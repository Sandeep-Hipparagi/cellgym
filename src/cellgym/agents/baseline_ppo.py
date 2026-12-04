"""Self-contained NumPy Actor-Critic PPO baseline for BioLabEnv's hybrid Dict action space."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cellgym.envs.biolab_env import BioLabEnv


def _softmax(logits: NDArray[np.float32]) -> NDArray[np.float32]:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return np.asarray(exp / np.sum(exp, axis=-1, keepdims=True), dtype=np.float32)


def _sigmoid(x: NDArray[np.float32]) -> NDArray[np.float32]:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -15.0, 15.0)))).astype(np.float32)


def _categorical_grad(
    probs: NDArray[np.float32],
    actions: NDArray[np.int64],
    pg_weight: NDArray[np.float32],
    entropy_coef: float,
) -> NDArray[np.float32]:
    """Compute exact softmax policy gradient + negative-entropy regularization gradient."""
    t_len = probs.shape[0]
    idx = np.arange(t_len)
    grad = probs.copy()
    grad[idx, actions] -= 1.0
    grad *= pg_weight[:, None]

    log_p = np.log(np.clip(probs, 1e-7, 1.0))
    entropy = -np.sum(probs * log_p, axis=-1, keepdims=True)
    # d(-H)/dz_j = p_j * (log(p_j) + H(p))
    grad += (entropy_coef / max(t_len, 1)) * probs * (log_p + entropy)
    return grad.astype(np.float32)


@dataclass
class PPOConfig:
    """Hyperparameters for BaselinePPOAgent."""

    hidden_dim: int = 64
    learning_rate: float = 1e-3
    gamma: float = 0.97
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.05
    ppo_epochs: int = 4
    batch_episodes: int = 4
    seed: int = 42


class _LinearLayer:
    """Linear layer with Adam optimizer state in NumPy."""

    def __init__(self, in_dim: int, out_dim: int, rng: np.random.Generator, scale: float = 0.1) -> None:
        limit = np.sqrt(2.0 / max(in_dim + out_dim, 1)) * (scale * 10.0)
        self.w = rng.normal(0.0, limit, size=(in_dim, out_dim)).astype(np.float32)
        self.b = np.zeros(out_dim, dtype=np.float32)
        self.m_w = np.zeros_like(self.w)
        self.v_w = np.zeros_like(self.w)
        self.m_b = np.zeros_like(self.b)
        self.v_b = np.zeros_like(self.b)

    def forward(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
        return (x @ self.w + self.b).astype(np.float32)

    def step_adam(
        self,
        grad_w: NDArray[np.float32],
        grad_b: NDArray[np.float32],
        lr: float,
        step_idx: int,
    ) -> None:
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        # Gradient clipping for numerical stability
        grad_w = np.clip(grad_w, -2.0, 2.0)
        grad_b = np.clip(grad_b, -2.0, 2.0)

        self.m_w = beta1 * self.m_w + (1.0 - beta1) * grad_w
        self.v_w = beta2 * self.v_w + (1.0 - beta2) * (grad_w * grad_w)
        m_hat_w = self.m_w / (1.0 - beta1**step_idx)
        v_hat_w = self.v_w / (1.0 - beta2**step_idx)
        self.w -= np.float32(lr) * (m_hat_w / (np.sqrt(v_hat_w) + eps)).astype(np.float32)

        self.m_b = beta1 * self.m_b + (1.0 - beta1) * grad_b
        self.v_b = beta2 * self.v_b + (1.0 - beta2) * (grad_b * grad_b)
        m_hat_b = self.m_b / (1.0 - beta1**step_idx)
        v_hat_b = self.v_b / (1.0 - beta2**step_idx)
        self.b -= np.float32(lr) * (m_hat_b / (np.sqrt(v_hat_b) + eps)).astype(np.float32)


class BaselinePPOAgent:
    """Multi-head Actor-Critic PPO agent operating directly on BioLabEnv POMDP observations."""

    def __init__(self, env: BioLabEnv, config: PPOConfig | None = None) -> None:
        self.env = env
        self.config = config or PPOConfig()
        self.rng = np.random.default_rng(self.config.seed)

        self.obs_dim = env.obs_dim
        self.feat_dim = self.obs_dim * 2 + 7
        self.n_interventions = len(env.get_allowed_intervention_mask())
        self.n_targets = len(env.catalog)
        self.n_assays = 4

        h = self.config.hidden_dim
        self.fc1 = _LinearLayer(self.feat_dim, h, self.rng, scale=0.1)
        self.fc2 = _LinearLayer(h, h, self.rng, scale=0.1)

        self.head_int = _LinearLayer(h, self.n_interventions, self.rng, scale=0.05)
        self.head_tgt = _LinearLayer(h, self.n_targets, self.rng, scale=0.05)
        self.head_assay = _LinearLayer(h, self.n_assays, self.rng, scale=0.05)
        self.head_dose = _LinearLayer(h, 1, self.rng, scale=0.05)
        self.head_value = _LinearLayer(h, 1, self.rng, scale=0.1)

        self.dose_std = np.float32(0.22)
        self._adam_step = 0

    def featurize(self, obs: dict[str, Any]) -> NDArray[np.float32]:
        """Convert POMDP Dict observation into a normalized feature vector."""
        expr = np.where(
            np.asarray(obs["observed_mask"], dtype=np.float32) > 0.5,
            np.asarray(obs["observed_expression"], dtype=np.float32) / np.float32(16.0),
            np.float32(0.0),
        )
        mask = np.asarray(obs["observed_mask"], dtype=np.float32)
        scalars = np.array(
            [
                float(obs["viability"][0]),
                float(obs["remaining_budget"][0]),
                float(obs["elapsed_time"][0]),
                float(obs["uncertainty"][0]) / 5.0,
                float(obs["uncertainty"][1]) / 5.0,
                float(obs["last_assay_type"]) / 3.0,
                float(obs["step_index"]) / max(float(self.env.max_steps), 1.0),
            ],
            dtype=np.float32,
        )
        return np.concatenate([expr, mask, scalars]).astype(np.float32)

    def _forward_batch(
        self, feats: NDArray[np.float32]
    ) -> tuple[
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
    ]:
        h1 = np.tanh(self.fc1.forward(feats)).astype(np.float32)
        h2 = np.tanh(self.fc2.forward(h1)).astype(np.float32)
        logits_int = self.head_int.forward(h2)
        logits_tgt = self.head_tgt.forward(h2)
        logits_assay = self.head_assay.forward(h2)
        dose_mu = _sigmoid(self.head_dose.forward(h2)).reshape(-1)
        values = self.head_value.forward(h2).reshape(-1)
        return h1, h2, logits_int, logits_tgt, logits_assay, dose_mu, values

    def _masked_intervention_probs(
        self, logits_int: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        mask = self.env.get_allowed_intervention_mask()
        masked_logits = np.where(mask[None, :], logits_int, np.float32(-1e9))
        return _softmax(masked_logits)

    def _action_log_prob(
        self,
        logits_int: NDArray[np.float32],
        logits_tgt: NDArray[np.float32],
        logits_assay: NDArray[np.float32],
        dose_mu: NDArray[np.float32],
        act_int: NDArray[np.int64],
        act_tgt: NDArray[np.int64],
        act_assay: NDArray[np.int64],
        act_dose: NDArray[np.float32],
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        p_int = self._masked_intervention_probs(logits_int)
        p_tgt = _softmax(logits_tgt)
        p_assay = _softmax(logits_assay)

        idx = np.arange(len(act_int))
        lp_int = np.log(np.clip(p_int[idx, act_int], 1e-7, 1.0))
        lp_tgt = np.log(np.clip(p_tgt[idx, act_tgt], 1e-7, 1.0))
        lp_assay = np.log(np.clip(p_assay[idx, act_assay], 1e-7, 1.0))

        std = float(self.dose_std)
        lp_dose = -0.5 * (((act_dose - dose_mu) / std) ** 2) - np.log(std * np.sqrt(2.0 * np.pi))

        total_lp = (lp_int + lp_tgt + lp_assay + lp_dose).astype(np.float32)
        entropy = (
            -np.sum(p_int * np.log(np.clip(p_int, 1e-7, 1.0)), axis=-1)
            - np.sum(p_tgt * np.log(np.clip(p_tgt, 1e-7, 1.0)), axis=-1)
            - np.sum(p_assay * np.log(np.clip(p_assay, 1e-7, 1.0)), axis=-1)
        ).astype(np.float32)
        return total_lp, entropy

    def act(
        self,
        observation: dict[str, Any],
        *,
        deterministic: bool = False,
    ) -> dict[str, Any]:
        """Select a hybrid action from the current POMDP observation."""
        feat = self.featurize(observation)[None, :]
        _, _, l_int, l_tgt, l_assay, d_mu, _ = self._forward_batch(feat)

        p_int = self._masked_intervention_probs(l_int)[0]
        p_tgt = _softmax(l_tgt)[0]
        p_assay = _softmax(l_assay)[0]

        if deterministic:
            a_int = int(np.argmax(p_int))
            a_tgt = int(np.argmax(p_tgt))
            a_assay = int(np.argmax(p_assay))
            a_dose = float(np.clip(d_mu[0], 0.05, 0.98))
        else:
            a_int = int(self.rng.choice(self.n_interventions, p=p_int))
            a_tgt = int(self.rng.choice(self.n_targets, p=p_tgt))
            a_assay = int(self.rng.choice(self.n_assays, p=p_assay))
            a_dose = float(
                np.clip(self.rng.normal(float(d_mu[0]), float(self.dose_std)), 0.05, 0.98)
            )

        return {
            "intervention_type": a_int,
            "target_id_or_smiles": a_tgt,
            "dosage_level": np.array([a_dose], dtype=np.float32),
            "assay_readout_type": a_assay,
        }

    def train(self, total_episodes: int = 40, *, seed: int = 42) -> list[float]:
        """Run on-policy PPO training across ``total_episodes`` with multi-episode batching."""
        episode_returns: list[float] = []

        batch_feats: list[NDArray[np.float32]] = []
        batch_int: list[int] = []
        batch_tgt: list[int] = []
        batch_assay: list[int] = []
        batch_dose: list[float] = []
        batch_adv: list[float] = []
        batch_ret: list[float] = []
        batch_old_lp: list[float] = []

        for ep in range(total_episodes):
            obs, _ = self.env.reset(seed=seed + ep)
            feats_buf: list[NDArray[np.float32]] = []
            act_int_buf: list[int] = []
            act_tgt_buf: list[int] = []
            act_assay_buf: list[int] = []
            act_dose_buf: list[float] = []
            rew_buf: list[float] = []
            val_buf: list[float] = []
            old_lp_buf: list[float] = []
            done_buf: list[bool] = []

            ep_return = 0.0
            done = False
            while not done:
                feat = self.featurize(obs)
                _, _, l_int, l_tgt, l_assay, d_mu, val = self._forward_batch(feat[None, :])
                p_int = self._masked_intervention_probs(l_int)[0]
                p_tgt = _softmax(l_tgt)[0]
                p_assay = _softmax(l_assay)[0]

                a_int = int(self.rng.choice(self.n_interventions, p=p_int))
                a_tgt = int(self.rng.choice(self.n_targets, p=p_tgt))
                a_assay = int(self.rng.choice(self.n_assays, p=p_assay))
                a_dose = float(
                    np.clip(self.rng.normal(float(d_mu[0]), float(self.dose_std)), 0.05, 0.98)
                )

                lp, _ = self._action_log_prob(
                    l_int,
                    l_tgt,
                    l_assay,
                    d_mu,
                    np.array([a_int], dtype=np.int64),
                    np.array([a_tgt], dtype=np.int64),
                    np.array([a_assay], dtype=np.int64),
                    np.array([a_dose], dtype=np.float32),
                )

                action = {
                    "intervention_type": a_int,
                    "target_id_or_smiles": a_tgt,
                    "dosage_level": np.array([a_dose], dtype=np.float32),
                    "assay_readout_type": a_assay,
                }
                next_obs, reward, terminated, truncated, _ = self.env.step(action)
                done = bool(terminated or truncated)

                feats_buf.append(feat)
                act_int_buf.append(a_int)
                act_tgt_buf.append(a_tgt)
                act_assay_buf.append(a_assay)
                act_dose_buf.append(a_dose)
                rew_buf.append(float(reward))
                val_buf.append(float(val[0]))
                old_lp_buf.append(float(lp[0]))
                done_buf.append(done)

                obs = next_obs
                ep_return += float(reward)

            episode_returns.append(ep_return)

            t_len = len(rew_buf)
            ep_adv = np.zeros(t_len, dtype=np.float32)
            gae = 0.0
            next_val = 0.0
            for t in reversed(range(t_len)):
                non_terminal = 0.0 if done_buf[t] else 1.0
                delta = rew_buf[t] + self.config.gamma * next_val * non_terminal - val_buf[t]
                gae = delta + self.config.gamma * self.config.gae_lambda * non_terminal * gae
                ep_adv[t] = np.float32(gae)
                next_val = val_buf[t]
            ep_ret = ep_adv + np.array(val_buf, dtype=np.float32)

            batch_feats.extend(feats_buf)
            batch_int.extend(act_int_buf)
            batch_tgt.extend(act_tgt_buf)
            batch_assay.extend(act_assay_buf)
            batch_dose.extend(act_dose_buf)
            batch_adv.extend(ep_adv.tolist())
            batch_ret.extend(ep_ret.tolist())
            batch_old_lp.extend(old_lp_buf)

            is_batch_end = ((ep + 1) % self.config.batch_episodes == 0) or (
                ep + 1 == total_episodes
            )
            if is_batch_end and batch_feats:
                self._update_ppo(
                    feats=np.stack(batch_feats, axis=0),
                    act_int=np.array(batch_int, dtype=np.int64),
                    act_tgt=np.array(batch_tgt, dtype=np.int64),
                    act_assay=np.array(batch_assay, dtype=np.int64),
                    act_dose=np.array(batch_dose, dtype=np.float32),
                    advantages=np.array(batch_adv, dtype=np.float32),
                    returns=np.array(batch_ret, dtype=np.float32),
                    old_log_probs=np.array(batch_old_lp, dtype=np.float32),
                )
                batch_feats.clear()
                batch_int.clear()
                batch_tgt.clear()
                batch_assay.clear()
                batch_dose.clear()
                batch_adv.clear()
                batch_ret.clear()
                batch_old_lp.clear()

        return episode_returns

    def _update_ppo(
        self,
        *,
        feats: NDArray[np.float32],
        act_int: NDArray[np.int64],
        act_tgt: NDArray[np.int64],
        act_assay: NDArray[np.int64],
        act_dose: NDArray[np.float32],
        advantages: NDArray[np.float32],
        returns: NDArray[np.float32],
        old_log_probs: NDArray[np.float32],
    ) -> None:
        t_len = len(returns)
        if t_len > 1:
            advantages = (
                (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-6)
            ).astype(np.float32)

        for _ in range(self.config.ppo_epochs):
            self._adam_step += 1
            h1, h2, l_int, l_tgt, l_assay, d_mu, v_pred = self._forward_batch(feats)
            new_lp, _ = self._action_log_prob(
                l_int, l_tgt, l_assay, d_mu, act_int, act_tgt, act_assay, act_dose
            )

            ratio = np.exp(np.clip(new_lp - old_log_probs, -10.0, 10.0)).astype(np.float32)
            clipped_mask = (
                ((advantages > 0) & (ratio > 1.0 + self.config.clip_eps))
                | ((advantages < 0) & (ratio < 1.0 - self.config.clip_eps))
            )
            pg_weight = (
                np.where(clipped_mask, np.float32(0.0), ratio * advantages) / max(t_len, 1)
            ).astype(np.float32)

            p_int = self._masked_intervention_probs(l_int)
            p_tgt = _softmax(l_tgt)
            p_assay = _softmax(l_assay)

            grad_l_int = _categorical_grad(p_int, act_int, pg_weight, self.config.entropy_coef)
            mask = self.env.get_allowed_intervention_mask()
            grad_l_int = np.where(mask[None, :], grad_l_int, np.float32(0.0))
            grad_l_tgt = _categorical_grad(p_tgt, act_tgt, pg_weight, self.config.entropy_coef)
            grad_l_assay = _categorical_grad(
                p_assay, act_assay, pg_weight, self.config.entropy_coef
            )

            # Gaussian dosage head gradient: d(-lp)/dmu = -(act - mu)/std^2 -> dL/d(raw_dose)
            grad_d_mu = pg_weight * (-(act_dose - d_mu) / (float(self.dose_std) ** 2))
            grad_l_dose = (grad_d_mu * d_mu * (1.0 - d_mu))[:, None].astype(np.float32)

            # Value head MSE gradient
            grad_v = (
                self.config.value_coef * (2.0 * (v_pred - returns) / max(t_len, 1))
            )[:, None].astype(np.float32)

            # Backpropagate through shared trunk
            grad_h2 = (
                grad_l_int @ self.head_int.w.T
                + grad_l_tgt @ self.head_tgt.w.T
                + grad_l_assay @ self.head_assay.w.T
                + grad_l_dose @ self.head_dose.w.T
                + grad_v @ self.head_value.w.T
            )
            grad_z2 = grad_h2 * (1.0 - h2 * h2)
            grad_h1 = grad_z2 @ self.fc2.w.T
            grad_z1 = grad_h1 * (1.0 - h1 * h1)

            lr = self.config.learning_rate
            step = self._adam_step
            self.head_int.step_adam(h2.T @ grad_l_int, np.sum(grad_l_int, axis=0), lr, step)
            self.head_tgt.step_adam(h2.T @ grad_l_tgt, np.sum(grad_l_tgt, axis=0), lr, step)
            self.head_assay.step_adam(h2.T @ grad_l_assay, np.sum(grad_l_assay, axis=0), lr, step)
            self.head_dose.step_adam(h2.T @ grad_l_dose, np.sum(grad_l_dose, axis=0), lr, step)
            self.head_value.step_adam(h2.T @ grad_v, np.sum(grad_v, axis=0), lr, step)
            self.fc2.step_adam(h1.T @ grad_z2, np.sum(grad_z2, axis=0), lr, step)
            self.fc1.step_adam(feats.T @ grad_z1, np.sum(grad_z1, axis=0), lr, step)
