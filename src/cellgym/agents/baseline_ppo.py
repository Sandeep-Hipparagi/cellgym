"""Self-contained NumPy Actor-Critic PPO baseline for BioLabEnv's hybrid Dict action space."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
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
    gamma: float = 0.90
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.05
    ppo_epochs: int = 6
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
        self._scalar_dim = 13
        self._legacy_feat_dims: tuple[int, ...] = (
            self.obs_dim * 2 + 7,
            self.obs_dim * 2 + 11,
        )
        self.feat_dim = self.obs_dim * 2 + self._scalar_dim
        self.n_interventions = len(env.get_allowed_intervention_mask())
        self.n_targets = len(env.catalog)
        self.n_assays = 4

        h = self.config.hidden_dim
        self.fc1 = _LinearLayer(self.feat_dim, h, self.rng, scale=0.1)
        self.fc2 = _LinearLayer(h, h, self.rng, scale=0.1)
        self.v_fc1 = _LinearLayer(self.feat_dim, h, self.rng, scale=0.1)
        self.v_fc2 = _LinearLayer(h, h, self.rng, scale=0.1)

        self.head_int = _LinearLayer(h, self.n_interventions, self.rng, scale=0.05)
        self.head_tgt = _LinearLayer(h, self.n_targets, self.rng, scale=0.05)
        self.head_assay = _LinearLayer(h, self.n_assays, self.rng, scale=0.05)
        self.head_dose = _LinearLayer(h, 1, self.rng, scale=0.05)
        self.head_value = _LinearLayer(h, 1, self.rng, scale=0.1)

        self.dose_std = np.float32(0.22)
        self._adam_step = 0
        self._belief_expr = np.zeros(self.obs_dim, dtype=np.float32)
        self._belief_mask = np.zeros(self.obs_dim, dtype=np.float32)
        self._initial_belief_expr = np.zeros(self.obs_dim, dtype=np.float32)
        self._has_initial_belief: bool = False
        self._first_assay_step: int | None = None
        self._last_step_index: int | None = None

    def reset_episode_memory(self) -> None:
        """Clear episode-scoped POMDP observation belief buffers."""
        self._belief_expr.fill(0.0)
        self._belief_mask.fill(0.0)
        self._initial_belief_expr.fill(0.0)
        self._has_initial_belief = False
        self._first_assay_step = None
        self._last_step_index = None

    def _named_layers(self) -> tuple[tuple[str, _LinearLayer], ...]:
        return (
            ("fc1", self.fc1),
            ("fc2", self.fc2),
            ("v_fc1", self.v_fc1),
            ("v_fc2", self.v_fc2),
            ("head_int", self.head_int),
            ("head_tgt", self.head_tgt),
            ("head_assay", self.head_assay),
            ("head_dose", self.head_dose),
            ("head_value", self.head_value),
        )

    def export_weights(self) -> dict[str, NDArray[np.float32]]:
        """Return an immutable snapshot of all policy/value layer weights."""
        weights: dict[str, NDArray[np.float32]] = {}
        for name, layer in self._named_layers():
            w_copy = layer.w.copy()
            b_copy = layer.b.copy()
            w_copy.setflags(write=False)
            b_copy.setflags(write=False)
            weights[f"{name}.w"] = w_copy
            weights[f"{name}.b"] = b_copy
        return weights

    def load_weights(self, weights: dict[str, NDArray[np.float32]]) -> None:
        """Load layer weights from an exported dictionary (supports v1/v2/v3/v4 schemas)."""
        for name, layer in self._named_layers():
            w_key = f"{name}.w"
            b_key = f"{name}.b"
            if name in ("v_fc1", "v_fc2") and (w_key not in weights or b_key not in weights):
                fallback_name = "fc1" if name == "v_fc1" else "fc2"
                w_arr = np.asarray(weights[f"{fallback_name}.w"], dtype=np.float32)
                b_arr = np.asarray(weights[f"{fallback_name}.b"], dtype=np.float32)
            else:
                w_arr = np.asarray(weights[w_key], dtype=np.float32)
                b_arr = np.asarray(weights[b_key], dtype=np.float32)
            if (
                name in ("fc1", "v_fc1")
                and w_arr.shape[0] in self._legacy_feat_dims
                and w_arr.shape[1] == layer.w.shape[1]
                and b_arr.shape == layer.b.shape
            ):
                padded = np.zeros(layer.w.shape, dtype=np.float32)
                padded[: w_arr.shape[0], :] = w_arr
                w_arr = padded
            if w_arr.shape != layer.w.shape or b_arr.shape != layer.b.shape:
                raise ValueError(
                    f"Weight shape mismatch for {name}: expected "
                    f"{layer.w.shape}/{layer.b.shape}, got {w_arr.shape}/{b_arr.shape}."
                )
            layer.w = w_arr.copy()
            layer.b = b_arr.copy()

    def save_weights(self, path: str | Path) -> Path:
        """Persist policy/value weights and schema metadata to an ``.npz`` file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = dict(self.export_weights())
        payload["schema_version"] = np.array([4], dtype=np.int32)
        np.savez(out_path, **payload)
        return out_path

    def load_weights_file(self, path: str | Path) -> None:
        """Load policy/value weights from a v1/v2 ``.npz`` file."""
        with np.load(Path(path), allow_pickle=False) as archive:
            weights = {
                k: np.asarray(archive[k], dtype=np.float32)
                for k in archive.files
                if k != "schema_version"
            }
            self.load_weights(weights)

    def fork_for_env(self, env: BioLabEnv, *, seed: int | None = None) -> BaselinePPOAgent:
        """Create an isolated agent copy bound to ``env`` with a fresh RNG and preserved memory."""
        cfg = PPOConfig(
            hidden_dim=self.config.hidden_dim,
            learning_rate=self.config.learning_rate,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            clip_eps=self.config.clip_eps,
            value_coef=self.config.value_coef,
            entropy_coef=self.config.entropy_coef,
            ppo_epochs=self.config.ppo_epochs,
            batch_episodes=self.config.batch_episodes,
            seed=self.config.seed if seed is None else int(seed),
        )
        clone = BaselinePPOAgent(env, config=cfg)
        clone.load_weights(self.export_weights())
        clone._belief_expr = self._belief_expr.copy()
        clone._belief_mask = self._belief_mask.copy()
        clone._initial_belief_expr = self._initial_belief_expr.copy()
        clone._has_initial_belief = self._has_initial_belief
        clone._first_assay_step = self._first_assay_step
        clone._last_step_index = self._last_step_index
        return clone

    def featurize(
        self,
        obs: dict[str, Any],
        *,
        update_memory: bool = True,
    ) -> NDArray[np.float32]:
        """Convert POMDP Dict observation into a normalized feature vector with belief memory."""
        raw_mask = np.asarray(obs["observed_mask"], dtype=np.float32) > 0.5
        raw_expr = np.where(
            raw_mask,
            np.asarray(obs["observed_expression"], dtype=np.float32) / np.float32(16.0),
            np.float32(0.0),
        )
        step_idx = int(obs["step_index"])

        if update_memory:
            if step_idx == 0 or (
                self._last_step_index is not None and step_idx < self._last_step_index
            ):
                self.reset_episode_memory()
            self._last_step_index = step_idx

            if np.any(raw_mask):
                prior_valid = self._belief_mask > 0.5
                blended = np.where(
                    prior_valid,
                    np.float32(0.35) * self._belief_expr + np.float32(0.65) * raw_expr,
                    raw_expr,
                )
                self._belief_expr = np.where(raw_mask, blended, self._belief_expr).astype(
                    np.float32
                )
                self._belief_mask = np.where(
                    raw_mask,
                    np.float32(1.0),
                    self._belief_mask * np.float32(0.95),
                ).astype(np.float32)
                if not self._has_initial_belief:
                    self._initial_belief_expr = self._belief_expr.copy()
                    self._has_initial_belief = True
                    self._first_assay_step = step_idx
            else:
                self._belief_mask = (self._belief_mask * np.float32(0.95)).astype(np.float32)

            expr = self._belief_expr
            mask = self._belief_mask
        else:
            expr = np.where(raw_mask, raw_expr, self._belief_expr).astype(np.float32)
            mask = np.where(
                raw_mask, np.float32(1.0), self._belief_mask * np.float32(0.95)
            ).astype(np.float32)

        measured_valid = mask > 0.01
        has_transcriptomic_assay = 1.0 if np.any(measured_valid) else 0.0
        measured_fraction = float(np.mean(measured_valid))
        measured_expr_mean = float(np.mean(expr[measured_valid])) if np.any(measured_valid) else 0.0
        measured_expr_std = float(np.std(expr[measured_valid])) if np.any(measured_valid) else 0.0
        if np.any(measured_valid) and self._has_initial_belief:
            expr_shift = float(
                np.clip(
                    np.mean(np.abs(expr[measured_valid] - self._initial_belief_expr[measured_valid]))
                    * 4.0,
                    0.0,
                    1.0,
                )
            )
        else:
            expr_shift = 0.0
        steps_since_assay = (
            float(max(0, step_idx - self._first_assay_step)) / max(float(self.env.max_steps), 1.0)
            if self._first_assay_step is not None
            else 0.0
        )

        scalars = np.array(
            [
                float(obs["viability"][0]),
                float(obs["remaining_budget"][0]),
                float(obs["elapsed_time"][0]),
                float(obs["uncertainty"][0]) / 5.0,
                float(obs["uncertainty"][1]) / 5.0,
                float(obs["last_assay_type"]) / 3.0,
                float(step_idx) / max(float(self.env.max_steps), 1.0),
                has_transcriptomic_assay,
                measured_fraction,
                measured_expr_mean,
                measured_expr_std,
                expr_shift,
                steps_since_assay,
            ],
            dtype=np.float32,
        )
        return np.concatenate([expr, mask, scalars]).astype(np.float32)

    def _scale_features(self, feats: NDArray[np.float32]) -> NDArray[np.float32]:
        """Balance gene mask energy against expression and discriminative POMDP state signals."""
        x = feats.copy()
        x[:, self.obs_dim : 2 * self.obs_dim] *= np.float32(0.20)
        # Keep baseline scalars (viability, budget, elapsed) unamplified so tanh(fc1)
        # does not saturate; amplify post-assay temporal & shift indicators cleanly.
        x[:, 2 * self.obs_dim + 6] *= np.float32(2.0)   # step_idx / max_steps
        x[:, 2 * self.obs_dim + 7] *= np.float32(1.5)   # has_transcriptomic_assay
        x[:, 2 * self.obs_dim + 11] *= np.float32(2.0)  # expr_shift
        x[:, 2 * self.obs_dim + 12] *= np.float32(4.0)  # steps_since_assay
        return x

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
        x = self._scale_features(feats)
        h1 = np.tanh(self.fc1.forward(x)).astype(np.float32)
        h2 = np.tanh(self.fc2.forward(h1)).astype(np.float32)
        vh1 = np.tanh(self.v_fc1.forward(x)).astype(np.float32)
        vh2 = np.tanh(self.v_fc2.forward(vh1)).astype(np.float32)
        raw_int = self.head_int.forward(h2)
        cap = np.float32(3.0)
        logits_int = (cap * np.tanh(raw_int / cap)).astype(np.float32)
        logits_tgt = self.head_tgt.forward(h2)
        logits_assay = self.head_assay.forward(h2)
        dose_mu = _sigmoid(self.head_dose.forward(h2)).reshape(-1)
        values = self.head_value.forward(vh2).reshape(-1)
        return h1, h2, logits_int, logits_tgt, logits_assay, dose_mu, values

    def _masked_intervention_probs(
        self, logits_int: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        mask = self.env.get_allowed_intervention_mask()
        masked_logits = np.where(mask[None, :], logits_int, np.float32(-1e9))
        return _softmax(masked_logits)

    def _masked_target_probs(
        self,
        logits_tgt: NDArray[np.float32],
        act_int: NDArray[np.int64] | int,
    ) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
        if isinstance(act_int, (int, np.integer)):
            mask = self.env.get_valid_target_mask(int(act_int))[None, :]
        else:
            mask = np.stack(
                [self.env.get_valid_target_mask(int(i)) for i in act_int],
                axis=0,
            )
        masked_logits = np.where(mask, logits_tgt, np.float32(-1e9))
        return _softmax(masked_logits), mask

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
        p_tgt, _ = self._masked_target_probs(logits_tgt, act_int)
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
        p_assay = _softmax(l_assay)[0]

        if deterministic:
            a_int = int(np.argmax(p_int))
            p_tgt = self._masked_target_probs(l_tgt, a_int)[0][0]
            a_tgt = int(np.argmax(p_tgt))
            a_assay = int(np.argmax(p_assay))
            a_dose = float(np.clip(d_mu[0], 0.05, 0.98))
        else:
            a_int = int(self.rng.choice(self.n_interventions, p=p_int))
            p_tgt = self._masked_target_probs(l_tgt, a_int)[0][0]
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
            self.reset_episode_memory()
            obs, _ = self.env.reset(seed=seed + ep)
            feats_buf: list[NDArray[np.float32]] = []
            act_int_buf: list[int] = []
            act_tgt_buf: list[int] = []
            act_assay_buf: list[int] = []
            act_dose_buf: list[float] = []
            rew_buf: list[float] = []
            val_buf: list[float] = []
            old_lp_buf: list[float] = []
            term_buf: list[bool] = []

            ep_return = 0.0
            done = False
            last_terminated = False
            last_truncated = False
            while not done:
                feat = self.featurize(obs)
                _, _, l_int, l_tgt, l_assay, d_mu, val = self._forward_batch(feat[None, :])
                p_int = self._masked_intervention_probs(l_int)[0]
                p_assay = _softmax(l_assay)[0]

                # Training-only exploration floor over allowed interventions prevents terminal-action collapse
                allowed_mask = self.env.get_allowed_intervention_mask()
                n_allowed = int(np.sum(allowed_mask))
                progress_frac = ep / max(total_episodes, 1)
                if n_allowed > 1:
                    eps_floor = 0.10 * (1.0 - 0.5 * progress_frac)
                    uniform_allowed = allowed_mask.astype(np.float32) / np.float32(n_allowed)
                    p_int_sample = (1.0 - eps_floor) * p_int + eps_floor * uniform_allowed
                    p_int_sample = p_int_sample / np.sum(p_int_sample)
                else:
                    p_int_sample = p_int

                a_int = int(self.rng.choice(self.n_interventions, p=p_int_sample))
                p_tgt = self._masked_target_probs(l_tgt, a_int)[0][0]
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
                last_terminated = bool(terminated)
                last_truncated = bool(truncated)
                done = bool(last_terminated or last_truncated)

                feats_buf.append(feat)
                act_int_buf.append(a_int)
                act_tgt_buf.append(a_tgt)
                act_assay_buf.append(a_assay)
                act_dose_buf.append(a_dose)
                rew_buf.append(float(reward))
                val_buf.append(float(val[0]))
                old_lp_buf.append(float(lp[0]))
                term_buf.append(last_terminated)

                obs = next_obs
                ep_return += float(reward)

            episode_returns.append(ep_return)

            t_len = len(rew_buf)
            ep_adv = np.zeros(t_len, dtype=np.float32)
            gae = 0.0
            next_val = 0.0
            if t_len > 0 and last_truncated and not last_terminated:
                boot_feat = self.featurize(obs)[None, :]
                _, _, _, _, _, _, boot_v = self._forward_batch(boot_feat)
                next_val = float(boot_v[0])
            for t in reversed(range(t_len)):
                non_terminal = 0.0 if term_buf[t] else 1.0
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
        entropy_coef: float | None = None,
    ) -> None:
        eff_ent = self.config.entropy_coef if entropy_coef is None else float(entropy_coef)
        t_len = len(returns)
        if t_len > 1:
            advantages = (
                (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-6)
            ).astype(np.float32)

        x = self._scale_features(feats)
        cap = np.float32(3.0)
        for _ in range(self.config.ppo_epochs):
            self._adam_step += 1
            h1, h2, l_int, l_tgt, l_assay, d_mu, v_pred = self._forward_batch(feats)
            vh1 = np.tanh(self.v_fc1.forward(x)).astype(np.float32)
            vh2 = np.tanh(self.v_fc2.forward(vh1)).astype(np.float32)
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
            p_tgt, tgt_mask = self._masked_target_probs(l_tgt, act_int)
            p_assay = _softmax(l_assay)

            grad_l_int = _categorical_grad(
                p_int, act_int, pg_weight, max(eff_ent, 0.08)
            )
            grad_l_int = grad_l_int + (np.float32(0.008) / max(t_len, 1)) * l_int
            mask = self.env.get_allowed_intervention_mask()
            grad_l_int = np.where(mask[None, :], grad_l_int, np.float32(0.0))
            t_int = l_int / cap
            grad_l_int = (grad_l_int * (np.float32(1.0) - t_int * t_int)).astype(np.float32)
            grad_l_tgt = _categorical_grad(p_tgt, act_tgt, pg_weight, self.config.entropy_coef)
            grad_l_tgt = np.where(tgt_mask, grad_l_tgt, np.float32(0.0))
            grad_l_assay = _categorical_grad(
                p_assay, act_assay, pg_weight, self.config.entropy_coef
            )

            # Gaussian dosage head gradient: d(-lp)/dmu = -(act - mu)/std^2 -> dL/d(raw_dose)
            grad_d_mu = pg_weight * (-(act_dose - d_mu) / (float(self.dose_std) ** 2))
            grad_l_dose = (grad_d_mu * d_mu * (1.0 - d_mu))[:, None].astype(np.float32)

            # Value head MSE gradient on decoupled critic trunk
            grad_v = (
                self.config.value_coef * (2.0 * (v_pred - returns) / max(t_len, 1))
            )[:, None].astype(np.float32)

            grad_h2 = (
                grad_l_int @ self.head_int.w.T
                + grad_l_tgt @ self.head_tgt.w.T
                + grad_l_assay @ self.head_assay.w.T
                + grad_l_dose @ self.head_dose.w.T
            )
            grad_z2 = grad_h2 * (1.0 - h2 * h2)
            grad_h1 = grad_z2 @ self.fc2.w.T
            grad_z1 = grad_h1 * (1.0 - h1 * h1)

            grad_vh2 = grad_v @ self.head_value.w.T
            grad_vz2 = grad_vh2 * (1.0 - vh2 * vh2)
            grad_vh1 = grad_vz2 @ self.v_fc2.w.T
            grad_vz1 = grad_vh1 * (1.0 - vh1 * vh1)

            lr = self.config.learning_rate
            step = self._adam_step
            self.head_int.step_adam(h2.T @ grad_l_int, np.sum(grad_l_int, axis=0), lr * 2.0, step)
            self.head_tgt.step_adam(h2.T @ grad_l_tgt, np.sum(grad_l_tgt, axis=0), lr, step)
            self.head_assay.step_adam(h2.T @ grad_l_assay, np.sum(grad_l_assay, axis=0), lr, step)
            self.head_dose.step_adam(h2.T @ grad_l_dose, np.sum(grad_l_dose, axis=0), lr, step)
            self.head_value.step_adam(vh2.T @ grad_v, np.sum(grad_v, axis=0), lr, step)
            self.fc2.step_adam(h1.T @ grad_z2, np.sum(grad_z2, axis=0), lr, step)
            self.fc1.step_adam(x.T @ grad_z1, np.sum(grad_z1, axis=0), lr, step)
            self.v_fc2.step_adam(vh1.T @ grad_vz2, np.sum(grad_vz2, axis=0), lr, step)
            self.v_fc1.step_adam(x.T @ grad_vz1, np.sum(grad_vz1, axis=0), lr, step)
