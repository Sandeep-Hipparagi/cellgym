"""Tests for RandomAgent, BaselinePPOAgent, EvalHarness, and TrajectoryExporter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from cellgym import AssayReadoutType, BioLabEnv, InterventionClass, load_config
from cellgym.agents import BaselinePPOAgent, PPOConfig, RandomAgent, evaluate_agent
from cellgym.logging import TrajectoryExporter


def test_ppo_training_eval_and_trajectory_export(tmp_path: Path) -> None:
    cfg = load_config(task_name="sensitization", noise_name="low_noise")
    cfg.environment.n_genes = 2000
    cfg.environment.n_cells = 16
    cfg.environment.max_steps = 6
    cfg.budgets.max_steps = 6

    env = BioLabEnv(config=cfg)
    rand_agent = RandomAgent(env, seed=1)
    rand_eval = evaluate_agent(env, rand_agent, agent_name="random", n_episodes=3, deterministic=False)
    assert rand_eval.n_episodes == 3

    ppo = BaselinePPOAgent(env, config=PPOConfig(hidden_dim=32, ppo_epochs=2, seed=42))
    train_returns = ppo.train(total_episodes=6, seed=10)
    assert len(train_returns) == 6

    exporter = TrajectoryExporter(task_name="sensitization")
    ppo_eval = evaluate_agent(
        env,
        ppo,
        agent_name="ppo",
        n_episodes=3,
        deterministic=True,
        exporter=exporter,
    )
    assert ppo_eval.n_episodes == 3
    assert ppo_eval.mean_steps >= 1.0

    pq_path = exporter.export_parquet(tmp_path / "traj.parquet")
    h5_path = exporter.export_anndata(tmp_path / "cells.h5ad")
    assert pq_path.exists()
    assert h5_path.exists()

    df = pd.read_parquet(pq_path)
    assert len(df) >= 3
    assert {"episode_id", "step", "target_id", "reward", "epistemic_uncertainty"}.issubset(
        df.columns
    )

    adata = ad.read_h5ad(h5_path)
    assert adata.n_vars == 2000
    assert adata.n_obs >= 3
    assert "in_50_panel" in adata.var.columns


def test_ppo_truncation_bootstrap_target_masking_and_pomdp_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config(task_name="sensitization", noise_name="low_noise")
    cfg.environment.n_genes = 256
    cfg.environment.n_cells = 16
    cfg.environment.max_steps = 4
    cfg.budgets.max_steps = 4
    env = BioLabEnv(config=cfg)

    agent = BaselinePPOAgent(env, config=PPOConfig(hidden_dim=16, seed=7))

    # 1. Cross-step POMDP belief memory retains prior readouts after VIABILITY_ONLY
    obs0, _ = env.reset(seed=12)
    f0 = agent.featurize(obs0)
    assert float(np.sum(f0[env.obs_dim : 2 * env.obs_dim])) == 0.0

    obs1, _, _, _, _ = env.step_custom(
        intervention_type=InterventionClass.SMALL_MOLECULE,
        target_id_or_smiles="trametinib",
        dosage_level=0.5,
        assay_readout_type=AssayReadoutType.TARGETED_PANEL_50,
    )
    f1 = agent.featurize(obs1)
    assert float(np.sum(f1[env.obs_dim : env.obs_dim + 50])) == pytest.approx(50.0)

    obs2, _, _, _, _ = env.step_custom(
        intervention_type=InterventionClass.SMALL_MOLECULE,
        target_id_or_smiles="dmso_vehicle",
        dosage_level=0.1,
        assay_readout_type=AssayReadoutType.VIABILITY_ONLY,
    )
    assert float(np.sum(obs2["observed_mask"])) == 0.0
    f2 = agent.featurize(obs2)
    # Retained panel beliefs remain active despite VIABILITY_ONLY masking
    assert np.allclose(f2[:50], f1[:50])
    assert float(np.mean(f2[env.obs_dim : env.obs_dim + 50])) > 0.90

    forked = agent.fork_for_env(env, seed=99)
    assert np.allclose(forked._belief_expr, agent._belief_expr)
    assert np.allclose(forked._belief_mask, agent._belief_mask)

    # 2. Action-conditioned target masking never samples targets outside valid_target_indices
    agent.head_tgt.b[:] = -20.0
    # Force an out-of-class target (CRISPR index) to have huge logit
    crispr_indices = env.valid_target_indices(InterventionClass.CRISPR)
    assert crispr_indices
    agent.head_tgt.b[crispr_indices[0]] = 50.0
    # Force intervention choice to SMALL_MOLECULE (index 0)
    agent.head_int.b[:] = -50.0
    agent.head_int.b[0] = 50.0
    sm_valid = set(env.valid_target_indices(InterventionClass.SMALL_MOLECULE))
    for det in (True, False):
        act = agent.act(obs1, deterministic=det)
        assert act["intervention_type"] == 0
        assert act["target_id_or_smiles"] in sm_valid

    # 3. Truncated episodes bootstrap V(next_obs) while terminated episodes zero next_val
    captured_returns: list[np.ndarray] = []

    def capture_update(**kwargs: object) -> None:
        captured_returns.append(np.asarray(kwargs["returns"], dtype=np.float32))

    monkeypatch.setattr(agent, "_update_ppo", capture_update)

    for is_term, is_trunc in ((False, True), (True, False)):
        step_counter = {"n": 0}
        orig_step = env.step

        def one_step_done(
            action: dict[str, Any],
            _orig: Any = orig_step,
            _term: bool = is_term,
            _trunc: bool = is_trunc,
            _cnt: dict[str, int] = step_counter,
        ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
            _cnt["n"] += 1
            o, _r, _t, _tr, inf = _orig(action)
            return o, 1.0, _term, _trunc, inf

        monkeypatch.setattr(env, "step", one_step_done)
        # Set constant positive value head bias so V(next_obs) ~ 2.0
        agent.head_value.w.fill(0.0)
        agent.head_value.b.fill(2.0)
        agent.train(total_episodes=1, seed=5)
        monkeypatch.setattr(env, "step", orig_step)

    trunc_ret = float(captured_returns[0][0])
    term_ret = float(captured_returns[1][0])
    assert trunc_ret == pytest.approx(1.0 + agent.config.gamma * 2.0, abs=1e-4)
    assert term_ret == pytest.approx(1.0, abs=1e-4)

    # 4. Backward compatibility: v3 weight snapshot without v_fc1/v_fc2 loads into v4 agent
    v3_weights = {
        k: v for k, v in agent.export_weights().items() if not k.startswith(("v_fc1.", "v_fc2."))
    }
    restored = BaselinePPOAgent(env, config=PPOConfig(hidden_dim=16, seed=77))
    restored.load_weights(v3_weights)
    assert np.allclose(restored.v_fc1.w, restored.fc1.w)
    assert np.allclose(restored.v_fc2.w, restored.fc2.w)
