"""Tests for RandomAgent, BaselinePPOAgent, EvalHarness, and TrajectoryExporter."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import pandas as pd

from cellgym import BioLabEnv, load_config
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
