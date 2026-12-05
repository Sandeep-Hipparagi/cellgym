"""Build compact pre-trained .npz PPO weights for instant Vercel API inference."""

from __future__ import annotations

import argparse
from pathlib import Path

from cellgym import BioLabEnv, load_config
from cellgym.agents.baseline_ppo import BaselinePPOAgent, PPOConfig
from cellgym.envs.tasks.thyroid_gpnmb import THYROID_CELL_LINES

COHORT_SEEDS: dict[str, tuple[int, int]] = {
    "B-CPAP": (80, 42),
    "IHH-4": (80, 43),
    "TPC-1": (100, 44),
    "random_blinded": (160, 45),
}


def build_weights(output_dir: Path, *, max_steps: int = 8) -> list[Path]:
    """Train and export compact PPO .npz checkpoints for all thyroid UI cohorts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for cohort in (*THYROID_CELL_LINES, "random_blinded"):
        episodes, seed = COHORT_SEEDS[cohort]
        cfg = load_config(
            task_name="thyroid_gpnmb",
            noise_name="scrna_realistic",
            budget_name="standard_lab",
        )
        cfg.environment.n_cells = 16
        cfg.environment.max_steps = max_steps
        cfg.budgets.max_steps = max_steps
        cfg.backend.n_rollouts_uncertainty = 1
        cfg.task.baseline_profile = cohort

        env = BioLabEnv(config=cfg)
        agent = BaselinePPOAgent(
            env,
            config=PPOConfig(
                hidden_dim=32,
                learning_rate=2e-3,
                entropy_coef=0.07,
                ppo_epochs=6,
                batch_episodes=8,
                seed=seed,
            ),
        )
        returns = agent.train(total_episodes=episodes, seed=seed)
        out_path = agent.save_weights(output_dir / f"thyroid_gpnmb_{cohort}.npz")
        size_kb = out_path.stat().st_size / 1024.0
        print(
            f"Saved {out_path.name} | episodes={episodes} | seed={seed} | "
            f"tail_return={sum(returns[-5:]) / 5:+.3f} | size={size_kb:.1f} KB"
        )
        written.append(out_path)

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Build pre-trained PPO .npz weights for Vercel.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "api" / "weights",
    )
    parser.add_argument("--max-steps", type=int, default=8)
    args = parser.parse_args()
    build_weights(args.output_dir, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
