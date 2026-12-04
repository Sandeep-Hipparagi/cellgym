"""Prospective Thyroid Carcinoma (B-CPAP, IHH-4, TPC-1 & random_blinded) GPNMB benchmark."""

from __future__ import annotations

import argparse
from collections import Counter
from typing import Any

import numpy as np

from cellgym import BioLabEnv, load_config
from cellgym.agents import AgentProtocol, BaselinePPOAgent, PPOConfig, RandomAgent
from cellgym.envs.tasks.thyroid_gpnmb import THYROID_CELL_LINES


def _evaluate_cohort(
    env: BioLabEnv,
    agent: AgentProtocol,
    *,
    cohort_label: str,
    baseline_option: str,
    n_episodes: int,
    seed: int,
    deterministic: bool,
) -> dict[str, Any]:
    gpnmb_fcs: list[float] = []
    killing_scores: list[float] = []
    remaining_budgets: list[float] = []
    returns: list[float] = []
    successes: list[float] = []
    assays_counts: list[int] = []
    action_counts: Counter[str] = Counter()

    initial_budget = env.budget_manager.config.initial_budget_usd

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep, options={"cell_line": baseline_option})
        done = False
        ep_ret = 0.0
        last_info: dict[str, Any] = {}
        while not done:
            action = agent.act(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            action_counts[str(info["target_id"])] += 1
            ep_ret += float(reward)
            last_info = info
            done = bool(terminated or truncated)

        metrics = last_info["task_metrics"]
        gpnmb_fcs.append(float(metrics["gpnmb_fold_change"]))
        killing_scores.append(float(metrics["car_t_killing_efficiency"]))
        remaining_budgets.append(float(last_info["budget_receipt"].remaining_budget_usd))
        returns.append(ep_ret)
        successes.append(1.0 if last_info.get("task_solved", False) else 0.0)
        assays_counts.append(len(last_info.get("assays_run", [])))

    top_action = action_counts.most_common(1)[0][0] if action_counts else "N/A"
    budget_eff = float(np.mean(remaining_budgets)) / max(initial_budget, 1.0)
    return {
        "cohort": cohort_label,
        "mean_return": float(np.mean(returns)),
        "success_rate": 100.0 * float(np.mean(successes)),
        "gpnmb_fc": float(np.mean(gpnmb_fcs)),
        "car_t_killing": float(np.mean(killing_scores)),
        "top_action": top_action,
        "avg_assays": float(np.mean(assays_counts)),
        "budget_eff_pct": 100.0 * budget_eff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark RandomAgent vs BaselinePPOAgent on Thyroid GPNMB cohorts."
    )
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--eval-episodes", type=int, default=12)
    args = parser.parse_args()

    cohorts: tuple[str, ...] = (*THYROID_CELL_LINES, "random_blinded")
    rows: list[tuple[str, dict[str, Any]]] = []

    for c_idx, cohort in enumerate(cohorts):
        cfg = load_config(task_name="thyroid_gpnmb")
        cfg.task.baseline_profile = cohort
        env = BioLabEnv(config=cfg)

        rand_agent = RandomAgent(env, seed=100 + c_idx)
        rand_res = _evaluate_cohort(
            env,
            rand_agent,
            cohort_label=cohort,
            baseline_option=cohort,
            n_episodes=args.eval_episodes,
            seed=2000 + c_idx * 50,
            deterministic=False,
        )
        rows.append(("RandomAgent", rand_res))

        train_episodes = args.episodes * (2 if cohort == "random_blinded" else 1)
        ppo_agent = BaselinePPOAgent(
            env,
            config=PPOConfig(
                hidden_dim=64,
                learning_rate=2e-3,
                entropy_coef=0.07,
                batch_episodes=8,
                seed=42 + c_idx,
            ),
        )
        ppo_agent.train(total_episodes=train_episodes, seed=300 + c_idx * 100)
        ppo_res = _evaluate_cohort(
            env,
            ppo_agent,
            cohort_label=cohort,
            baseline_option=cohort,
            n_episodes=args.eval_episodes,
            seed=2000 + c_idx * 50,
            deterministic=True,
        )
        rows.append(("BaselinePPOAgent", ppo_res))

    print("\n### Thyroid Carcinoma GPNMB Prospective Benchmark (`thyroid_gpnmb`)\n")
    print(
        "| Cohort | Agent | Mean Return | Success Rate | GPNMB FC | CAR T Killing | Top Action / Compound | Avg Assays | Budget Saved (%) |"
    )
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |")
    for agent_name, res in rows:
        print(
            f"| `{res['cohort']}` | `{agent_name}` | `{res['mean_return']:+.3f}` | "
            f"`{res['success_rate']:.0f}%` | `{res['gpnmb_fc']:.2f}x` | "
            f"`{res['car_t_killing']:.3f}` | `{res['top_action']}` | "
            f"`{res['avg_assays']:.2f}` | `{res['budget_eff_pct']:.1f}%` |"
        )


if __name__ == "__main__":
    main()
