"""Train BaselinePPOAgent vs RandomAgent on Sensitization and PathwayDiscovery tasks."""

from __future__ import annotations

import argparse

from cellgym import BioLabEnv, load_config
from cellgym.agents import BaselinePPOAgent, PPOConfig, RandomAgent, evaluate_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate CellGym RL agents.")
    parser.add_argument("--task", default="sensitization", choices=["sensitization", "pathway_discovery"])
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--eval-episodes", type=int, default=10)
    args = parser.parse_args()

    budget_name = "strict_discovery" if args.task == "pathway_discovery" else "standard_lab"
    config = load_config(task_name=args.task, budget_name=budget_name)
    env = BioLabEnv(config=config)

    random_agent = RandomAgent(env, seed=7)
    random_summary = evaluate_agent(
        env, random_agent, agent_name="RandomAgent", n_episodes=args.eval_episodes, deterministic=False
    )

    ppo_agent = BaselinePPOAgent(env, config=PPOConfig(seed=42))
    returns = ppo_agent.train(total_episodes=args.episodes, seed=42)
    ppo_summary = evaluate_agent(
        env, ppo_agent, agent_name="BaselinePPOAgent", n_episodes=args.eval_episodes, deterministic=True
    )

    print(f"Task: {args.task}")
    print(f"PPO training return (first 5 avg -> last 5 avg): "
          f"{sum(returns[:5])/5:.3f} -> {sum(returns[-5:])/5:.3f}")
    print("RandomAgent:", random_summary.to_dict())
    print("BaselinePPOAgent:", ppo_summary.to_dict())


if __name__ == "__main__":
    main()
