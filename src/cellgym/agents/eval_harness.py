"""Evaluation harness comparing RL policies across CellGym benchmark tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from cellgym.envs.biolab_env import BioLabEnv
from cellgym.logging.trajectory_exporter import TrajectoryExporter


class AgentProtocol(Protocol):
    """Protocol implemented by CellGym agents."""

    def act(self, observation: dict[str, Any], *, deterministic: bool = False) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class EvalSummary:
    """Aggregated benchmark evaluation metrics."""

    agent_name: str
    task_name: str
    n_episodes: int
    mean_return: float
    std_return: float
    success_rate: float
    mean_final_viability: float
    mean_steps: float
    mean_remaining_budget_usd: float
    ood_action_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "task_name": self.task_name,
            "n_episodes": self.n_episodes,
            "mean_return": round(self.mean_return, 4),
            "std_return": round(self.std_return, 4),
            "success_rate": round(self.success_rate, 4),
            "mean_final_viability": round(self.mean_final_viability, 4),
            "mean_steps": round(self.mean_steps, 2),
            "mean_remaining_budget_usd": round(self.mean_remaining_budget_usd, 2),
            "ood_action_rate": round(self.ood_action_rate, 4),
        }


def evaluate_agent(
    env: BioLabEnv,
    agent: AgentProtocol,
    *,
    agent_name: str = "agent",
    n_episodes: int = 10,
    seed: int = 1000,
    deterministic: bool = True,
    exporter: TrajectoryExporter | None = None,
) -> EvalSummary:
    """Evaluate an agent over ``n_episodes`` and return an EvalSummary."""
    returns: list[float] = []
    successes: list[float] = []
    viabilities: list[float] = []
    steps_list: list[int] = []
    budgets: list[float] = []
    ood_flags: list[float] = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_ret = 0.0
        ep_steps = 0
        done = False
        last_info: dict[str, Any] = {}

        while not done:
            action = agent.act(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            if exporter is not None:
                exporter.record_step(
                    episode_id=f"{agent_name}_ep{ep}",
                    step=ep_steps + 1,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                    info=info,
                    state=info.get("latent_state") or env.state,
                )
            ep_ret += float(reward)
            ep_steps += 1
            ood_flags.append(1.0 if info["ood_assessment"].is_ood else 0.0)
            last_info = info
            done = bool(terminated or truncated)

        returns.append(ep_ret)
        successes.append(1.0 if last_info.get("task_solved", False) else 0.0)
        latent_state = last_info.get("latent_state")
        final_viab = (
            float(latent_state.viability)
            if latent_state is not None
            else float(env.state.viability)
        )
        viabilities.append(final_viab)
        steps_list.append(ep_steps)
        budgets.append(float(last_info["budget_receipt"].remaining_budget_usd))

    return EvalSummary(
        agent_name=agent_name,
        task_name=env.task.name,
        n_episodes=n_episodes,
        mean_return=float(np.mean(returns)),
        std_return=float(np.std(returns)),
        success_rate=float(np.mean(successes)),
        mean_final_viability=float(np.mean(viabilities)),
        mean_steps=float(np.mean(steps_list)),
        mean_remaining_budget_usd=float(np.mean(budgets)),
        ood_action_rate=float(np.mean(ood_flags)) if ood_flags else 0.0,
    )
