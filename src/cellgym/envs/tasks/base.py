"""Base task interface and RewardRegistry for CellGym."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import ClassVar

from cellgym.biology.catalog import TargetSpec
from cellgym.biology.noise import AssayOutput
from cellgym.biology.ood_guard import OODAssessment
from cellgym.biology.state import CellPopulationState
from cellgym.config import TaskConfig
from cellgym.envs.budget import BudgetReceipt
from cellgym.types import InterventionType


@dataclass(frozen=True, slots=True)
class RewardBreakdown:
    """Decomposed reward signal for interpretability and anti-reward-hacking audits."""

    total: float
    progress: float
    alignment: float
    toxicity_penalty: float
    ood_penalty: float
    cost_penalty: float
    parsimony_penalty: float = 0.0
    terminal_bonus: float = 0.0
    metrics: dict[str, float] = field(default_factory=dict)


class BaseTask(ABC):
    """Abstract benchmark task defining biological objective and reward shaping."""

    name: str = "base"
    allowed_intervention_types: tuple[InterventionType, ...] | None = None

    def __init__(self, config: TaskConfig | None = None) -> None:
        self.config = config or TaskConfig()

    @property
    def baseline_profile(self) -> str:
        return self.config.baseline_profile

    @abstractmethod
    def evaluate_state(self, state: CellPopulationState) -> dict[str, float]:
        """Compute latent biological progress metrics on ``state``."""

    @abstractmethod
    def is_success(self, state: CellPopulationState) -> bool:
        """Return True if the task's biological success criteria are satisfied."""

    @abstractmethod
    def compute_step_reward(
        self,
        *,
        prev_state: CellPopulationState,
        next_state: CellPopulationState,
        target: TargetSpec,
        dosage_normalized: float,
        assay_output: AssayOutput,
        ood_assessment: OODAssessment,
        budget_receipt: BudgetReceipt,
        initial_budget_usd: float,
        min_viability: float,
    ) -> RewardBreakdown:
        """Compute step reward and component breakdown."""


class RewardRegistry:
    """Pluggable registry mapping task names to BaseTask implementations."""

    _tasks: ClassVar[dict[str, type[BaseTask]]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[type[BaseTask]], type[BaseTask]]:
        def decorator(task_cls: type[BaseTask]) -> type[BaseTask]:
            cls._tasks[name] = task_cls
            task_cls.name = name
            return task_cls

        return decorator

    @classmethod
    def create(cls, name: str, config: TaskConfig | None = None) -> BaseTask:
        if name not in cls._tasks:
            available = ", ".join(sorted(cls._tasks))
            raise KeyError(f"Unknown task {name!r}. Available tasks: {available}")
        return cls._tasks[name](config=config)

    @classmethod
    def available(cls) -> tuple[str, ...]:
        return tuple(sorted(cls._tasks))
