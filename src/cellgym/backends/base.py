"""Base interfaces and data models for CellGemma inference backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cellgym.backends.decoder import DecodedPerturbation, RankedResidual
from cellgym.types import InterventionClass


@dataclass(frozen=True, slots=True)
class CellGemmaInferenceConfig:
    """Sampling and tokenization hyperparameters mandated by google/cellgemma-e4b."""

    model_id: str = "google/cellgemma-e4b"
    do_sample: bool = True
    temperature: float = 0.7
    max_new_tokens: int = 8192
    add_special_tokens: bool = False
    quantization: str = "4bit"
    device_map: str = "auto"

    def __post_init__(self) -> None:
        if self.add_special_tokens:
            raise ValueError("CellGemma requires add_special_tokens=False.")
        if self.temperature < 0.0:
            raise ValueError("temperature must be non-negative.")
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive.")


@dataclass(frozen=True, slots=True)
class PerturbationQuery:
    """Structured biological query passed into a CellGemma backend."""

    intervention_class: InterventionClass
    target_id_or_smiles: str
    dosage_normalized: float
    dosage_display: str
    cell_context: str
    gene_names: tuple[str, ...]
    baseline_expression: NDArray[np.float32]
    mean_shift_baseline: NDArray[np.float32] | None = None
    source_genes: tuple[str, ...] = ()
    mean_global_genes: tuple[str, ...] = ()
    combinatorial_targets: tuple[str, ...] = ()
    smiles: str | None = None
    passage_number: int = 1
    stress_load: float = 0.0


@dataclass(frozen=True, slots=True)
class CellGemmaPrediction:
    """Complete CellGemma rollout output including prompt, raw text, and decoded LFC."""

    prompt: str
    raw_text: str
    ranked_residuals: tuple[RankedResidual, ...]
    decoded: DecodedPerturbation
    rollout_seed: int
    temperature: float
    metadata: dict[str, Any] = field(default_factory=dict)


class CellGemmaBackend(ABC):
    """Abstract base class for CellGemma biological foundation model backends."""

    @property
    @abstractmethod
    def config(self) -> CellGemmaInferenceConfig:
        """Return inference configuration."""

    @abstractmethod
    def predict(
        self,
        query: PerturbationQuery,
        *,
        seed: int | None = None,
        temperature: float | None = None,
    ) -> CellGemmaPrediction:
        """Execute a single CellGemma inference rollout for a perturbation query."""

    def predict_stochastic_ensemble(
        self,
        query: PerturbationQuery,
        n_rollouts: int = 3,
        *,
        base_seed: int = 0,
        temperature: float | None = None,
    ) -> list[CellGemmaPrediction]:
        """Run ``n_rollouts`` stochastic predictions to quantify epistemic uncertainty."""
        if n_rollouts < 1:
            raise ValueError("n_rollouts must be >= 1.")
        effective_temp = self.config.temperature if temperature is None else temperature
        return [
            self.predict(query, seed=base_seed + i, temperature=effective_temp)
            for i in range(n_rollouts)
        ]

    @staticmethod
    def top_gene_tokens(
        expression: Sequence[float] | NDArray[np.float32],
        gene_names: Sequence[str],
        top_k: int = 24,
    ) -> tuple[str, ...]:
        """Select top expressed genes for the ``Source:`` prompt section."""
        arr = np.asarray(expression, dtype=np.float32)
        k = min(top_k, len(gene_names))
        indices = np.argpartition(arr, -k)[-k:]
        ordered = indices[np.argsort(arr[indices])[::-1]]
        return tuple(gene_names[int(i)] for i in ordered)
