"""Benchmark Task 1: Tumor Immunotherapy Sensitization (e.g., GPNMB upregulation)."""

from __future__ import annotations

import numpy as np

from cellgym.biology.catalog import TargetSpec
from cellgym.biology.noise import AssayOutput
from cellgym.biology.ood_guard import OODAssessment
from cellgym.biology.state import CellPopulationState
from cellgym.config import TaskConfig
from cellgym.envs.budget import BudgetReceipt
from cellgym.envs.tasks.base import BaseTask, RewardBreakdown, RewardRegistry


@RewardRegistry.register("sensitization")
class SensitizationTask(BaseTask):
    """Shift resistant tumor cells toward an immunotherapy-sensitive biomarker state.

    Objectives:
    - Upregulate primary surface biomarker (default ``GPNMB``) and antigen-presentation
      machinery (``HLA-A``, ``B2M``, ``CD274``, ``CXCL10``) toward target signature.
    - Maintain high culture viability and low cumulative off-target cellular stress.
    - Avoid OOD interventions and unnecessary high-cost sequencing every step.
    """

    def __init__(self, config: TaskConfig | None = None) -> None:
        super().__init__(
            config
            or TaskConfig(
                name="sensitization",
                baseline_profile="melanoma_braf_resistant",
                primary_biomarker="GPNMB",
            )
        )

    def _signature_alignment(self, state: CellPopulationState) -> tuple[float, float]:
        """Return ``(alignment_score in [0, 1], primary_biomarker_expr)``."""
        gene_to_idx = {g: i for i, g in enumerate(state.gene_names)}
        mean_expr = state.mean_expression

        errors: list[float] = []
        for gene, target_val in self.config.target_signature.items():
            idx = gene_to_idx.get(gene)
            if idx is None:
                continue
            actual = float(mean_expr[idx])
            # Asymmetric tolerance: reaching/exceeding target up to +2.0 is fine; shortfall penalized
            shortfall = max(0.0, target_val - actual)
            overshoot = max(0.0, actual - (target_val + 2.0))
            norm_err = (shortfall + 0.5 * overshoot) / max(target_val, 1.0)
            errors.append(norm_err)

        mean_err = float(np.mean(errors)) if errors else 1.0
        alignment = float(np.clip(1.0 - mean_err, 0.0, 1.0))

        p_idx = gene_to_idx.get(self.config.primary_biomarker)
        primary_val = float(mean_expr[p_idx]) if p_idx is not None else 0.0
        return alignment, primary_val

    def evaluate_state(self, state: CellPopulationState) -> dict[str, float]:
        alignment, primary_val = self._signature_alignment(state)
        return {
            "signature_alignment": alignment,
            "primary_biomarker": primary_val,
            "viability": state.viability,
            "stress_load": state.stress_load,
        }

    def is_success(self, state: CellPopulationState) -> bool:
        alignment, primary_val = self._signature_alignment(state)
        target_primary = self.config.target_signature.get(self.config.primary_biomarker, 8.5)
        return (
            alignment >= 0.72
            and primary_val >= (target_primary - 3.0)
            and state.viability >= 0.50
        )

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
        prev_align, prev_primary = self._signature_alignment(prev_state)
        next_align, next_primary = self._signature_alignment(next_state)

        progress = 4.0 * (next_align - prev_align) + 0.15 * (next_primary - prev_primary)
        alignment_bonus = 0.6 * next_align

        # Off-target toxicity & viability preservation
        viability_drop = max(0.0, prev_state.viability - next_state.viability)
        low_viability_penalty = max(0.0, 0.65 - next_state.viability) * 2.0
        stress_penalty = 0.12 * max(0.0, next_state.stress_load - 1.2)
        toxicity_penalty = self.config.toxicity_weight * (
            1.8 * viability_drop + low_viability_penalty + stress_penalty
        )

        # Off-target transcriptomic drift on unrelated housekeeping/background genes
        background_drift = float(
            np.mean(np.abs(next_state.mean_expression[80:] - prev_state.mean_expression[80:]))
        ) if next_state.n_genes > 80 else 0.0
        toxicity_penalty += 0.25 * background_drift

        ood_penalty = self.config.ood_penalty_weight * ood_assessment.reward_penalty
        cost_penalty = self.config.budget_efficiency_weight * (
            budget_receipt.total_cost_usd / max(initial_budget_usd, 1.0)
        ) * 5.0

        terminal_bonus = 0.0
        if not next_state.is_alive(min_viability):
            terminal_bonus = -4.0
        elif self.is_success(next_state):
            terminal_bonus = 2.0

        total = (
            progress
            + alignment_bonus
            - toxicity_penalty
            - ood_penalty
            - cost_penalty
            + terminal_bonus
        )

        return RewardBreakdown(
            total=float(total),
            progress=float(progress),
            alignment=float(alignment_bonus),
            toxicity_penalty=float(toxicity_penalty),
            ood_penalty=float(ood_penalty),
            cost_penalty=float(cost_penalty),
            terminal_bonus=float(terminal_bonus),
            metrics={
                "signature_alignment": next_align,
                "primary_biomarker": next_primary,
                "viability": next_state.viability,
                "stress_load": next_state.stress_load,
            },
        )
