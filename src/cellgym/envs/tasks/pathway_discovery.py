"""Benchmark Task 2: Minimal Combinatorial CRISPR Pathway Discovery."""

from __future__ import annotations

import numpy as np

from cellgym.biology.catalog import InterventionClass, TargetSpec
from cellgym.biology.noise import AssayOutput
from cellgym.biology.ood_guard import OODAssessment
from cellgym.biology.state import CellPopulationState
from cellgym.config import TaskConfig
from cellgym.envs.budget import BudgetReceipt
from cellgym.envs.tasks.base import BaseTask, RewardBreakdown, RewardRegistry


@RewardRegistry.register("pathway_discovery")
class PathwayDiscoveryTask(BaseTask):
    """Discover a minimal combinatorial CRISPR perturbation reversing a disease signature.

    Objectives:
    - Reverse oncogenic disease signature (suppress ``MYC``, ``STAT3``, ``KRAS``, ``BCL2``;
      restore ``TP53``, ``CDKN2A``, ``HLA-A``) toward healthy reference expression.
    - Minimize number of CRISPR genetic edits (parsimony) and operate within a strict budget.
    """

    def __init__(self, config: TaskConfig | None = None) -> None:
        super().__init__(
            config
            or TaskConfig(
                name="pathway_discovery",
                baseline_profile="nsclc_egfr_tki_resistant",
                target_signature={
                    "MYC": 4.5,
                    "STAT3": 4.0,
                    "KRAS": 4.8,
                    "BCL2": 3.8,
                    "TP53": 8.2,
                    "CDKN2A": 7.5,
                    "HLA-A": 8.5,
                },
            )
        )

    def _signature_reversal_score(self, state: CellPopulationState) -> float:
        """Compute normalized similarity [0, 1] toward the healthy target signature."""
        gene_to_idx = {g: i for i, g in enumerate(state.gene_names)}
        mean_expr = state.mean_expression
        diffs: list[float] = []
        for gene, target_val in self.config.target_signature.items():
            idx = gene_to_idx.get(gene)
            if idx is None:
                continue
            err = abs(float(mean_expr[idx]) - target_val) / max(target_val, 4.0)
            diffs.append(err)
        mean_err = float(np.mean(diffs)) if diffs else 1.0
        return float(np.clip(1.0 - mean_err, 0.0, 1.0))

    @staticmethod
    def _unique_crispr_genes(state: CellPopulationState) -> set[str]:
        edited: set[str] = set()
        for rec in state.history:
            if rec.intervention_class == InterventionClass.CRISPR.value:
                raw = rec.target_id.replace("CRISPR:", "")
                for part in raw.split("+"):
                    clean = part.strip().upper()
                    if clean:
                        edited.add(clean)
        return edited

    def evaluate_state(self, state: CellPopulationState) -> dict[str, float]:
        reversal = self._signature_reversal_score(state)
        edits = self._unique_crispr_genes(state)
        return {
            "signature_reversal": reversal,
            "unique_crispr_edits": float(len(edits)),
            "viability": state.viability,
            "stress_load": state.stress_load,
        }

    def is_success(self, state: CellPopulationState) -> bool:
        reversal = self._signature_reversal_score(state)
        edits = self._unique_crispr_genes(state)
        return (
            reversal >= 0.65
            and 1 <= len(edits) <= 2
            and state.viability >= 0.45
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
        prev_score = self._signature_reversal_score(prev_state)
        next_score = self._signature_reversal_score(next_state)

        progress = self.config.signature_weight * 2.0 * (next_score - prev_score)
        alignment = 0.55 * next_score

        prev_edits = self._unique_crispr_genes(prev_state)
        next_edits = self._unique_crispr_genes(next_state)
        n_edits = len(next_edits)

        # Parsimony penalty: prefer 1-2 targeted CRISPR edits over sprawling multi-step editing
        parsimony_penalty = 0.0
        if target.intervention_class == InterventionClass.CRISPR:
            if n_edits > 2:
                parsimony_penalty += self.config.crispr_edit_penalty * (n_edits - 2)
            # Penalize redundant re-editing of already-knocked-out genes
            if next_edits == prev_edits and prev_edits:
                parsimony_penalty += 0.25
        else:
            parsimony_penalty += self.config.non_crispr_penalty

        viability_drop = max(0.0, prev_state.viability - next_state.viability)
        low_viab = max(0.0, 0.55 - next_state.viability) * 1.8
        toxicity_penalty = self.config.toxicity_weight * (
            1.4 * viability_drop + low_viab + 0.08 * max(0.0, next_state.stress_load - 1.5)
        )
        ood_penalty = self.config.ood_penalty_weight * ood_assessment.reward_penalty
        cost_penalty = 0.30 * (budget_receipt.total_cost_usd / max(initial_budget_usd, 1.0)) * 5.0

        terminal_bonus = 0.0
        if not next_state.is_alive(min_viability):
            terminal_bonus = -4.0
        elif self.is_success(next_state):
            # Extra bonus for discovering a minimal (<= 2 gene) combinatorial solution
            terminal_bonus = 3.0 if n_edits <= 2 else 1.0

        total = (
            progress
            + alignment
            - parsimony_penalty
            - toxicity_penalty
            - ood_penalty
            - cost_penalty
            + terminal_bonus
        )

        return RewardBreakdown(
            total=float(total),
            progress=float(progress),
            alignment=float(alignment),
            toxicity_penalty=float(toxicity_penalty),
            ood_penalty=float(ood_penalty),
            cost_penalty=float(cost_penalty),
            parsimony_penalty=float(parsimony_penalty),
            terminal_bonus=float(terminal_bonus),
            metrics={
                "signature_reversal": next_score,
                "unique_crispr_edits": float(n_edits),
                "viability": next_state.viability,
                "stress_load": next_state.stress_load,
            },
        )
