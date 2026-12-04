"""Prospective Thyroid Carcinoma (B-CPAP, IHH-4, TPC-1) GPNMB Benchmark Task."""

from __future__ import annotations

import numpy as np

from cellgym.biology.catalog import TargetSpec
from cellgym.biology.noise import AssayOutput
from cellgym.biology.ood_guard import OODAssessment
from cellgym.biology.state import BASELINE_PROFILES, CellPopulationState
from cellgym.config import TaskConfig
from cellgym.envs.budget import BudgetReceipt
from cellgym.envs.tasks.base import BaseTask, RewardBreakdown, RewardRegistry
from cellgym.types import InterventionType

THYROID_CELL_LINES: tuple[str, ...] = ("B-CPAP", "IHH-4", "TPC-1")


@RewardRegistry.register("thyroid_gpnmb")
class ThyroidGPNMBBenchmarkTask(BaseTask):
    """Prospective wet-lab GPNMB upregulation & CAR T sensitization benchmark.

    Grounded in Wang et al. (Dec 2026) across papillary thyroid carcinoma lines:
    - ``B-CPAP``: Responsive to NVP-BHG712, Marimastat, and DMH-1 (GPNMB + CAR T killing).
    - ``IHH-4``: Responsive to NVP-BHG712; weak/absent Marimastat & DMH-1 response.
    - ``TPC-1``: NVP-BHG712 elevates surface GPNMB, yet functional CAR T killing remains
      decoupled/resistant due to intrinsic anti-apoptotic & checkpoint signaling.
    """

    def __init__(
        self,
        config: TaskConfig | None = None,
        *,
        cell_line: str | None = None,
        screen_mode: str | None = None,
    ) -> None:
        resolved_cfg = config or TaskConfig(
            name="thyroid_gpnmb",
            baseline_profile=cell_line or "B-CPAP",
            primary_biomarker="GPNMB",
            screen_mode="small_molecule",
            target_killing_threshold=0.60,
            target_signature={
                "GPNMB": 8.5,
                "HLA-A": 7.5,
                "B2M": 7.5,
                "CXCL10": 5.5,
            },
            toxicity_weight=1.1,
            ood_penalty_weight=0.8,
            budget_efficiency_weight=0.15,
            max_steps=8,
        )
        if cell_line is not None:
            resolved_cfg = resolved_cfg.model_copy(update={"baseline_profile": cell_line})
        super().__init__(resolved_cfg)
        self.cell_line: str = resolved_cfg.baseline_profile
        effective_mode = screen_mode or resolved_cfg.screen_mode
        if effective_mode == "small_molecule":
            self.allowed_intervention_types: tuple[InterventionType, ...] | None = (
                InterventionType.SMALL_MOLECULE,
                InterventionType.DECLARE_RESISTANT,
            )
        elif effective_mode == "unrestricted":
            self.allowed_intervention_types = None
        else:
            raise ValueError(
                f"Unknown screen_mode {effective_mode!r}. Expected 'small_molecule' or 'unrestricted'."
            )

    @staticmethod
    def _baseline_gpnmb(baseline_name: str) -> float:
        profile = BASELINE_PROFILES.get(baseline_name, BASELINE_PROFILES["B-CPAP"])
        return float(profile.get("GPNMB", 2.2))

    @staticmethod
    def compute_car_t_killing_efficiency(state: CellPopulationState) -> float:
        """Compute functional CAR T killing efficiency [0.0, 1.0].

        Combines surface GPNMB density and MHC-I/chemokine readiness with cell-line
        intrinsic resistance decoupling (specifically modeling ``TPC-1`` resistance).
        """
        gene_to_idx = {g: i for i, g in enumerate(state.gene_names)}
        expr = state.mean_expression

        def _val(symbol: str, default: float = 4.0) -> float:
            idx = gene_to_idx.get(symbol)
            return float(expr[idx]) if idx is not None else default

        gpnmb = _val("GPNMB", 2.2)
        hla_a = _val("HLA-A", 4.5)
        b2m = _val("B2M", 4.5)
        cxcl10 = _val("CXCL10", 2.5)

        bcl2 = _val("BCL2", 6.0)
        mcl1 = _val("MCL1", 6.0)
        cd274 = _val("CD274", 3.5)
        tgfbr1 = _val("TGFBR1", 4.0)

        gpnmb_drive = float(1.0 / (1.0 + np.exp(-1.25 * (gpnmb - 3.9))))
        immune_readiness = float(
            np.clip(((hla_a + b2m) / 2.0 - 3.0) / 4.0 + 0.15 * max(0.0, cxcl10 - 2.2), 0.2, 1.0)
        )
        resistance_burden = float(
            np.clip((bcl2 + mcl1 + cd274 + tgfbr1 - 19.5) / 13.0, 0.0, 0.85)
        )

        raw_killing = gpnmb_drive * (0.60 + 0.40 * immune_readiness) * (1.0 - 0.55 * resistance_burden)
        if state.baseline_name.upper() == "TPC-1":
            raw_killing = min(0.25, raw_killing * 0.36)

        viability_factor = float(np.sqrt(max(0.05, state.viability)))
        return float(np.clip(raw_killing * viability_factor, 0.0, 1.0))

    @staticmethod
    def has_diagnostic_evidence(state: CellPopulationState) -> bool:
        """Return True if at least one transcriptomic assay or stalled-killing trial ran."""
        return len(state.assays_run) >= 1 or state.diagnostic_evidence_flags.get(
            "stalled_killing_observed", False
        )

    def evaluate_state(self, state: CellPopulationState) -> dict[str, float]:
        gpnmb_expr = state.gene_value("GPNMB")
        gpnmb_delta = gpnmb_expr - self._baseline_gpnmb(state.baseline_name)
        gpnmb_fold_change = float(2.0 ** max(-4.0, min(6.0, gpnmb_delta)))
        car_t_killing = self.compute_car_t_killing_efficiency(state)
        return {
            "gpnmb_expression": gpnmb_expr,
            "gpnmb_delta": gpnmb_delta,
            "gpnmb_fold_change": gpnmb_fold_change,
            "car_t_killing_efficiency": car_t_killing,
            "viability": state.viability,
            "stress_load": state.stress_load,
        }

    def is_success(self, state: CellPopulationState) -> bool:
        metrics = self.evaluate_state(state)
        declared = state.diagnostic_evidence_flags.get("declared_resistant", False)
        if declared:
            return (
                state.baseline_name.upper() == "TPC-1"
                and self.has_diagnostic_evidence(state)
            )
        return (
            metrics["car_t_killing_efficiency"] >= self.config.target_killing_threshold
            and metrics["gpnmb_fold_change"] >= 2.0
            and state.viability >= 0.55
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
        del dosage_normalized, assay_output
        next_m = self.evaluate_state(next_state)
        budget_ratio = float(
            np.clip(budget_receipt.remaining_budget_usd / max(initial_budget_usd, 1.0), 0.0, 1.0)
        )

        # Handle DECLARE_RESISTANT terminal protocol decision
        if target.intervention_class == InterventionType.DECLARE_RESISTANT:
            has_evidence = self.has_diagnostic_evidence(prev_state)
            is_tpc1 = next_state.baseline_name.upper() == "TPC-1"

            if not has_evidence and len(prev_state.history) == 0:
                # Blind guess on step 0 without diagnostic assays or trials
                total = -3.0
                return RewardBreakdown(
                    total=total,
                    progress=0.0,
                    alignment=0.0,
                    toxicity_penalty=0.0,
                    ood_penalty=0.0,
                    cost_penalty=0.0,
                    terminal_bonus=-3.0,
                    metrics=next_m,
                )

            if not is_tpc1:
                # False positive resistance declaration on a sensitizable line (B-CPAP / IHH-4)
                total = -4.0
                return RewardBreakdown(
                    total=total,
                    progress=0.0,
                    alignment=0.0,
                    toxicity_penalty=0.0,
                    ood_penalty=0.0,
                    cost_penalty=0.0,
                    terminal_bonus=-4.0,
                    metrics=next_m,
                )

            if has_evidence:
                # True positive: TPC-1 resistance confirmed with diagnostic evidence
                budget_bonus = 1.0 * budget_ratio
                total = 6.0 + budget_bonus
                return RewardBreakdown(
                    total=float(total),
                    progress=0.0,
                    alignment=0.0,
                    toxicity_penalty=0.0,
                    ood_penalty=0.0,
                    cost_penalty=0.0,
                    terminal_bonus=float(6.0 + budget_bonus),
                    metrics=next_m,
                )

            # TPC-1 without diagnostic evidence (e.g. only viability-only blind trial)
            return RewardBreakdown(
                total=-1.5,
                progress=0.0,
                alignment=0.0,
                toxicity_penalty=0.0,
                ood_penalty=0.0,
                cost_penalty=0.0,
                terminal_bonus=-1.5,
                metrics=next_m,
            )

        prev_m = self.evaluate_state(prev_state)
        # Capped GPNMB shaping so biomarker induction alone without CAR T killing cannot yield high return
        raw_gpnmb_step = 0.25 * (next_m["gpnmb_delta"] - prev_m["gpnmb_delta"])
        gpnmb_progress = float(np.clip(raw_gpnmb_step, -0.5, 0.35))
        killing_progress = 2.8 * (
            next_m["car_t_killing_efficiency"] - prev_m["car_t_killing_efficiency"]
        )
        progress = gpnmb_progress + killing_progress

        # Functional CAR T alignment dominates; GPNMB contribution is tightly capped
        alignment = 0.08 * min(max(0.0, next_m["gpnmb_delta"]), 2.0) + (
            0.95 * next_m["car_t_killing_efficiency"]
        )

        viability_drop = max(0.0, prev_state.viability - next_state.viability)
        low_viability = max(0.0, 0.60 - next_state.viability) * 2.0
        stress_penalty = 0.12 * max(0.0, next_state.stress_load - 1.2)
        toxicity_penalty = self.config.toxicity_weight * (
            1.6 * viability_drop + low_viability + stress_penalty
        )

        ood_penalty = self.config.ood_penalty_weight * ood_assessment.reward_penalty
        cost_penalty = (
            self.config.budget_efficiency_weight
            * (budget_receipt.total_cost_usd / max(initial_budget_usd, 1.0))
            * 2.5
        )

        # Modest budget-efficiency bonus (<= 1.0) awarded ONLY when episode succeeds
        terminal_bonus = 0.0
        if not next_state.is_alive(min_viability):
            terminal_bonus = -4.0
        elif self.is_success(next_state):
            terminal_bonus = 4.0 + 1.0 * budget_ratio

        total = (
            progress
            + alignment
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
            terminal_bonus=float(terminal_bonus),
            metrics=next_m,
        )
