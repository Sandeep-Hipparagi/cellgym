"""Layer 5: Wet-lab financial, reagent, sequencing, and wall-clock budget manager."""

from __future__ import annotations

from dataclasses import dataclass

from cellgym.biology.catalog import InterventionClass, TargetSpec
from cellgym.biology.noise import AssayReadoutType
from cellgym.config import BudgetConfig

_ASSAY_KEYS: dict[AssayReadoutType, str] = {
    AssayReadoutType.VIABILITY_ONLY: "viability_only",
    AssayReadoutType.TARGETED_PANEL_50: "targeted_panel_50",
    AssayReadoutType.BULK_RNA_SEQ: "bulk_rna_seq",
    AssayReadoutType.FULL_SCRNA_SEQ: "full_scrna_seq",
}


@dataclass(frozen=True, slots=True)
class BudgetReceipt:
    """Itemized cost and incubation time receipt for a single RL step."""

    intervention_cost_usd: float
    assay_cost_usd: float
    total_cost_usd: float
    incubation_hours: float
    assay_hours: float
    total_hours: float
    remaining_budget_usd: float
    elapsed_hours: float
    budget_exhausted: bool
    time_exhausted: bool


class LabBudgetManager:
    """Enforces wet-lab reagent costs, assay sequencing costs, and incubation time."""

    def __init__(self, config: BudgetConfig | None = None) -> None:
        self.config = config or BudgetConfig()
        self.remaining_budget_usd: float = self.config.initial_budget_usd
        self.elapsed_hours: float = 0.0
        self.step_count: int = 0

    def reset(self) -> None:
        """Reset budget, wall-clock time, and step counter for a new episode."""
        self.remaining_budget_usd = self.config.initial_budget_usd
        self.elapsed_hours = 0.0
        self.step_count = 0

    @property
    def normalized_remaining_budget(self) -> float:
        return float(max(0.0, self.remaining_budget_usd / self.config.initial_budget_usd))

    @property
    def normalized_elapsed_time(self) -> float:
        return float(min(1.0, self.elapsed_hours / self.config.max_hours))

    def estimate_step_cost(
        self,
        target: TargetSpec,
        dosage_normalized: float,
        assay_type: AssayReadoutType,
    ) -> tuple[float, float, float, float]:
        """Return ``(intervention_cost, assay_cost, incubation_hours, assay_hours)``."""
        base_int_cost = self.config.intervention_costs_usd.get(
            target.intervention_class.value, 100.0
        )
        if target.target_id == "dmso_vehicle":
            intervention_cost = 25.0
        elif target.intervention_class == InterventionClass.CRISPR:
            # Combinatorial CRISPR adds sgRNA library synthesis & lentiviral packaging cost
            n_guides = max(1, len(target.crispr_genes))
            intervention_cost = base_int_cost * (1.0 + 0.65 * (n_guides - 1))
        else:
            intervention_cost = base_int_cost * (0.75 + 0.5 * max(0.0, dosage_normalized))

        assay_key = _ASSAY_KEYS[assay_type]
        assay_cost = float(self.config.assay_costs_usd.get(assay_key, 100.0))
        assay_hours = float(self.config.assay_durations_hours.get(assay_key, 6.0))

        if target.intervention_class == InterventionClass.CRISPR:
            incubation_hours = 72.0
        elif target.intervention_class == InterventionClass.PATIENT_TUMOR_BASELINE:
            incubation_hours = 24.0
        elif target.intervention_class == InterventionClass.CYTOKINE:
            incubation_hours = 18.0
        else:
            incubation_hours = 24.0

        return intervention_cost, assay_cost, incubation_hours, assay_hours

    def charge(
        self,
        target: TargetSpec,
        dosage_normalized: float,
        assay_type: AssayReadoutType,
    ) -> BudgetReceipt:
        """Deduct step costs and advance elapsed laboratory time."""
        int_cost, assay_cost, inc_hours, assay_hours = self.estimate_step_cost(
            target, dosage_normalized, assay_type
        )
        total_cost = int_cost + assay_cost
        total_hours = inc_hours + assay_hours

        self.remaining_budget_usd -= total_cost
        self.elapsed_hours += total_hours
        self.step_count += 1

        budget_exhausted = self.remaining_budget_usd <= 0.0
        time_exhausted = self.elapsed_hours >= self.config.max_hours

        return BudgetReceipt(
            intervention_cost_usd=int_cost,
            assay_cost_usd=assay_cost,
            total_cost_usd=total_cost,
            incubation_hours=inc_hours,
            assay_hours=assay_hours,
            total_hours=total_hours,
            remaining_budget_usd=max(0.0, self.remaining_budget_usd),
            elapsed_hours=self.elapsed_hours,
            budget_exhausted=budget_exhausted,
            time_exhausted=time_exhausted,
        )
