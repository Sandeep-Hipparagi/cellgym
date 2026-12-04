"""Layer 1: Heterogeneous CellPopulationState representation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

# Curated log2(1 + CPM) baseline overrides for supported patient tumor phenotypes
BASELINE_PROFILES: dict[str, dict[str, float]] = {
    "melanoma_braf_resistant": {
        "GPNMB": 2.4,
        "HLA-A": 3.5,
        "B2M": 3.8,
        "CD274": 2.1,
        "CXCL10": 1.8,
        "BRAF": 9.8,
        "AXL": 9.4,
        "MITF": 3.1,
        "MYC": 8.9,
        "BCL2": 8.4,
        "MCL1": 8.1,
        "STAT3": 7.8,
        "ABCB1": 7.5,
        "VIM": 8.2,
        "CDKN2A": 2.2,
        "TP53": 4.1,
        "MKI67": 8.6,
    },
    "nsclc_egfr_tki_resistant": {
        "EGFR": 10.2,
        "KRAS": 8.9,
        "MYC": 9.6,
        "STAT3": 9.1,
        "BCL2": 8.5,
        "MCL1": 8.2,
        "AXL": 8.8,
        "MET": 8.4,
        "TP53": 3.8,
        "CDKN2A": 2.5,
        "HLA-A": 4.2,
        "B2M": 4.4,
        "GPNMB": 3.2,
        "MKI67": 8.8,
    },
    "tnbc_chemo_resistant": {
        "MYC": 9.5,
        "BCL2": 8.0,
        "MCL1": 8.7,
        "ABCB1": 9.1,
        "STAT3": 8.4,
        "EZH2": 8.6,
        "KDM5A": 8.1,
        "TP53": 3.2,
        "BRCA1": 3.5,
        "HLA-A": 3.9,
        "GPNMB": 4.2,
    },
    "healthy_reference": {
        "MYC": 4.5,
        "STAT3": 4.0,
        "KRAS": 4.8,
        "BCL2": 3.8,
        "TP53": 8.2,
        "CDKN2A": 7.5,
        "HLA-A": 8.5,
        "B2M": 8.6,
        "GPNMB": 5.5,
        "MKI67": 3.5,
    },
    # Prospective Thyroid Carcinoma cell lines (Wang et al., Dec 2026)
    # Distinct across the 50-gene targeted panel (BRAF/PIK3CA/MET/AXL/BCL2/CD274/HLA-A)
    "B-CPAP": {
        "GPNMB": 2.2,
        "HLA-A": 5.8,
        "B2M": 6.0,
        "CXCL10": 2.8,
        "CD274": 2.2,
        "BRAF": 10.5,
        "PIK3CA": 4.2,
        "EGFR": 4.8,
        "VEGFA": 4.5,
        "STAT3": 4.6,
        "MITF": 3.5,
        "BCL2": 4.2,
        "MCL1": 4.4,
        "AXL": 3.8,
        "MET": 3.5,
        "CCND1": 9.2,
        "JUN": 8.5,
        "FOS": 8.3,
        "MYC": 7.6,
        "MKI67": 8.2,
        "TP53": 4.5,
    },
    "IHH-4": {
        "GPNMB": 2.1,
        "HLA-A": 4.8,
        "B2M": 5.0,
        "CXCL10": 2.4,
        "CD274": 3.5,
        "BRAF": 9.0,
        "PIK3CA": 9.6,
        "EGFR": 8.8,
        "VEGFA": 8.9,
        "STAT3": 8.2,
        "MITF": 3.2,
        "BCL2": 6.0,
        "MCL1": 5.8,
        "AXL": 6.2,
        "MET": 5.0,
        "CCND1": 6.2,
        "JUN": 5.4,
        "MYC": 8.1,
        "MKI67": 8.4,
        "TP53": 4.3,
    },
    "TPC-1": {
        "GPNMB": 2.3,
        "HLA-A": 3.0,
        "B2M": 3.2,
        "CXCL10": 1.8,
        "CD274": 8.8,
        "BRAF": 3.6,
        "PIK3CA": 5.1,
        "EGFR": 5.4,
        "VEGFA": 6.2,
        "STAT3": 8.9,
        "EZH2": 8.6,
        "TGFBR1": 8.4,
        "BCL2": 9.5,
        "MCL1": 9.2,
        "AXL": 9.6,
        "MET": 9.8,
        "CCND1": 5.0,
        "MYC": 8.5,
        "MKI67": 8.5,
        "TP53": 4.0,
    },
}


@dataclass(frozen=True, slots=True)
class InterventionRecord:
    """Compact record of an intervention applied to the cell population."""

    step: int
    intervention_class: str
    target_id: str
    dosage_normalized: float
    viability_after: float
    stress_after: float


@dataclass(eq=False)
class CellPopulationState:
    """Layer 1 state representing a heterogeneous population of tumor/engineered cells.

    Expressions are stored in bounded ``log2(1 + CPM)`` space across ``n_genes``
    (default ~20,000 protein-coding genes) for ``n_cells`` heterogeneous subclones.
    """

    cell_expressions: NDArray[np.float32]
    subclone_weights: NDArray[np.float32]
    subclone_resistance: NDArray[np.float32]
    gene_names: tuple[str, ...]
    viability: float = 1.0
    passage_number: int = 1
    stress_load: float = 0.0
    elapsed_hours: float = 0.0
    baseline_name: str = "melanoma_braf_resistant"
    max_expression: float = 16.0
    target_repeat_counts: dict[str, int] = field(default_factory=dict)
    history: list[InterventionRecord] = field(default_factory=list)
    assays_run: list[str] = field(default_factory=list)
    diagnostic_evidence_flags: dict[str, bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.cell_expressions.ndim != 2:
            raise ValueError("cell_expressions must be a 2D array (n_cells, n_genes).")
        n_cells, n_genes = self.cell_expressions.shape
        if n_genes != len(self.gene_names):
            raise ValueError(
                f"Gene dimension mismatch: {n_genes} != {len(self.gene_names)}."
            )
        if self.subclone_weights.shape != (n_cells,):
            raise ValueError("subclone_weights shape must match n_cells.")
        if self.subclone_resistance.shape != (n_cells,):
            raise ValueError("subclone_resistance shape must match n_cells.")
        self.cell_expressions = np.clip(
            self.cell_expressions.astype(np.float32, copy=False), 0.0, self.max_expression
        )
        weight_sum = float(np.sum(self.subclone_weights))
        if weight_sum <= 0.0:
            self.subclone_weights = np.full(n_cells, 1.0 / n_cells, dtype=np.float32)
        else:
            self.subclone_weights = (self.subclone_weights / weight_sum).astype(np.float32)
        self.viability = float(np.clip(self.viability, 0.0, 1.0))
        self.stress_load = float(max(0.0, self.stress_load))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CellPopulationState):
            return NotImplemented
        return (
            self.viability == other.viability
            and self.passage_number == other.passage_number
            and self.stress_load == other.stress_load
            and self.elapsed_hours == other.elapsed_hours
            and self.baseline_name == other.baseline_name
            and self.gene_names == other.gene_names
            and self.target_repeat_counts == other.target_repeat_counts
            and self.history == other.history
            and self.assays_run == other.assays_run
            and self.diagnostic_evidence_flags == other.diagnostic_evidence_flags
            and np.array_equal(self.cell_expressions, other.cell_expressions)
            and np.array_equal(self.subclone_weights, other.subclone_weights)
            and np.array_equal(self.subclone_resistance, other.subclone_resistance)
        )

    @property
    def n_cells(self) -> int:
        return int(self.cell_expressions.shape[0])

    @property
    def n_genes(self) -> int:
        return int(self.cell_expressions.shape[1])

    @property
    def mean_expression(self) -> NDArray[np.float32]:
        """Subclone-weighted mean expression vector across all genes."""
        return (self.subclone_weights @ self.cell_expressions).astype(np.float32)

    @property
    def std_expression(self) -> NDArray[np.float32]:
        """Subclone-weighted standard deviation across cells per gene."""
        mean = self.mean_expression[None, :]
        diff_sq = (self.cell_expressions - mean) ** 2
        var = self.subclone_weights @ diff_sq
        return np.sqrt(np.maximum(var, 0.0)).astype(np.float32)

    def is_alive(self, min_viability: float = 0.05) -> bool:
        """Return True if population viability remains above the death threshold."""
        return self.viability >= min_viability

    def gene_value(self, gene_symbol: str) -> float:
        """Return population-mean expression of a named gene."""
        try:
            idx = self.gene_names.index(gene_symbol)
        except ValueError as exc:
            raise KeyError(f"Gene {gene_symbol!r} not in gene universe.") from exc
        return float(self.mean_expression[idx])

    def clone(self) -> CellPopulationState:
        """Return a deep copy of the population state."""
        return CellPopulationState(
            cell_expressions=self.cell_expressions.copy(),
            subclone_weights=self.subclone_weights.copy(),
            subclone_resistance=self.subclone_resistance.copy(),
            gene_names=self.gene_names,
            viability=self.viability,
            passage_number=self.passage_number,
            stress_load=self.stress_load,
            elapsed_hours=self.elapsed_hours,
            baseline_name=self.baseline_name,
            max_expression=self.max_expression,
            target_repeat_counts=dict(self.target_repeat_counts),
            history=list(self.history),
            assays_run=list(self.assays_run),
            diagnostic_evidence_flags=dict(self.diagnostic_evidence_flags),
        )

    @classmethod
    def from_baseline(
        cls,
        baseline_profile: str,
        gene_names: Sequence[str],
        *,
        n_cells: int = 64,
        seed: int = 42,
        max_expression: float = 16.0,
    ) -> CellPopulationState:
        """Instantiate a heterogeneous cell population from a patient tumor baseline."""
        rng = np.random.default_rng(seed)
        names_tuple = tuple(gene_names)
        n_genes = len(names_tuple)
        gene_to_idx = {name: i for i, name in enumerate(names_tuple)}

        # Realistic skewed baseline expression over ~20k protein-coding genes
        base_mu = rng.gamma(shape=2.0, scale=1.4, size=n_genes).astype(np.float32)
        base_mu = np.clip(base_mu, 0.2, 11.0)

        profile_overrides = BASELINE_PROFILES.get(
            baseline_profile, BASELINE_PROFILES["melanoma_braf_resistant"]
        )
        for gene, expr_val in profile_overrides.items():
            idx = gene_to_idx.get(gene)
            if idx is not None:
                base_mu[idx] = np.float32(expr_val)

        # Create heterogeneous subclones (~20% drug-tolerant persister subpopulation)
        subclone_resistance = np.clip(
            rng.beta(a=1.6, b=4.5, size=n_cells), 0.02, 0.92
        ).astype(np.float32)
        persister_count = max(1, n_cells // 5)
        subclone_resistance[:persister_count] = np.clip(
            rng.uniform(0.55, 0.92, size=persister_count), 0.5, 0.95
        ).astype(np.float32)

        cell_noise = rng.normal(loc=0.0, scale=0.45, size=(n_cells, n_genes)).astype(np.float32)
        cell_expressions = base_mu[None, :] + cell_noise

        # Resistant subclones carry higher baseline efflux/survival markers
        for marker, shift in (("AXL", 1.2), ("ABCB1", 1.4), ("BCL2", 0.9), ("GPNMB", -0.8)):
            idx = gene_to_idx.get(marker)
            if idx is not None:
                cell_expressions[:, idx] += (subclone_resistance * np.float32(shift))

        cell_expressions = np.clip(cell_expressions, 0.0, max_expression).astype(np.float32)
        subclone_weights = np.full(n_cells, 1.0 / n_cells, dtype=np.float32)

        return cls(
            cell_expressions=cell_expressions,
            subclone_weights=subclone_weights,
            subclone_resistance=subclone_resistance,
            gene_names=names_tuple,
            viability=0.98,
            passage_number=1,
            stress_load=0.10,
            elapsed_hours=0.0,
            baseline_name=baseline_profile,
            max_expression=max_expression,
        )
