"""Shared core enums and type definitions with zero internal dependencies."""

from __future__ import annotations

from enum import StrEnum


class InterventionClass(StrEnum):
    """Supported CellGemma biological intervention classes and protocol actions."""

    SMALL_MOLECULE = "small_molecule"
    CYTOKINE = "cytokine"
    CRISPR = "crispr"
    PATIENT_TUMOR_BASELINE = "patient_tumor_baseline"
    DECLARE_RESISTANT = "declare_resistant"


# Public alias matching RL task/environment specifications
InterventionType = InterventionClass
