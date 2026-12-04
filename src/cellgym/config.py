"""Configuration schemas and YAML loaders for CellGym."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class BackendConfig(BaseModel):
    """Configuration for the CellGemma inference backend."""

    type: Literal["mock", "huggingface"] = "mock"
    model_id: str = "google/cellgemma-e4b"
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_new_tokens: int = Field(default=8192, ge=64, le=32768)
    do_sample: bool = True
    quantization: Literal["none", "4bit", "8bit"] = "4bit"
    device_map: str = "auto"
    n_rollouts_uncertainty: int = Field(default=3, ge=1, le=16)


class NoiseConfig(BaseModel):
    """Configuration for scRNA-seq technical noise injection."""

    library_size_mean: float = Field(default=10000.0, gt=0.0)
    library_size_cv: float = Field(default=0.35, ge=0.0, le=2.0)
    nb_dispersion: float = Field(default=0.18, ge=0.0, le=5.0)
    dropout_midpoint: float = Field(default=2.2, ge=0.0, le=16.0)
    dropout_steepness: float = Field(default=1.4, gt=0.0, le=10.0)
    batch_effect_std: float = Field(default=0.12, ge=0.0, le=2.0)
    enable_batch_effects: bool = True


class BudgetConfig(BaseModel):
    """Configuration for wet-lab financial, time, and step constraints."""

    initial_budget_usd: float = Field(default=6000.0, gt=0.0)
    max_hours: float = Field(default=336.0, gt=0.0)
    max_steps: int = Field(default=12, ge=1, le=200)
    min_viability: float = Field(default=0.05, ge=0.0, lt=1.0)
    assay_costs_usd: dict[str, float] = Field(
        default_factory=lambda: {
            "viability_only": 20.0,
            "targeted_panel_50": 120.0,
            "bulk_rna_seq": 450.0,
            "full_scrna_seq": 1500.0,
        }
    )
    assay_durations_hours: dict[str, float] = Field(
        default_factory=lambda: {
            "viability_only": 2.0,
            "targeted_panel_50": 6.0,
            "bulk_rna_seq": 24.0,
            "full_scrna_seq": 48.0,
        }
    )
    intervention_costs_usd: dict[str, float] = Field(
        default_factory=lambda: {
            "small_molecule": 100.0,
            "cytokine": 150.0,
            "crispr": 420.0,
            "patient_tumor_baseline": 75.0,
        }
    )


class TaskConfig(BaseModel):
    """Configuration for an RL virtual lab benchmark task."""

    name: str = "sensitization"
    baseline_profile: str = "melanoma_braf_resistant"
    primary_biomarker: str = "GPNMB"
    screen_mode: Literal["small_molecule", "unrestricted"] = "small_molecule"
    target_killing_threshold: float = 0.60
    target_signature: dict[str, float] = Field(
        default_factory=lambda: {
            "GPNMB": 9.5,
            "HLA-A": 8.8,
            "B2M": 9.2,
            "CD274": 6.5,
            "CXCL10": 7.0,
        }
    )
    toxicity_weight: float = 1.2
    ood_penalty_weight: float = 0.8
    budget_efficiency_weight: float = 0.15
    crispr_edit_penalty: float = 0.35
    non_crispr_penalty: float = 0.15
    signature_weight: float = 2.5
    max_steps: int = Field(default=12, ge=1, le=200)


class EnvironmentConfig(BaseModel):
    """Core dimensions and simulation parameters for BioLabEnv."""

    n_genes: int = Field(default=20000, ge=256, le=30000)
    n_cells: int = Field(default=64, ge=4, le=4096)
    observed_panel_size: int = Field(default=256, ge=50, le=20000)
    max_steps: int = Field(default=12, ge=1, le=200)
    min_viability: float = Field(default=0.05, ge=0.0, lt=1.0)
    seed: int = 42

    @field_validator("observed_panel_size")
    @classmethod
    def _validate_panel_size(cls, value: int, info: Any) -> int:
        n_genes = info.data.get("n_genes", 20000)
        if value > n_genes:
            raise ValueError(f"observed_panel_size ({value}) cannot exceed n_genes ({n_genes}).")
        return value


class CellGymConfig(BaseModel):
    """Top-level configuration aggregating backend, biology, budget, and task."""

    backend: BackendConfig = Field(default_factory=BackendConfig)
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
    noise: NoiseConfig = Field(default_factory=NoiseConfig)
    budgets: BudgetConfig = Field(default_factory=BudgetConfig)
    task: TaskConfig = Field(default_factory=TaskConfig)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping from disk."""
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at {path}, got {type(data).__name__}.")
    return data


def load_config(
    config_path: str | Path | None = None,
    *,
    task_name: str | None = None,
    noise_name: str | None = None,
    budget_name: str | None = None,
) -> CellGymConfig:
    """Load a CellGymConfig from YAML files, resolving defaults cleanly."""
    if config_path is None:
        base_dir = Path(__file__).resolve().parents[2] / "configs"
        if not base_dir.exists():
            return CellGymConfig()
        root_path = base_dir / "config.yaml"
    else:
        root_path = Path(config_path)
        base_dir = root_path.parent

    raw_root: dict[str, Any] = load_yaml(root_path) if root_path.exists() else {}

    defaults_map: dict[str, str] = {}
    for entry in raw_root.get("defaults", []):
        if isinstance(entry, dict):
            for key, val in entry.items():
                defaults_map[str(key)] = str(val)

    resolved_task = task_name or defaults_map.get("tasks", "sensitization")
    resolved_noise = noise_name or defaults_map.get("noise", "scrna_realistic")
    resolved_budget = budget_name or defaults_map.get("budgets", "standard_lab")

    task_data = (
        load_yaml(base_dir / "tasks" / f"{resolved_task}.yaml")
        if (base_dir / "tasks" / f"{resolved_task}.yaml").exists()
        else {}
    )
    noise_data = (
        load_yaml(base_dir / "noise" / f"{resolved_noise}.yaml")
        if (base_dir / "noise" / f"{resolved_noise}.yaml").exists()
        else {}
    )
    budget_data = (
        load_yaml(base_dir / "budgets" / f"{resolved_budget}.yaml")
        if (base_dir / "budgets" / f"{resolved_budget}.yaml").exists()
        else {}
    )

    env_data = dict(raw_root.get("environment", {}))
    if "max_steps" in task_data:
        env_data["max_steps"] = task_data["max_steps"]
        budget_data["max_steps"] = task_data["max_steps"]

    return CellGymConfig(
        backend=BackendConfig(**raw_root.get("backend", {})),
        environment=EnvironmentConfig(**env_data),
        noise=NoiseConfig(**noise_data),
        budgets=BudgetConfig(**budget_data),
        task=TaskConfig(**task_data),
    )
