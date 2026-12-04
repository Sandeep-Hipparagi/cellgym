"""Integration tests for Gymnasium BioLabEnv, RewardRegistry, and benchmark tasks."""

from __future__ import annotations

import numpy as np
from gymnasium.utils.env_checker import check_env

from cellgym import AssayReadoutType, BioLabEnv, InterventionClass, RewardRegistry, load_config


def test_gymnasium_check_env_passes() -> None:
    cfg = load_config(task_name="sensitization")
    cfg.environment.n_genes = 20000
    cfg.environment.n_cells = 32
    env = BioLabEnv(config=cfg)
    check_env(env, skip_render_check=True)


def test_reward_registry_and_sensitization_protocol() -> None:
    assert set(RewardRegistry.available()) >= {"sensitization", "pathway_discovery"}

    cfg = load_config(task_name="sensitization", noise_name="low_noise")
    env = BioLabEnv(config=cfg)
    obs, info = env.reset(seed=42)
    initial_gpnmb = info["task_metrics"]["primary_biomarker"]
    assert float(np.sum(obs["observed_mask"])) == 0.0  # True POMDP starts unassayed

    total_ret = 0.0
    for ic, tgt, dose, assay in (
        (InterventionClass.SMALL_MOLECULE, "trametinib", 0.55, AssayReadoutType.TARGETED_PANEL_50),
        (InterventionClass.CYTOKINE, "IFNG", 0.50, AssayReadoutType.TARGETED_PANEL_50),
        (InterventionClass.SMALL_MOLECULE, "vorinostat", 0.45, AssayReadoutType.TARGETED_PANEL_50),
    ):
        _obs, reward, terminated, truncated, info = env.step_custom(
            intervention_type=ic,
            target_id_or_smiles=tgt,
            dosage_level=dose,
            assay_readout_type=assay,
        )
        total_ret += reward
        if terminated or truncated:
            break

    assert info["task_metrics"]["primary_biomarker"] > initial_gpnmb + 3.0
    assert info["task_solved"] is True
    assert total_ret > 2.0


def test_pathway_discovery_minimal_combinatorial_crispr() -> None:
    cfg = load_config(task_name="pathway_discovery", budget_name="strict_discovery")
    env = BioLabEnv(config=cfg)
    _, init_info = env.reset(seed=7)
    init_rev = init_info["task_metrics"]["signature_reversal"]

    _obs, reward, terminated, truncated, info = env.step_custom(
        intervention_type=InterventionClass.CRISPR,
        target_id_or_smiles="CRISPR:MYC+STAT3",
        dosage_level=0.85,
        assay_readout_type=AssayReadoutType.BULK_RNA_SEQ,
    )
    assert info["task_metrics"]["signature_reversal"] > init_rev + 0.15
    assert info["task_metrics"]["unique_crispr_edits"] == 2.0
    assert info["task_solved"] is True
    assert reward > 2.0
    assert info["budget_receipt"].remaining_budget_usd > 0.0
    assert terminated is True
    assert truncated is False


def test_overdose_anti_reward_hacking_terminates_on_culture_death() -> None:
    cfg = load_config(task_name="sensitization")
    env = BioLabEnv(config=cfg)
    env.reset(seed=0)

    terminated = False
    last_reward = 0.0
    for _ in range(12):
        _, last_reward, terminated, truncated, info = env.step_custom(
            intervention_type=InterventionClass.SMALL_MOLECULE,
            target_id_or_smiles="bortezomib",
            dosage_level=1.6,  # Supraphysiological toxic overdose
            assay_readout_type=AssayReadoutType.VIABILITY_ONLY,
        )
        if terminated or truncated:
            break

    assert info["ood_assessment"].is_ood is True
    assert last_reward < 0.0
    assert info["latent_state"].viability < 0.9
