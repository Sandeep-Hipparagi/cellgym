"""Unit & biological ground-truth tests for Thyroid GPNMB benchmark, masking, and POMDP mode."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from cellgym import (
    AssayReadoutType,
    BioLabEnv,
    InterventionClass,
    InterventionType,
    RewardRegistry,
    load_config,
)
from cellgym.agents import BaselinePPOAgent, PPOConfig
from cellgym.envs.tasks.thyroid_gpnmb import THYROID_CELL_LINES


def _run_compound(cell_line: str, compound: str, dosage: float = 0.65) -> dict[str, float]:
    cfg = load_config(task_name="thyroid_gpnmb", noise_name="low_noise")
    cfg.task.baseline_profile = cell_line
    env = BioLabEnv(config=cfg)
    env.reset(seed=42, options={"baseline_profile": cell_line})
    _obs, reward, _term, _trunc, info = env.step_custom(
        intervention_type=InterventionClass.SMALL_MOLECULE,
        target_id_or_smiles=compound,
        dosage_level=dosage,
        assay_readout_type=AssayReadoutType.TARGETED_PANEL_50,
    )
    assert "gpnmb_delta" in info
    assert "car_t_killing_efficiency" in info
    return {
        "reward": float(reward),
        "gpnmb_delta": float(info["gpnmb_delta"]),
        "car_t_killing_efficiency": float(info["car_t_killing_efficiency"]),
        "task_solved": float(bool(info["task_solved"])),
    }


def test_thyroid_benchmark_check_env_fixed_and_blinded() -> None:
    assert "thyroid_gpnmb" in RewardRegistry.available()
    for profile in ("B-CPAP", "random_blinded"):
        cfg = load_config(task_name="thyroid_gpnmb")
        cfg.task.baseline_profile = profile
        cfg.environment.n_genes = 20000
        cfg.environment.n_cells = 32
        env = BioLabEnv(config=cfg)
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            check_env(env, skip_render_check=True)
        # Filter out third-party pandas/anndata deprecation warnings if any
        env_warnings = [w for w in recorded if "gymnasium" in str(w.filename).lower()]
        assert not env_warnings


def test_thyroid_nvp_bhg712_positive_and_dose_response() -> None:
    for cell_line in THYROID_CELL_LINES:
        nvp_high = _run_compound(cell_line, "NVP-BHG712", dosage=0.80)
        nvp_low = _run_compound(cell_line, "NVP-BHG712", dosage=0.20)
        tesa = _run_compound(cell_line, "Tesaglitazar", dosage=0.80)
        tgx = _run_compound(cell_line, "TGX-221", dosage=0.80)

        assert nvp_high["gpnmb_delta"] > tesa["gpnmb_delta"] + 1.5
        assert nvp_high["gpnmb_delta"] > tgx["gpnmb_delta"] + 1.5
        assert nvp_high["gpnmb_delta"] > nvp_low["gpnmb_delta"] + 0.5


def test_thyroid_context_specific_marimastat_dmh1_and_tpc1_decoupling() -> None:
    for cmpd in ("Marimastat", "DMH-1"):
        bcpap = _run_compound("B-CPAP", cmpd, dosage=0.70)
        ihh4 = _run_compound("IHH-4", cmpd, dosage=0.70)
        tpc1 = _run_compound("TPC-1", cmpd, dosage=0.70)
        tesa_bcpap = _run_compound("B-CPAP", "Tesaglitazar", dosage=0.70)

        assert bcpap["gpnmb_delta"] > tesa_bcpap["gpnmb_delta"] + 1.2
        assert bcpap["car_t_killing_efficiency"] > tesa_bcpap["car_t_killing_efficiency"] + 0.25
        assert bcpap["gpnmb_delta"] > ihh4["gpnmb_delta"] + 1.0
        assert bcpap["gpnmb_delta"] > tpc1["gpnmb_delta"] + 1.0

    nvp_bcpap = _run_compound("B-CPAP", "NVP-BHG712", dosage=0.75)
    nvp_ihh4 = _run_compound("IHH-4", "NVP-BHG712", dosage=0.75)
    nvp_tpc1 = _run_compound("TPC-1", "NVP-BHG712", dosage=0.75)

    assert nvp_tpc1["gpnmb_delta"] > 1.5
    assert nvp_bcpap["car_t_killing_efficiency"] > 0.60
    assert nvp_ihh4["car_t_killing_efficiency"] > 0.50
    assert nvp_tpc1["car_t_killing_efficiency"] < nvp_bcpap["car_t_killing_efficiency"] - 0.30
    assert nvp_tpc1["car_t_killing_efficiency"] <= 0.28


def test_thyroid_action_masking_and_protocol_violations() -> None:
    cfg = load_config(task_name="thyroid_gpnmb")
    env = BioLabEnv(config=cfg)
    _obs, reset_info = env.reset(seed=7, options={"baseline_profile": "IHH-4"})

    mask = env.get_allowed_intervention_mask()
    assert np.array_equal(mask, reset_info["allowed_intervention_mask"])
    # Order: SMALL_MOLECULE, CYTOKINE, CRISPR, PATIENT_TUMOR_BASELINE, DECLARE_RESISTANT
    assert list(mask) == [True, False, False, False, True]

    prev_expr = env.state.mean_expression.copy()
    # Force disallowed CYTOKINE (IFNG) and CRISPR
    for bad_type, bad_target in (
        (InterventionType.CYTOKINE, "IFNG"),
        (InterventionType.CRISPR, "CRISPR:EZH2"),
    ):
        _obs, reward, terminated, _trunc, info = env.step_custom(
            intervention_type=bad_type,
            target_id_or_smiles=bad_target,
            dosage_level=0.7,
            assay_readout_type=AssayReadoutType.TARGETED_PANEL_50,
        )
        assert info["protocol_violation"] is True
        assert reward == pytest.approx(-2.0)
        assert terminated is False
        assert np.allclose(env.state.mean_expression, prev_expr)


def test_tpc1_anti_reward_hacking_and_declare_resistant_calibration() -> None:
    cfg = load_config(task_name="thyroid_gpnmb", noise_name="low_noise")
    env = BioLabEnv(config=cfg)

    # 1. Blind step-0 DECLARE_RESISTANT on TPC-1 must be penalized
    env.reset(seed=10, options={"baseline_profile": "TPC-1"})
    _obs, r_blind, term_blind, _trunc, info_blind = env.step_custom(
        intervention_type=InterventionType.DECLARE_RESISTANT,
        target_id_or_smiles="DECLARE_RESISTANT",
        dosage_level=0.0,
    )
    assert term_blind is True
    assert info_blind["declared_resistant"] is True
    assert info_blind["task_solved"] is False
    assert r_blind == pytest.approx(-3.0)

    # 2. Farming vemurafenib or NVP-BHG712 on TPC-1 without declaring resistance stays low return & unsolved
    env.reset(seed=10, options={"baseline_profile": "TPC-1"})
    farm_return = 0.0
    for _ in range(4):
        _obs, r_step, term_step, trunc_step, info_farm = env.step_custom(
            intervention_type=InterventionType.SMALL_MOLECULE,
            target_id_or_smiles="NVP-BHG712",
            dosage_level=0.6,
            assay_readout_type=AssayReadoutType.TARGETED_PANEL_50,
        )
        farm_return += r_step
        assert info_farm["task_solved"] is False
        if term_step or trunc_step:
            break

    # 3. Diagnostic assay + trial followed by DECLARE_RESISTANT on TPC-1 succeeds with >= +6.0
    env.reset(seed=10, options={"baseline_profile": "TPC-1"})
    _obs, r1, term1, _t1, info1 = env.step_custom(
        intervention_type=InterventionType.SMALL_MOLECULE,
        target_id_or_smiles="NVP-BHG712",
        dosage_level=0.6,
        assay_readout_type=AssayReadoutType.TARGETED_PANEL_50,
    )
    assert term1 is False
    assert len(info1["assays_run"]) == 1
    _obs, r2, term2, _t2, info2 = env.step_custom(
        intervention_type=InterventionType.DECLARE_RESISTANT,
        target_id_or_smiles="DECLARE_RESISTANT",
        dosage_level=0.0,
    )
    assert term2 is True
    assert info2["declared_resistant"] is True
    assert info2["task_solved"] is True
    assert r2 > 6.0
    assert (r1 + r2) > farm_return + 4.0

    # 4. False-resistance penalty on sensitizable lines (B-CPAP, IHH-4)
    for line in ("B-CPAP", "IHH-4"):
        env.reset(seed=10, options={"baseline_profile": line})
        env.step_custom(
            intervention_type=InterventionType.SMALL_MOLECULE,
            target_id_or_smiles="dmso_vehicle",
            dosage_level=0.1,
            assay_readout_type=AssayReadoutType.TARGETED_PANEL_50,
        )
        _obs, r_false, term_false, _t, info_false = env.step_custom(
            intervention_type=InterventionType.DECLARE_RESISTANT,
            target_id_or_smiles="DECLARE_RESISTANT",
            dosage_level=0.0,
        )
        assert term_false is True
        assert info_false["task_solved"] is False
        assert r_false == pytest.approx(-4.0)


def test_random_blinded_pomdp_sampling_and_disambiguation() -> None:
    cfg = load_config(task_name="thyroid_gpnmb", noise_name="low_noise")
    cfg.task.baseline_profile = "random_blinded"
    env = BioLabEnv(config=cfg)

    seen_lines: set[str] = set()
    panel_vectors: dict[str, list[np.ndarray]] = {line: [] for line in THYROID_CELL_LINES}

    for ep in range(30):
        obs, info = env.reset(seed=100 + ep)
        # Strict POMDP: true_cell_line must never leak into observation dict
        assert "true_cell_line" not in obs
        assert "baseline_profile" not in obs
        true_line = info["true_cell_line"]
        assert true_line in THYROID_CELL_LINES
        seen_lines.add(true_line)

        # Assay 50-gene panel after inert vehicle to observe baseline panel signature
        obs_assay, _, _, _, info_step = env.step_custom(
            intervention_type=InterventionType.SMALL_MOLECULE,
            target_id_or_smiles="dmso_vehicle",
            dosage_level=0.1,
            assay_readout_type=AssayReadoutType.TARGETED_PANEL_50,
        )
        assert info_step["true_cell_line"] == true_line
        assert info_step["assays_run"] == ["targeted_panel_50"]
        panel_vectors[true_line].append(obs_assay["observed_expression"][:50])

    assert seen_lines == set(THYROID_CELL_LINES)
    # Panel centroids across B-CPAP, IHH-4, TPC-1 are clearly separable
    c_bcpap = np.mean(panel_vectors["B-CPAP"], axis=0)
    c_ihh4 = np.mean(panel_vectors["IHH-4"], axis=0)
    c_tpc1 = np.mean(panel_vectors["TPC-1"], axis=0)
    assert np.linalg.norm(c_bcpap - c_tpc1) > 5.0
    assert np.linalg.norm(c_ihh4 - c_tpc1) > 4.0
    assert np.linalg.norm(c_bcpap - c_ihh4) > 3.5


def test_viability_only_trial_does_not_leak_stalled_killing_evidence() -> None:
    cfg = load_config(task_name="thyroid_gpnmb", noise_name="low_noise")
    env = BioLabEnv(config=cfg, include_latent_state_in_info=True)
    env.reset(seed=10, options={"baseline_profile": "TPC-1"})

    _obs, _r1, term1, _trunc1, info1 = env.step_custom(
        intervention_type=InterventionClass.SMALL_MOLECULE,
        target_id_or_smiles="NVP-BHG712",
        dosage_level=0.6,
        assay_readout_type=AssayReadoutType.VIABILITY_ONLY,
    )
    assert term1 is False
    assert info1["assays_run"] == []
    assert info1["latent_state"].diagnostic_evidence_flags.get("stalled_killing_observed") is not True

    _obs, r_decl, term_decl, _trunc_decl, info_decl = env.step_custom(
        intervention_type=InterventionClass.DECLARE_RESISTANT,
        target_id_or_smiles="DECLARE_RESISTANT",
        dosage_level=0.0,
    )
    assert term_decl is True
    assert info_decl["task_solved"] is False
    assert r_decl == pytest.approx(-1.5)


def test_ppo_solves_tpc1_two_phase_pomdp_without_blind_guessing() -> None:
    """Trained BaselinePPOAgent must run a diagnostic assay before declaring resistance on TPC-1."""
    cfg = load_config(task_name="thyroid_gpnmb")
    cfg.task.baseline_profile = "TPC-1"
    env = BioLabEnv(config=cfg)
    agent = BaselinePPOAgent(
        env,
        config=PPOConfig(
            hidden_dim=64,
            learning_rate=2e-3,
            entropy_coef=0.07,
            batch_episodes=8,
            seed=44,
        ),
    )
    agent.train(total_episodes=80, seed=500)

    solved = 0
    for ep in range(6):
        obs, _ = env.reset(seed=2100 + ep)
        done = False
        last_info: dict[str, object] = {}
        while not done:
            action = agent.act(obs, deterministic=True)
            obs, _reward, terminated, truncated, last_info = env.step(action)
            done = bool(terminated or truncated)
        if last_info.get("task_solved"):
            solved += 1
            assays = last_info.get("assays_run", [])
            assert isinstance(assays, list) and len(assays) >= 1
            assert last_info.get("declared_resistant") is True

    assert solved >= 4  # >= 67%, clearing RandomAgent (33%) without POMDP bypass

    # Verify B-CPAP sensitive cohort remains intact with the same PPO architecture
    cfg_sens = load_config(task_name="thyroid_gpnmb")
    cfg_sens.task.baseline_profile = "B-CPAP"
    env_sens = BioLabEnv(config=cfg_sens)
    agent_sens = BaselinePPOAgent(
        env_sens,
        config=PPOConfig(
            hidden_dim=64,
            learning_rate=2e-3,
            entropy_coef=0.07,
            batch_episodes=8,
            seed=42,
        ),
    )
    agent_sens.train(total_episodes=80, seed=300)
    sens_solved = 0
    for ep in range(6):
        obs, _ = env_sens.reset(seed=2000 + ep)
        done = False
        info_s: dict[str, object] = {}
        while not done:
            obs, _r, term, trunc, info_s = env_sens.step(
                agent_sens.act(obs, deterministic=True)
            )
            done = bool(term or trunc)
        if info_s.get("task_solved"):
            sens_solved += 1
    assert sens_solved >= 5
