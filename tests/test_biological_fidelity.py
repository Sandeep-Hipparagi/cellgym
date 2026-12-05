"""Unit and biological invariant tests for the 5-Layer Biological Fidelity Engine."""

from __future__ import annotations

import numpy as np
import pytest

from cellgym.backends import MockCellGemmaBackend
from cellgym.biology import (
    AssayNoiseInjector,
    AssayReadoutType,
    CellGemmaTransition,
    CellPopulationState,
    InterventionClass,
    OODGuard,
    TargetCatalog,
    build_gene_universe,
)
from cellgym.config import BudgetConfig, NoiseConfig
from cellgym.envs.budget import LabBudgetManager


def test_biological_bounds_and_hill_saturation_invariants() -> None:
    """Repeated drug dosing must obey saturation ceilings, non-negativity, and desensitization."""
    genes = build_gene_universe(512)
    state = CellPopulationState.from_baseline("melanoma_braf_resistant", genes, n_cells=32, seed=7)
    catalog = TargetCatalog()
    trametinib = catalog.resolve("trametinib")
    transition = CellGemmaTransition(MockCellGemmaBackend(), n_rollouts=2)

    assert np.std(state.cell_expressions[:, 0]) > 0.0  # Heterogeneous population
    assert CellGemmaTransition.hill_dose_response(0.0, 0.25, 1.6) == 0.0
    assert (
        CellGemmaTransition.hill_dose_response(0.8, 0.25, 1.6)
        > CellGemmaTransition.hill_dose_response(0.2, 0.25, 1.6)
    )

    deltas: list[float] = []
    cur = state
    for step_idx in range(1, 7):
        res = transition.step(
            cur,
            trametinib,
            dosage_normalized=0.75,
            duration_hours=24.0,
            step_index=step_idx,
            seed=step_idx,
        )
        deltas.append(float(res.next_state.gene_value("GPNMB") - cur.gene_value("GPNMB")))
        cur = res.next_state
        assert np.all(cur.cell_expressions >= 0.0)
        assert np.all(cur.cell_expressions <= cur.max_expression)

    # Desensitization + saturation ceiling ensures marginal gain diminishes rather than exploding
    assert deltas[0] > 0.3
    assert deltas[-1] < deltas[0]
    assert cur.stress_load > state.stress_load
    assert cur.viability < state.viability


def test_all_four_intervention_classes_supported() -> None:
    genes = build_gene_universe(256)
    state = CellPopulationState.from_baseline("melanoma_braf_resistant", genes, n_cells=16, seed=1)
    catalog = TargetCatalog()
    transition = CellGemmaTransition(MockCellGemmaBackend(), n_rollouts=2)

    targets = [
        catalog.resolve("trametinib"),
        catalog.resolve("IFNG"),
        catalog.resolve("CRISPR:MYC+STAT3"),
        catalog.resolve("melanoma_braf_resistant"),
    ]
    seen_classes: set[InterventionClass] = set()
    for idx, tgt in enumerate(targets, start=1):
        res = transition.step(state, tgt, dosage_normalized=0.6, duration_hours=24.0, step_index=idx, seed=idx)
        seen_classes.add(tgt.intervention_class)
        assert res.next_state.n_genes == 256
    assert len(seen_classes) == 4


def test_assay_noise_injector_dropout_and_pomdp_masking() -> None:
    genes = build_gene_universe(256)
    state = CellPopulationState.from_baseline("melanoma_braf_resistant", genes, n_cells=48, seed=11)
    # Create explicit low vs high expressed genes to verify zero-inflation dropout curve
    state.cell_expressions[:, 0] = 11.5  # high
    state.cell_expressions[:, 1] = 0.4   # very low

    injector = AssayNoiseInjector(NoiseConfig())

    viab_out = injector.measure(state, AssayReadoutType.VIABILITY_ONLY, observed_panel_size=256, seed=1)
    assert float(np.sum(viab_out.observed_mask)) == 0.0
    assert np.all(viab_out.observed_vector == -1.0)

    panel_out = injector.measure(state, AssayReadoutType.TARGETED_PANEL_50, observed_panel_size=256, seed=2)
    assert float(np.sum(panel_out.observed_mask)) == 50.0
    assert float(np.sum(panel_out.observed_mask[50:])) == 0.0

    sc_out = injector.measure(state, AssayReadoutType.FULL_SCRNA_SEQ, observed_panel_size=256, seed=3)
    assert float(np.sum(sc_out.observed_mask)) == 256.0
    assert sc_out.single_cell_counts is not None
    assert sc_out.single_cell_counts.shape == (48, 256)
    dropout_high = float(np.mean(sc_out.single_cell_counts[:, 0] == 0.0))
    dropout_low = float(np.mean(sc_out.single_cell_counts[:, 1] == 0.0))
    assert dropout_low > dropout_high


def test_ood_guard_flags_unphysiological_actions_and_measures_uncertainty() -> None:
    genes = tuple(build_gene_universe(256))
    state = CellPopulationState.from_baseline("melanoma_braf_resistant", genes, n_cells=16, seed=5)
    catalog = TargetCatalog()
    backend = MockCellGemmaBackend()
    transition = CellGemmaTransition(backend, n_rollouts=4)
    guard = OODGuard()

    known_target = catalog.resolve("trametinib")
    res_known = transition.step(state, known_target, dosage_normalized=0.5, duration_hours=24.0, step_index=1, seed=10)
    ood_known = guard.evaluate(state, known_target, 0.5, res_known.ensemble_predictions)
    assert ood_known.is_ood is False

    # Unphysiological overdose + novel SMILES / >2 CRISPR targets
    novel_target = catalog.resolve("CC(C)NCC(O)COc1ccccc1", intervention_class=InterventionClass.SMALL_MOLECULE)
    res_over = transition.step(state, novel_target, dosage_normalized=1.8, duration_hours=24.0, step_index=2, seed=20)
    ood_over = guard.evaluate(state, novel_target, 1.8, res_over.ensemble_predictions)
    assert ood_over.is_ood is True
    assert "supraphysiological_dosage" in ood_over.flags
    assert ood_over.epistemic_uncertainty > ood_known.epistemic_uncertainty
    assert ood_over.reward_penalty > ood_known.reward_penalty

    triple_crispr = catalog.resolve("CRISPR:MYC+STAT3+KRAS", intervention_class=InterventionClass.CRISPR)
    res_triple = transition.step(state, triple_crispr, dosage_normalized=0.8, duration_hours=72.0, step_index=3, seed=30)
    ood_triple = guard.evaluate(state, triple_crispr, 0.8, res_triple.ensemble_predictions)
    assert "excessive_combinatorial_crispr" in ood_triple.flags


def test_lab_budget_manager_charges_and_exhausts() -> None:
    cfg = BudgetConfig(initial_budget_usd=1000.0, max_hours=100.0)
    mgr = LabBudgetManager(cfg)
    catalog = TargetCatalog()
    crispr = catalog.resolve("CRISPR:MYC+STAT3")

    r1 = mgr.charge(crispr, 0.8, AssayReadoutType.FULL_SCRNA_SEQ)
    assert r1.total_cost_usd > 1500.0
    assert r1.budget_exhausted is True
    assert r1.remaining_budget_usd == pytest.approx(0.0)


def test_zero_dose_active_drug_has_zero_effect_while_dmso_washes_out() -> None:
    genes = build_gene_universe(256)
    state = CellPopulationState.from_baseline("melanoma_braf_resistant", genes, n_cells=16, seed=9)
    catalog = TargetCatalog()
    transition = CellGemmaTransition(MockCellGemmaBackend(), n_rollouts=1)

    bortezomib = catalog.resolve("bortezomib")
    zero_res = transition.step(
        state, bortezomib, dosage_normalized=0.0, duration_hours=24.0, step_index=1, seed=1
    )
    assert np.allclose(zero_res.next_state.cell_expressions, state.cell_expressions)
    assert np.allclose(zero_res.applied_lfc_mean, 0.0)

    dmso = catalog.resolve("dmso_vehicle")
    stressed_state = state.clone()
    stressed_state.viability = 0.75
    stressed_state.stress_load = 0.5
    wash_res = transition.step(
        stressed_state, dmso, dosage_normalized=0.01, duration_hours=24.0, step_index=2, seed=2
    )
    assert wash_res.next_state.viability > stressed_state.viability
