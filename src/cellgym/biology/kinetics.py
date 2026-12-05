"""Layer 2: Perturbation Transition Engine and State-Update Kinetics Layer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cellgym.backends.base import CellGemmaBackend, CellGemmaPrediction, PerturbationQuery
from cellgym.backends.decoder import DecodedPerturbation
from cellgym.biology.catalog import InterventionClass, TargetSpec
from cellgym.biology.state import CellPopulationState, InterventionRecord
from cellgym.types import InterventionType


@dataclass(frozen=True, slots=True)
class KineticsParams:
    """Biophysical parameters governing Hill dose-response, saturation, and toxicity."""

    hill_coefficient: float = 1.6
    max_expression: float = 16.0
    desensitization_decay: float = 0.22
    stress_clearance_rate: float = 0.25
    apoptosis_viability_weight: float = 0.14
    dose_toxicity_weight: float = 0.28
    passage_senescence_drift: float = 0.03


@dataclass(frozen=True, slots=True)
class TransitionResult:
    """Result of advancing CellPopulationState through CellGemma + Kinetics."""

    next_state: CellPopulationState
    primary_prediction: CellGemmaPrediction
    ensemble_predictions: tuple[CellGemmaPrediction, ...]
    applied_lfc_mean: NDArray[np.float32]
    hill_response: float
    viability_delta: float
    stress_delta: float


class CellGemmaTransition:
    """Applies CellGemma perturbation predictions via a biophysical kinetics layer."""

    def __init__(
        self,
        backend: CellGemmaBackend,
        params: KineticsParams | None = None,
        *,
        n_rollouts: int = 3,
    ) -> None:
        self.backend = backend
        self.params = params or KineticsParams()
        self.n_rollouts = n_rollouts

    @staticmethod
    def hill_dose_response(
        dosage_normalized: float,
        ec50: float,
        hill_n: float,
    ) -> float:
        """Compute non-linear Hill-equation response bounded in [0.0, 1.35]."""
        d = max(0.0, float(dosage_normalized))
        if d == 0.0:
            return 0.0
        effective_d = min(d, 2.5)
        num = effective_d**hill_n
        denom = (max(ec50, 1e-4) ** hill_n) + num
        base = num / denom
        # Supra-physiological overdose slightly amplifies stress response up to saturation
        overdose_boost = 0.25 * max(0.0, effective_d - 1.0)
        return float(min(1.35, base * 1.15 + overdose_boost))

    def step(
        self,
        state: CellPopulationState,
        target: TargetSpec,
        dosage_normalized: float,
        *,
        duration_hours: float,
        step_index: int,
        seed: int = 0,
    ) -> TransitionResult:
        """Transition ``state`` under an intervention across all 4 CellGemma classes."""
        if target.intervention_class == InterventionType.DECLARE_RESISTANT:
            no_op_state = state.clone()
            no_op_state.diagnostic_evidence_flags["declared_resistant"] = True
            n_genes = no_op_state.n_genes
            zero_vec = np.zeros(n_genes, dtype=np.float32)
            stub_decoded = DecodedPerturbation(
                lfc_vector=zero_vec,
                residual_lfc=zero_vec,
                mean_shift_baseline=zero_vec,
                predicted_expression=no_op_state.mean_expression,
                ranked_residuals=(),
                unmapped_genes=(),
            )
            stub_pred = CellGemmaPrediction(
                prompt="",
                raw_text="",
                ranked_residuals=(),
                decoded=stub_decoded,
                rollout_seed=seed,
                temperature=0.0,
                metadata={"backend": "noop_declare_resistant"},
            )
            return TransitionResult(
                next_state=no_op_state,
                primary_prediction=stub_pred,
                ensemble_predictions=(stub_pred,),
                applied_lfc_mean=zero_vec,
                hill_response=0.0,
                viability_delta=0.0,
                stress_delta=0.0,
            )

        step_seq = np.random.SeedSequence([int(seed), int(step_index)])
        rng = np.random.default_rng(step_seq)
        rollout_base_seed = int(step_seq.generate_state(1, dtype=np.uint32)[0])
        physical_dose = max(0.0, dosage_normalized) * target.max_physiological_dose
        dosage_display = f"{physical_dose:.2f} {target.unit}"

        query = PerturbationQuery(
            intervention_class=target.intervention_class,
            target_id_or_smiles=target.target_id,
            dosage_normalized=dosage_normalized,
            dosage_display=dosage_display,
            cell_context=f"{state.baseline_name} (passage {state.passage_number})",
            gene_names=state.gene_names,
            baseline_expression=state.mean_expression,
            combinatorial_targets=target.crispr_genes,
            smiles=target.smiles,
            passage_number=state.passage_number,
            stress_load=state.stress_load,
        )

        ensemble = self.backend.predict_stochastic_ensemble(
            query,
            n_rollouts=self.n_rollouts,
            base_seed=rollout_base_seed,
        )
        primary = ensemble[0]

        next_state = state.clone()
        next_state.elapsed_hours += float(duration_hours)

        if (
            target.intervention_class == InterventionClass.PATIENT_TUMOR_BASELINE
            or duration_hours >= 36.0
        ):
            next_state.passage_number += 1

        # Hill dose-response scaling + tolerance/desensitization for repeated drugs
        repeat_count = next_state.target_repeat_counts.get(target.target_id, 0)
        tolerance_factor = 1.0 / (1.0 + self.params.desensitization_decay * repeat_count)
        if target.intervention_class == InterventionClass.CRISPR:
            # CRISPR knockouts produce durable genetic ablation rather than reversible occupancy
            tolerance_factor = 1.35 if repeat_count == 0 else 0.25

        hill_factor = self.hill_dose_response(
            dosage_normalized,
            ec50=target.ec50_reference,
            hill_n=self.params.hill_coefficient,
        )
        effective_scale = hill_factor * tolerance_factor

        # Subclone heterogeneous sensitivity
        subclone_sensitivity = np.clip(
            1.0
            - 0.45 * next_state.subclone_resistance
            + rng.normal(0.0, 0.06, size=next_state.n_cells),
            0.20,
            1.30,
        ).astype(np.float32)

        raw_lfc = primary.decoded.lfc_vector
        if target.target_id == "dmso_vehicle":
            # Washout: subtle partial reversion toward baseline + stress recovery
            effective_scale = 0.15
        elif dosage_normalized <= 0.02:
            # Zero / sub-threshold dose on an active drug induces no perturbation
            effective_scale = 0.0

        scaled_deltas = (
            subclone_sensitivity[:, None] * raw_lfc[None, :] * np.float32(effective_scale)
        )

        # Biological bounds: logistic saturation ceiling & non-negative floor
        x = next_state.cell_expressions
        x_max = np.float32(self.params.max_expression)
        pos_mask = scaled_deltas > 0
        neg_mask = scaled_deltas < 0

        bounded_deltas = np.zeros_like(scaled_deltas)
        if np.any(pos_mask):
            headroom = np.clip((x_max - x) / x_max, 0.0, 1.0)
            bounded_deltas[pos_mask] = scaled_deltas[pos_mask] * headroom[pos_mask]
        if np.any(neg_mask):
            floor_damping = np.clip(x / (x + np.float32(1.5)), 0.0, 1.0)
            bounded_deltas[neg_mask] = scaled_deltas[neg_mask] * floor_damping[neg_mask]

        # Subtle passage-number senescence drift
        senescence_penalty = self.params.passage_senescence_drift * max(
            0, next_state.passage_number - 3
        )
        next_state.cell_expressions = np.clip(
            x + bounded_deltas, 0.0, float(self.params.max_expression)
        ).astype(np.float32)

        # Update stress_load and viability
        gene_to_idx = {g: i for i, g in enumerate(next_state.gene_names)}
        stress_markers = ("ATF4", "DDIT3", "HSPA1A", "CASP3", "BAX", "BCL2L11")
        apoptosis_signal = 0.0
        for g in stress_markers:
            idx = gene_to_idx.get(g)
            if idx is not None:
                apoptosis_signal += max(0.0, float(raw_lfc[idx]) * effective_scale)
        apoptosis_signal /= max(len(stress_markers), 1)

        overdose = max(0.0, dosage_normalized - 0.85)
        crispr_burden = 0.18 * len(target.crispr_genes) if target.crispr_genes else 0.0
        added_stress = (
            self.params.dose_toxicity_weight * max(0.0, dosage_normalized)
            + 0.45 * overdose
            + 0.25 * apoptosis_signal
            + crispr_burden
        )
        if target.target_id == "dmso_vehicle" or (
            target.intervention_class == InterventionClass.PATIENT_TUMOR_BASELINE
        ):
            added_stress *= 0.15

        prev_stress = next_state.stress_load
        cleared_stress = prev_stress * (1.0 - self.params.stress_clearance_rate)
        next_stress = max(0.0, cleared_stress + added_stress)
        next_state.stress_load = next_stress

        viability_loss = (
            0.035 * next_stress
            + self.params.apoptosis_viability_weight * apoptosis_signal
            + 0.22 * overdose
            + 0.02 * senescence_penalty
        )
        if target.target_id == "dmso_vehicle" and next_stress < 1.2:
            # Gentle culture recovery during washout
            viability_gain = 0.04 * (1.0 - next_state.viability)
            viability_delta = viability_gain - 0.01 * next_stress
        else:
            viability_delta = -viability_loss

        prev_viability = next_state.viability
        next_state.viability = float(np.clip(prev_viability + viability_delta, 0.0, 1.0))

        # Darwinian selection under high stress: shift weights toward resistant subclones
        if added_stress > 0.35:
            selection = np.exp(0.35 * added_stress * next_state.subclone_resistance)
            new_weights = next_state.subclone_weights * selection.astype(np.float32)
            next_state.subclone_weights = (new_weights / np.sum(new_weights)).astype(np.float32)

        next_state.target_repeat_counts[target.target_id] = repeat_count + 1
        next_state.history.append(
            InterventionRecord(
                step=step_index,
                intervention_class=target.intervention_class.value,
                target_id=target.target_id,
                dosage_normalized=float(dosage_normalized),
                viability_after=next_state.viability,
                stress_after=next_state.stress_load,
            )
        )

        applied_lfc_mean = (next_state.mean_expression - state.mean_expression).astype(np.float32)
        return TransitionResult(
            next_state=next_state,
            primary_prediction=primary,
            ensemble_predictions=tuple(ensemble),
            applied_lfc_mean=applied_lfc_mean,
            hill_response=hill_factor,
            viability_delta=next_state.viability - prev_viability,
            stress_delta=next_state.stress_load - prev_stress,
        )
