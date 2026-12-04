"""Layer 4: Epistemic Uncertainty & Out-of-Distribution (OOD) Hallucination Guard."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from cellgym.backends.base import CellGemmaPrediction
from cellgym.biology.catalog import InterventionClass, TargetSpec
from cellgym.biology.state import CellPopulationState

_VALID_SMILES_RE = re.compile(r"^[A-Za-z0-9@+\-\[\]()=#$./\\%]+$")


@dataclass(frozen=True, slots=True)
class OODAssessment:
    """Epistemic uncertainty and OOD guard verdict fed into observations & rewards."""

    is_ood: bool
    ood_score: float
    epistemic_uncertainty: float
    rollout_lfc_std: float
    rank_disagreement: float
    flags: tuple[str, ...]
    reward_penalty: float


class OODGuard:
    """Detects unphysiological actions and quantifies stochastic rollout disagreement."""

    def __init__(
        self,
        *,
        ood_threshold: float = 0.65,
        max_consecutive_repeats: int = 3,
        max_safe_stress: float = 4.0,
    ) -> None:
        self.ood_threshold = ood_threshold
        self.max_consecutive_repeats = max_consecutive_repeats
        self.max_safe_stress = max_safe_stress

    @staticmethod
    def _is_valid_smiles(smiles: str) -> bool:
        if not smiles or not _VALID_SMILES_RE.match(smiles):
            return False
        depth = 0
        for ch in smiles:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    return False
        return depth == 0

    def evaluate(
        self,
        state: CellPopulationState,
        target: TargetSpec,
        dosage_normalized: float,
        ensemble_predictions: Sequence[CellGemmaPrediction],
    ) -> OODAssessment:
        """Score biological plausibility and epistemic variance across stochastic rollouts."""
        flags: list[str] = []
        rule_score = 0.0

        # 1. Physiological dosage checks
        if dosage_normalized < 0.0:
            flags.append("negative_dosage")
            rule_score += 1.0
        elif dosage_normalized > 1.0:
            excess = dosage_normalized - 1.0
            flags.append("supraphysiological_dosage")
            rule_score += min(1.5, 0.55 + excess)

        # 2. Structural intervention checks
        if target.intervention_class == InterventionClass.SMALL_MOLECULE and target.smiles is not None and not self._is_valid_smiles(target.smiles):
            flags.append("malformed_smiles")
            rule_score += 1.0

        if target.intervention_class == InterventionClass.CRISPR:
            if len(target.crispr_genes) == 0:
                flags.append("empty_crispr_target")
                rule_score += 0.8
            elif len(target.crispr_genes) > 2:
                flags.append("excessive_combinatorial_crispr")
                rule_score += 0.9

        # 3. Repeated spamming / high-stress regime guard
        repeats = state.target_repeat_counts.get(target.target_id, 0)
        if repeats >= self.max_consecutive_repeats and target.target_id != "dmso_vehicle":
            flags.append("repeated_treatment_saturation")
            rule_score += 0.35 * (repeats - self.max_consecutive_repeats + 1)

        if state.stress_load > self.max_safe_stress:
            flags.append("extreme_cellular_stress")
            rule_score += 0.45

        # 4. Epistemic uncertainty across N stochastic CellGemma rollouts (temperature=0.7)
        if len(ensemble_predictions) > 1:
            lfc_stack = np.stack(
                [pred.decoded.lfc_vector for pred in ensemble_predictions], axis=0
            )
            gene_std = np.std(lfc_stack, axis=0)
            # Focus on active/perturbed genes so 20k zero-background doesn't dilute signal
            active_mask = np.max(np.abs(lfc_stack), axis=0) > 0.05
            if np.any(active_mask):
                rollout_lfc_std = float(np.mean(gene_std[active_mask]))
            else:
                rollout_lfc_std = float(np.mean(gene_std))

            top_sets = [
                {r.gene for r in pred.ranked_residuals[:15]} for pred in ensemble_predictions
            ]
            jaccards: list[float] = []
            for i in range(len(top_sets)):
                for j in range(i + 1, len(top_sets)):
                    union = top_sets[i] | top_sets[j]
                    inter = top_sets[i] & top_sets[j]
                    jaccards.append(len(inter) / len(union) if union else 1.0)
            rank_disagreement = 1.0 - (float(np.mean(jaccards)) if jaccards else 1.0)
        else:
            rollout_lfc_std = 0.0
            rank_disagreement = 0.0

        epistemic_uncertainty = float(
            np.clip(0.75 * rollout_lfc_std + 0.65 * rank_disagreement, 0.0, 5.0)
        )
        ood_score = float(np.clip(rule_score + 0.45 * epistemic_uncertainty, 0.0, 5.0))
        is_ood = ood_score >= self.ood_threshold or len(flags) > 0
        reward_penalty = float(0.4 * rule_score + 0.2 * max(0.0, epistemic_uncertainty - 0.35))

        return OODAssessment(
            is_ood=is_ood,
            ood_score=ood_score,
            epistemic_uncertainty=epistemic_uncertainty,
            rollout_lfc_std=rollout_lfc_std,
            rank_disagreement=rank_disagreement,
            flags=tuple(flags),
            reward_penalty=reward_penalty,
        )
