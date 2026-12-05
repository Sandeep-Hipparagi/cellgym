"""Gymnasium POMDP virtual laboratory environment (BioLabEnv) powered by CellGemma."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from cellgym.backends.base import CellGemmaBackend
from cellgym.backends.mock_backend import MockCellGemmaBackend
from cellgym.biology.catalog import (
    TargetCatalog,
    TargetSpec,
    build_gene_universe,
    build_thyroid_catalog,
)
from cellgym.biology.kinetics import CellGemmaTransition
from cellgym.biology.noise import AssayNoiseInjector, AssayOutput, AssayReadoutType
from cellgym.biology.ood_guard import OODAssessment, OODGuard
from cellgym.biology.state import CellPopulationState
from cellgym.config import CellGymConfig
from cellgym.envs.budget import BudgetReceipt, LabBudgetManager
from cellgym.envs.tasks.base import BaseTask, RewardBreakdown, RewardRegistry
from cellgym.envs.tasks.thyroid_gpnmb import THYROID_CELL_LINES
from cellgym.types import InterventionClass, InterventionType

__all__ = ["AssayReadoutType", "BioLabEnv"]

_INTERVENTION_ORDER: tuple[InterventionClass, ...] = (
    InterventionClass.SMALL_MOLECULE,
    InterventionClass.CYTOKINE,
    InterventionClass.CRISPR,
    InterventionClass.PATIENT_TUMOR_BASELINE,
    InterventionClass.DECLARE_RESISTANT,
)


class BioLabEnv(gym.Env[dict[str, Any], dict[str, Any]]):
    """Partially Observable Markov Decision Process (POMDP) RL virtual laboratory.

    Action space (Dict):
        - ``intervention_type``: Discrete(4) -> Small molecule, Cytokine, CRISPR, Baseline
        - ``target_id_or_smiles``: Discrete(N) -> Target index into ``TargetCatalog``
        - ``dosage_level``: Box(0, 1, (1,)) -> Normalized dose / MOI intensity
        - ``assay_readout_type``: Discrete(4) -> Viability, 50-gene panel, Bulk RNA-seq, scRNA-seq

    Observation space (Dict):
        - ``observed_expression``: Box(-1, 20, (obs_dim,)) (-1.0 for unassayed genes)
        - ``observed_mask``: Box(0, 1, (obs_dim,)) (1.0 where gene was assayed this step)
        - ``viability``: Box(0, 1, (1,))
        - ``remaining_budget``: Box(0, 1, (1,))
        - ``elapsed_time``: Box(0, 1, (1,))
        - ``uncertainty``: Box(0, 10, (2,)) -> [epistemic_uncertainty, ood_score]
        - ``last_assay_type``: Discrete(4)
        - ``step_index``: Discrete(max_steps + 1)
    """

    metadata: dict[str, list[str]] = {"render_modes": ["human", "ansi"]}  # noqa: RUF012

    def __init__(
        self,
        config: CellGymConfig | None = None,
        *,
        backend: CellGemmaBackend | None = None,
        task: BaseTask | None = None,
        catalog: TargetCatalog | None = None,
        render_mode: str | None = None,
        include_latent_state_in_info: bool | None = None,
    ) -> None:
        super().__init__()
        self.config = config or CellGymConfig()
        self.render_mode = render_mode
        self.include_latent_state_in_info = (
            self.config.environment.include_latent_state_in_info
            if include_latent_state_in_info is None
            else bool(include_latent_state_in_info)
        )
        self.gene_names = tuple(build_gene_universe(self.config.environment.n_genes))
        self.obs_dim = min(self.config.environment.observed_panel_size, len(self.gene_names))
        self.max_steps = self.config.environment.max_steps
        self.min_viability = self.config.environment.min_viability

        self.backend: CellGemmaBackend = backend or MockCellGemmaBackend()
        self.task: BaseTask = task or RewardRegistry.create(
            self.config.task.name, config=self.config.task
        )
        if catalog is not None:
            self.catalog = catalog
        elif self.task.name == "thyroid_gpnmb":
            self.catalog = build_thyroid_catalog()
        else:
            self.catalog = TargetCatalog()
        self.transition_engine = CellGemmaTransition(
            self.backend,
            n_rollouts=self.config.backend.n_rollouts_uncertainty,
        )
        self.noise_injector = AssayNoiseInjector(self.config.noise)
        self.ood_guard = OODGuard()
        self.budget_manager = LabBudgetManager(self.config.budgets)

        self._class_index_map: dict[InterventionClass, list[int]] = {
            ic: [i for i, spec in enumerate(self.catalog.specs) if spec.intervention_class == ic]
            for ic in _INTERVENTION_ORDER
        }

        self.action_space = spaces.Dict(
            {
                "intervention_type": spaces.Discrete(len(_INTERVENTION_ORDER)),
                "target_id_or_smiles": spaces.Discrete(len(self.catalog)),
                "dosage_level": spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
                "assay_readout_type": spaces.Discrete(len(AssayReadoutType)),
            }
        )

        self.observation_space = spaces.Dict(
            {
                "observed_expression": spaces.Box(
                    low=-1.0, high=20.0, shape=(self.obs_dim,), dtype=np.float32
                ),
                "observed_mask": spaces.Box(
                    low=0.0, high=1.0, shape=(self.obs_dim,), dtype=np.float32
                ),
                "viability": spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
                "remaining_budget": spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
                "elapsed_time": spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
                "uncertainty": spaces.Box(low=0.0, high=10.0, shape=(2,), dtype=np.float32),
                "last_assay_type": spaces.Discrete(len(AssayReadoutType)),
                "step_index": spaces.Discrete(self.max_steps + 1),
            }
        )

        self._state: CellPopulationState | None = None
        self._episode_seed: int = self.config.environment.seed
        self._episode_counter: int = 0
        self._last_assay_output: AssayOutput | None = None
        self._last_uncertainty: tuple[float, float] = (0.0, 0.0)

    def _spawn_step_seeds(self, step_index: int) -> tuple[int, int]:
        """Derive collision-free transition and assay seeds from SeedSequence."""
        seq = np.random.SeedSequence([self._episode_seed, int(step_index)])
        trans_seq, noise_seq = seq.spawn(2)
        return (
            int(trans_seq.generate_state(1, dtype=np.uint32)[0]),
            int(noise_seq.generate_state(1, dtype=np.uint32)[0]),
        )

    @property
    def state(self) -> CellPopulationState:
        if self._state is None:
            raise RuntimeError("Environment has not been reset. Call reset() first.")
        return self._state

    def valid_target_indices(self, intervention_type: int | InterventionClass) -> list[int]:
        """Return catalog indices matching a given InterventionClass."""
        ic = (
            intervention_type
            if isinstance(intervention_type, InterventionClass)
            else _INTERVENTION_ORDER[int(intervention_type)]
        )
        return list(self._class_index_map[ic])

    def get_valid_target_mask(self, intervention_type: int | InterventionClass) -> NDArray[np.bool_]:
        """Return boolean mask over ``TargetCatalog`` indices valid for ``intervention_type``."""
        mask = np.zeros(len(self.catalog), dtype=np.bool_)
        indices = self.valid_target_indices(intervention_type)
        if indices:
            mask[indices] = True
        else:
            mask[0] = True
        return mask

    def get_allowed_intervention_mask(self) -> NDArray[np.bool_]:
        """Return boolean mask over ``_INTERVENTION_ORDER`` allowed by the active task."""
        allowed = self.task.allowed_intervention_types
        if allowed is None:
            return np.ones(len(_INTERVENTION_ORDER), dtype=np.bool_)
        allowed_set = set(allowed)
        return np.array([ic in allowed_set for ic in _INTERVENTION_ORDER], dtype=np.bool_)

    def _resolve_action_target(
        self,
        intervention_idx: int,
        target_spec_or_idx: int | str,
    ) -> TargetSpec:
        ic = _INTERVENTION_ORDER[int(intervention_idx) % len(_INTERVENTION_ORDER)]
        if ic == InterventionType.DECLARE_RESISTANT:
            return TargetSpec(
                target_id="DECLARE_RESISTANT",
                display_name="Declare Tumor Culture Resistant",
                intervention_class=InterventionType.DECLARE_RESISTANT,
                max_physiological_dose=0.0,
                unit="flag",
                mechanism="Protocol termination declaring culture resistant to screening panel",
            )
        if isinstance(target_spec_or_idx, str):
            return self.catalog.resolve(target_spec_or_idx, intervention_class=ic)

        idx = int(target_spec_or_idx)
        candidate = self.catalog.get_by_index(idx)
        if candidate.intervention_class == ic:
            return candidate
        # Map mismatched catalog index cleanly into the chosen intervention class
        valid_indices = self._class_index_map[ic]
        mapped_idx = valid_indices[idx % len(valid_indices)]
        return self.catalog.get_by_index(mapped_idx)

    def _build_observation(
        self,
        assay_output: AssayOutput,
        epistemic_uncertainty: float,
        ood_score: float,
    ) -> dict[str, Any]:
        return {
            "observed_expression": assay_output.observed_vector.astype(np.float32),
            "observed_mask": assay_output.observed_mask.astype(np.float32),
            "viability": np.array([assay_output.noisy_viability], dtype=np.float32),
            "remaining_budget": np.array(
                [self.budget_manager.normalized_remaining_budget], dtype=np.float32
            ),
            "elapsed_time": np.array(
                [self.budget_manager.normalized_elapsed_time], dtype=np.float32
            ),
            "uncertainty": np.array([epistemic_uncertainty, ood_score], dtype=np.float32),
            "last_assay_type": int(assay_output.assay_type),
            "step_index": int(min(self.budget_manager.step_count, self.max_steps)),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        super().reset(seed=seed)
        if seed is None:
            self._episode_counter += 1
            ep_seq = np.random.SeedSequence([self.config.environment.seed, self._episode_counter])
            effective_seed = int(ep_seq.generate_state(1, dtype=np.uint32)[0])
        else:
            effective_seed = int(seed)
        self._episode_seed = effective_seed

        baseline = self.task.baseline_profile
        if options and "cell_line" in options:
            baseline = str(options["cell_line"])
        elif options and "baseline_profile" in options:
            baseline = str(options["baseline_profile"])

        if baseline.lower() == "random_blinded":
            idx = int(self.np_random.integers(0, len(THYROID_CELL_LINES)))
            baseline = THYROID_CELL_LINES[idx]

        self._state = CellPopulationState.from_baseline(
            baseline_profile=baseline,
            gene_names=self.gene_names,
            n_cells=self.config.environment.n_cells,
            seed=effective_seed,
        )
        self.budget_manager.reset()
        self._last_uncertainty = (0.0, 0.0)

        # At t=0, only baseline viability is observed unless an initial assay is requested
        initial_assay = AssayReadoutType.VIABILITY_ONLY
        if options and "initial_assay" in options:
            initial_assay = AssayReadoutType(int(options["initial_assay"]))

        reset_noise_seed = int(
            np.random.SeedSequence([effective_seed, 0]).generate_state(1, dtype=np.uint32)[0]
        )
        assay_out = self.noise_injector.measure(
            self._state,
            initial_assay,
            observed_panel_size=self.obs_dim,
            batch_id=0,
            seed=reset_noise_seed,
        )
        if initial_assay != AssayReadoutType.VIABILITY_ONLY:
            self._state.assays_run.append(initial_assay.name.lower())
        self._last_assay_output = assay_out
        obs = self._build_observation(assay_out, 0.0, 0.0)
        task_metrics = self.task.evaluate_state(self._state)
        info: dict[str, Any] = {
            "baseline_profile": baseline,
            "true_cell_line": baseline,
            "task_name": self.task.name,
            "task_metrics": task_metrics,
            "remaining_budget_usd": self.budget_manager.remaining_budget_usd,
            "elapsed_hours": self.budget_manager.elapsed_hours,
            "allowed_intervention_mask": self.get_allowed_intervention_mask(),
            "assays_run": list(self._state.assays_run),
            "protocol_violation": False,
            "declared_resistant": False,
        }
        if self.include_latent_state_in_info:
            info["latent_state"] = self._state.clone()
        if "gpnmb_delta" in task_metrics:
            info["gpnmb_delta"] = task_metrics["gpnmb_delta"]
        if "car_t_killing_efficiency" in task_metrics:
            info["car_t_killing_efficiency"] = task_metrics["car_t_killing_efficiency"]
        return obs, info

    def step(
        self,
        action: dict[str, Any],
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        prev_state = self.state

        int_idx = int(action["intervention_type"]) % len(_INTERVENTION_ORDER)
        raw_target = action["target_id_or_smiles"]
        dosage_raw = action["dosage_level"]
        dosage_val = float(
            np.asarray(dosage_raw, dtype=np.float32).reshape(-1)[0]
        )
        assay_type = AssayReadoutType(int(action["assay_readout_type"]))
        allowed_mask = self.get_allowed_intervention_mask()

        if not bool(allowed_mask[int_idx]):
            self.budget_manager.step_count += 1
            ic = _INTERVENTION_ORDER[int_idx]
            last_assay = self._last_assay_output or AssayOutput(
                assay_type=AssayReadoutType.VIABILITY_ONLY,
                observed_vector=np.full(self.obs_dim, -1.0, dtype=np.float32),
                observed_mask=np.zeros(self.obs_dim, dtype=np.float32),
                noisy_viability=prev_state.viability,
                subclone_dispersion=0.0,
            )
            obs = self._build_observation(
                last_assay, self._last_uncertainty[0], self._last_uncertainty[1]
            )
            zero_receipt = BudgetReceipt(
                intervention_cost_usd=0.0,
                assay_cost_usd=0.0,
                total_cost_usd=0.0,
                incubation_hours=0.0,
                assay_hours=0.0,
                total_hours=0.0,
                remaining_budget_usd=max(0.0, self.budget_manager.remaining_budget_usd),
                elapsed_hours=self.budget_manager.elapsed_hours,
                budget_exhausted=self.budget_manager.remaining_budget_usd <= 0.0,
                time_exhausted=self.budget_manager.elapsed_hours >= self.budget_manager.config.max_hours,
            )
            ood_stub = OODAssessment(
                is_ood=True,
                ood_score=1.0,
                epistemic_uncertainty=self._last_uncertainty[0],
                rollout_lfc_std=0.0,
                rank_disagreement=0.0,
                flags=("disallowed_intervention_type",),
                reward_penalty=2.0,
            )
            task_metrics = self.task.evaluate_state(prev_state)
            violation_bd = RewardBreakdown(
                total=-2.0,
                progress=0.0,
                alignment=0.0,
                toxicity_penalty=0.0,
                ood_penalty=2.0,
                cost_penalty=0.0,
                metrics=task_metrics,
            )
            truncated = bool(self.budget_manager.step_count >= self.max_steps)
            info_violation: dict[str, Any] = {
                "target_id": "PROTOCOL_VIOLATION",
                "intervention_class": ic.value,
                "dosage_normalized": dosage_val,
                "assay_type": assay_type.name.lower(),
                "culture_dead": False,
                "task_solved": False,
                "protocol_violation": True,
                "declared_resistant": False,
                "true_cell_line": prev_state.baseline_name,
                "allowed_intervention_mask": allowed_mask,
                "assays_run": list(prev_state.assays_run),
                "budget_receipt": zero_receipt,
                "ood_assessment": ood_stub,
                "reward_breakdown": violation_bd,
                "task_metrics": task_metrics,
                "assay_output": last_assay,
                "primary_prompt": "",
                "ranked_residuals": (),
            }
            if self.include_latent_state_in_info:
                info_violation["latent_state"] = prev_state.clone()
            if "gpnmb_delta" in task_metrics:
                info_violation["gpnmb_delta"] = task_metrics["gpnmb_delta"]
            if "car_t_killing_efficiency" in task_metrics:
                info_violation["car_t_killing_efficiency"] = task_metrics[
                    "car_t_killing_efficiency"
                ]
            return obs, -2.0, False, truncated, info_violation

        target_spec = self._resolve_action_target(int_idx, raw_target)
        if target_spec.intervention_class == InterventionType.DECLARE_RESISTANT:
            self.budget_manager.step_count += 1
            next_state = prev_state.clone()
            next_state.diagnostic_evidence_flags["declared_resistant"] = True
            self._state = next_state
            zero_receipt = BudgetReceipt(
                intervention_cost_usd=0.0,
                assay_cost_usd=0.0,
                total_cost_usd=0.0,
                incubation_hours=0.0,
                assay_hours=0.0,
                total_hours=0.0,
                remaining_budget_usd=max(0.0, self.budget_manager.remaining_budget_usd),
                elapsed_hours=self.budget_manager.elapsed_hours,
                budget_exhausted=self.budget_manager.remaining_budget_usd <= 0.0,
                time_exhausted=self.budget_manager.elapsed_hours >= self.budget_manager.config.max_hours,
            )
            last_assay = self._last_assay_output or AssayOutput(
                assay_type=AssayReadoutType.VIABILITY_ONLY,
                observed_vector=np.full(self.obs_dim, -1.0, dtype=np.float32),
                observed_mask=np.zeros(self.obs_dim, dtype=np.float32),
                noisy_viability=next_state.viability,
                subclone_dispersion=0.0,
            )
            ood_clear = OODAssessment(
                is_ood=False,
                ood_score=0.0,
                epistemic_uncertainty=self._last_uncertainty[0],
                rollout_lfc_std=0.0,
                rank_disagreement=0.0,
                flags=(),
                reward_penalty=0.0,
            )
            reward_bd = self.task.compute_step_reward(
                prev_state=prev_state,
                next_state=next_state,
                target=target_spec,
                dosage_normalized=0.0,
                assay_output=last_assay,
                ood_assessment=ood_clear,
                budget_receipt=zero_receipt,
                initial_budget_usd=self.budget_manager.config.initial_budget_usd,
                min_viability=self.min_viability,
            )
            task_solved = self.task.is_success(next_state)
            obs = self._build_observation(
                last_assay, self._last_uncertainty[0], self._last_uncertainty[1]
            )
            task_metrics = self.task.evaluate_state(next_state)
            info_decl: dict[str, Any] = {
                "target_id": "DECLARE_RESISTANT",
                "intervention_class": InterventionType.DECLARE_RESISTANT.value,
                "dosage_normalized": 0.0,
                "assay_type": last_assay.assay_type.name.lower(),
                "culture_dead": False,
                "task_solved": task_solved,
                "protocol_violation": False,
                "declared_resistant": True,
                "true_cell_line": next_state.baseline_name,
                "allowed_intervention_mask": allowed_mask,
                "assays_run": list(next_state.assays_run),
                "budget_receipt": zero_receipt,
                "ood_assessment": ood_clear,
                "reward_breakdown": reward_bd,
                "task_metrics": task_metrics,
                "assay_output": last_assay,
                "primary_prompt": "",
                "ranked_residuals": (),
            }
            if self.include_latent_state_in_info:
                info_decl["latent_state"] = next_state.clone()
            if "gpnmb_delta" in task_metrics:
                info_decl["gpnmb_delta"] = task_metrics["gpnmb_delta"]
            if "car_t_killing_efficiency" in task_metrics:
                info_decl["car_t_killing_efficiency"] = task_metrics["car_t_killing_efficiency"]
            return obs, float(reward_bd.total), True, False, info_decl

        _, _, inc_hours, assay_hours = self.budget_manager.estimate_step_cost(
            target_spec, dosage_val, assay_type
        )
        receipt = self.budget_manager.charge(target_spec, dosage_val, assay_type)
        trans_seed, noise_seed = self._spawn_step_seeds(self.budget_manager.step_count)

        transition = self.transition_engine.step(
            prev_state,
            target_spec,
            dosage_val,
            duration_hours=inc_hours + assay_hours,
            step_index=self.budget_manager.step_count,
            seed=trans_seed,
        )
        next_state = transition.next_state
        if assay_type != AssayReadoutType.VIABILITY_ONLY:
            next_state.assays_run.append(assay_type.name.lower())
        pre_metrics = self.task.evaluate_state(next_state)
        if (
            assay_type != AssayReadoutType.VIABILITY_ONLY
            and target_spec.intervention_class == InterventionType.SMALL_MOLECULE
            and pre_metrics.get("gpnmb_fold_change", 1.0) >= 2.0
            and pre_metrics.get("car_t_killing_efficiency", 1.0) < 0.30
        ):
            next_state.diagnostic_evidence_flags["stalled_killing_observed"] = True
        self._state = next_state

        ood = self.ood_guard.evaluate(
            prev_state,
            target_spec,
            dosage_val,
            transition.ensemble_predictions,
        )
        self._last_uncertainty = (ood.epistemic_uncertainty, ood.ood_score)

        assay_out = self.noise_injector.measure(
            next_state,
            assay_type,
            observed_panel_size=self.obs_dim,
            batch_id=next_state.passage_number,
            seed=noise_seed,
        )
        self._last_assay_output = assay_out

        reward_bd = self.task.compute_step_reward(
            prev_state=prev_state,
            next_state=next_state,
            target=target_spec,
            dosage_normalized=dosage_val,
            assay_output=assay_out,
            ood_assessment=ood,
            budget_receipt=receipt,
            initial_budget_usd=self.budget_manager.config.initial_budget_usd,
            min_viability=self.min_viability,
        )

        culture_dead = not next_state.is_alive(self.min_viability)
        task_solved = self.task.is_success(next_state)
        terminated = bool(culture_dead or receipt.budget_exhausted or task_solved)
        truncated = bool(
            (not terminated)
            and (
                receipt.time_exhausted
                or self.budget_manager.step_count >= self.max_steps
            )
        )

        obs = self._build_observation(
            assay_out,
            ood.epistemic_uncertainty,
            ood.ood_score,
        )
        task_metrics = self.task.evaluate_state(next_state)
        info: dict[str, Any] = {
            "target_id": target_spec.target_id,
            "intervention_class": target_spec.intervention_class.value,
            "dosage_normalized": dosage_val,
            "assay_type": assay_type.name.lower(),
            "culture_dead": culture_dead,
            "task_solved": task_solved,
            "protocol_violation": False,
            "declared_resistant": False,
            "true_cell_line": next_state.baseline_name,
            "allowed_intervention_mask": allowed_mask,
            "assays_run": list(next_state.assays_run),
            "budget_receipt": receipt,
            "ood_assessment": ood,
            "reward_breakdown": reward_bd,
            "task_metrics": task_metrics,
            "assay_output": assay_out,
            "primary_prompt": transition.primary_prediction.prompt,
            "ranked_residuals": transition.primary_prediction.ranked_residuals,
        }
        if self.include_latent_state_in_info:
            info["latent_state"] = next_state.clone()
        if "gpnmb_delta" in task_metrics:
            info["gpnmb_delta"] = task_metrics["gpnmb_delta"]
        if "car_t_killing_efficiency" in task_metrics:
            info["car_t_killing_efficiency"] = task_metrics["car_t_killing_efficiency"]
        return obs, float(reward_bd.total), terminated, truncated, info

    def step_custom(
        self,
        *,
        intervention_type: InterventionClass,
        target_id_or_smiles: str,
        dosage_level: float,
        assay_readout_type: AssayReadoutType = AssayReadoutType.TARGETED_PANEL_50,
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Convenience wrapper accepting string SMILES, gene names, or target IDs."""
        action: dict[str, Any] = {
            "intervention_type": _INTERVENTION_ORDER.index(intervention_type),
            "target_id_or_smiles": target_id_or_smiles,
            "dosage_level": np.array([dosage_level], dtype=np.float32),
            "assay_readout_type": int(assay_readout_type),
        }
        return self.step(action)

    def render(self) -> str | None:
        if self._state is None:
            return None
        metrics = self.task.evaluate_state(self._state)
        summary = (
            f"Step {self.budget_manager.step_count}/{self.max_steps} | "
            f"Viability={self._state.viability:.3f} | "
            f"Stress={self._state.stress_load:.2f} | "
            f"Budget=${self.budget_manager.remaining_budget_usd:.0f} | "
            f"Time={self.budget_manager.elapsed_hours:.0f}h | "
            f"Uncertainty={self._last_uncertainty[0]:.3f} | "
            f"Metrics={metrics}"
        )
        if self.render_mode == "human":
            print(summary)
            return None
        return summary
