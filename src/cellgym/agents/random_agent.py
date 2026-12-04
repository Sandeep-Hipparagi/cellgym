"""Random baseline agent for BioLabEnv respecting task-level action masks."""

from __future__ import annotations

from typing import Any

import numpy as np

from cellgym.envs.biolab_env import BioLabEnv


class RandomAgent:
    """Uniform random policy baseline over BioLabEnv's hybrid Dict action space."""

    def __init__(self, env: BioLabEnv, *, seed: int = 0) -> None:
        self.env = env
        self.rng = np.random.default_rng(seed)
        self._n_targets = len(env.catalog)
        self._n_assays = 4

    def act(self, observation: dict[str, Any], *, deterministic: bool = False) -> dict[str, Any]:
        """Sample an allowed action uniformly (or first allowed action if deterministic)."""
        del observation
        allowed_mask = self.env.get_allowed_intervention_mask()
        allowed_indices = np.flatnonzero(allowed_mask)
        if allowed_indices.size == 0:
            allowed_indices = np.arange(len(allowed_mask))

        if deterministic:
            return {
                "intervention_type": int(allowed_indices[0]),
                "target_id_or_smiles": 0,
                "dosage_level": np.array([0.5], dtype=np.float32),
                "assay_readout_type": 1,
            }
        chosen_int = int(self.rng.choice(allowed_indices))
        return {
            "intervention_type": chosen_int,
            "target_id_or_smiles": int(self.rng.integers(0, self._n_targets)),
            "dosage_level": np.array([float(self.rng.uniform(0.1, 0.95))], dtype=np.float32),
            "assay_readout_type": int(self.rng.integers(0, self._n_assays)),
        }
