"""Synthetic trajectory exporter producing AnnData (.h5ad) and Parquet artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from cellgym.biology.catalog import PANEL_50_GENES
from cellgym.biology.state import CellPopulationState


class TrajectoryExporter:
    """Collects RL virtual-lab rollouts and exports to AnnData (.h5ad) & Parquet."""

    def __init__(self, *, task_name: str = "unknown") -> None:
        self.task_name = task_name
        self._step_rows: list[dict[str, Any]] = []
        self._expr_rows: list[NDArray[np.float32]] = []
        self._obs_rows: list[dict[str, Any]] = []
        self._gene_names: tuple[str, ...] | None = None

    def record_step(
        self,
        *,
        episode_id: str,
        step: int,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict[str, Any],
    ) -> None:
        """Record a single BioLabEnv step for tabular and single-cell/population export."""
        state: CellPopulationState = info["latent_state"]
        receipt = info["budget_receipt"]
        ood = info["ood_assessment"]
        assay_out = info["assay_output"]

        if self._gene_names is None:
            self._gene_names = state.gene_names

        row: dict[str, Any] = {
            "episode_id": episode_id,
            "step": int(step),
            "intervention_class": str(info["intervention_class"]),
            "target_id": str(info["target_id"]),
            "dosage_normalized": float(info["dosage_normalized"]),
            "assay_type": str(info["assay_type"]),
            "cost_usd": float(receipt.total_cost_usd),
            "remaining_budget_usd": float(receipt.remaining_budget_usd),
            "elapsed_hours": float(receipt.elapsed_hours),
            "viability": float(state.viability),
            "stress_load": float(state.stress_load),
            "passage_number": int(state.passage_number),
            "epistemic_uncertainty": float(ood.epistemic_uncertainty),
            "ood_score": float(ood.ood_score),
            "is_ood": bool(ood.is_ood),
            "reward": float(reward),
            "task_solved": bool(info.get("task_solved", False)),
            "culture_dead": bool(info.get("culture_dead", False)),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        }
        for metric_k, metric_v in info.get("task_metrics", {}).items():
            row[f"metric_{metric_k}"] = float(metric_v)
        self._step_rows.append(row)

        # Store single-cell noisy profiles if full scRNA-seq was assayed; otherwise population summary
        if assay_out.single_cell_log_cpm is not None and assay_out.single_cell_log_cpm.shape[1] == len(
            state.gene_names
        ):
            sc_mat = assay_out.single_cell_log_cpm
            for cell_idx in range(sc_mat.shape[0]):
                self._expr_rows.append(sc_mat[cell_idx].astype(np.float32, copy=False))
                self._obs_rows.append(
                    {
                        "episode_id": episode_id,
                        "step": int(step),
                        "cell_id": f"{episode_id}_s{step}_c{cell_idx}",
                        "source_assay": str(info["assay_type"]),
                        "target_id": str(info["target_id"]),
                        "intervention_class": str(info["intervention_class"]),
                        "viability": float(state.viability),
                        "reward": float(reward),
                        "epistemic_uncertainty": float(ood.epistemic_uncertainty),
                    }
                )
        else:
            self._expr_rows.append(state.mean_expression.astype(np.float32, copy=False))
            self._obs_rows.append(
                {
                    "episode_id": episode_id,
                    "step": int(step),
                    "cell_id": f"{episode_id}_s{step}_pop",
                    "source_assay": f"latent_summary ({info['assay_type']})",
                    "target_id": str(info["target_id"]),
                    "intervention_class": str(info["intervention_class"]),
                    "viability": float(state.viability),
                    "reward": float(reward),
                    "epistemic_uncertainty": float(ood.epistemic_uncertainty),
                }
            )

    def to_dataframe(self) -> pd.DataFrame:
        """Return step-level RL trajectories as a pandas DataFrame."""
        return pd.DataFrame(self._step_rows)

    def export_parquet(self, path: str | Path) -> Path:
        """Write step-level trajectory table to a Parquet file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df = self.to_dataframe()
        df.to_parquet(out_path, index=False)
        return out_path

    def to_anndata(self) -> ad.AnnData:
        """Build an AnnData object containing simulated expression matrices and metadata."""
        if not self._expr_rows or self._gene_names is None:
            raise ValueError("No trajectory steps recorded; cannot build AnnData.")

        x_mat = np.stack(self._expr_rows, axis=0).astype(np.float32)
        obs_df = pd.DataFrame(self._obs_rows)
        obs_df.index = obs_df["cell_id"].astype(str)

        panel_set = set(PANEL_50_GENES)
        var_df = pd.DataFrame(
            {
                "gene_symbol": list(self._gene_names),
                "in_50_panel": [g in panel_set for g in self._gene_names],
                "is_curated": [not g.startswith("ENSG_PC_") for g in self._gene_names],
            },
            index=pd.Index(list(self._gene_names), name="gene_symbol"),
        )
        return ad.AnnData(
            X=x_mat,
            obs=obs_df,
            var=var_df,
            uns={
                "task_name": self.task_name,
                "n_steps_recorded": len(self._step_rows),
                "units": "log2(1 + CPM)",
            },
        )

    def export_anndata(self, path: str | Path) -> Path:
        """Write simulated single-cell/population trajectories to an ``.h5ad`` file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        adata = self.to_anndata()
        adata.write_h5ad(out_path)
        return out_path
