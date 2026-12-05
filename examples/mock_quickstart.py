"""Quickstart: run a multi-step sensitization workflow in CPU Mock mode."""

from __future__ import annotations

from pathlib import Path

from cellgym import (
    AssayReadoutType,
    BioLabEnv,
    InterventionClass,
    load_config,
)
from cellgym.logging import TrajectoryExporter


def main() -> None:
    config = load_config(task_name="sensitization", noise_name="scrna_realistic")
    env = BioLabEnv(config=config, include_latent_state_in_info=True)
    exporter = TrajectoryExporter(task_name=config.task.name)

    _obs, info = env.reset(seed=42)
    print(f"Initial state | baseline={info['baseline_profile']} | metrics={info['task_metrics']}")

    # Biologically motivated 3-step sequential immunotherapy sensitization protocol
    protocol = [
        (InterventionClass.SMALL_MOLECULE, "trametinib", 0.55, AssayReadoutType.TARGETED_PANEL_50),
        (InterventionClass.CYTOKINE, "IFNG", 0.50, AssayReadoutType.TARGETED_PANEL_50),
        (InterventionClass.SMALL_MOLECULE, "vorinostat", 0.45, AssayReadoutType.FULL_SCRNA_SEQ),
    ]

    total_reward = 0.0
    for step_idx, (ic, target, dose, assay) in enumerate(protocol, start=1):
        _obs, reward, terminated, truncated, info = env.step_custom(
            intervention_type=ic,
            target_id_or_smiles=target,
            dosage_level=dose,
            assay_readout_type=assay,
        )
        total_reward += reward
        exporter.record_step(
            episode_id="quickstart_protocol",
            step=step_idx,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info=info,
        )
        print(
            f"Step {step_idx} | {target:12s} | reward={reward:+.3f} | "
            f"GPNMB={info['task_metrics']['primary_biomarker']:.2f} | "
            f"viab={info['task_metrics']['viability']:.3f} | "
            f"budget=${info['budget_receipt'].remaining_budget_usd:.0f}"
        )
        if terminated or truncated:
            break

    out_dir = Path("artifacts")
    parquet_path = exporter.export_parquet(out_dir / "quickstart_trajectories.parquet")
    h5ad_path = exporter.export_anndata(out_dir / "quickstart_cells.h5ad")
    print(f"\nTotal return: {total_reward:+.3f} | task_solved={info['task_solved']}")
    print(f"Exported Parquet -> {parquet_path}")
    print(f"Exported AnnData -> {h5ad_path}")


if __name__ == "__main__":
    main()
