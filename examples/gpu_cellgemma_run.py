"""Local GPU inference example using google/cellgemma-e4b with 4-bit quantization."""

from __future__ import annotations

import argparse

from cellgym import (
    AssayReadoutType,
    BioLabEnv,
    CellGemmaInferenceConfig,
    HuggingFaceCellGemmaBackend,
    InterventionClass,
    load_config,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CellGym with local google/cellgemma-e4b GPU weights.")
    parser.add_argument("--quantization", default="4bit", choices=["4bit", "8bit", "none"])
    parser.add_argument("--task", default="sensitization")
    args = parser.parse_args()

    config = load_config(task_name=args.task)
    inf_cfg = CellGemmaInferenceConfig(
        model_id="google/cellgemma-e4b",
        do_sample=True,
        temperature=0.7,
        max_new_tokens=8192,
        add_special_tokens=False,
        quantization=args.quantization,
    )
    backend = HuggingFaceCellGemmaBackend(config=inf_cfg, lazy_load=False)
    env = BioLabEnv(config=config, backend=backend)

    _obs, info = env.reset(seed=0)
    print("Initialized GPU BioLabEnv:", info["task_metrics"])
    _obs, reward, _terminated, _truncated, info = env.step_custom(
        intervention_type=InterventionClass.SMALL_MOLECULE,
        target_id_or_smiles="trametinib",
        dosage_level=0.5,
        assay_readout_type=AssayReadoutType.TARGETED_PANEL_50,
    )
    print(f"Reward={reward:.3f} | Metrics={info['task_metrics']} | OOD={info['ood_assessment'].is_ood}")


if __name__ == "__main__":
    main()
