"""Local GGUF inference example via llama.cpp (llama-server).

Launch llama-server first with gene-token-preserving GGUF weights
(use ``-ngl 20`` or partial CPU offload on 4GB GPUs):
    llama-server -hf Sandeep4235/cellgemma-e4b-GGUF:Q8_0 -ngl 20 -c 8192
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cellgym import (
    AssayReadoutType,
    BioLabEnv,
    InterventionClass,
    LlamaCppCellGemmaBackend,
    LlamaCppConfig,
    load_config,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run CellGym against a local llama.cpp llama-server GGUF endpoint."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--n-predict", type=int, default=1024)
    parser.add_argument("--task", default="sensitization")
    parser.add_argument(
        "--save-artifact",
        default="examples/sample_outputs/live_llamacpp_rollout.json",
        help="Optional path to save the live rollout JSON summary.",
    )
    args = parser.parse_args()

    cfg = load_config(task_name=args.task)
    # Use 1 rollout by default when calling live llama-server for fast local iteration
    cfg.backend.n_rollouts_uncertainty = 1

    backend = LlamaCppCellGemmaBackend(
        LlamaCppConfig(base_url=args.base_url, n_predict=args.n_predict)
    )
    if not backend.health_check():
        print(
            "llama-server is not reachable at "
            f"{args.base_url}.\nStart it first with:\n"
            "  llama-server -hf Sandeep4235/cellgemma-e4b-GGUF:Q8_0 -ngl 20 -c 8192"
        )
        return

    intact, token_ids = backend.verify_gene_tokenization(" GPNMB")
    print(f"Gene tokenization check (' GPNMB'): intact={intact}, token_ids={token_ids}")

    env = BioLabEnv(config=cfg, backend=backend)
    _obs, info = env.reset(seed=0)
    print("Initialized llama.cpp BioLabEnv:", info["task_metrics"])

    _obs, reward, _terminated, _truncated, info = env.step_custom(
        intervention_type=InterventionClass.SMALL_MOLECULE,
        target_id_or_smiles="trametinib",
        dosage_level=0.55,
        assay_readout_type=AssayReadoutType.TARGETED_PANEL_50,
    )
    print(
        f"Step complete | reward={reward:.3f} | "
        f"residuals={len(info['ranked_residuals'])} | metrics={info['task_metrics']}"
    )

    if args.save_artifact:
        out_path = Path(args.save_artifact)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        artifact = {
            "model_repo": backend.llamacpp_config.model_repo,
            "gene_tokenization_check": {"content": " GPNMB", "intact": intact, "token_ids": token_ids},
            "task": args.task,
            "intervention": "trametinib",
            "dosage_normalized": 0.55,
            "reward": reward,
            "task_metrics": info["task_metrics"],
            "ranked_residuals": [
                f"{'+' if r.direction == 1 else '-'}{r.gene}"
                for r in info["ranked_residuals"][:50]
            ],
        }
        out_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
        print(f"Saved live rollout artifact -> {out_path}")


if __name__ == "__main__":
    main()
