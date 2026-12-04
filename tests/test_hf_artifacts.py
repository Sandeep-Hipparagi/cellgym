"""Unit tests for Phase 1: Official HF artifacts, preprocessing, and KG prompt rules."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file as safetensors_save_numpy

from cellgym.backends import (
    CellGemmaArtifactStore,
    CellGemmaPromptBuilder,
    DecoderRegistry,
    InterventionClass,
    OfficialExpressionDecoder,
    parse_cellgemma_output,
    preprocess_pseudobulk_counts,
)


def _create_synthetic_hf_repo(root: Path, dataset_name: str = "tahoe") -> Path:
    dec_dir = root / "decoders" / dataset_name
    dec_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "dataset": dataset_name,
        "assay_type": "single_cell",
        "residual_scale": 2.5,
        "rank_decay": 0.05,
        "max_abs_residual": 4.5,
    }
    (dec_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")

    mean_delta = {
        "GPNMB": 1.2,
        "HLA-A": 0.9,
        "MYC": -1.5,
        "TP53": 0.6,
        "ZERO_NEG": -5.0,
    }
    (dec_dir / "mean_delta_global.json").write_text(json.dumps(mean_delta), encoding="utf-8")

    weights = {
        "gene_scale": np.array([1.2, 1.0, 1.1, 0.9, 1.0], dtype=np.float32),
    }
    safetensors_save_numpy(weights, str(dec_dir / "model.safetensors"))

    kg_sentences = {
        "MYC": "MYC encodes a master oncogenic bHLH transcription factor driving proliferation.",
        "STAT3": "STAT3 mediates cytokine-driven survival and immune evasion signaling.",
        "IFN-\u03b3": "Interferon gamma activates JAK1/2-STAT1 signaling to induce MHC-I antigen presentation.",
    }
    (root / "kg_sentences.json").write_text(json.dumps(kg_sentences), encoding="utf-8")

    controls = {
        "vehicle": {"GPNMB": 1.0, "HLA-A": 2.0, "MYC": 4.0, "TP53": 1.5, "ZERO_NEG": 0.5}
    }
    (root / "controls_sample.json").write_text(json.dumps(controls), encoding="utf-8")
    return root


def test_artifact_store_and_official_decoder(tmp_path: Path) -> None:
    repo_dir = _create_synthetic_hf_repo(tmp_path, dataset_name="tahoe")
    store = CellGemmaArtifactStore(cache_dir=repo_dir, local_files_only=True)

    bundle = store.load_decoder_bundle("tahoe")
    assert bundle.dataset_name == "tahoe"
    assert bundle.expected_assay_type == "single_cell"
    assert "gene_scale" in bundle.weights

    # Assay context mismatch must emit a UserWarning (e.g., single-cell decoder with bulk L1000)
    with pytest.warns(UserWarning, match="expects assay modality 'single_cell'"):
        store.load_decoder_bundle("tahoe", assay_context="bulk_l1000")

    # Compatible assay context should not emit compatibility warnings
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        decoder = OfficialExpressionDecoder(bundle=bundle, assay_context="scrna_seq")
    assert not recorded

    assert "official_hf" in DecoderRegistry.available()
    reg_decoder = DecoderRegistry.create("official_hf", bundle=bundle)
    assert isinstance(reg_decoder, OfficialExpressionDecoder)

    genes = ("GPNMB", "HLA-A", "MYC", "TP53", "ZERO_NEG")
    parsed = parse_cellgemma_output("+GPNMB -MYC +UNKNOWN_GENE")
    decoded = decoder.decode(
        parsed,
        np.zeros(len(genes), dtype=np.float32),
        genes,
        baseline_expression=np.array([2.0, 3.0, 8.0, 4.0, 1.0], dtype=np.float32),
    )
    assert decoded.unmapped_genes == ("UNKNOWN_GENE",)
    assert decoded.residual_lfc[0] > 0.0
    assert decoded.residual_lfc[2] < 0.0
    # mean_delta_global from bundle is automatically used when caller passes zero baseline
    assert decoded.mean_shift_baseline[0] == pytest.approx(1.2)
    assert decoded.lfc_vector[0] > decoded.residual_lfc[0]

    kg = store.load_kg_sentences()
    assert "IFNG" in kg  # Normalized alias for IFN-gamma
    controls = store.load_controls_sample()
    assert "vehicle" in controls


def test_artifact_store_hf_hub_download_offline_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_dir = _create_synthetic_hf_repo(tmp_path / "hub_mirror", dataset_name="k562")
    calls: list[bool] = []

    def fake_hf_hub_download(
        *,
        repo_id: str,
        filename: str,
        cache_dir: str | None = None,
        local_files_only: bool = False,
    ) -> str:
        del repo_id, cache_dir
        calls.append(local_files_only)
        if not local_files_only:
            raise ConnectionError("Simulated offline environment")
        return str(repo_dir / filename)

    monkeypatch.setattr("cellgym.backends.hf_artifacts.hf_hub_download", fake_hf_hub_download)
    store = CellGemmaArtifactStore(local_files_only=False)
    bundle = store.load_decoder_bundle("k562")
    assert bundle.dataset_name == "k562"
    assert calls[:2] == [False, True]


def test_preprocess_pseudobulk_counts_and_prompt_ranking() -> None:
    protein_coding = ["tp53", "gpnmb", "myc", "hla-a", "b2m"]
    raw_counts = {
        "tp53": 300.0,
        "GPNMB": 100.0,
        "myc": 600.0,
        "MT-RNR1": 5000.0,  # non-coding mitochondrial rRNA -> must be excluded
        "b2m": 0.0,
    }
    pre = preprocess_pseudobulk_counts(raw_counts, protein_coding, target_sum=1e4)
    assert pre.gene_symbols == ("TP53", "GPNMB", "MYC", "HLA-A", "B2M")

    # Excluded MT-RNR1 means total protein-coding sum = 1000 -> scale factor = 10
    assert pre.expression[0] == pytest.approx(np.log1p(3000.0), rel=1e-5)
    assert pre.expression[1] == pytest.approx(np.log1p(1000.0), rel=1e-5)
    assert pre.expression[2] == pytest.approx(np.log1p(6000.0), rel=1e-5)
    assert pre.expression[3] == pytest.approx(0.0)
    assert pre.expression[4] == pytest.approx(0.0)

    # Top-1000 cap & strictly > 0 filtering
    many_genes = [f"GENE_{i:04d}" for i in range(1500)]
    many_expr = np.linspace(-1.0, 12.0, 1500, dtype=np.float32)
    ranked = CellGemmaPromptBuilder.rank_positive_genes(many_expr, many_genes, top_k=1000)
    assert len(ranked) == 1000
    assert ranked[0] == "GENE_1499"
    assert all(many_expr[many_genes.index(g)] > 0.0 for g in ranked)


def test_prompt_builder_mean_global_kg_and_combinatorial(tmp_path: Path) -> None:
    repo_dir = _create_synthetic_hf_repo(tmp_path, dataset_name="norman")
    store = CellGemmaArtifactStore(cache_dir=repo_dir, local_files_only=True)
    bundle = store.load_decoder_bundle("norman")
    kg = store.load_kg_sentences()

    builder = CellGemmaPromptBuilder(kg_sentences=kg)
    genes = ("GPNMB", "HLA-A", "MYC", "TP53", "ZERO_NEG")
    ctrl = np.array([1.0, 2.0, 4.0, 1.5, 0.5], dtype=np.float32)

    # Mean global: ctrl + mean_delta = [2.2, 2.9, 2.5, 2.1, -4.5] -> clamped >= 0 -> ZERO_NEG dropped!
    mean_genes = builder.compute_mean_global_genes(ctrl, bundle.mean_delta_global, genes)
    assert mean_genes == ("HLA-A", "MYC", "GPNMB", "TP53")

    # Combinatorial CRISPR emits sequential Gene knockdown blocks with KG sentences
    crispr_prompt = builder.build_prompt(
        intervention_class=InterventionClass.CRISPR,
        target_id_or_smiles="CRISPR:MYC+STAT3",
        dosage_display="1.00 MOI_norm",
        cell_context="norman_k562",
        source_expression=ctrl,
        mean_delta_global=bundle.mean_delta_global,
        gene_names=genes,
    )
    CellGemmaPromptBuilder.validate_formatted_prompt(crispr_prompt)
    assert crispr_prompt.count("Gene knockdown:") == 2
    assert "master oncogenic bHLH transcription factor" in crispr_prompt
    assert "immune evasion signaling" in crispr_prompt
    assert "Mean Global prediction: HLA-A MYC GPNMB TP53" in crispr_prompt

    # Cytokine IFNG injects IFN-gamma KG sentence
    cytokine_prompt = builder.build_prompt(
        intervention_class=InterventionClass.CYTOKINE,
        target_id_or_smiles="IFNG",
        dosage_display="50.00 ng/mL",
        cell_context="B-CPAP",
        source_expression=ctrl,
        mean_delta_global=bundle.mean_delta_global,
        gene_names=genes,
    )
    assert "JAK1/2-STAT1 signaling" in cytokine_prompt
