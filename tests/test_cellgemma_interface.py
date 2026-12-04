"""Unit tests for CellGemma prompt formatting, sampling constraints, decoders, and backends."""

from __future__ import annotations

import numpy as np
import pytest

from cellgym.backends import (
    CellGemmaInferenceConfig,
    CellGemmaPromptBuilder,
    DecoderRegistry,
    HuggingFaceCellGemmaBackend,
    InterventionClass,
    MockCellGemmaBackend,
    PerturbationQuery,
    QuantileCalibratedDecoder,
    RankDecayExpressionDecoder,
    parse_cellgemma_output,
)
from cellgym.biology.catalog import build_gene_universe


def test_inference_config_defaults_and_constraints() -> None:
    cfg = CellGemmaInferenceConfig()
    assert cfg.model_id == "google/cellgemma-e4b"
    assert cfg.do_sample is True
    assert cfg.temperature == pytest.approx(0.7)
    assert cfg.max_new_tokens == 8192
    assert cfg.add_special_tokens is False

    with pytest.raises(ValueError, match="add_special_tokens=False"):
        CellGemmaInferenceConfig(add_special_tokens=True)


def test_prompt_builder_enforces_strict_gemma4_format_and_section_order() -> None:
    builder = CellGemmaPromptBuilder()
    prompt = builder.build_prompt(
        intervention_class=InterventionClass.SMALL_MOLECULE,
        target_id_or_smiles="trametinib",
        dosage_display="5.00 uM",
        cell_context="melanoma_braf_resistant (passage 1)",
        source_genes=("BRAF", "AXL", "MYC"),
        mean_global_genes=("GPNMB", "HLA-A"),
    )

    assert prompt.startswith("<|turn>user\n")
    assert prompt.endswith("\n<|turn>model\n")
    assert "<|think|>" not in prompt
    assert "System:" not in prompt

    p_idx = prompt.index("Perturbation:")
    s_idx = prompt.index("Source:")
    m_idx = prompt.index("Mean Global prediction:")
    t_idx = prompt.index("Target:")
    assert p_idx < s_idx < m_idx < t_idx

    with pytest.raises(ValueError, match="Forbidden token"):
        builder.build_prompt(
            intervention_class=InterventionClass.CRISPR,
            target_id_or_smiles="MYC",
            dosage_display="1.00 MOI_norm",
            cell_context="nsclc",
            source_genes=("MYC",),
            mean_global_genes=("TP53",),
            preamble="<|think|> Let me reason step by step",
        )


def test_residual_parser_and_decoders() -> None:
    raw = "1. +GPNMB, +HLA-A -MYC\n2. +B2M -CCND1 +GPNMB"
    parsed = parse_cellgemma_output(raw)
    assert [(r.gene, r.direction, r.rank) for r in parsed] == [
        ("GPNMB", 1, 0),
        ("HLA-A", 1, 1),
        ("MYC", -1, 2),
        ("B2M", 1, 3),
        ("CCND1", -1, 4),
    ]

    genes = build_gene_universe(256)
    mean_shift = np.zeros(256, dtype=np.float32)
    base_expr = np.full(256, 4.0, dtype=np.float32)

    for decoder_name in ("rank_decay", "quantile_calibrated"):
        decoder = DecoderRegistry.create(decoder_name)
        decoded = decoder.decode(
            parsed,
            mean_shift,
            genes,
            baseline_expression=base_expr,
        )
        assert decoded.lfc_vector.shape == (256,)
        assert decoded.predicted_expression.shape == (256,)
        assert decoded.lfc_vector[genes.index("GPNMB")] > decoded.lfc_vector[genes.index("HLA-A")] > 0.0
        assert decoded.lfc_vector[genes.index("MYC")] < 0.0
        assert np.all(decoded.predicted_expression >= 0.0)
        assert np.all(decoded.predicted_expression <= 16.0)

    assert isinstance(DecoderRegistry.create("rank_decay"), RankDecayExpressionDecoder)
    assert isinstance(DecoderRegistry.create("quantile_calibrated"), QuantileCalibratedDecoder)


def test_mock_backend_determinism_and_hf_kwargs() -> None:
    genes = tuple(build_gene_universe(256))
    base_expr = np.full(256, 4.0, dtype=np.float32)
    query = PerturbationQuery(
        intervention_class=InterventionClass.SMALL_MOLECULE,
        target_id_or_smiles="trametinib",
        dosage_normalized=0.6,
        dosage_display="6.00 uM",
        cell_context="melanoma_braf_resistant",
        gene_names=genes,
        baseline_expression=base_expr,
    )

    backend = MockCellGemmaBackend()
    p1 = backend.predict(query, seed=123, temperature=0.7)
    p2 = backend.predict(query, seed=123, temperature=0.7)
    assert p1.raw_text == p2.raw_text
    assert np.allclose(p1.decoded.lfc_vector, p2.decoded.lfc_vector)

    hf_backend = HuggingFaceCellGemmaBackend(lazy_load=True)
    prompt, mean_shift = hf_backend.format_query(query)
    CellGemmaPromptBuilder.validate_formatted_prompt(prompt)
    assert mean_shift.shape == (256,)
    gen_kwargs = hf_backend.build_generation_kwargs()
    assert gen_kwargs == {"do_sample": True, "temperature": 0.7, "max_new_tokens": 8192}
