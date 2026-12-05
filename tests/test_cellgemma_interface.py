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


def test_hf_backend_format_query_top1000_combinatorial_and_mocked_predict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import SimpleNamespace

    genes = tuple(f"GENE_{i:04d}" for i in range(1200))
    base_expr = np.linspace(0.5, 10.0, 1200, dtype=np.float32)
    crispr_query = PerturbationQuery(
        intervention_class=InterventionClass.CRISPR,
        target_id_or_smiles="CRISPR:CUSTOM",
        dosage_normalized=1.0,
        dosage_display="1.00 MOI_norm",
        cell_context="norman_k562",
        gene_names=genes,
        baseline_expression=base_expr,
        combinatorial_targets=("GENE_1199", "GENE_1198"),
    )

    hf_backend = HuggingFaceCellGemmaBackend(lazy_load=True)
    prompt, _ = hf_backend.format_query(crispr_query)
    assert prompt.count("Gene knockdown:") == 2
    assert "GENE_1199" in prompt and "GENE_1198" in prompt
    source_section = prompt.split("Source: ")[1].split("\nMean Global prediction:")[0].split()
    mean_section = prompt.split("Mean Global prediction: ")[1].split("\nTarget:")[0].split()
    assert len(source_section) == 1000
    assert len(mean_section) == 1000
    assert source_section[0] == "GENE_1199"
    assert mean_section[0] == "GENE_1199"

    mock_pred = MockCellGemmaBackend().predict(crispr_query, seed=1)
    assert mock_pred.prompt.count("Gene knockdown:") == 2

    class _FakeTensor:
        def __init__(self, data: np.ndarray) -> None:
            self._data = data
            self.shape = data.shape

        def to(self, _device: object) -> _FakeTensor:
            return self

        def __getitem__(self, item: object) -> _FakeTensor:
            return _FakeTensor(self._data[item])

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            return None

    fake_torch = SimpleNamespace(
        bfloat16="torch.bfloat16",
        float16="torch.float16",
        cuda=SimpleNamespace(is_available=lambda: False),
        manual_seed=lambda _s: None,
        no_grad=lambda: _NoGrad(),
    )

    class _FakeModel:
        def __init__(self) -> None:
            self.eval_called = False

        def parameters(self) -> object:
            return iter([SimpleNamespace(device="cpu")])

        def eval(self) -> None:
            self.eval_called = True

        def generate(self, **kwargs: object) -> _FakeTensor:
            input_ids = kwargs["input_ids"]
            assert isinstance(input_ids, _FakeTensor)
            out = np.concatenate([input_ids._data, np.array([[101, 102]], dtype=np.int64)], axis=1)
            return _FakeTensor(out)

    class _FakeTokenizer:
        def __call__(self, _prompt: str, return_tensors: str, add_special_tokens: bool) -> dict[str, _FakeTensor]:
            assert return_tensors == "pt"
            assert add_special_tokens is False
            return {"input_ids": _FakeTensor(np.array([[1, 2, 3]], dtype=np.int64))}

        def decode(self, _ids: object, skip_special_tokens: bool) -> str:
            assert skip_special_tokens is True
            return "+GENE_1199 -GENE_0001"

    captured_from_pretrained: dict[str, object] = {}

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: object) -> _FakeModel:
            captured_from_pretrained["model_id"] = model_id
            captured_from_pretrained["kwargs"] = kwargs
            return _FakeModel()

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(_model_id: str) -> _FakeTokenizer:
            return _FakeTokenizer()

    class _FakeBNBConfig:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    fake_transformers = SimpleNamespace(
        AutoModelForCausalLM=_FakeAutoModel,
        AutoTokenizer=_FakeAutoTokenizer,
        BitsAndBytesConfig=_FakeBNBConfig,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "bitsandbytes", SimpleNamespace())

    for qmode in ("none", "4bit", "8bit"):
        q_backend = HuggingFaceCellGemmaBackend(
            config=CellGemmaInferenceConfig(quantization=qmode),
            lazy_load=True,
        )
        q_kwargs = q_backend.build_quantization_kwargs()
        assert q_kwargs["torch_dtype"] == "torch.bfloat16"
        if qmode == "4bit":
            assert q_kwargs["quantization_config"].kwargs["bnb_4bit_compute_dtype"] == "torch.bfloat16"

    pred = hf_backend.predict(crispr_query, seed=5)
    assert captured_from_pretrained["model_id"] == "google/cellgemma-e4b"
    assert [r.gene for r in pred.ranked_residuals] == ["GENE_1199", "GENE_0001"]
    assert pred.metadata["backend"] == "huggingface"


def test_decoder_numeric_token_filtering_case_insensitive_and_safetensors_validation() -> None:
    from cellgym.backends import DecoderBundle, OfficialExpressionDecoder

    # 1. Bare signed numbers must never be parsed as gene symbols
    raw = "+1 -0.5 +2.3e-4 -100 +gpnmb -hla-a +Myc"
    parsed = parse_cellgemma_output(raw)
    assert [(r.gene, r.direction) for r in parsed] == [
        ("gpnmb", 1),
        ("hla-a", -1),
        ("Myc", 1),
    ]

    # 2. Case-insensitive gene resolution across RankDecay and QuantileCalibrated decoders
    genes = ("GPNMB", "HLA-A", "MYC", "TP53")
    mean_shift = np.zeros(len(genes), dtype=np.float32)
    for dec_name in ("rank_decay", "quantile_calibrated"):
        dec = DecoderRegistry.create(dec_name)
        decoded = dec.decode(parsed, mean_shift, genes)
        assert decoded.unmapped_genes == ()
        assert decoded.lfc_vector[0] > 0.0
        assert decoded.lfc_vector[1] < 0.0
        assert decoded.lfc_vector[2] > 0.0

    # 3. Unexpected safetensors keys emit UserWarning and use deterministic scaling (no RMS heuristic)
    bundle_a = DecoderBundle(
        dataset_name="synthetic_unexpected",
        config={"residual_scale": 2.0, "rank_decay": 0.05, "max_abs_residual": 5.0},
        mean_delta_global={},
        weights={"unexpected_blob": np.array([10.0, 10.0], dtype=np.float32)},
    )
    bundle_b = DecoderBundle(
        dataset_name="synthetic_unexpected",
        config={"residual_scale": 2.0, "rank_decay": 0.05, "max_abs_residual": 5.0},
        mean_delta_global={},
        weights={"unexpected_blob": np.array([0.01, 0.01], dtype=np.float32)},
    )
    with pytest.warns(UserWarning, match="do not contain any expected tensor keys"):
        dec_a = OfficialExpressionDecoder(bundle=bundle_a)
    with pytest.warns(UserWarning, match="do not contain any expected tensor keys"):
        dec_b = OfficialExpressionDecoder(bundle=bundle_b)

    res_a = dec_a.decode(parsed, mean_shift, genes)
    res_b = dec_b.decode(parsed, mean_shift, genes)
    assert np.allclose(res_a.residual_lfc, res_b.residual_lfc)
