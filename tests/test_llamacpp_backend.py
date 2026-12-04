"""Unit tests for Phase 2: LlamaCppCellGemmaBackend using httpx.MockTransport."""

from __future__ import annotations

import json

import httpx
import numpy as np
import pytest

from cellgym.backends import (
    InterventionClass,
    LlamaCppCellGemmaBackend,
    LlamaCppConfig,
    PerturbationQuery,
    strip_leading_bos,
)
from cellgym.biology.catalog import build_gene_universe


def test_strip_leading_bos_prevents_double_bos() -> None:
    raw = "<bos><|turn>user\nHello\n<|turn>model\n"
    assert strip_leading_bos(raw) == "<|turn>user\nHello\n<|turn>model\n"
    assert strip_leading_bos("<bos><bos><|turn>user\n") == "<|turn>user\n"


def test_llamacpp_payload_sampling_and_completion_parsing() -> None:
    captured_requests: list[tuple[str, dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [256100]})
        if request.url.path == "/completion":
            body = json.loads(request.content.decode("utf-8"))
            captured_requests.append((request.url.path, body))
            return httpx.Response(
                200,
                json={
                    "content": "+GPNMB +HLA-A -MYC +B2M",
                    "tokens_predicted": 4,
                },
            )
        return httpx.Response(404, text="Unexpected endpoint")

    transport = httpx.MockTransport(handler)
    client = httpx.Client(base_url="http://127.0.0.1:8080", transport=transport)

    backend = LlamaCppCellGemmaBackend(
        LlamaCppConfig(n_predict=1024, temperature=0.7, top_k=64, top_p=0.95, min_p=0.0),
        http_client=client,
    )
    assert backend.health_check() is True
    intact, token_ids = backend.verify_gene_tokenization(" GPNMB")
    assert intact is True
    assert token_ids == [256100]

    # Verify build_completion_payload strips leading <bos>
    payload_with_bos = backend.build_completion_payload(
        "<bos><|turn>user\nPreamble\nPerturbation: X\nSource: A\nMean Global prediction: B\nTarget:\n<|turn>model\n",
        seed=7,
    )
    assert not str(payload_with_bos["prompt"]).startswith("<bos>")

    genes = tuple(build_gene_universe(256))
    query = PerturbationQuery(
        intervention_class=InterventionClass.SMALL_MOLECULE,
        target_id_or_smiles="NVP-BHG712",
        dosage_normalized=0.6,
        dosage_display="1.00 uM",
        cell_context="B-CPAP",
        gene_names=genes,
        baseline_expression=np.full(256, 3.0, dtype=np.float32),
    )

    pred = backend.predict(query, seed=42)
    assert len(captured_requests) == 1
    endpoint, sent_payload = captured_requests[0]
    assert endpoint == "/completion"
    assert "/v1/chat/completions" not in endpoint
    assert not str(sent_payload["prompt"]).startswith("<bos>")
    assert str(sent_payload["prompt"]).startswith("<|turn>user\n")
    assert str(sent_payload["prompt"]).endswith("\n<|turn>model\n")
    assert sent_payload["temperature"] == pytest.approx(0.7)
    assert sent_payload["top_k"] == 64
    assert sent_payload["top_p"] == pytest.approx(0.95)
    assert sent_payload["min_p"] == pytest.approx(0.0)
    assert sent_payload["samplers"] == ["temperature", "top_k", "top_p"]
    assert sent_payload["n_predict"] == 1024
    assert sent_payload["seed"] == 42

    assert [r.gene for r in pred.ranked_residuals] == ["GPNMB", "HLA-A", "MYC", "B2M"]
    assert pred.decoded.lfc_vector[genes.index("GPNMB")] > 0.0
    assert pred.decoded.lfc_vector[genes.index("MYC")] < 0.0
    assert pred.metadata["backend"] == "llamacpp"


def test_llamacpp_non_200_error_handling() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(503, json={"status": "loading"})
        return httpx.Response(500, text="Internal llama-server error")

    client = httpx.Client(
        base_url="http://127.0.0.1:8080",
        transport=httpx.MockTransport(failing_handler),
    )
    backend = LlamaCppCellGemmaBackend(
        LlamaCppConfig(max_retries=1),
        http_client=client,
    )
    assert backend.health_check() is False

    genes = tuple(build_gene_universe(256))
    query = PerturbationQuery(
        intervention_class=InterventionClass.SMALL_MOLECULE,
        target_id_or_smiles="trametinib",
        dosage_normalized=0.5,
        dosage_display="5.00 uM",
        cell_context="B-CPAP",
        gene_names=genes,
        baseline_expression=np.full(256, 3.0, dtype=np.float32),
    )
    with pytest.raises(RuntimeError, match="HTTP 500"):
        backend.predict(query)
