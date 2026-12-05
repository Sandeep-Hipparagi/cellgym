"""llama.cpp GGUF HTTP inference backend for gene-token-preserving CellGemma GGUFs.

Compatible with GGUF conversions such as ``Sandeep4235/cellgemma-e4b-GGUF``
(https://huggingface.co/Sandeep4235/cellgemma-e4b-GGUF, ``:Q8_0``, ``:Q6_K``, ``:BF16``)
where the 20,256 added gene-symbol tokens are marked ``USER_DEFINED`` so gene symbols
are not fragmented into subwords.

Recommended server launch command::

    llama-server -hf Sandeep4235/cellgemma-e4b-GGUF:Q8_0 -ngl 99 -c 8192
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from cellgym.backends.base import (
    CellGemmaBackend,
    CellGemmaInferenceConfig,
    CellGemmaPrediction,
    PerturbationQuery,
)
from cellgym.backends.decoder import (
    ExpressionDecoder,
    RankDecayExpressionDecoder,
    parse_cellgemma_output,
)
from cellgym.backends.prompt import CellGemmaPromptBuilder

RECOMMENDED_GGUF_REPO = "Sandeep4235/cellgemma-e4b-GGUF"
OFFICIAL_ADDED_GENE_TOKENS = 20256
SUPPORTED_GGUF_QUANTIZATIONS: tuple[str, ...] = ("Q8_0", "Q6_K", "BF16")
DEFAULT_SAMPLERS: tuple[str, ...] = ("temperature", "top_k", "top_p")
_LEADING_BOS_TOKENS: tuple[str, ...] = ("<bos>", "<s>")


@dataclass(frozen=True, slots=True)
class LlamaCppConfig:
    """Configuration for llama-server raw ``/completion`` inference."""

    base_url: str = "http://127.0.0.1:8080"
    n_predict: int = 1024
    temperature: float = 0.7
    top_k: int = 64
    top_p: float = 0.95
    min_p: float = 0.0
    samplers: tuple[str, ...] = DEFAULT_SAMPLERS
    timeout_seconds: float = 120.0
    max_retries: int = 2
    model_repo: str = RECOMMENDED_GGUF_REPO
    api_key: str | None = None

    def __post_init__(self) -> None:
        if not (1 <= self.n_predict <= 8192):
            raise ValueError(f"n_predict must be in [1, 8192], got {self.n_predict}.")
        if self.temperature < 0.0:
            raise ValueError("temperature must be non-negative.")
        if self.top_k < 0:
            raise ValueError("top_k must be non-negative.")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0, 1].")
        if self.min_p < 0.0 or self.min_p > 1.0:
            raise ValueError("min_p must be in [0, 1].")
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative.")


def strip_leading_bos(prompt: str) -> str:
    """Strip any leading ``<bos>`` token because ``llama.cpp`` prepends BOS automatically."""
    cleaned = prompt
    stripped = True
    while stripped:
        stripped = False
        for bos in _LEADING_BOS_TOKENS:
            if cleaned.startswith(bos):
                cleaned = cleaned[len(bos) :]
                stripped = True
    return cleaned


class LlamaCppCellGemmaBackend(CellGemmaBackend):
    """CellGemma backend talking to ``llama-server``'s raw ``/completion`` endpoint.

    Never uses ``/v1/chat/completions`` and always strips leading ``<bos>`` to
    prevent double-BOS degradation while preserving ``USER_DEFINED`` gene tokens.
    """

    def __init__(
        self,
        llamacpp_config: LlamaCppConfig | None = None,
        *,
        inference_config: CellGemmaInferenceConfig | None = None,
        decoder: ExpressionDecoder | None = None,
        prompt_builder: CellGemmaPromptBuilder | None = None,
        http_client: Any | None = None,
    ) -> None:
        self.llamacpp_config = llamacpp_config or LlamaCppConfig()
        self._inference_config = inference_config or CellGemmaInferenceConfig(
            model_id=self.llamacpp_config.model_repo,
            temperature=self.llamacpp_config.temperature,
            max_new_tokens=self.llamacpp_config.n_predict,
        )
        self._decoder = decoder or RankDecayExpressionDecoder()
        self._prompt_builder = prompt_builder or CellGemmaPromptBuilder()
        self._http_client = http_client
        self._owns_client = http_client is None

    @property
    def config(self) -> CellGemmaInferenceConfig:
        return self._inference_config

    def _get_client(self) -> Any:
        if self._http_client is not None:
            return self._http_client
        try:
            httpx = importlib.import_module("httpx")
        except ImportError as exc:
            raise RuntimeError(
                "LlamaCppCellGemmaBackend requires 'cellgym[gguf]' (httpx>=0.27)."
            ) from exc
        headers: dict[str, str] = {}
        if self.llamacpp_config.api_key:
            headers["Authorization"] = f"Bearer {self.llamacpp_config.api_key}"
        self._http_client = httpx.Client(
            base_url=self.llamacpp_config.base_url.rstrip("/"),
            timeout=self.llamacpp_config.timeout_seconds,
            headers=headers or None,
        )
        self._owns_client = True
        return self._http_client

    def close(self) -> None:
        """Close the underlying HTTP client if owned by this backend."""
        if self._http_client is not None and self._owns_client:
            close_fn = getattr(self._http_client, "close", None)
            if callable(close_fn):
                close_fn()
            self._http_client = None

    def __enter__(self) -> LlamaCppCellGemmaBackend:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def health_check(self) -> bool:
        """Verify ``llama-server`` is reachable and ready."""
        client = self._get_client()
        try:
            resp = client.get("/health")
            if resp.status_code != 200:
                return False
            data = resp.json() if resp.content else {}
            if isinstance(data, dict) and "status" in data:
                return str(data["status"]).lower() in {"ok", "healthy", "ready"}
            return True
        except Exception:
            return False

    def verify_gene_tokenization(self, content: str = " GPNMB") -> tuple[bool, list[int]]:
        """Query ``/tokenize`` to verify gene symbols remain single USER_DEFINED tokens."""
        client = self._get_client()
        resp = client.post("/tokenize", json={"content": content})
        if resp.status_code != 200:
            raise RuntimeError(
                f"llama-server /tokenize returned HTTP {resp.status_code}: {resp.text[:200]}"
            )
        data = resp.json()
        raw_tokens = data.get("tokens", []) if isinstance(data, dict) else []
        token_ids = [int(t["id"] if isinstance(t, dict) else t) for t in raw_tokens]
        # Expect a single gene token (excluding optional BOS token id 1/2 if prepended)
        is_single_token = len(token_ids) == 1 or (len(token_ids) == 2 and token_ids[0] in {1, 2})
        return is_single_token, token_ids

    def build_completion_payload(
        self,
        prompt: str,
        *,
        seed: int | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Build the exact ``/completion`` JSON payload with stripped BOS and sampler order."""
        raw_prompt = strip_leading_bos(prompt)
        self._prompt_builder.validate_formatted_prompt(raw_prompt)
        eff_temp = (
            self.llamacpp_config.temperature if temperature is None else float(temperature)
        )
        payload: dict[str, Any] = {
            "prompt": raw_prompt,
            "temperature": eff_temp,
            "top_k": self.llamacpp_config.top_k,
            "top_p": self.llamacpp_config.top_p,
            "min_p": self.llamacpp_config.min_p,
            "samplers": list(self.llamacpp_config.samplers),
            "n_predict": self.llamacpp_config.n_predict,
            "stop": ["<|turn>", "<end_of_turn>"],
        }
        if seed is not None:
            payload["seed"] = int(seed)
        return payload

    def _post_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        client = self._get_client()
        last_error: Exception | None = None
        attempts = self.llamacpp_config.max_retries + 1

        for _ in range(attempts):
            try:
                response = client.post("/completion", json=payload)
                if response.status_code == 200:
                    data = response.json()
                    if not isinstance(data, dict):
                        raise RuntimeError(
                            f"Expected JSON object from /completion, got {type(data).__name__}."
                        )
                    return data
                last_error = RuntimeError(
                    f"llama-server /completion returned HTTP {response.status_code}: "
                    f"{response.text[:300]}"
                )
            except Exception as exc:
                last_error = exc

        raise RuntimeError(
            f"llama-server /completion request failed after {attempts} attempt(s): {last_error}"
        ) from last_error

    def predict(
        self,
        query: PerturbationQuery,
        *,
        seed: int | None = None,
        temperature: float | None = None,
    ) -> CellGemmaPrediction:
        mean_shift = (
            np.asarray(query.mean_shift_baseline, dtype=np.float32)
            if query.mean_shift_baseline is not None
            else np.zeros(len(query.gene_names), dtype=np.float32)
        )
        source_genes = query.source_genes or self._prompt_builder.rank_positive_genes(
            query.baseline_expression, query.gene_names, top_k=1000
        )
        mean_global_genes = query.mean_global_genes or self._prompt_builder.compute_mean_global_genes(
            query.baseline_expression, mean_shift, query.gene_names, top_k=1000
        )
        prompt = self._prompt_builder.build_prompt(
            intervention_class=query.intervention_class,
            target_id_or_smiles=query.target_id_or_smiles,
            dosage_display=query.dosage_display,
            cell_context=query.cell_context,
            source_genes=source_genes,
            mean_global_genes=mean_global_genes,
            combinatorial_targets=query.combinatorial_targets,
        )

        effective_seed = 0 if seed is None else int(seed)
        payload = self.build_completion_payload(
            prompt,
            seed=effective_seed,
            temperature=temperature,
        )
        result = self._post_completion(payload)
        raw_text = str(result.get("content", ""))

        ranked = parse_cellgemma_output(raw_text)
        decoded = self._decoder.decode(
            ranked,
            mean_shift,
            query.gene_names,
            baseline_expression=query.baseline_expression,
        )

        return CellGemmaPrediction(
            prompt=str(payload["prompt"]),
            raw_text=raw_text,
            ranked_residuals=tuple(ranked),
            decoded=decoded,
            rollout_seed=effective_seed,
            temperature=float(payload["temperature"]),
            metadata={
                "backend": "llamacpp",
                "base_url": self.llamacpp_config.base_url,
                "model_repo": self.llamacpp_config.model_repo,
                "n_predict": self.llamacpp_config.n_predict,
                "tokens_predicted": result.get("tokens_predicted"),
            },
        )
