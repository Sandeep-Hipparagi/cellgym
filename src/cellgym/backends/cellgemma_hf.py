"""HuggingFace GPU inference backend for google/cellgemma-e4b with bitsandbytes quantization."""

from __future__ import annotations

import importlib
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


class HuggingFaceCellGemmaBackend(CellGemmaBackend):
    """Local GPU inference backend for ``google/cellgemma-e4b``.

    Supports CUDA execution with optional 4-bit / 8-bit ``bitsandbytes`` quantization
    for single-GPU workstations, strictly enforcing Gemma 4 non-conversational turn
    formatting and ``add_special_tokens=False``.
    """

    def __init__(
        self,
        config: CellGemmaInferenceConfig | None = None,
        decoder: ExpressionDecoder | None = None,
        prompt_builder: CellGemmaPromptBuilder | None = None,
        *,
        lazy_load: bool = True,
    ) -> None:
        self._config = config or CellGemmaInferenceConfig()
        self._decoder = decoder or RankDecayExpressionDecoder()
        self._prompt_builder = prompt_builder or CellGemmaPromptBuilder()
        self._model: Any = None
        self._tokenizer: Any = None
        if not lazy_load:
            self.load_model()

    @property
    def config(self) -> CellGemmaInferenceConfig:
        return self._config

    def build_quantization_kwargs(self) -> dict[str, Any]:
        """Construct HuggingFace/bitsandbytes loading parameters with bfloat16 dtype."""
        quant = self._config.quantization.lower()
        try:
            torch = importlib.import_module("torch")
            transformers = importlib.import_module("transformers")
            if quant in {"4bit", "8bit"}:
                importlib.import_module("bitsandbytes")
        except ImportError as exc:
            raise RuntimeError(
                "GPU quantized inference requires 'cellgym[gpu]' "
                "(torch, transformers, accelerate, bitsandbytes)."
            ) from exc

        kwargs: dict[str, Any] = {
            "device_map": self._config.device_map,
            "torch_dtype": torch.bfloat16,
        }
        if quant == "none":
            return kwargs

        if quant == "4bit":
            kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        elif quant == "8bit":
            kwargs["quantization_config"] = transformers.BitsAndBytesConfig(load_in_8bit=True)
        else:
            raise ValueError(f"Unsupported quantization mode: {self._config.quantization!r}")
        return kwargs

    def load_model(self) -> None:
        """Load google/cellgemma-e4b tokenizer and causal LM onto GPU/CPU."""
        if self._model is not None and self._tokenizer is not None:
            return
        try:
            transformers = importlib.import_module("transformers")
        except ImportError as exc:
            raise RuntimeError(
                "HuggingFaceCellGemmaBackend requires 'cellgym[gpu]' installed."
            ) from exc

        model_kwargs = self.build_quantization_kwargs()
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(self._config.model_id)
        self._model = transformers.AutoModelForCausalLM.from_pretrained(
            self._config.model_id,
            **model_kwargs,
        )
        self._model.eval()

    def build_generation_kwargs(
        self,
        *,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Return validated generation kwargs enforcing CellGemma sampling rules."""
        temp = self._config.temperature if temperature is None else float(temperature)
        return {
            "do_sample": bool(self._config.do_sample and temp > 0.0),
            "temperature": temp if temp > 0.0 else 1.0,
            "max_new_tokens": int(self._config.max_new_tokens),
        }

    def format_query(self, query: PerturbationQuery) -> tuple[str, np.ndarray[Any, np.dtype[np.float32]]]:
        """Construct the strict CellGemma turn prompt and mean-shift baseline."""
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
        return prompt, mean_shift

    def predict(
        self,
        query: PerturbationQuery,
        *,
        seed: int | None = None,
        temperature: float | None = None,
    ) -> CellGemmaPrediction:
        self.load_model()
        torch = importlib.import_module("torch")

        prompt, mean_shift = self.format_query(query)
        effective_seed = 0 if seed is None else int(seed)
        torch.manual_seed(effective_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(effective_seed)

        encoded = self._tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
        )
        device = next(self._model.parameters()).device
        encoded = {k: v.to(device) for k, v in encoded.items()}

        gen_kwargs = self.build_generation_kwargs(temperature=temperature)
        with torch.no_grad():
            output_ids = self._model.generate(**encoded, **gen_kwargs)

        prompt_len = int(encoded["input_ids"].shape[1])
        generated_ids = output_ids[0][prompt_len:]
        raw_text = str(self._tokenizer.decode(generated_ids, skip_special_tokens=True))

        ranked = parse_cellgemma_output(raw_text)
        decoded = self._decoder.decode(
            ranked,
            mean_shift,
            query.gene_names,
            baseline_expression=query.baseline_expression,
        )
        return CellGemmaPrediction(
            prompt=prompt,
            raw_text=raw_text,
            ranked_residuals=tuple(ranked),
            decoded=decoded,
            rollout_seed=effective_seed,
            temperature=float(gen_kwargs["temperature"]),
            metadata={
                "backend": "huggingface",
                "model_id": self._config.model_id,
                "quantization": self._config.quantization,
            },
        )
