"""CellGemma model backends, prompt builder, HF artifact store, and residual decoders."""

from __future__ import annotations

from cellgym.backends.base import (
    CellGemmaBackend,
    CellGemmaInferenceConfig,
    CellGemmaPrediction,
    PerturbationQuery,
)
from cellgym.backends.cellgemma_hf import HuggingFaceCellGemmaBackend
from cellgym.backends.decoder import (
    DecodedPerturbation,
    DecoderRegistry,
    ExpressionDecoder,
    OfficialExpressionDecoder,
    QuantileCalibratedDecoder,
    RankDecayExpressionDecoder,
    RankedResidual,
    parse_cellgemma_output,
)
from cellgym.backends.hf_artifacts import (
    CellGemmaArtifactStore,
    DecoderBundle,
    normalize_assay_modality,
)
from cellgym.backends.llamacpp_backend import (
    OFFICIAL_ADDED_GENE_TOKENS,
    RECOMMENDED_GGUF_REPO,
    LlamaCppCellGemmaBackend,
    LlamaCppConfig,
    strip_leading_bos,
)
from cellgym.backends.mock_backend import MockCellGemmaBackend
from cellgym.backends.prompt import (
    OFFICIAL_PROTEIN_CODING_GENE_COUNT,
    OFFICIAL_TOP_GENES_LIMIT,
    CellGemmaPromptBuilder,
    CellGemmaPromptSpec,
    PreprocessedPseudobulk,
    preprocess_pseudobulk_counts,
)
from cellgym.types import InterventionClass

__all__ = [
    "OFFICIAL_ADDED_GENE_TOKENS",
    "OFFICIAL_PROTEIN_CODING_GENE_COUNT",
    "OFFICIAL_TOP_GENES_LIMIT",
    "RECOMMENDED_GGUF_REPO",
    "CellGemmaArtifactStore",
    "CellGemmaBackend",
    "CellGemmaInferenceConfig",
    "CellGemmaPrediction",
    "CellGemmaPromptBuilder",
    "CellGemmaPromptSpec",
    "DecodedPerturbation",
    "DecoderBundle",
    "DecoderRegistry",
    "ExpressionDecoder",
    "HuggingFaceCellGemmaBackend",
    "InterventionClass",
    "LlamaCppCellGemmaBackend",
    "LlamaCppConfig",
    "MockCellGemmaBackend",
    "OfficialExpressionDecoder",
    "PerturbationQuery",
    "PreprocessedPseudobulk",
    "QuantileCalibratedDecoder",
    "RankDecayExpressionDecoder",
    "RankedResidual",
    "normalize_assay_modality",
    "parse_cellgemma_output",
    "preprocess_pseudobulk_counts",
    "strip_leading_bos",
]
