"""Modular output parsing and ExpressionDecoder implementations for CellGemma."""

from __future__ import annotations

import math
import re
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray

from cellgym.backends.hf_artifacts import CellGemmaArtifactStore, DecoderBundle

RESIDUAL_TOKEN_RE = re.compile(r"(?:^|[\s,;])([+-])([A-Za-z][A-Za-z0-9_.\-]*)")


def _norm_ppf(p: float) -> float:
    """Acklam rational approximation to the standard normal inverse CDF (no SciPy required)."""
    if p <= 0.0 or p >= 1.0:
        raise ValueError(f"Probability must be in (0, 1), got {p}.")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        ) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


@dataclass(frozen=True, slots=True)
class RankedResidual:
    """Single ranked residual DEG token produced by CellGemma."""

    gene: str
    direction: Literal[1, -1]
    rank: int


@dataclass(frozen=True, slots=True)
class DecodedPerturbation:
    """Continuous expression and Log-Fold Change vectors decoded from CellGemma residuals."""

    lfc_vector: NDArray[np.float32]
    residual_lfc: NDArray[np.float32]
    mean_shift_baseline: NDArray[np.float32]
    predicted_expression: NDArray[np.float32]
    ranked_residuals: tuple[RankedResidual, ...]
    unmapped_genes: tuple[str, ...]


def parse_cellgemma_output(raw_text: str) -> list[RankedResidual]:
    """Parse CellGemma's ranked ``+GENE`` / ``-GENE`` residual output.

    Preserves first-seen rank order and deduplicates repeated symbols while
    ignoring numbering prefixes or trailing punctuation.
    """
    residuals: list[RankedResidual] = []
    seen_genes: set[str] = set()

    for line in raw_text.splitlines():
        cleaned = re.sub(r"^\s*\d+[.)]\s*", "", line.strip())
        if not cleaned:
            continue
        for match in RESIDUAL_TOKEN_RE.finditer(f" {cleaned}"):
            sign_char, raw_gene = match.group(1), match.group(2)
            gene = raw_gene.rstrip(".,;:)")
            if not gene or gene in seen_genes:
                continue
            direction: Literal[1, -1] = 1 if sign_char == "+" else -1
            residuals.append(RankedResidual(gene=gene, direction=direction, rank=len(residuals)))
            seen_genes.add(gene)

    return residuals


class ExpressionDecoder(ABC):
    """Abstract decoder converting ranked residual DEGs into continuous LFC and expression."""

    @abstractmethod
    def decode(
        self,
        ranked_residuals: Sequence[RankedResidual],
        mean_shift_baseline: NDArray[np.float32],
        gene_names: Sequence[str],
        *,
        baseline_expression: NDArray[np.float32] | None = None,
        max_expression: float = 16.0,
    ) -> DecodedPerturbation:
        """Decode ranked residuals relative to the mean-shift baseline."""


class DecoderRegistry:
    """Registry for pluggable ExpressionDecoder implementations."""

    _registry: ClassVar[dict[str, type[ExpressionDecoder]]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[type[ExpressionDecoder]], type[ExpressionDecoder]]:
        def decorator(decoder_cls: type[ExpressionDecoder]) -> type[ExpressionDecoder]:
            cls._registry[name] = decoder_cls
            return decoder_cls

        return decorator

    @classmethod
    def create(cls, name: str, **kwargs: Any) -> ExpressionDecoder:
        if name not in cls._registry:
            available = ", ".join(sorted(cls._registry))
            raise KeyError(f"Unknown ExpressionDecoder {name!r}. Available: {available}")
        return cls._registry[name](**kwargs)

    @classmethod
    def available(cls) -> tuple[str, ...]:
        return tuple(sorted(cls._registry))


@DecoderRegistry.register("rank_decay")
class RankDecayExpressionDecoder(ExpressionDecoder):
    """Maps ranked ``+GENE`` / ``-GENE`` residuals using exponential rank decay.

    Residual LFC magnitude for rank $r$ is:
    ``amplitude * exp(-decay_rate * r)`` signed by ``+1`` or ``-1``.
    """

    def __init__(self, amplitude: float = 3.2, decay_rate: float = 0.035) -> None:
        if amplitude <= 0.0:
            raise ValueError("amplitude must be positive.")
        if decay_rate < 0.0:
            raise ValueError("decay_rate must be non-negative.")
        self.amplitude = amplitude
        self.decay_rate = decay_rate

    def decode(
        self,
        ranked_residuals: Sequence[RankedResidual],
        mean_shift_baseline: NDArray[np.float32],
        gene_names: Sequence[str],
        *,
        baseline_expression: NDArray[np.float32] | None = None,
        max_expression: float = 16.0,
    ) -> DecodedPerturbation:
        n_genes = len(gene_names)
        baseline_arr = np.asarray(mean_shift_baseline, dtype=np.float32)
        if baseline_arr.shape != (n_genes,):
            raise ValueError(
                f"mean_shift_baseline shape {baseline_arr.shape} != ({n_genes},)."
            )

        gene_to_idx = {name.upper(): i for i, name in enumerate(gene_names)}
        residual_lfc = np.zeros(n_genes, dtype=np.float32)
        unmapped: list[str] = []

        for item in ranked_residuals:
            idx = gene_to_idx.get(item.gene.upper())
            if idx is None:
                unmapped.append(item.gene)
                continue
            magnitude = self.amplitude * math.exp(-self.decay_rate * item.rank)
            residual_lfc[idx] = np.float32(item.direction * magnitude)

        lfc_vector = (baseline_arr + residual_lfc).astype(np.float32)
        if baseline_expression is not None:
            base_expr = np.asarray(baseline_expression, dtype=np.float32)
            predicted = np.clip(base_expr + lfc_vector, 0.0, max_expression).astype(np.float32)
        else:
            predicted = np.clip(lfc_vector, 0.0, max_expression).astype(np.float32)

        return DecodedPerturbation(
            lfc_vector=lfc_vector,
            residual_lfc=residual_lfc,
            mean_shift_baseline=baseline_arr,
            predicted_expression=predicted,
            ranked_residuals=tuple(ranked_residuals),
            unmapped_genes=tuple(unmapped),
        )


@DecoderRegistry.register("quantile_calibrated")
class QuantileCalibratedDecoder(ExpressionDecoder):
    """Maps ranked residuals onto a calibrated tail-quantile LFC distribution."""

    def __init__(self, effect_scale: float = 1.15, max_abs_residual: float = 3.5) -> None:
        if effect_scale <= 0.0:
            raise ValueError("effect_scale must be positive.")
        if max_abs_residual <= 0.0:
            raise ValueError("max_abs_residual must be positive.")
        self.effect_scale = effect_scale
        self.max_abs_residual = max_abs_residual

    def decode(
        self,
        ranked_residuals: Sequence[RankedResidual],
        mean_shift_baseline: NDArray[np.float32],
        gene_names: Sequence[str],
        *,
        baseline_expression: NDArray[np.float32] | None = None,
        max_expression: float = 16.0,
    ) -> DecodedPerturbation:
        n_genes = len(gene_names)
        baseline_arr = np.asarray(mean_shift_baseline, dtype=np.float32)
        if baseline_arr.shape != (n_genes,):
            raise ValueError(
                f"mean_shift_baseline shape {baseline_arr.shape} != ({n_genes},)."
            )

        gene_to_idx = {name.upper(): i for i, name in enumerate(gene_names)}
        residual_lfc = np.zeros(n_genes, dtype=np.float32)
        unmapped: list[str] = []
        total_ranked = max(len(ranked_residuals), 1)

        for item in ranked_residuals:
            idx = gene_to_idx.get(item.gene.upper())
            if idx is None:
                unmapped.append(item.gene)
                continue
            quantile = 0.5 + 0.495 * (1.0 - item.rank / (total_ranked + 1.0))
            z_val = _norm_ppf(quantile) * self.effect_scale
            bounded = min(z_val, self.max_abs_residual)
            residual_lfc[idx] = np.float32(item.direction * bounded)

        lfc_vector = (baseline_arr + residual_lfc).astype(np.float32)
        if baseline_expression is not None:
            base_expr = np.asarray(baseline_expression, dtype=np.float32)
            predicted = np.clip(base_expr + lfc_vector, 0.0, max_expression).astype(np.float32)
        else:
            predicted = np.clip(lfc_vector, 0.0, max_expression).astype(np.float32)

        return DecodedPerturbation(
            lfc_vector=lfc_vector,
            residual_lfc=residual_lfc,
            mean_shift_baseline=baseline_arr,
            predicted_expression=predicted,
            ranked_residuals=tuple(ranked_residuals),
            unmapped_genes=tuple(unmapped),
        )


@DecoderRegistry.register("official_hf")
class OfficialExpressionDecoder(ExpressionDecoder):
    """Decoder backed by official ``google/cellgemma-e4b`` HF ``model.safetensors`` bundles."""

    def __init__(
        self,
        bundle: DecoderBundle | None = None,
        *,
        dataset_name: str = "tahoe",
        artifact_store: CellGemmaArtifactStore | None = None,
        assay_context: str | None = None,
    ) -> None:
        if bundle is None:
            store = artifact_store or CellGemmaArtifactStore()
            bundle = store.load_decoder_bundle(dataset_name, assay_context=assay_context)
        elif assay_context is not None:
            CellGemmaArtifactStore.validate_assay_compatibility(bundle, assay_context)

        self.bundle = bundle
        self.dataset_name = bundle.dataset_name
        self.config = bundle.config
        self.weights = bundle.weights
        self._base_scale = float(self.config.get("residual_scale", self.config.get("scale", 2.8)))
        self._decay = float(self.config.get("rank_decay", 0.03))
        self._max_abs = float(self.config.get("max_abs_residual", 5.0))
        self._validate_weight_keys()

    _SCALE_KEYS: ClassVar[tuple[str, ...]] = ("gene_scale", "decoder.scale", "scale")
    _PROJ_WEIGHT_KEYS: ClassVar[tuple[str, ...]] = (
        "decoder.weight",
        "proj.weight",
        "linear.weight",
        "weight",
    )
    _PROJ_BIAS_KEYS: ClassVar[tuple[str, ...]] = (
        "decoder.bias",
        "proj.bias",
        "linear.bias",
        "bias",
    )

    def _validate_weight_keys(self) -> None:
        if not self.weights:
            warnings.warn(
                f"OfficialExpressionDecoder bundle {self.dataset_name!r} has empty weights; "
                "using unprojected rank-decay scaling.",
                UserWarning,
                stacklevel=3,
            )
            return
        expected = set(self._SCALE_KEYS) | set(self._PROJ_WEIGHT_KEYS)
        if not (expected & set(self.weights.keys())):
            warnings.warn(
                f"OfficialExpressionDecoder bundle {self.dataset_name!r} weights "
                f"{sorted(self.weights.keys())} do not contain any expected tensor keys "
                f"{sorted(expected)}; falling back to unprojected rank-decay scaling.",
                UserWarning,
                stacklevel=3,
            )

    @classmethod
    def from_pretrained(
        cls,
        dataset_name: str = "tahoe",
        *,
        repo_id: str = "google/cellgemma-e4b",
        cache_dir: str | None = None,
        local_files_only: bool = False,
        assay_context: str | None = None,
    ) -> OfficialExpressionDecoder:
        """Load an official CellGemma decoder bundle from Hugging Face or local cache."""
        store = CellGemmaArtifactStore(
            repo_id=repo_id,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        bundle = store.load_decoder_bundle(dataset_name, assay_context=assay_context)
        return cls(bundle=bundle, assay_context=None)

    def mean_delta_vector(self, gene_names: Sequence[str]) -> NDArray[np.float32]:
        """Return ``mean_delta_global`` aligned to ``gene_names``."""
        return self.bundle.mean_delta_vector(list(gene_names))

    def _compute_rank_magnitudes(
        self,
        n_residuals: int,
        gene_indices: list[int | None],
        directions: list[int],
        n_genes: int,
    ) -> NDArray[np.float32]:
        """Apply loaded safetensors weights to project ranked residuals into continuous LFC."""
        raw_scores = np.zeros(n_genes, dtype=np.float32)
        for rank, (g_idx, direction) in enumerate(zip(gene_indices, directions, strict=True)):
            if g_idx is None:
                continue
            raw_scores[g_idx] = np.float32(direction * math.exp(-self._decay * rank))

        # Apply diagonal / linear / MLP projection weights when present in model.safetensors
        weight = self._find_tensor(self._SCALE_KEYS)
        if weight is not None:
            if weight.ndim == 1 and weight.shape[0] == n_genes:
                projected = raw_scores * weight * np.float32(self._base_scale)
                return np.asarray(
                    np.clip(projected, -self._max_abs, self._max_abs), dtype=np.float32
                )
            warnings.warn(
                f"Scale tensor shape {weight.shape} does not match expected ({n_genes},); "
                "falling back to unprojected rank-decay scaling.",
                UserWarning,
                stacklevel=3,
            )

        proj_w = self._find_tensor(self._PROJ_WEIGHT_KEYS)
        proj_b = self._find_tensor(self._PROJ_BIAS_KEYS)
        if proj_w is not None:
            if proj_w.ndim == 2 and proj_w.shape == (n_genes, n_genes):
                projected = raw_scores @ proj_w.T
                if proj_b is not None and proj_b.shape == (n_genes,):
                    projected = projected + proj_b
                # Preserve zero residual for unranked background when bias is zero
                return np.asarray(
                    np.clip(projected, -self._max_abs, self._max_abs), dtype=np.float32
                )
            if proj_w.ndim == 2 and proj_w.shape[0] == n_genes and proj_w.shape[1] >= 1:
                rank_basis = np.zeros(proj_w.shape[1], dtype=np.float32)
                for rank, (g_idx, direction) in enumerate(
                    zip(gene_indices, directions, strict=True)
                ):
                    if g_idx is not None and rank < proj_w.shape[1]:
                        rank_basis[rank] = np.float32(direction * math.exp(-self._decay * rank))
                if np.any(rank_basis != 0.0):
                    projected = proj_w @ rank_basis
                    if proj_b is not None and proj_b.shape == (n_genes,):
                        projected = projected + proj_b
                    return np.asarray(
                        np.clip(projected, -self._max_abs, self._max_abs), dtype=np.float32
                    )
            else:
                warnings.warn(
                    f"Projection tensor shape {proj_w.shape} incompatible with n_genes={n_genes}; "
                    "falling back to unprojected rank-decay scaling.",
                    UserWarning,
                    stacklevel=3,
                )

        # Deterministic unprojected rank-decay scaling (never depends on arbitrary dict tensor order)
        scaled = raw_scores * np.float32(self._base_scale)
        return np.asarray(np.clip(scaled, -self._max_abs, self._max_abs), dtype=np.float32)

    def _find_tensor(self, candidates: tuple[str, ...]) -> NDArray[np.float32] | None:
        for key in candidates:
            if key in self.weights:
                return self.weights[key]
        return None

    def decode(
        self,
        ranked_residuals: Sequence[RankedResidual],
        mean_shift_baseline: NDArray[np.float32],
        gene_names: Sequence[str],
        *,
        baseline_expression: NDArray[np.float32] | None = None,
        max_expression: float = 16.0,
    ) -> DecodedPerturbation:
        n_genes = len(gene_names)
        baseline_arr = np.asarray(mean_shift_baseline, dtype=np.float32)
        if baseline_arr.shape != (n_genes,):
            raise ValueError(
                f"mean_shift_baseline shape {baseline_arr.shape} != ({n_genes},)."
            )

        # If caller passed zeros and bundle carries mean_delta_global, use the bundle prior
        if not np.any(baseline_arr != 0.0) and self.bundle.mean_delta_global:
            baseline_arr = self.mean_delta_vector(gene_names)

        gene_to_idx = {name.upper(): i for i, name in enumerate(gene_names)}
        gene_indices: list[int | None] = []
        directions: list[int] = []
        unmapped: list[str] = []

        for item in ranked_residuals:
            idx = gene_to_idx.get(item.gene.upper())
            gene_indices.append(idx)
            directions.append(int(item.direction))
            if idx is None:
                unmapped.append(item.gene)

        residual_lfc = self._compute_rank_magnitudes(
            len(ranked_residuals), gene_indices, directions, n_genes
        )
        lfc_vector = (baseline_arr + residual_lfc).astype(np.float32)
        if baseline_expression is not None:
            base_expr = np.asarray(baseline_expression, dtype=np.float32)
            predicted = np.clip(base_expr + lfc_vector, 0.0, max_expression).astype(np.float32)
        else:
            predicted = np.clip(lfc_vector, 0.0, max_expression).astype(np.float32)

        return DecodedPerturbation(
            lfc_vector=lfc_vector,
            residual_lfc=residual_lfc,
            mean_shift_baseline=baseline_arr,
            predicted_expression=predicted,
            ranked_residuals=tuple(ranked_residuals),
            unmapped_genes=tuple(unmapped),
        )
