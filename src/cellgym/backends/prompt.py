"""Strict prompt formatting, pseudobulk preprocessing, and KG injection for google/cellgemma-e4b."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cellgym.types import InterventionClass

TURN_USER_PREFIX = "<|turn>user\n"
TURN_MODEL_SUFFIX = "\n<|turn>model\n"
OFFICIAL_PROTEIN_CODING_GENE_COUNT = 19881
OFFICIAL_TOP_GENES_LIMIT = 1000
FORBIDDEN_TOKENS: tuple[str, ...] = (
    "<|think|>",
    "</|think|>",
    "<|turn>system",
    "<|system|>",
    "System:",
)

_CYTOKINE_SYMBOL_ALIASES: dict[str, tuple[str, ...]] = {
    "IFNG": ("IFNG", "IFN-\u03b3", "IFN-gamma"),
    "TNF": ("TNF", "TNF-\u03b1", "TNF-alpha"),
    "TGFB1": ("TGFB1", "TGF-\u03b21", "TGF-beta1"),
    "IL6": ("IL6", "IL-6"),
    "IL2": ("IL2", "IL-2"),
    "IL10": ("IL10", "IL-10"),
}


@dataclass(frozen=True, slots=True)
class PreprocessedPseudobulk:
    """Library-size normalized log1p pseudobulk profile over protein-coding genes."""

    expression: NDArray[np.float32]
    gene_symbols: tuple[str, ...]

    def as_dict(self) -> dict[str, float]:
        """Return mapping from uppercase HGNC symbol to normalized log1p expression."""
        return {
            gene: float(val)
            for gene, val in zip(self.gene_symbols, self.expression, strict=True)
        }


def preprocess_pseudobulk_counts(
    counts: Mapping[str, float | int] | NDArray[np.floating[Any]] | Sequence[float],
    protein_coding_genes: Sequence[str],
    *,
    input_genes: Sequence[str] | None = None,
    target_sum: float = 1e4,
) -> PreprocessedPseudobulk:
    """Preprocess raw counts to match CellGemma's pseudobulk specification.

    Steps:
    1. Subset to the target ``protein_coding_genes`` panel (19,881 standard genes).
    2. Normalize library size to ``target_sum`` (default 10,000 CPM/CP10K).
    3. Apply ``log1p``.
    4. Uppercase all HGNC gene symbols.
    """
    if target_sum <= 0.0:
        raise ValueError("target_sum must be positive.")

    upper_panel = tuple(str(g).strip().upper() for g in protein_coding_genes)
    if not upper_panel:
        raise ValueError("protein_coding_genes must be non-empty.")

    if isinstance(counts, Mapping):
        upper_counts: dict[str, float] = {}
        for k, v in counts.items():
            upper_counts[str(k).strip().upper()] = max(0.0, float(v))
        subset = np.array([upper_counts.get(g, 0.0) for g in upper_panel], dtype=np.float64)
    else:
        arr = np.asarray(counts, dtype=np.float64)
        if arr.ndim == 2:
            arr = np.sum(arr, axis=0)
        elif arr.ndim != 1:
            raise ValueError(f"Expected 1D or 2D counts array, got shape {arr.shape}.")

        if input_genes is not None:
            if len(input_genes) != arr.shape[0]:
                raise ValueError(
                    f"input_genes length ({len(input_genes)}) != counts length ({arr.shape[0]})."
                )
            lookup = {
                str(g).strip().upper(): max(0.0, float(val))
                for g, val in zip(input_genes, arr, strict=True)
            }
            subset = np.array([lookup.get(g, 0.0) for g in upper_panel], dtype=np.float64)
        else:
            if arr.shape[0] != len(upper_panel):
                raise ValueError(
                    f"1D counts length ({arr.shape[0]}) must match protein_coding_genes "
                    f"({len(upper_panel)}) when input_genes is omitted."
                )
            subset = np.maximum(arr, 0.0)

    total = float(np.sum(subset))
    normalized = (subset / total) * float(target_sum) if total > 0.0 else subset
    logged = np.log1p(normalized).astype(np.float32)
    return PreprocessedPseudobulk(expression=logged, gene_symbols=upper_panel)


@dataclass(frozen=True, slots=True)
class CellGemmaPromptSpec:
    """Validated components of a CellGemma prompt in strict section order."""

    preamble: str
    perturbation_description: str
    source_genes: tuple[str, ...]
    mean_global_genes: tuple[str, ...]

    def render_body(self) -> str:
        """Render the prompt body preserving exact CellGemma section ordering."""
        source_block = " ".join(self.source_genes)
        mean_global_block = " ".join(self.mean_global_genes)
        sections = (
            self.preamble.strip(),
            self.perturbation_description.strip(),
            f"Source: {source_block}",
            f"Mean Global prediction: {mean_global_block}",
            "Target:",
        )
        return "\n".join(sections)


class CellGemmaPromptBuilder:
    """Constructs non-conversational Gemma 4 turn prompts for CellGemma.

    Enforces:
    - No system prompts or chat history
    - No ``<|think|>`` reasoning tokens
    - Exact section order: ``preamble`` -> perturbation description -> ``Source:`` ->
      ``Mean Global prediction:`` -> ``Target:``
    - Exact turn wrapper: ``<|turn>user\\n{prompt}\\n<|turn>model\\n``
    - Top 1,000 genes strictly > 0 ranked highest to lowest for ``Source:`` and
      ``Mean Global prediction:``
    - Automatic ``kg_sentences.json`` injection for CRISPR knockdowns and cytokines
    """

    DEFAULT_PREAMBLE = (
        "Predict ranked residual differentially expressed genes (+GENE / -GENE) "
        "relative to the mean global shift for the following biological perturbation."
    )

    def __init__(
        self,
        *,
        kg_sentences: Mapping[str, str] | None = None,
        top_k_genes: int = OFFICIAL_TOP_GENES_LIMIT,
    ) -> None:
        self.kg_sentences: dict[str, str] = (
            {str(k).strip(): str(v).strip() for k, v in kg_sentences.items()}
            if kg_sentences is not None
            else {}
        )
        self.top_k_genes = int(top_k_genes)

    @staticmethod
    def rank_positive_genes(
        expression: Sequence[float] | NDArray[np.floating[Any]],
        gene_names: Sequence[str],
        *,
        top_k: int = OFFICIAL_TOP_GENES_LIMIT,
    ) -> tuple[str, ...]:
        """Return up to ``top_k`` genes with expression strictly > 0, ranked highest to lowest."""
        arr = np.asarray(expression, dtype=np.float32)
        if arr.shape != (len(gene_names),):
            raise ValueError(
                f"expression shape {arr.shape} does not match gene_names ({len(gene_names)},)."
            )
        pos_idx = np.flatnonzero(arr > 0.0)
        if pos_idx.size == 0:
            return ()
        ordered = pos_idx[np.argsort(arr[pos_idx], kind="stable")[::-1]]
        capped = ordered[: min(top_k, ordered.size)]
        return tuple(str(gene_names[int(i)]).strip().upper() for i in capped)

    @classmethod
    def compute_mean_global_genes(
        cls,
        control_expression: Sequence[float] | NDArray[np.floating[Any]],
        mean_delta_global: Sequence[float] | NDArray[np.floating[Any]] | Mapping[str, float],
        gene_names: Sequence[str],
        *,
        top_k: int = OFFICIAL_TOP_GENES_LIMIT,
    ) -> tuple[str, ...]:
        """Compute ``np.maximum(0.0, control_expr + mean_delta_global)`` and rank top >0 genes."""
        ctrl = np.asarray(control_expression, dtype=np.float32)
        if isinstance(mean_delta_global, Mapping):
            delta = np.array(
                [float(mean_delta_global.get(str(g).strip().upper(), 0.0)) for g in gene_names],
                dtype=np.float32,
            )
        else:
            delta = np.asarray(mean_delta_global, dtype=np.float32)
        shifted = np.maximum(np.float32(0.0), ctrl + delta)
        return cls.rank_positive_genes(shifted, gene_names, top_k=top_k)

    def _lookup_kg_sentence(self, target: str) -> str | None:
        clean = target.replace("CRISPR:", "").strip()
        upper = clean.upper()
        for candidate in (clean, upper):
            if candidate in self.kg_sentences:
                return self.kg_sentences[candidate]
        for alias in _CYTOKINE_SYMBOL_ALIASES.get(upper, ()):
            for variant in (alias, alias.upper()):
                if variant in self.kg_sentences:
                    return self.kg_sentences[variant]
        return None

    def _build_single_perturbation_block(
        self,
        intervention_class: InterventionClass,
        target_id_or_smiles: str,
        dosage_display: str,
        cell_context: str,
    ) -> str:
        if intervention_class == InterventionClass.SMALL_MOLECULE:
            return (
                f"Perturbation: Small molecule {target_id_or_smiles} at dose {dosage_display} "
                f"in cell context {cell_context}."
            )
        if intervention_class == InterventionClass.CYTOKINE:
            kg = self._lookup_kg_sentence(target_id_or_smiles)
            if kg is not None:
                return (
                    f"Perturbation: Cytokine stimulation at {dosage_display} "
                    f"in cell context {cell_context}.\n{kg}"
                )
            return (
                f"Perturbation: Cytokine stimulation {target_id_or_smiles} at {dosage_display} "
                f"in cell context {cell_context}."
            )
        if intervention_class == InterventionClass.CRISPR:
            clean_target = target_id_or_smiles.replace("CRISPR:", "").strip()
            kg = self._lookup_kg_sentence(clean_target)
            if kg is not None:
                return (
                    f"Gene knockdown: {clean_target} ({dosage_display}) "
                    f"in cell context {cell_context}.\n{kg}"
                )
            return (
                f"Gene knockdown: CRISPR knockout {clean_target} ({dosage_display}) "
                f"in cell context {cell_context}."
            )
        return (
            f"Perturbation: Patient tumor baseline profiling {target_id_or_smiles} "
            f"({dosage_display}) in cell context {cell_context}."
        )

    def build_perturbation_description(
        self,
        intervention_class: InterventionClass,
        target_id_or_smiles: str,
        dosage_display: str,
        cell_context: str,
        *,
        combinatorial_targets: Sequence[str] = (),
    ) -> str:
        """Format one or sequentially emitted combinatorial perturbation blocks."""
        if intervention_class == InterventionClass.CRISPR:
            parts = tuple(combinatorial_targets) or tuple(
                p.strip()
                for p in target_id_or_smiles.replace("CRISPR:", "").split("+")
                if p.strip()
            )
            if len(parts) > 1:
                blocks = [
                    self._build_single_perturbation_block(
                        InterventionClass.CRISPR,
                        part,
                        dosage_display,
                        cell_context,
                    )
                    for part in parts
                ]
                return "\n".join(blocks)

        if "+" in target_id_or_smiles and intervention_class != InterventionClass.SMALL_MOLECULE:
            parts = tuple(p.strip() for p in target_id_or_smiles.split("+") if p.strip())
            if len(parts) > 1:
                blocks = [
                    self._build_single_perturbation_block(
                        intervention_class,
                        part,
                        dosage_display,
                        cell_context,
                    )
                    for part in parts
                ]
                return "\n".join(blocks)

        return self._build_single_perturbation_block(
            intervention_class,
            target_id_or_smiles,
            dosage_display,
            cell_context,
        )

    def build_prompt(
        self,
        *,
        intervention_class: InterventionClass,
        target_id_or_smiles: str,
        dosage_display: str,
        cell_context: str,
        source_genes: Sequence[str] = (),
        mean_global_genes: Sequence[str] = (),
        source_expression: Sequence[float] | NDArray[np.floating[Any]] | None = None,
        mean_delta_global: Sequence[float] | NDArray[np.floating[Any]] | Mapping[str, float] | None = None,
        gene_names: Sequence[str] | None = None,
        combinatorial_targets: Sequence[str] = (),
        preamble: str | None = None,
    ) -> str:
        """Build and validate a complete CellGemma turn-formatted prompt."""
        resolved_source = tuple(source_genes)
        if not resolved_source and source_expression is not None and gene_names is not None:
            resolved_source = self.rank_positive_genes(
                source_expression, gene_names, top_k=self.top_k_genes
            )

        resolved_mean = tuple(mean_global_genes)
        if (
            not resolved_mean
            and source_expression is not None
            and mean_delta_global is not None
            and gene_names is not None
        ):
            resolved_mean = self.compute_mean_global_genes(
                source_expression,
                mean_delta_global,
                gene_names,
                top_k=self.top_k_genes,
            )

        spec = CellGemmaPromptSpec(
            preamble=preamble or self.DEFAULT_PREAMBLE,
            perturbation_description=self.build_perturbation_description(
                intervention_class=intervention_class,
                target_id_or_smiles=target_id_or_smiles,
                dosage_display=dosage_display,
                cell_context=cell_context,
                combinatorial_targets=combinatorial_targets,
            ),
            source_genes=resolved_source,
            mean_global_genes=resolved_mean,
        )
        body = spec.render_body()
        formatted = f"{TURN_USER_PREFIX}{body}{TURN_MODEL_SUFFIX}"
        self.validate_formatted_prompt(formatted)
        return formatted

    @staticmethod
    def validate_formatted_prompt(formatted_prompt: str) -> None:
        """Verify strict CellGemma prompt format, forbidden tokens, and section order."""
        if not formatted_prompt.startswith(TURN_USER_PREFIX):
            raise ValueError("CellGemma prompt must start with '<|turn>user\\n'.")
        if not formatted_prompt.endswith(TURN_MODEL_SUFFIX):
            raise ValueError("CellGemma prompt must end with '\\n<|turn>model\\n'.")

        for forbidden in FORBIDDEN_TOKENS:
            if forbidden in formatted_prompt:
                raise ValueError(f"Forbidden token detected in CellGemma prompt: {forbidden!r}")

        body = formatted_prompt[len(TURN_USER_PREFIX) : -len(TURN_MODEL_SUFFIX)]
        source_pos = body.find("Source:")
        mean_pos = body.find("Mean Global prediction:")
        target_pos = body.find("Target:")

        pert_candidates = [pos for pos in (body.find("Perturbation:"), body.find("Gene knockdown:")) if pos >= 0]
        if not pert_candidates or source_pos < 0 or mean_pos < 0 or target_pos < 0:
            raise ValueError(
                "Missing required CellGemma sections. Expected perturbation description, "
                f"'Source:', 'Mean Global prediction:', and 'Target:', got body:\n{body}"
            )
        pert_pos = min(pert_candidates)
        if not (0 < pert_pos < source_pos < mean_pos < target_pos):
            raise ValueError(
                "Invalid section ordering. Required: preamble -> perturbation description -> "
                "Source: -> Mean Global prediction: -> Target:"
            )
        if not body.rstrip().endswith("Target:"):
            raise ValueError("CellGemma prompt body must terminate cleanly with 'Target:'.")
