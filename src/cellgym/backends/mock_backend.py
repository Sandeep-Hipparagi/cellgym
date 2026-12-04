"""Deterministic CPU-compatible MockCellGemmaBackend grounded in Perturb-seq priors."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from numpy.typing import NDArray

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
from cellgym.biology.catalog import DEFAULT_TARGET_CATALOG, THYROID_BENCHMARK_CATALOG
from cellgym.types import InterventionClass

_SMILES_TO_TARGET_ID: dict[str, str] = {
    spec.smiles.lower(): spec.target_id.lower()
    for spec in (*DEFAULT_TARGET_CATALOG, *THYROID_BENCHMARK_CATALOG)
    if spec.smiles is not None
}

# Curated Perturb-seq / SciPlex-inspired gene-level directional priors (log2 fold-change scale)
_PATHWAY_PRIORS: dict[str, dict[str, float]] = {
    # Small molecules
    "trametinib": {
        "GPNMB": 3.4,
        "MITF": 2.3,
        "HLA-A": 1.6,
        "B2M": 1.4,
        "CXCL10": 1.2,
        "CD274": 0.9,
        "BCL2L11": 1.1,
        "MYC": -1.8,
        "CCND1": -1.9,
        "MKI67": -1.6,
        "MAP2K1": -0.9,
        "AXL": -1.1,
        "VEGFA": -0.8,
    },
    "vorinostat": {
        "GPNMB": 2.4,
        "HLA-A": 2.2,
        "B2M": 2.1,
        "CDKN2A": 1.8,
        "TP53": 1.1,
        "CD274": 1.3,
        "BCL2L11": 1.2,
        "MYC": -1.5,
        "EZH2": -1.2,
        "HDAC1": -1.4,
        "HDAC2": -1.3,
        "BCL2": -1.0,
        "HSPA1A": 0.9,
    },
    "vemurafenib": {
        "GPNMB": 1.9,
        "MITF": 1.5,
        "BCL2L11": 1.0,
        "CCND1": -1.5,
        "MYC": -1.2,
        "BRAF": -0.8,
        "MKI67": -1.1,
    },
    "decitabine": {
        "GPNMB": 2.0,
        "HLA-A": 2.5,
        "B2M": 2.3,
        "CXCL10": 2.4,
        "ISG15": 2.6,
        "CD274": 1.5,
        "DNMT3A": -1.2,
        "MYC": -0.9,
    },
    "bortezomib": {
        "ATF4": 2.9,
        "DDIT3": 3.1,
        "HSPA1A": 2.8,
        "CASP3": 2.1,
        "BAX": 1.8,
        "BCL2": -1.4,
        "MCL1": -1.1,
        "MYC": -1.3,
        "GPNMB": 0.6,
    },
    "olaparib": {
        "TP53": 1.4,
        "CDKN2A": 1.3,
        "BAX": 1.2,
        "DDIT3": 1.1,
        "PARP1": -1.5,
        "BRCA1": -0.8,
        "MKI67": -1.2,
    },
    "dmso_vehicle": {
        "HSPA1A": -0.3,
        "ATF4": -0.4,
        "DDIT3": -0.4,
    },
    # Cytokines
    "ifng": {
        "HLA-A": 3.3,
        "B2M": 3.0,
        "CXCL10": 3.5,
        "CD274": 2.8,
        "ISG15": 2.9,
        "JAK1": 1.2,
        "JAK2": 1.3,
        "SOCS1": 1.9,
        "GPNMB": 1.3,
        "MYC": -0.7,
    },
    "tnf": {
        "NFKB1": 2.6,
        "CXCL10": 2.0,
        "HLA-A": 1.4,
        "CD274": 1.2,
        "BCL2": 0.9,
        "BAX": 0.8,
        "CASP3": 0.7,
    },
    "tgfb1": {
        "VIM": 2.7,
        "TWIST1": 2.3,
        "SNAI1": 2.2,
        "AXL": 1.8,
        "CDH1": -2.4,
        "EPCAM": -2.1,
        "HLA-A": -1.6,
        "B2M": -1.4,
        "GPNMB": -1.3,
    },
    "il6": {
        "STAT3": 2.4,
        "BCL2": 1.5,
        "MCL1": 1.6,
        "MYC": 1.3,
        "SOCS1": 1.1,
        "HLA-A": -0.8,
    },
    # CRISPR single & combinatorial perturbations
    "crispr:myc": {
        "MYC": -4.2,
        "CCND1": -2.1,
        "CDK4": -1.6,
        "MKI67": -2.2,
        "TP53": 1.4,
        "CDKN2A": 1.7,
        "HLA-A": 1.2,
    },
    "crispr:stat3": {
        "STAT3": -4.1,
        "BCL2": -1.9,
        "MCL1": -1.8,
        "VEGFA": -1.5,
        "HLA-A": 1.6,
        "B2M": 1.5,
        "CXCL10": 1.4,
        "CDKN2A": 1.2,
    },
    "crispr:kras": {
        "KRAS": -4.3,
        "MAP2K1": -1.5,
        "MYC": -1.7,
        "CCND1": -1.6,
        "CDKN2A": 1.4,
        "TP53": 1.1,
    },
    "crispr:ezh2": {
        "EZH2": -4.0,
        "GPNMB": 2.3,
        "HLA-A": 2.2,
        "B2M": 2.0,
        "CDKN2A": 2.1,
        "CXCL10": 1.6,
    },
    "crispr:myc+stat3": {
        "MYC": -4.4,
        "STAT3": -4.3,
        "KRAS": -2.1,
        "BCL2": -2.6,
        "MCL1": -2.0,
        "CCND1": -2.2,
        "TP53": 2.5,
        "CDKN2A": 2.7,
        "HLA-A": 2.6,
        "B2M": 2.1,
        "GPNMB": 1.6,
    },
    "crispr:kras+bcl2": {
        "KRAS": -4.2,
        "BCL2": -4.1,
        "MYC": -2.2,
        "STAT3": -1.7,
        "TP53": 2.1,
        "CDKN2A": 1.9,
        "CASP3": 1.8,
        "BAX": 1.6,
    },
    "crispr:ezh2+kdm5a": {
        "EZH2": -4.0,
        "KDM5A": -3.9,
        "GPNMB": 2.9,
        "HLA-A": 2.6,
        "B2M": 2.4,
        "CDKN2A": 2.3,
        "AXL": -1.8,
    },
}

# Prospective Thyroid Carcinoma (B-CPAP, IHH-4, TPC-1) GPNMB benchmark priors
# Grounded in prospective wet-lab validation from Wang et al., Dec 2026.
# Tagged separately so they can be swapped 1:1 with live HF or llama.cpp backends.
_THYROID_BENCHMARK_PRIORS: dict[str, dict[str, dict[str, float]]] = {
    "nvp-bhg712": {
        "b-cpap": {
            "GPNMB": 4.1,
            "HLA-A": 2.4,
            "B2M": 2.1,
            "CXCL10": 1.8,
            "MITF": 1.9,
            "CD274": 0.7,
            "MYC": -1.4,
            "MKI67": -1.2,
        },
        "ihh-4": {
            "GPNMB": 3.8,
            "HLA-A": 2.1,
            "B2M": 1.9,
            "CXCL10": 1.5,
            "MITF": 1.7,
            "MYC": -1.2,
            "MKI67": -1.0,
        },
        "tpc-1": {
            # TPC-1 shows strong surface GPNMB induction, yet retains intrinsic CAR T resistance markers
            "GPNMB": 3.6,
            "MITF": 1.5,
            "BCL2": 0.9,
            "MCL1": 0.8,
            "CD274": 1.1,
            "AXL": 0.6,
        },
    },
    "marimastat": {
        "b-cpap": {
            "GPNMB": 3.0,
            "HLA-A": 1.8,
            "B2M": 1.6,
            "CXCL10": 1.4,
            "MITF": 1.3,
            "MYC": -0.9,
        },
        "ihh-4": {
            "GPNMB": 0.25,
            "HLA-A": 0.20,
            "B2M": 0.15,
            "ENSG_PC_00105": 0.6,
        },
        "tpc-1": {
            "GPNMB": 0.20,
            "BCL2": 0.30,
            "ENSG_PC_00106": 0.6,
        },
    },
    "dmh-1": {
        "b-cpap": {
            "GPNMB": 2.8,
            "HLA-A": 1.7,
            "B2M": 1.5,
            "CXCL10": 1.3,
            "MITF": 1.2,
            "MYC": -0.8,
        },
        "ihh-4": {
            "GPNMB": 0.20,
            "HLA-A": 0.15,
            "ENSG_PC_00107": 0.55,
        },
        "tpc-1": {
            "GPNMB": 0.18,
            "BCL2": 0.25,
            "ENSG_PC_00108": 0.55,
        },
    },
    "tesaglitazar": {
        "default": {
            # Negative control: no meaningful GPNMB or sensitization shift
            "ENSG_PC_00120": 0.45,
            "ENSG_PC_00121": -0.35,
        },
    },
    "tgx-221": {
        "default": {
            # Negative control: no meaningful GPNMB or sensitization shift
            "ENSG_PC_00122": 0.40,
            "ENSG_PC_00123": -0.30,
        },
    },
}


class MockCellGemmaBackend(CellGemmaBackend):
    """Deterministic Perturb-seq/SciPlex-grounded CellGemma simulator for CPU & CI."""

    def __init__(
        self,
        config: CellGemmaInferenceConfig | None = None,
        decoder: ExpressionDecoder | None = None,
        prompt_builder: CellGemmaPromptBuilder | None = None,
        top_residual_k: int = 40,
    ) -> None:
        self._config = config or CellGemmaInferenceConfig()
        self._decoder = decoder or RankDecayExpressionDecoder()
        self._prompt_builder = prompt_builder or CellGemmaPromptBuilder()
        self._top_residual_k = top_residual_k

    @property
    def config(self) -> CellGemmaInferenceConfig:
        return self._config

    @staticmethod
    def _resolve_thyroid_prior(key: str, cell_context: str) -> dict[str, float] | None:
        compound_map = _THYROID_BENCHMARK_PRIORS.get(key)
        if compound_map is None:
            return None
        ctx_lower = cell_context.lower()
        for line in ("b-cpap", "ihh-4", "tpc-1"):
            if line in ctx_lower and line in compound_map:
                return compound_map[line]
        return compound_map.get("default") or compound_map.get("b-cpap")

    def _compute_prior_effects(self, query: PerturbationQuery) -> tuple[NDArray[np.float32], float]:
        """Compute latent biological prior deltas and an intrinsic novelty/OOD factor."""
        n_genes = len(query.gene_names)
        gene_to_idx = {name: i for i, name in enumerate(query.gene_names)}
        latent_delta = np.zeros(n_genes, dtype=np.float32)

        key = query.target_id_or_smiles.strip().lower()
        prior = self._resolve_thyroid_prior(key, query.cell_context) or _PATHWAY_PRIORS.get(key)
        if prior is None and query.smiles:
            mapped_id = _SMILES_TO_TARGET_ID.get(query.smiles.strip().lower())
            if mapped_id is not None:
                prior = self._resolve_thyroid_prior(mapped_id, query.cell_context) or _PATHWAY_PRIORS.get(mapped_id)
        if prior is None and key in _SMILES_TO_TARGET_ID:
            mapped_key = _SMILES_TO_TARGET_ID[key]
            prior = self._resolve_thyroid_prior(mapped_key, query.cell_context) or _PATHWAY_PRIORS.get(mapped_key)
        novelty_sigma = 0.22

        if prior is not None:
            for gene, val in prior.items():
                idx = gene_to_idx.get(gene)
                if idx is not None:
                    latent_delta[idx] = np.float32(val)
        elif query.intervention_class == InterventionClass.CRISPR:
            targets = query.combinatorial_targets or tuple(
                part.strip().upper()
                for part in query.target_id_or_smiles.replace("CRISPR:", "").split("+")
                if part.strip()
            )
            for tgt in targets:
                idx = gene_to_idx.get(tgt)
                if idx is not None:
                    latent_delta[idx] = np.float32(-4.0)
            novelty_sigma = 1.45 if len(targets) > 2 else 0.45
        elif query.intervention_class == InterventionClass.PATIENT_TUMOR_BASELINE:
            # Gentle passaging drift / homeostatic equilibrium
            latent_delta[: min(10, n_genes)] = np.float32(0.08)
            novelty_sigma = 0.15
        else:
            # Deterministic SMILES / custom target hash into sparse pathway signature
            novelty_sigma = 0.95
            digest = hashlib.sha256(key.encode("utf-8")).digest()
            rng_hash = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            curated_span = min(80, n_genes)
            selected = rng_hash.choice(curated_span, size=min(10, curated_span), replace=False)
            effects = rng_hash.normal(loc=0.0, scale=1.4, size=len(selected))
            for idx, eff in zip(selected, effects, strict=True):
                latent_delta[int(idx)] = np.float32(eff)

        # Dose scaling & context feedback
        dose_scale = max(0.05, min(float(query.dosage_normalized), 2.5))
        if query.dosage_normalized > 1.0:
            # Unphysiological / toxic concentrations trigger high epistemic uncertainty & ER stress
            novelty_sigma += 0.9 * (query.dosage_normalized - 1.0)
            for stress_gene in ("ATF4", "DDIT3", "HSPA1A", "CASP3"):
                s_idx = gene_to_idx.get(stress_gene)
                if s_idx is not None:
                    latent_delta[s_idx] += np.float32(1.4 * (query.dosage_normalized - 0.8))

        latent_delta *= np.float32(0.45 + 0.75 * min(dose_scale, 1.35))

        # Slight state-dependent feedback: already saturated genes have attenuated delta
        headroom = np.clip((14.5 - query.baseline_expression) / 14.5, 0.15, 1.0)
        up_mask = latent_delta > 0
        latent_delta[up_mask] *= headroom[up_mask]

        return latent_delta, novelty_sigma

    def _compute_mean_shift_baseline(
        self,
        query: PerturbationQuery,
        latent_delta: NDArray[np.float32],
    ) -> NDArray[np.float32]:
        if query.mean_shift_baseline is not None:
            return np.asarray(query.mean_shift_baseline, dtype=np.float32)
        # Mean global shift captures broad class-level effect (~25% of pathway prior)
        global_shift = np.zeros_like(latent_delta)
        curated = min(80, len(latent_delta))
        global_shift[:curated] = np.float32(0.25) * latent_delta[:curated]
        return global_shift

    def predict(
        self,
        query: PerturbationQuery,
        *,
        seed: int | None = None,
        temperature: float | None = None,
    ) -> CellGemmaPrediction:
        effective_seed = 0 if seed is None else int(seed)
        effective_temp = (
            self._config.temperature if temperature is None else float(temperature)
        )
        if not self._config.do_sample:
            effective_temp = 0.0

        latent_delta, novelty_sigma = self._compute_prior_effects(query)
        mean_shift = self._compute_mean_shift_baseline(query, latent_delta)
        residual_target = latent_delta - mean_shift

        source_genes = query.source_genes or self.top_gene_tokens(
            query.baseline_expression, query.gene_names, top_k=24
        )
        mean_global_genes = query.mean_global_genes or self.top_gene_tokens(
            np.abs(mean_shift), query.gene_names, top_k=16
        )

        prompt = self._prompt_builder.build_prompt(
            intervention_class=query.intervention_class,
            target_id_or_smiles=query.target_id_or_smiles,
            dosage_display=query.dosage_display,
            cell_context=query.cell_context,
            source_genes=source_genes,
            mean_global_genes=mean_global_genes,
        )

        # Deterministic hash combined with rollout seed so different queries stay reproducible
        query_hash = int.from_bytes(
            hashlib.blake2b(prompt.encode("utf-8"), digest_size=8).digest(),
            "little",
        )
        rng = np.random.default_rng((query_hash ^ effective_seed) & 0xFFFFFFFFFFFFFFFF)

        # Stochastic sampling across perturbed + background genes
        # Keep in-distribution unperturbed genes clean while letting OOD/novel queries exhibit high variance
        noise_scale = effective_temp * novelty_sigma
        noisy_scores = residual_target.copy()
        if noise_scale > 0.0:
            curated = min(100, len(noisy_scores))
            active_curated = np.abs(residual_target[:curated]) > 0.05
            bg_sigma = noise_scale * (0.45 if novelty_sigma > 0.5 else 0.08)
            curated_noise = rng.normal(0.0, 1.0, size=curated).astype(np.float32)
            per_gene_sigma = np.where(active_curated, noise_scale, bg_sigma).astype(np.float32)
            noisy_scores[:curated] += curated_noise * per_gene_sigma
            noisy_scores[curated:] += rng.normal(
                0.0, bg_sigma * 0.5, size=len(noisy_scores) - curated
            ).astype(np.float32)

        k = min(self._top_residual_k, len(noisy_scores))
        abs_scores = np.abs(noisy_scores)
        top_idx = np.argpartition(abs_scores, -k)[-k:]
        ordered_idx = top_idx[np.argsort(abs_scores[top_idx])[::-1]]

        min_emit_threshold = 0.22
        tokens: list[str] = []
        for idx in ordered_idx:
            score = float(noisy_scores[int(idx)])
            if abs(score) < min_emit_threshold:
                continue
            sign = "+" if score >= 0.0 else "-"
            tokens.append(f"{sign}{query.gene_names[int(idx)]}")

        raw_text = " ".join(tokens)
        ranked = parse_cellgemma_output(raw_text)
        decoded = self._decoder.decode(
            ranked,
            mean_shift,
            query.gene_names,
            baseline_expression=query.baseline_expression,
        )

        metadata: dict[str, Any] = {
            "backend": "mock",
            "novelty_sigma": novelty_sigma,
            "n_tokens": len(ranked),
        }
        return CellGemmaPrediction(
            prompt=prompt,
            raw_text=raw_text,
            ranked_residuals=tuple(ranked),
            decoded=decoded,
            rollout_seed=effective_seed,
            temperature=effective_temp,
            metadata=metadata,
        )
