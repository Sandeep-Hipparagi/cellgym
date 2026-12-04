"""Layer 3: Biological and technical scRNA-seq noise injection."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

from cellgym.biology.state import CellPopulationState
from cellgym.config import NoiseConfig


class AssayReadoutType(IntEnum):
    """Supported wet-lab assay readouts trading off cost/time vs resolution."""

    VIABILITY_ONLY = 0
    TARGETED_PANEL_50 = 1
    BULK_RNA_SEQ = 2
    FULL_SCRNA_SEQ = 3


@dataclass(frozen=True, slots=True, eq=False)
class AssayOutput:
    """Noisy experimental readout produced by AssayNoiseInjector."""

    assay_type: AssayReadoutType
    observed_vector: NDArray[np.float32]
    observed_mask: NDArray[np.float32]
    noisy_viability: float
    subclone_dispersion: float
    single_cell_counts: NDArray[np.float32] | None = None
    single_cell_log_cpm: NDArray[np.float32] | None = None
    batch_id: int = 0

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AssayOutput):
            return NotImplemented
        return (
            self.assay_type == other.assay_type
            and self.noisy_viability == other.noisy_viability
            and self.subclone_dispersion == other.subclone_dispersion
            and self.batch_id == other.batch_id
            and np.array_equal(self.observed_vector, other.observed_vector)
            and np.array_equal(self.observed_mask, other.observed_mask)
            and (
                (self.single_cell_counts is None and other.single_cell_counts is None)
                or (
                    self.single_cell_counts is not None
                    and other.single_cell_counts is not None
                    and np.array_equal(self.single_cell_counts, other.single_cell_counts)
                )
            )
            and (
                (self.single_cell_log_cpm is None and other.single_cell_log_cpm is None)
                or (
                    self.single_cell_log_cpm is not None
                    and other.single_cell_log_cpm is not None
                    and np.array_equal(self.single_cell_log_cpm, other.single_cell_log_cpm)
                )
            )
        )


class AssayNoiseInjector:
    """Simulates scRNA-seq zero-inflation, library-size scaling, NB sampling, and batch effects."""

    def __init__(self, config: NoiseConfig | None = None) -> None:
        self.config = config or NoiseConfig()

    def _simulate_scrna_counts(
        self,
        latent_log_expr: NDArray[np.float32],
        rng: np.random.Generator,
        batch_shift: NDArray[np.float32],
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Generate noisy UMI counts and re-normalized log2(1 + CPM) matrix."""
        n_cells, n_genes = latent_log_expr.shape
        shifted_log = np.clip(latent_log_expr + batch_shift[None, :], 0.0, 16.0)

        # Convert log2(1 + CPM) -> CPM -> expected UMI counts scaled by library size
        linear_cpm = np.expm1(shifted_log * np.float32(np.log(2.0)))
        rel_abundance = linear_cpm / np.maximum(np.sum(linear_cpm, axis=1, keepdims=True), 1e-6)

        if self.config.library_size_cv > 0.0:
            sigma_sq = np.log1p(self.config.library_size_cv**2)
            mu_log = np.log(self.config.library_size_mean) - 0.5 * sigma_sq
            lib_sizes = rng.lognormal(
                mean=mu_log, sigma=np.sqrt(sigma_sq), size=(n_cells, 1)
            ).astype(np.float32)
        else:
            lib_sizes = np.full((n_cells, 1), self.config.library_size_mean, dtype=np.float32)

        expected_counts = np.clip(rel_abundance * lib_sizes, 1e-6, 1e6)

        # Negative binomial via Gamma-Poisson mixture
        phi = self.config.nb_dispersion
        if phi > 1e-6:
            theta = 1.0 / phi
            gamma_rates = rng.gamma(shape=theta, scale=expected_counts / theta)
            counts = rng.poisson(np.clip(gamma_rates, 0.0, 1e6)).astype(np.float32)
        else:
            counts = rng.poisson(expected_counts).astype(np.float32)

        # Logistic zero-inflation (dropout) higher for lowly expressed transcripts
        dropout_logits = -self.config.dropout_steepness * (
            shifted_log - self.config.dropout_midpoint
        )
        dropout_prob = 1.0 / (1.0 + np.exp(-np.clip(dropout_logits, -20.0, 20.0)))
        keep_mask = rng.random((n_cells, n_genes)) >= dropout_prob
        counts *= keep_mask.astype(np.float32)

        # Re-normalize back to log2(1 + CPM)
        total_umi = np.maximum(np.sum(counts, axis=1, keepdims=True), 1.0)
        cpm = (counts / total_umi) * np.float32(1e6)
        log_cpm = np.log2(1.0 + cpm).astype(np.float32)
        return counts, log_cpm

    def measure(
        self,
        state: CellPopulationState,
        assay_type: AssayReadoutType,
        *,
        observed_panel_size: int = 256,
        batch_id: int = 0,
        seed: int = 0,
    ) -> AssayOutput:
        """Produce a partial, noisy assay observation from the latent population state."""
        rng = np.random.default_rng(seed)
        panel_dim = min(observed_panel_size, state.n_genes)

        noisy_viability = float(
            np.clip(state.viability + rng.normal(0.0, 0.015), 0.0, 1.0)
        )

        if assay_type == AssayReadoutType.VIABILITY_ONLY:
            return AssayOutput(
                assay_type=assay_type,
                observed_vector=np.full(panel_dim, -1.0, dtype=np.float32),
                observed_mask=np.zeros(panel_dim, dtype=np.float32),
                noisy_viability=noisy_viability,
                subclone_dispersion=0.0,
                batch_id=batch_id,
            )

        if self.config.enable_batch_effects and self.config.batch_effect_std > 0.0:
            batch_rng = np.random.default_rng(batch_id + 9001)
            batch_shift = batch_rng.normal(
                0.0, self.config.batch_effect_std, size=state.n_genes
            ).astype(np.float32)
        else:
            batch_shift = np.zeros(state.n_genes, dtype=np.float32)

        if assay_type == AssayReadoutType.TARGETED_PANEL_50:
            n_panel_50 = min(50, panel_dim)
            subset_expr = state.cell_expressions[:, :n_panel_50]
            _, log_cpm_50 = self._simulate_scrna_counts(
                subset_expr, rng, batch_shift[:n_panel_50]
            )
            mean_50 = (state.subclone_weights @ log_cpm_50).astype(np.float32)
            # Rescale panel CPM back toward full-transcriptome dynamic range for interpretability
            latent_mean_50 = state.mean_expression[:n_panel_50]
            calibrated_50 = np.clip(
                0.65 * latent_mean_50 + 0.35 * (mean_50 * 0.65) + rng.normal(0.0, 0.12, n_panel_50),
                0.0,
                state.max_expression,
            ).astype(np.float32)

            obs_vec = np.full(panel_dim, -1.0, dtype=np.float32)
            obs_vec[:n_panel_50] = calibrated_50
            obs_mask = np.zeros(panel_dim, dtype=np.float32)
            obs_mask[:n_panel_50] = 1.0
            return AssayOutput(
                assay_type=assay_type,
                observed_vector=obs_vec,
                observed_mask=obs_mask,
                noisy_viability=noisy_viability,
                subclone_dispersion=float(np.mean(np.std(log_cpm_50, axis=0))),
                batch_id=batch_id,
            )

        if assay_type == AssayReadoutType.BULK_RNA_SEQ:
            bulk_latent = state.mean_expression + batch_shift
            bulk_noise = rng.normal(
                0.0, 0.08 + 0.35 * self.config.nb_dispersion, size=state.n_genes
            ).astype(np.float32)
            bulk_expr = np.clip(bulk_latent + bulk_noise, 0.0, state.max_expression).astype(
                np.float32
            )
            return AssayOutput(
                assay_type=assay_type,
                observed_vector=bulk_expr[:panel_dim].copy(),
                observed_mask=np.ones(panel_dim, dtype=np.float32),
                noisy_viability=noisy_viability,
                subclone_dispersion=0.0,
                single_cell_log_cpm=bulk_expr[None, :],
                batch_id=batch_id,
            )

        # FULL_SCRNA_SEQ: full 20k-gene single-cell noisy counts + log_cpm
        counts, log_cpm = self._simulate_scrna_counts(state.cell_expressions, rng, batch_shift)
        # Blend technical log_cpm readout with batch-perturbed latent scale to keep LFC units comparable
        mean_sc = (state.subclone_weights @ log_cpm).astype(np.float32)
        dispersion = float(np.mean(np.std(log_cpm[:, :panel_dim], axis=0)))
        return AssayOutput(
            assay_type=assay_type,
            observed_vector=mean_sc[:panel_dim].copy(),
            observed_mask=np.ones(panel_dim, dtype=np.float32),
            noisy_viability=noisy_viability,
            subclone_dispersion=dispersion,
            single_cell_counts=counts,
            single_cell_log_cpm=log_cpm,
            batch_id=batch_id,
        )
