"""Official Hugging Face artifact loader for google/cellgemma-e4b decoders and KG assets."""

from __future__ import annotations

import importlib
import json
import os
import tempfile
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

DEFAULT_HF_REPO_ID = "google/cellgemma-e4b"
KNOWN_DECODER_ASSAYS: dict[str, str] = {
    "tahoe": "single_cell",
    "k562": "single_cell",
    "norman": "single_cell",
    "l1000": "bulk_l1000",
    "lincs_l1000": "bulk_l1000",
}

_ASSAY_ALIASES: dict[str, str] = {
    "scrna": "single_cell",
    "scrna_seq": "single_cell",
    "full_scrna_seq": "single_cell",
    "single-cell": "single_cell",
    "single_cell": "single_cell",
    "perturb-seq": "single_cell",
    "perturb_seq": "single_cell",
    "bulk": "bulk_rna_seq",
    "bulk_rna_seq": "bulk_rna_seq",
    "bulk_l1000": "bulk_l1000",
    "l1000": "bulk_l1000",
}

_CYTOKINE_ALIASES: dict[str, tuple[str, ...]] = {
    "IFNG": ("IFNG", "IFN-\u03b3", "IFN-gamma", "Interferon gamma", "Interferon-gamma"),
    "TNF": ("TNF", "TNF-\u03b1", "TNF-alpha", "TNFa"),
    "TGFB1": ("TGFB1", "TGF-\u03b21", "TGF-beta1", "TGF-beta"),
    "IL6": ("IL6", "IL-6", "Interleukin-6"),
    "IL2": ("IL2", "IL-2", "Interleukin-2"),
    "IL10": ("IL10", "IL-10", "Interleukin-10"),
}


def normalize_assay_modality(assay_type: str) -> str:
    """Normalize assay/modality descriptors into canonical categories."""
    cleaned = assay_type.strip().lower().replace(" ", "_")
    return _ASSAY_ALIASES.get(cleaned, cleaned)


def _parse_mean_delta_payload(payload: Any) -> dict[str, float]:
    """Parse ``mean_delta_global.json`` across common schema conventions."""
    if isinstance(payload, Mapping):
        if "genes" in payload and "deltas" in payload:
            genes = payload["genes"]
            deltas = payload["deltas"]
            return {
                str(g).strip().upper(): float(d)
                for g, d in zip(genes, deltas, strict=True)
            }
        if "mean_delta" in payload and isinstance(payload["mean_delta"], Mapping):
            payload = payload["mean_delta"]
        return {str(k).strip().upper(): float(v) for k, v in payload.items()}
    raise ValueError(
        f"Unsupported mean_delta_global.json structure: expected mapping, got {type(payload).__name__}."
    )


hf_hub_download: Any = None


def _hf_download(
    *,
    repo_id: str,
    filename: str,
    cache_dir: str | None = None,
    local_files_only: bool = False,
) -> str:
    if hf_hub_download is not None:
        return str(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
            )
        )
    try:
        hub = importlib.import_module("huggingface_hub")
    except ImportError as exc:
        raise RuntimeError(
            "Fetching Hugging Face artifacts requires 'cellgym[hf]' (huggingface-hub>=0.24)."
        ) from exc
    return str(
        hub.hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
    )


def _load_safetensors_as_numpy(path: Path) -> dict[str, NDArray[np.float32]]:
    """Load safetensors weights as float32 NumPy arrays with optional Torch bf16 fallback."""
    try:
        st_np = importlib.import_module("safetensors.numpy")
    except ImportError as exc:
        raise RuntimeError(
            "Loading model.safetensors requires 'cellgym[hf]' (safetensors>=0.4.3)."
        ) from exc
    try:
        raw = st_np.load_file(str(path))
        return {k: np.asarray(v, dtype=np.float32) for k, v in raw.items()}
    except Exception as numpy_exc:
        try:
            st_torch = importlib.import_module("safetensors.torch")
            raw_tensors = st_torch.load_file(str(path), device="cpu")
            return {k: v.detach().float().cpu().numpy() for k, v in raw_tensors.items()}
        except Exception as torch_exc:
            raise RuntimeError(
                f"Failed to load safetensors weights at {path}: {numpy_exc}"
            ) from torch_exc


@dataclass(frozen=True, slots=True)
class DecoderBundle:
    """Loaded ``decoders/<dataset_name>/`` artifact bundle from CellGemma HF."""

    dataset_name: str
    config: dict[str, Any]
    mean_delta_global: dict[str, float]
    weights: dict[str, NDArray[np.float32]]
    expected_assay_type: str | None = None
    source_dir: Path | None = None

    def mean_delta_vector(self, gene_names: tuple[str, ...] | list[str]) -> NDArray[np.float32]:
        """Align ``mean_delta_global`` mapping onto an ordered gene list."""
        vec = np.zeros(len(gene_names), dtype=np.float32)
        for idx, gene in enumerate(gene_names):
            val = self.mean_delta_global.get(gene.upper())
            if val is not None:
                vec[idx] = np.float32(val)
        return vec


class CellGemmaArtifactStore:
    """Fetches and caches official ``google/cellgemma-e4b`` decoders, KG sentences, and controls."""

    def __init__(
        self,
        *,
        repo_id: str = DEFAULT_HF_REPO_ID,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.repo_id = repo_id
        if cache_dir is not None:
            self.cache_dir: Path | None = Path(cache_dir)
        elif os.environ.get("VERCEL"):
            # Vercel's home directory is read-only; route HF cache writes to /tmp
            self.cache_dir = Path(tempfile.gettempdir()) / "cellgym_hf_cache"
        else:
            self.cache_dir = None
        self.local_files_only = local_files_only

    def fetch_file(self, filename: str, *, local_files_only: bool | None = None) -> Path:
        """Fetch an asset from local cache directory or Hugging Face Hub with offline fallback."""
        if self.cache_dir is not None:
            direct_candidate = self.cache_dir / filename
            if direct_candidate.exists():
                return direct_candidate

        offline = self.local_files_only if local_files_only is None else local_files_only
        cache_arg = str(self.cache_dir) if self.cache_dir is not None else None
        try:
            downloaded = _hf_download(
                repo_id=self.repo_id,
                filename=filename,
                cache_dir=cache_arg,
                local_files_only=offline,
            )
            return Path(downloaded)
        except Exception as exc:
            if not offline:
                try:
                    cached = _hf_download(
                        repo_id=self.repo_id,
                        filename=filename,
                        cache_dir=cache_arg,
                        local_files_only=True,
                    )
                    return Path(cached)
                except Exception:
                    pass
            raise FileNotFoundError(
                f"Unable to locate CellGemma artifact {filename!r} in {self.repo_id!r} "
                f"(cache_dir={self.cache_dir}, local_files_only={offline})."
            ) from exc

    def load_decoder_bundle(
        self,
        dataset_name: str = "tahoe",
        *,
        assay_context: str | None = None,
    ) -> DecoderBundle:
        """Load ``config.json``, ``mean_delta_global.json``, and ``model.safetensors``."""
        prefix = f"decoders/{dataset_name}"
        config_path = self.fetch_file(f"{prefix}/config.json")
        mean_delta_path = self.fetch_file(f"{prefix}/mean_delta_global.json")
        weights_path = self.fetch_file(f"{prefix}/model.safetensors")

        with config_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        if not isinstance(config, dict):
            raise ValueError(f"Expected JSON object in {config_path}.")

        with mean_delta_path.open("r", encoding="utf-8") as handle:
            mean_delta_raw = json.load(handle)
        mean_delta = _parse_mean_delta_payload(mean_delta_raw)
        weights = _load_safetensors_as_numpy(weights_path)

        raw_assay = config.get("assay_type") or config.get("modality")
        expected_assay = (
            normalize_assay_modality(str(raw_assay))
            if raw_assay is not None
            else KNOWN_DECODER_ASSAYS.get(dataset_name.lower())
        )

        bundle = DecoderBundle(
            dataset_name=dataset_name,
            config=config,
            mean_delta_global=mean_delta,
            weights=weights,
            expected_assay_type=expected_assay,
            source_dir=config_path.parent,
        )
        if assay_context is not None:
            self.validate_assay_compatibility(bundle, assay_context)
        return bundle

    @staticmethod
    def validate_assay_compatibility(bundle: DecoderBundle, assay_context: str) -> None:
        """Warn if a decoder trained on one assay modality is paired with another."""
        if bundle.expected_assay_type is None:
            return
        expected = normalize_assay_modality(bundle.expected_assay_type)
        actual = normalize_assay_modality(assay_context)
        if expected != actual:
            warnings.warn(
                f"Decoder bundle {bundle.dataset_name!r} expects assay modality "
                f"{expected!r}, but is paired with {actual!r}. Expression scales and "
                "dropout calibration may mismatch.",
                UserWarning,
                stacklevel=2,
            )

    def load_kg_sentences(self) -> dict[str, str]:
        """Load ``kg_sentences.json`` mapping perturbation targets/cytokines to KG text."""
        kg_path = self.fetch_file("kg_sentences.json")
        with kg_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected JSON object in {kg_path}.")

        normalized: dict[str, str] = {}
        for key, value in raw.items():
            clean_key = str(key).strip()
            sentence = str(value).strip()
            normalized[clean_key] = sentence
            normalized[clean_key.upper()] = sentence

        for canonical, aliases in _CYTOKINE_ALIASES.items():
            if canonical not in normalized:
                for alias in aliases:
                    if alias in normalized:
                        normalized[canonical] = normalized[alias]
                        break
                    if alias.upper() in normalized:
                        normalized[canonical] = normalized[alias.upper()]
                        break
        return normalized

    def load_controls_sample(self) -> dict[str, Any]:
        """Load ``controls_sample.json`` containing reference control expression profiles."""
        ctrl_path = self.fetch_file("controls_sample.json")
        with ctrl_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if not isinstance(raw, dict):
            raise ValueError(f"Expected JSON object in {ctrl_path}.")
        return raw
