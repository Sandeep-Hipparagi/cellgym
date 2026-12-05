"""Vercel FastAPI entrypoint for the cellgym interactive virtual lab."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from numpy.typing import NDArray
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cellgym  # noqa: E402
from cellgym.agents.baseline_ppo import BaselinePPOAgent, PPOConfig  # noqa: E402
from cellgym.agents.random_agent import RandomAgent  # noqa: E402
from cellgym.backends.base import CellGemmaBackend  # noqa: E402
from cellgym.backends.llamacpp_backend import (  # noqa: E402
    LlamaCppCellGemmaBackend,
    LlamaCppConfig,
)
from cellgym.backends.mock_backend import MockCellGemmaBackend  # noqa: E402
from cellgym.biology.noise import AssayReadoutType  # noqa: E402
from cellgym.config import load_config  # noqa: E402
from cellgym.envs.biolab_env import BioLabEnv  # noqa: E402
from cellgym.types import InterventionType  # noqa: E402

TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "index.html"
DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
DEFAULT_SPACE_URL = "https://sandeep4235-cellgemma.hf.space"
_CACHED_TEMPLATE_HTML: str | None = (
    TEMPLATE_PATH.read_text(encoding="utf-8") if TEMPLATE_PATH.exists() else None
)

app = FastAPI(
    title="cellgym — CellGemma RL Virtual Lab",
    version=getattr(cellgym, "__version__", "0.2.2"),
)

_PPO_LOCK = threading.Lock()
_PPO_CACHE: dict[tuple[str, str, int, int, str], dict[str, NDArray[np.float32]]] = {}
_PRETRAINED_TEMPLATE_CACHE: dict[Path, BaselinePPOAgent] = {}

_BACKEND_LOCK = threading.Lock()
_LLAMACPP_BACKEND_CACHE: tuple[str, str | None, LlamaCppCellGemmaBackend] | None = None


class ManualActionSpec(BaseModel):
    compound: str = Field(
        default="NVP-BHG712",
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9@+\-\[\]()=#$./\\%_:]+$",
    )
    dosage: float = Field(default=1.0, ge=0.0, le=100.0)
    assay: Literal[
        "VIABILITY_ONLY",
        "TARGETED_PANEL_50",
        "BULK_RNA_SEQ",
        "FULL_SCRNA_SEQ",
    ] = "TARGETED_PANEL_50"


class SimulateRequest(BaseModel):
    task: Literal["thyroid_gpnmb", "sensitization", "pathway_discovery"] = "thyroid_gpnmb"
    cell_line: Literal["random_blinded", "B-CPAP", "IHH-4", "TPC-1"] = "random_blinded"
    agent: Literal["ppo", "random", "manual"] = "ppo"
    seed: int = Field(default=42, ge=0, le=99999)
    max_steps: int = Field(default=6, ge=1, le=10)
    manual_action: ManualActionSpec | None = None


class StepTrace(BaseModel):
    step: int
    action: str
    dosage: str
    assay: str
    gpnmb_fc: float
    car_t_killing: float
    viability: float
    uncertainty: float
    reward: float


class SimulateResponse(BaseModel):
    version: str
    backend: str
    cohort_requested: str
    true_cell_line: str
    task_solved: bool
    outcome_label: str
    total_return: float
    final_gpnmb_fc: float
    final_car_t_killing: float
    final_viability: float
    budget_saved_pct: float
    steps: list[StepTrace]


def _get_llamacpp_backend(server_url: str, api_key: str | None) -> LlamaCppCellGemmaBackend:
    """Reuse a module-level LlamaCppCellGemmaBackend per (server_url, api_key)."""
    global _LLAMACPP_BACKEND_CACHE
    with _BACKEND_LOCK:
        if _LLAMACPP_BACKEND_CACHE is not None:
            cached_url, cached_key, cached_backend = _LLAMACPP_BACKEND_CACHE
            if cached_url == server_url and cached_key == api_key:
                return cached_backend
            cached_backend.close()
        backend = LlamaCppCellGemmaBackend(
            LlamaCppConfig(
                base_url=server_url,
                n_predict=1024,
                timeout_seconds=30.0,
                api_key=api_key,
            )
        )
        _LLAMACPP_BACKEND_CACHE = (server_url, api_key, backend)
        return backend


def _build_backend() -> tuple[CellGemmaBackend, str, str | None]:
    """Use remote llama-server if CELLGEMMA_SERVER_URL is configured; else mock."""
    server_url = os.getenv("CELLGEMMA_SERVER_URL", "").strip()
    if server_url:
        api_key = os.getenv("CELLGEMMA_API_KEY", "").strip() or None
        backend = _get_llamacpp_backend(server_url, api_key)
        if backend.health_check():
            return backend, "llamacpp", None
        return (
            MockCellGemmaBackend(),
            "mock",
            "CELLGEMMA_SERVER_URL is configured but unreachable; using mock fallback.",
        )
    return MockCellGemmaBackend(), "mock", None


def _build_env(
    *,
    task_name: str,
    cell_line: str,
    max_steps: int,
    backend: CellGemmaBackend,
    n_cells: int = 16,
    n_rollouts: int = 2,
) -> BioLabEnv:
    budget_name = "strict_discovery" if task_name == "pathway_discovery" else "standard_lab"
    cfg = load_config(task_name=task_name, noise_name="scrna_realistic", budget_name=budget_name)
    cfg.environment.n_cells = n_cells
    cfg.environment.max_steps = max_steps
    cfg.budgets.max_steps = max_steps
    cfg.backend.n_rollouts_uncertainty = n_rollouts
    if task_name == "thyroid_gpnmb":
        cfg.task.baseline_profile = cell_line
    return BioLabEnv(config=cfg, backend=backend)


def _build_ppo_config(seed: int) -> PPOConfig:
    return PPOConfig(
        hidden_dim=32,
        learning_rate=2e-3,
        entropy_coef=0.05,
        ppo_epochs=2,
        batch_episodes=4,
        seed=seed,
    )


def _find_pretrained_ppo_weights(task_name: str, cell_line: str) -> Path | None:
    env_dir = os.getenv("CELLGEMMA_PPO_WEIGHTS_DIR")
    if env_dir is not None:
        cleaned = env_dir.strip()
        if not cleaned or cleaned.lower() == "none":
            return None
        weights_dir = Path(cleaned)
    else:
        weights_dir = DEFAULT_WEIGHTS_DIR
    if not weights_dir.is_dir():
        return None
    for filename in (f"{task_name}_{cell_line}.npz", f"{task_name}.npz"):
        candidate = weights_dir / filename
        if candidate.is_file():
            return candidate
    return None


def _get_trained_ppo(
    *,
    task_name: str,
    cell_line: str,
    seed: int,
    backend: CellGemmaBackend,
    backend_name: str,
    max_steps: int,
    eval_env: BioLabEnv,
) -> BaselinePPOAgent:
    """Return a request-isolated PPO agent loaded with pretrained or cached weights."""
    ppo_cfg = _build_ppo_config(seed)
    pretrained_path = _find_pretrained_ppo_weights(task_name, cell_line)
    if pretrained_path is not None:
        with _PPO_LOCK:
            template = _PRETRAINED_TEMPLATE_CACHE.get(pretrained_path)
            if template is None:
                template = BaselinePPOAgent(eval_env, config=ppo_cfg)
                template.load_weights_file(pretrained_path)
                _PRETRAINED_TEMPLATE_CACHE[pretrained_path] = template
        return template.fork_for_env(eval_env, seed=seed)

    cache_key = (task_name, cell_line, seed, max_steps, backend_name)
    with _PPO_LOCK:
        weights = _PPO_CACHE.get(cache_key)
        if weights is None:
            # Avoid blocking serverless timeouts by training surrogate priors on Mock when live HTTP backend is active
            train_backend: CellGemmaBackend = (
                MockCellGemmaBackend() if backend_name == "llamacpp" else backend
            )
            train_env = _build_env(
                task_name=task_name,
                cell_line=cell_line,
                max_steps=max_steps,
                backend=train_backend,
                n_cells=8,
                n_rollouts=1,
            )
            trainer = BaselinePPOAgent(train_env, config=ppo_cfg)
            trainer.train(total_episodes=16, seed=seed)
            weights = trainer.export_weights()
            if len(_PPO_CACHE) >= 32:
                _PPO_CACHE.pop(next(iter(_PPO_CACHE)))
            _PPO_CACHE[cache_key] = weights

    request_agent = BaselinePPOAgent(eval_env, config=ppo_cfg)
    request_agent.load_weights(weights)
    return request_agent


def _format_dosage(target_id: str, dosage_norm: float, env: BioLabEnv) -> str:
    if target_id == "DECLARE_RESISTANT":
        return "—"
    try:
        spec = env.catalog.resolve(target_id)
        physical = dosage_norm * spec.max_physiological_dose
        return f"{physical:.1f} {spec.unit}"
    except Exception:
        return f"{dosage_norm:.2f}"


def _format_outcome_label(info: dict[str, Any], solved: bool) -> str:
    if info.get("declared_resistant"):
        return "RESISTANCE DECLARED" if solved else "FALSE RESISTANCE"
    if info.get("protocol_violation"):
        return "PROTOCOL VIOLATION"
    return "SOLVED" if solved else "UNSOLVED"


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    if _CACHED_TEMPLATE_HTML is None:
        raise HTTPException(status_code=500, detail="UI template not found.")
    return HTMLResponse(_CACHED_TEMPLATE_HTML)


def _resolve_space_url() -> str:
    """Validate optional CELLGEMMA_SPACE_URL override (https:// only), falling back safely."""
    raw = os.getenv("CELLGEMMA_SPACE_URL", "").strip()
    if not raw:
        return DEFAULT_SPACE_URL
    if any(ch.isspace() for ch in raw):
        return DEFAULT_SPACE_URL
    parsed = urlparse(raw)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        return DEFAULT_SPACE_URL
    return raw.rstrip("/")


@app.get("/api/health")
def health() -> dict[str, Any]:
    _, backend_name, degraded_reason = _build_backend()
    payload: dict[str, Any] = {
        "status": "degraded" if degraded_reason else "ok",
        "version": getattr(cellgym, "__version__", "0.2.2"),
        "backend": backend_name,
        "backend_degraded": degraded_reason is not None,
        "space_url": _resolve_space_url(),
        "tasks": ["thyroid_gpnmb", "sensitization", "pathway_discovery"],
    }
    if degraded_reason:
        payload["detail"] = degraded_reason
    return payload


@app.post("/api/simulate", response_model=SimulateResponse)
def simulate(req: SimulateRequest) -> SimulateResponse:
    backend, backend_name, _ = _build_backend()
    env = _build_env(
        task_name=req.task,
        cell_line=req.cell_line,
        max_steps=req.max_steps,
        backend=backend,
    )

    reset_options = {"cell_line": req.cell_line} if req.task == "thyroid_gpnmb" else None
    obs, info = env.reset(seed=req.seed, options=reset_options)

    ppo_policy: BaselinePPOAgent | None = None
    rand_policy: RandomAgent | None = None
    if req.agent == "ppo":
        ppo_policy = _get_trained_ppo(
            task_name=req.task,
            cell_line=req.cell_line,
            seed=req.seed,
            backend=backend,
            backend_name=backend_name,
            max_steps=req.max_steps,
            eval_env=env,
        )
    elif req.agent == "random":
        rand_policy = RandomAgent(env, seed=req.seed)

    total_return = 0.0
    steps_out: list[StepTrace] = []
    terminated = False
    truncated = False
    initial_budget = float(env.budget_manager.config.initial_budget_usd)

    for step_idx in range(1, req.max_steps + 1):
        if terminated or truncated:
            break

        if req.agent == "manual":
            spec = req.manual_action or ManualActionSpec()
            assay_enum = AssayReadoutType[spec.assay]
            if spec.compound == "DECLARE_RESISTANT":
                obs, reward, terminated, truncated, info = env.step_custom(
                    intervention_type=InterventionType.DECLARE_RESISTANT,
                    target_id_or_smiles="DECLARE_RESISTANT",
                    dosage_level=0.0,
                    assay_readout_type=assay_enum,
                )
            else:
                target_spec = env.catalog.resolve(
                    spec.compound, intervention_class=InterventionType.SMALL_MOLECULE
                )
                norm_dose = min(
                    1.0, spec.dosage / max(target_spec.max_physiological_dose, 1.0)
                )
                obs, reward, terminated, truncated, info = env.step_custom(
                    intervention_type=InterventionType.SMALL_MOLECULE,
                    target_id_or_smiles=spec.compound,
                    dosage_level=norm_dose,
                    assay_readout_type=assay_enum,
                )
        elif ppo_policy is not None:
            action = ppo_policy.act(obs, deterministic=False)
            obs, reward, terminated, truncated, info = env.step(action)
        else:
            assert rand_policy is not None
            action = rand_policy.act(obs, deterministic=False)
            obs, reward, terminated, truncated, info = env.step(action)

        total_return += float(reward)
        metrics = info.get("task_metrics", {})
        ood = info.get("ood_assessment")
        target_id = str(info.get("target_id", "ACTION"))
        dosage_norm = float(info.get("dosage_normalized", 0.0))

        steps_out.append(
            StepTrace(
                step=step_idx,
                action=target_id,
                dosage=_format_dosage(target_id, dosage_norm, env),
                assay=str(info.get("assay_type", "targeted_panel_50")).upper(),
                gpnmb_fc=round(float(metrics.get("gpnmb_fold_change", 1.0)), 3),
                car_t_killing=round(float(metrics.get("car_t_killing_efficiency", 0.0)), 4),
                viability=round(float(metrics.get("viability", obs["viability"][0])), 4),
                uncertainty=round(
                    float(ood.epistemic_uncertainty if ood is not None else obs["uncertainty"][0]),
                    4,
                ),
                reward=round(float(reward), 4),
            )
        )

    receipt = info.get("budget_receipt")
    remaining_budget = (
        float(receipt.remaining_budget_usd)
        if receipt is not None
        else float(info.get("remaining_budget_usd", initial_budget))
    )
    budget_saved_pct = (
        max(0.0, min(100.0, (remaining_budget / initial_budget) * 100.0))
        if initial_budget > 0.0
        else 0.0
    )

    last = steps_out[-1] if steps_out else None
    task_solved = bool(info.get("task_solved", False))

    return SimulateResponse(
        version=getattr(cellgym, "__version__", "0.2.2"),
        backend=backend_name,
        cohort_requested=req.cell_line,
        true_cell_line=str(info.get("true_cell_line", req.cell_line)),
        task_solved=task_solved,
        outcome_label=_format_outcome_label(info, task_solved),
        total_return=round(total_return, 4),
        final_gpnmb_fc=round(last.gpnmb_fc if last else 1.0, 3),
        final_car_t_killing=round(last.car_t_killing if last else 0.0, 4),
        final_viability=round(last.viability if last else 1.0, 4),
        budget_saved_pct=round(budget_saved_pct, 2),
        steps=steps_out,
    )
