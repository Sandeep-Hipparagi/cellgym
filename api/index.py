"""Vercel FastAPI entrypoint for the cellgym interactive virtual lab."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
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

app = FastAPI(
    title="cellgym — CellGemma RL Virtual Lab",
    version=getattr(cellgym, "__version__", "0.2.1"),
)

_PPO_CACHE: dict[tuple[str, str, int], BaselinePPOAgent] = {}


class ManualActionSpec(BaseModel):
    compound: str = Field(default="NVP-BHG712")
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


def _build_backend() -> tuple[CellGemmaBackend, str]:
    """Use remote llama-server if CELLGEMMA_SERVER_URL is configured; else mock."""
    server_url = os.getenv("CELLGEMMA_SERVER_URL", "").strip()
    if server_url:
        backend = LlamaCppCellGemmaBackend(
            LlamaCppConfig(base_url=server_url, n_predict=1024, timeout_seconds=30.0)
        )
        if backend.health_check():
            return backend, "llamacpp"
    return MockCellGemmaBackend(), "mock"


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


def _get_trained_ppo(
    *,
    task_name: str,
    cell_line: str,
    seed: int,
    backend: CellGemmaBackend,
    max_steps: int,
) -> BaselinePPOAgent:
    cache_key = (task_name, cell_line, seed)
    if cache_key in _PPO_CACHE:
        return _PPO_CACHE[cache_key]

    train_env = _build_env(
        task_name=task_name,
        cell_line=cell_line,
        max_steps=max_steps,
        backend=backend,
        n_cells=8,
        n_rollouts=1,
    )
    ppo = BaselinePPOAgent(
        train_env,
        config=PPOConfig(
            hidden_dim=32,
            learning_rate=2e-3,
            entropy_coef=0.05,
            ppo_epochs=2,
            batch_episodes=4,
            seed=seed,
        ),
    )
    ppo.train(total_episodes=16, seed=seed)
    if len(_PPO_CACHE) >= 16:
        _PPO_CACHE.clear()
    _PPO_CACHE[cache_key] = ppo
    return ppo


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
    if not TEMPLATE_PATH.exists():
        raise HTTPException(status_code=500, detail="UI template not found.")
    return HTMLResponse(TEMPLATE_PATH.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    _, backend_name = _build_backend()
    return {
        "status": "ok",
        "version": getattr(cellgym, "__version__", "0.2.1"),
        "backend": backend_name,
        "tasks": ["thyroid_gpnmb", "sensitization", "pathway_discovery"],
    }


@app.post("/api/simulate", response_model=SimulateResponse)
def simulate(req: SimulateRequest) -> SimulateResponse:
    backend, backend_name = _build_backend()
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
            max_steps=req.max_steps,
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
        version=getattr(cellgym, "__version__", "0.2.1"),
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
