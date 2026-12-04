"""Lightweight FastAPI ASGI entrypoint for Vercel serverless deployment of CellGym."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

_ROOT_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = _ROOT_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cellgym import (  # noqa: E402
    AssayReadoutType,
    BioLabEnv,
    CellGemmaBackend,
    InterventionType,
    LlamaCppCellGemmaBackend,
    LlamaCppConfig,
    MockCellGemmaBackend,
    RewardRegistry,
    __version__,
    load_config,
)
from cellgym.agents.random_agent import RandomAgent  # noqa: E402
from cellgym.envs.tasks.thyroid_gpnmb import THYROID_CELL_LINES  # noqa: E402

app = FastAPI(
    title="CellGym Virtual Lab",
    version=__version__,
    description=(
        "Biologically grounded RL virtual laboratory powered by CellGemma "
        "(Gymnasium POMDP simulator + Thyroid GPNMB benchmark API)."
    ),
)


class StepActionInput(BaseModel):
    """Explicit intervention + assay step submitted to POST /api/simulate."""

    intervention_type: InterventionType = InterventionType.SMALL_MOLECULE
    target_id_or_smiles: str = "NVP-BHG712"
    dosage_level: float = Field(default=0.65, ge=0.0, le=2.0)
    assay_readout_type: Literal[
        "viability_only", "targeted_panel_50", "bulk_rna_seq", "full_scrna_seq"
    ] = "targeted_panel_50"


class SimulateRequest(BaseModel):
    """Bounded rollout request for serverless simulation."""

    task: Literal["sensitization", "pathway_discovery", "thyroid_gpnmb"] = "thyroid_gpnmb"
    cell_line: str | None = None
    steps: int = Field(default=3, ge=1, le=10)
    strategy: Literal["curated_protocol", "random_baseline"] = "curated_protocol"
    seed: int = Field(default=42, ge=0, le=100000)
    actions: list[StepActionInput] | None = Field(default=None, max_length=10)


_ASSAY_NAME_MAP: dict[str, AssayReadoutType] = {
    "viability_only": AssayReadoutType.VIABILITY_ONLY,
    "targeted_panel_50": AssayReadoutType.TARGETED_PANEL_50,
    "bulk_rna_seq": AssayReadoutType.BULK_RNA_SEQ,
    "full_scrna_seq": AssayReadoutType.FULL_SCRNA_SEQ,
}


def _create_backend() -> tuple[CellGemmaBackend, str]:
    server_url = os.environ.get("CELLGEMMA_SERVER_URL", "").strip()
    if server_url:
        return (
            LlamaCppCellGemmaBackend(
                LlamaCppConfig(base_url=server_url, n_predict=1024, max_retries=1)
            ),
            "llamacpp",
        )
    return MockCellGemmaBackend(), "mock"


def _default_protocol(
    task: str,
    true_cell_line: str,
) -> list[StepActionInput]:
    if task == "pathway_discovery":
        return [
            StepActionInput(
                intervention_type=InterventionType.CRISPR,
                target_id_or_smiles="CRISPR:MYC+STAT3",
                dosage_level=0.85,
                assay_readout_type="bulk_rna_seq",
            )
        ]
    if task == "sensitization":
        return [
            StepActionInput(
                intervention_type=InterventionType.SMALL_MOLECULE,
                target_id_or_smiles="trametinib",
                dosage_level=0.55,
                assay_readout_type="targeted_panel_50",
            ),
            StepActionInput(
                intervention_type=InterventionType.CYTOKINE,
                target_id_or_smiles="IFNG",
                dosage_level=0.50,
                assay_readout_type="targeted_panel_50",
            ),
            StepActionInput(
                intervention_type=InterventionType.SMALL_MOLECULE,
                target_id_or_smiles="vorinostat",
                dosage_level=0.45,
                assay_readout_type="targeted_panel_50",
            ),
        ]
    # thyroid_gpnmb: run diagnostic panel assay + NVP-BHG712; declare resistant if TPC-1
    if true_cell_line.upper() == "TPC-1":
        return [
            StepActionInput(
                intervention_type=InterventionType.SMALL_MOLECULE,
                target_id_or_smiles="NVP-BHG712",
                dosage_level=0.65,
                assay_readout_type="targeted_panel_50",
            ),
            StepActionInput(
                intervention_type=InterventionType.DECLARE_RESISTANT,
                target_id_or_smiles="DECLARE_RESISTANT",
                dosage_level=0.0,
                assay_readout_type="viability_only",
            ),
        ]
    return [
        StepActionInput(
            intervention_type=InterventionType.SMALL_MOLECULE,
            target_id_or_smiles="NVP-BHG712",
            dosage_level=0.75,
            assay_readout_type="targeted_panel_50",
        ),
        StepActionInput(
            intervention_type=InterventionType.SMALL_MOLECULE,
            target_id_or_smiles="Marimastat",
            dosage_level=0.65,
            assay_readout_type="targeted_panel_50",
        ),
    ]


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Return service health, CellGym version, active backend mode, and available tasks."""
    _, backend_mode = _create_backend()
    return {
        "status": "ok",
        "version": __version__,
        "backend_mode": backend_mode,
        "available_tasks": list(RewardRegistry.available()),
        "thyroid_cell_lines": [*THYROID_CELL_LINES, "random_blinded"],
    }


@app.post("/api/simulate")
def simulate(req: SimulateRequest) -> dict[str, Any]:
    """Execute a bounded deterministic rollout (<= 10 steps) in BioLabEnv."""
    budget_name = "strict_discovery" if req.task == "pathway_discovery" else "standard_lab"
    cfg = load_config(task_name=req.task, noise_name="scrna_realistic", budget_name=budget_name)
    cfg.environment.n_cells = 16
    cfg.environment.max_steps = min(cfg.environment.max_steps, 10)
    cfg.budgets.max_steps = cfg.environment.max_steps
    cfg.backend.n_rollouts_uncertainty = 2

    if req.cell_line:
        cfg.task.baseline_profile = req.cell_line

    backend, backend_mode = _create_backend()
    env = BioLabEnv(config=cfg, backend=backend)

    reset_options: dict[str, Any] = {}
    if req.cell_line:
        reset_options["cell_line"] = req.cell_line

    obs, reset_info = env.reset(seed=req.seed, options=reset_options or None)
    true_cell_line = str(reset_info.get("true_cell_line", reset_info.get("baseline_profile", "")))

    trace: list[dict[str, Any]] = []
    total_return = 0.0
    last_info: dict[str, Any] = reset_info
    random_agent = RandomAgent(env, seed=req.seed)

    planned_actions = req.actions
    if planned_actions is None and req.strategy == "curated_protocol":
        planned_actions = _default_protocol(req.task, true_cell_line)

    max_iters = min(req.steps, 10)
    for step_idx in range(max_iters):
        if planned_actions is not None:
            if step_idx >= len(planned_actions):
                break
            act_in = planned_actions[step_idx]
            obs, reward, terminated, truncated, info = env.step_custom(
                intervention_type=act_in.intervention_type,
                target_id_or_smiles=act_in.target_id_or_smiles,
                dosage_level=act_in.dosage_level,
                assay_readout_type=_ASSAY_NAME_MAP[act_in.assay_readout_type],
            )
        else:
            rand_act = random_agent.act(obs, deterministic=False)
            obs, reward, terminated, truncated, info = env.step(rand_act)

        total_return += float(reward)
        last_info = info
        metrics = info["task_metrics"]
        ood = info["ood_assessment"]
        receipt = info["budget_receipt"]
        residuals = [
            f"{'+' if r.direction == 1 else '-'}{r.gene}"
            for r in info.get("ranked_residuals", ())[:12]
        ]

        trace.append(
            {
                "step": step_idx + 1,
                "intervention_class": info["intervention_class"],
                "target_id": info["target_id"],
                "dosage_normalized": round(float(info["dosage_normalized"]), 3),
                "assay_type": info["assay_type"],
                "reward": round(float(reward), 4),
                "viability": round(float(metrics.get("viability", 0.0)), 4),
                "gpnmb_delta": round(float(metrics["gpnmb_delta"]), 4)
                if "gpnmb_delta" in metrics
                else None,
                "car_t_killing_efficiency": round(float(metrics["car_t_killing_efficiency"]), 4)
                if "car_t_killing_efficiency" in metrics
                else None,
                "epistemic_uncertainty": round(float(ood.epistemic_uncertainty), 4),
                "is_ood": bool(ood.is_ood),
                "declared_resistant": bool(info.get("declared_resistant", False)),
                "protocol_violation": bool(info.get("protocol_violation", False)),
                "remaining_budget_usd": round(float(receipt.remaining_budget_usd), 2),
                "top_residuals": residuals,
            }
        )
        if terminated or truncated:
            break

    final_receipt = last_info.get("budget_receipt")
    remaining_budget = (
        float(final_receipt.remaining_budget_usd)
        if final_receipt is not None
        else float(last_info.get("remaining_budget_usd", 0.0))
    )
    elapsed_hours = (
        float(final_receipt.elapsed_hours)
        if final_receipt is not None
        else float(last_info.get("elapsed_hours", 0.0))
    )
    return {
        "version": __version__,
        "task": req.task,
        "true_cell_line": true_cell_line,
        "backend_mode": backend_mode,
        "task_solved": bool(last_info.get("task_solved", False)),
        "total_return": round(total_return, 4),
        "remaining_budget_usd": round(remaining_budget, 2),
        "elapsed_hours": round(elapsed_hours, 1),
        "assays_run": list(last_info.get("assays_run", [])),
        "final_metrics": {
            k: round(float(v), 4) for k, v in last_info.get("task_metrics", {}).items()
        },
        "steps": trace,
    }


_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CellGym — CellGemma RL Virtual Lab</title>
  <style>
    :root {
      --bg: #0b1020; --panel: #131a2e; --border: #253052;
      --text: #e6ecff; --muted: #93a1c6; --accent: #4f9cf9; --ok: #34d399; --warn: #fbbf24;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5; padding: 2rem 1rem;
    }
    .wrap { max-width: 960px; margin: 0 auto; }
    h1 { margin: 0 0 0.25rem; font-size: 1.85rem; }
    .sub { color: var(--muted); margin-bottom: 1.5rem; }
    .card {
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 12px; padding: 1.25rem; margin-bottom: 1.25rem;
    }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 0.9rem; }
    label { display: block; font-size: 0.8rem; color: var(--muted); margin-bottom: 0.3rem; }
    select, input, button {
      width: 100%; padding: 0.55rem 0.7rem; border-radius: 8px;
      border: 1px solid var(--border); background: #0d1426; color: var(--text); font-size: 0.95rem;
    }
    button {
      background: var(--accent); color: #081124; font-weight: 600;
      border: none; cursor: pointer; margin-top: 1.3rem;
    }
    button:hover { opacity: 0.92; }
    .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 0.75rem; }
    .kpi { background: #0d1426; border: 1px solid var(--border); border-radius: 8px; padding: 0.75rem; }
    .kpi .k { font-size: 0.75rem; color: var(--muted); }
    .kpi .v { font-size: 1.2rem; font-weight: 700; margin-top: 0.15rem; }
    table { width: 100%; border-collapse: collapse; font-size: 0.88rem; margin-top: 0.75rem; }
    th, td { text-align: left; padding: 0.5rem; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; }
    code { background: #0d1426; padding: 0.15rem 0.35rem; border-radius: 4px; font-size: 0.82rem; }
    .ok { color: var(--ok); } .warn { color: var(--warn); }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>CellGym Virtual Lab</h1>
    <div class="sub">
      Biologically grounded Gymnasium POMDP powered by <code>google/cellgemma-e4b</code> priors &amp;
      5-Layer Biological Fidelity Engine.
    </div>

    <div class="card">
      <div class="grid">
        <div>
          <label for="task">Benchmark Task</label>
          <select id="task">
            <option value="thyroid_gpnmb" selected>thyroid_gpnmb (Prospective CAR T)</option>
            <option value="sensitization">sensitization (Melanoma GPNMB)</option>
            <option value="pathway_discovery">pathway_discovery (CRISPR)</option>
          </select>
        </div>
        <div>
          <label for="cell_line">Cell Line / Cohort</label>
          <select id="cell_line">
            <option value="B-CPAP">B-CPAP (Sensitive)</option>
            <option value="IHH-4">IHH-4 (NVP-BHG712)</option>
            <option value="TPC-1">TPC-1 (CAR T Resistant)</option>
            <option value="random_blinded">random_blinded (POMDP)</option>
            <option value="">Task Default</option>
          </select>
        </div>
        <div>
          <label for="strategy">Policy Strategy</label>
          <select id="strategy">
            <option value="curated_protocol" selected>Curated Protocol</option>
            <option value="random_baseline">Random Baseline</option>
          </select>
        </div>
        <div>
          <label for="steps">Max Steps (1-10)</label>
          <input id="steps" type="number" min="1" max="10" value="3" />
        </div>
        <div>
          <button id="runBtn" onclick="runSim()">Run Simulation</button>
        </div>
      </div>
    </div>

    <div id="results" class="card" style="display:none;">
      <div class="kpis" id="kpis"></div>
      <table>
        <thead>
          <tr>
            <th>Step</th><th>Action / Target</th><th>Class</th><th>Assay</th>
            <th>Reward</th><th>Viability</th><th>GPNMB &Delta;</th><th>CAR T</th><th>Top Residuals</th>
          </tr>
        </thead>
        <tbody id="traceBody"></tbody>
      </table>
    </div>
  </div>

  <script>
    async function runSim() {
      const btn = document.getElementById("runBtn");
      btn.disabled = true; btn.textContent = "Running...";
      try {
        const payload = {
          task: document.getElementById("task").value,
          cell_line: document.getElementById("cell_line").value || null,
          strategy: document.getElementById("strategy").value,
          steps: Number(document.getElementById("steps").value || 3)
        };
        const res = await fetch("/api/simulate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        const m = data.final_metrics || {};
        const kpis = [
          ["True Line", data.true_cell_line || "-"],
          ["Task Solved", data.task_solved ? "YES" : "NO"],
          ["Total Return", data.total_return],
          ["Viability", m.viability ?? "-"],
          ["GPNMB FC", m.gpnmb_fold_change ? m.gpnmb_fold_change + "x" : (m.primary_biomarker ?? "-")],
          ["CAR T Killing", m.car_t_killing_efficiency ?? "-"],
          ["Budget Left", "$" + data.remaining_budget_usd]
        ];
        document.getElementById("kpis").innerHTML = kpis.map(
          ([k, v]) => `<div class="kpi"><div class="k">${k}</div><div class="v">${v}</div></div>`
        ).join("");
        document.getElementById("traceBody").innerHTML = data.steps.map(s => `
          <tr>
            <td>${s.step}</td>
            <td><code>${s.target_id}</code></td>
            <td>${s.intervention_class}</td>
            <td>${s.assay_type}</td>
            <td>${s.reward}</td>
            <td>${s.viability}</td>
            <td>${s.gpnmb_delta ?? "-"}</td>
            <td>${s.car_t_killing_efficiency ?? "-"}</td>
            <td><code>${(s.top_residuals || []).slice(0, 5).join(" ")}</code></td>
          </tr>
        `).join("");
        document.getElementById("results").style.display = "block";
      } finally {
        btn.disabled = false; btn.textContent = "Run Simulation";
      }
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve the interactive CellGym Virtual Lab demo UI."""
    return HTMLResponse(content=_HTML_PAGE)
