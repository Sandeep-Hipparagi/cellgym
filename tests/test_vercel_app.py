"""Tests for Vercel ASGI entrypoint (api/index.py), editorial UI, and lightweight imports."""

from __future__ import annotations

import builtins
import importlib
import sys
from pathlib import Path
from typing import Any

import pytest
from api.index import TEMPLATE_PATH, app
from fastapi.testclient import TestClient


def test_vercel_editorial_ui_and_health() -> None:
    assert TEMPLATE_PATH.exists()
    assert TEMPLATE_PATH.stat().st_size < 15 * 1024

    client = TestClient(app)

    res_html = client.get("/")
    assert res_html.status_code == 200
    assert "#FF5500" in res_html.text
    assert 'id="trajChart"' in res_html.text

    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    payload = res_health.json()
    assert payload["status"] == "ok"
    assert payload["version"] == "0.2.1"
    assert payload["backend"] == "mock"
    assert "thyroid_gpnmb" in payload["tasks"]


def test_vercel_simulate_contract_ppo_random_and_manual() -> None:
    client = TestClient(app)

    # 1. Manual protocol on B-CPAP with NVP-BHG712 (5.0 uM) solves sensitization
    r_manual = client.post(
        "/api/simulate",
        json={
            "task": "thyroid_gpnmb",
            "cell_line": "B-CPAP",
            "agent": "manual",
            "seed": 42,
            "max_steps": 2,
            "manual_action": {
                "compound": "NVP-BHG712",
                "dosage": 5.0,
                "assay": "TARGETED_PANEL_50",
            },
        },
    )
    assert r_manual.status_code == 200
    d_manual = r_manual.json()
    assert d_manual["version"] == "0.2.1"
    assert d_manual["backend"] == "mock"
    assert d_manual["true_cell_line"] == "B-CPAP"
    assert d_manual["final_gpnmb_fc"] >= 2.0
    assert d_manual["final_car_t_killing"] >= 0.60
    assert d_manual["task_solved"] is True
    assert d_manual["outcome_label"] == "SOLVED"
    assert len(d_manual["steps"]) >= 1
    assert d_manual["steps"][0]["action"] == "NVP-BHG712"

    # 2. PPO & random agents on random_blinded return valid contract schema
    for agent_name in ("ppo", "random"):
        r_agent = client.post(
            "/api/simulate",
            json={
                "task": "thyroid_gpnmb",
                "cell_line": "random_blinded",
                "agent": agent_name,
                "seed": 42,
                "max_steps": 6,
            },
        )
        assert r_agent.status_code == 200
        d = r_agent.json()
        assert d["cohort_requested"] == "random_blinded"
        assert d["true_cell_line"] in {"B-CPAP", "IHH-4", "TPC-1"}
        assert 0.0 <= d["final_viability"] <= 1.0
        assert 0.0 <= d["budget_saved_pct"] <= 100.0
        assert 1 <= len(d["steps"]) <= 6

    # 3. max_steps > 10 rejected with 422
    r_bad = client.post(
        "/api/simulate",
        json={"task": "thyroid_gpnmb", "max_steps": 25},
    )
    assert r_bad.status_code == 422


def test_minimal_environment_without_heavy_optional_packages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify api/index.py works when torch/transformers/anndata/pandas/pyarrow/scipy are absent."""
    blocked = {"torch", "transformers", "anndata", "pandas", "pyarrow", "scipy"}
    real_import = builtins.__import__

    def guarded_import(
        name: str,
        globals_: dict[str, Any] | None = None,
        locals_: dict[str, Any] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        top = name.split(".")[0]
        if top in blocked:
            raise ImportError(f"Blocked optional heavy dependency in minimal env test: {name}")
        return real_import(name, globals_, locals_, fromlist, level)

    for mod_name in list(sys.modules):
        if mod_name == "cellgym" or mod_name.startswith(("cellgym.", "api.")):
            sys.modules.pop(mod_name, None)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    api_mod = importlib.import_module("api.index")
    client = TestClient(api_mod.app)
    resp = client.post(
        "/api/simulate",
        json={"task": "thyroid_gpnmb", "cell_line": "TPC-1", "agent": "manual", "max_steps": 1},
    )
    assert resp.status_code == 200
    assert Path(api_mod.TEMPLATE_PATH).exists()
