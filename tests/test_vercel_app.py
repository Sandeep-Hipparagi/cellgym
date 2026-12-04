"""Phase 3 tests for Vercel ASGI entrypoint (api/index.py) and lightweight imports."""

from __future__ import annotations

import builtins
import importlib
import sys
from typing import Any

import pytest
from api.index import app
from fastapi.testclient import TestClient


def test_vercel_app_health_and_ui() -> None:
    client = TestClient(app)

    res_html = client.get("/")
    assert res_html.status_code == 200
    assert "CellGym Virtual Lab" in res_html.text

    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    payload = res_health.json()
    assert payload["status"] == "ok"
    assert payload["version"] == "0.2.1"
    assert payload["backend_mode"] == "mock"
    assert set(payload["available_tasks"]) >= {
        "sensitization",
        "pathway_discovery",
        "thyroid_gpnmb",
    }


def test_vercel_app_simulate_endpoints_and_bounds() -> None:
    client = TestClient(app)

    # 1. B-CPAP curated NVP-BHG712 + Marimastat succeeds
    r_bcpap = client.post(
        "/api/simulate",
        json={"task": "thyroid_gpnmb", "cell_line": "B-CPAP", "steps": 3, "seed": 42},
    )
    assert r_bcpap.status_code == 200
    data_bcpap = r_bcpap.json()
    assert data_bcpap["true_cell_line"] == "B-CPAP"
    assert data_bcpap["task_solved"] is True
    assert data_bcpap["total_return"] > 4.0
    assert data_bcpap["final_metrics"]["car_t_killing_efficiency"] >= 0.60

    # 2. TPC-1 curated protocol detects resistance and invokes DECLARE_RESISTANT
    r_tpc1 = client.post(
        "/api/simulate",
        json={"task": "thyroid_gpnmb", "cell_line": "TPC-1", "steps": 3, "seed": 42},
    )
    assert r_tpc1.status_code == 200
    data_tpc1 = r_tpc1.json()
    assert data_tpc1["true_cell_line"] == "TPC-1"
    assert data_tpc1["task_solved"] is True
    assert any(s["declared_resistant"] for s in data_tpc1["steps"])

    # 3. Steps bound (> 10) rejected with 422
    r_bad = client.post(
        "/api/simulate",
        json={"task": "thyroid_gpnmb", "steps": 25},
    )
    assert r_bad.status_code == 422


def test_minimal_environment_without_heavy_optional_packages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify api/index.py and cellgym work even when torch/transformers/anndata/scipy are absent."""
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
        json={"task": "sensitization", "steps": 3, "seed": 7},
    )
    assert resp.status_code == 200
    assert resp.json()["task_solved"] is True
