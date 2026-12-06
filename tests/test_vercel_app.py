"""Tests for Vercel ASGI entrypoint (api/index.py), editorial UI, and lightweight imports."""

from __future__ import annotations

import builtins
import importlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest
from api.index import TEMPLATE_PATH, app
from fastapi.testclient import TestClient


def test_vercel_editorial_ui_and_health() -> None:
    assert TEMPLATE_PATH.exists()
    assert TEMPLATE_PATH.stat().st_size < 40 * 1024

    client = TestClient(app)

    res_html = client.get("/")
    assert res_html.status_code == 200
    assert "#FF5500" in res_html.text
    assert 'id="trajChart"' in res_html.text
    assert "RL Virtual Lab" in res_html.text
    assert "Live CellGemma Studio" in res_html.text
    assert 'role="tablist"' in res_html.text
    assert 'href="https://sandeep4235-cellgemma.hf.space"' in res_html.text
    assert 'id="backendBadge">v0.2.2</span>' in res_html.text
    assert "· mock" not in res_html.text
    assert '${d.backend||"mock"}' not in res_html.text
    assert 'id="degradedBadge"' in res_html.text
    assert 'id="apiHealthDot" class="api-health-dot"' in res_html.text
    assert ".api-health-dot.ok{background:#16A34A;}" in res_html.text
    assert 'd.status==="ok"' in res_html.text
    assert "<iframe" not in res_html.text.lower()
    assert "<gradio-app" not in res_html.text.lower()
    assert 'if(isStudio&&!studioFrame)mountStudio();' in res_html.text

    # GGUF insights section inside #panelLab
    panel_lab = res_html.text.split('id="panelLab"', 1)[1].split('id="panelStudio"', 1)[0]
    assert 'href="https://huggingface.co/Sandeep4235/cellgemma-e4b-GGUF"' in panel_lab
    for variant in ("Q8_0", "Q6_K", "BF16"):
        assert variant in panel_lab
    assert "253 / 253" in panel_lab
    assert "0.543 [0.465, 0.622]" in panel_lab
    assert "0.527 [0.451, 0.606]" in panel_lab
    assert "0.528 [0.453, 0.606]" in panel_lab
    assert "CELLGEMMA_SERVER_URL=http://127.0.0.1:8080" in panel_lab

    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    payload = res_health.json()
    assert payload["status"] == "ok"
    assert payload["version"] == "0.2.2"
    assert payload["backend"] == "mock"
    assert payload["space_url"] == "https://sandeep4235-cellgemma.hf.space"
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
    assert d_manual["version"] == "0.2.2"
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


def test_vercel_health_degraded_llamacpp_reuse_and_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    import api.index as api_mod

    client = TestClient(api_mod.app)

    # 1. Unreachable CELLGEMMA_SERVER_URL surfaces degraded status on /api/health
    monkeypatch.setenv("CELLGEMMA_SERVER_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("CELLGEMMA_API_KEY", "test-secret-key")

    class _UnreachableClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def get(self, _path: str) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        def close(self) -> None:
            pass

    monkeypatch.setattr(httpx, "Client", _UnreachableClient)
    degraded_res = client.get("/api/health")
    assert degraded_res.status_code == 200
    degraded_data = degraded_res.json()
    assert degraded_data["status"] == "degraded"
    assert degraded_data["backend"] == "mock"
    assert degraded_data["backend_degraded"] is True

    # 2. Reachable CELLGEMMA_SERVER_URL reuses module-level client and sends Bearer header
    created_clients: list[dict[str, Any]] = []

    class _HealthyClient:
        def __init__(self, **kwargs: Any) -> None:
            created_clients.append(kwargs)

        def get(self, path: str) -> httpx.Response:
            assert path == "/health"
            return httpx.Response(200, json={"status": "ok"})

        def close(self) -> None:
            pass

    monkeypatch.setenv("CELLGEMMA_SERVER_URL", "http://127.0.0.1:18080")
    monkeypatch.setattr(httpx, "Client", _HealthyClient)
    ok_res_1 = client.get("/api/health")
    ok_res_2 = client.get("/api/health")
    assert ok_res_1.json()["status"] == "ok"
    assert ok_res_1.json()["backend"] == "llamacpp"
    assert ok_res_2.json()["backend_degraded"] is False
    assert len(created_clients) == 1
    assert created_clients[0]["headers"]["Authorization"] == "Bearer test-secret-key"

    # Cleanup cached backend before leaving test
    if api_mod._LLAMACPP_BACKEND_CACHE is not None:
        api_mod._LLAMACPP_BACKEND_CACHE[2].close()
        api_mod._LLAMACPP_BACKEND_CACHE = None


def test_vercel_ppo_cache_key_thread_safety_pretrained_and_xss_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import api.index as api_mod

    from cellgym.agents.baseline_ppo import BaselinePPOAgent

    api_mod._PPO_CACHE.clear()
    api_mod._PRETRAINED_TEMPLATE_CACHE.clear()
    client = TestClient(api_mod.app)

    # 0. Default POST /api/simulate hits bundled api/weights/*.npz without calling train()
    train_calls = {"count": 0}
    orig_train = BaselinePPOAgent.train

    def counted_train(self: BaselinePPOAgent, total_episodes: int = 40, *, seed: int = 42) -> list[float]:
        train_calls["count"] += 1
        return orig_train(self, total_episodes=total_episodes, seed=seed)

    monkeypatch.delenv("CELLGEMMA_PPO_WEIGHTS_DIR", raising=False)
    monkeypatch.setattr(BaselinePPOAgent, "train", counted_train)
    r_bundled = client.post(
        "/api/simulate",
        json={"task": "thyroid_gpnmb", "cell_line": "B-CPAP", "agent": "ppo", "seed": 42, "max_steps": 6},
    )
    assert r_bundled.status_code == 200
    assert train_calls["count"] == 0

    r_tpc1 = client.post(
        "/api/simulate",
        json={"task": "thyroid_gpnmb", "cell_line": "TPC-1", "agent": "ppo", "seed": 44, "max_steps": 6},
    )
    assert r_tpc1.status_code == 200
    assert train_calls["count"] == 0
    tpc1_body = r_tpc1.json()
    assert tpc1_body["task_solved"] is True
    assert len(tpc1_body["steps"]) >= 2
    assert tpc1_body["steps"][0]["assay"] != "VIABILITY_ONLY"
    assert tpc1_body["steps"][-1]["action"] == "DECLARE_RESISTANT"

    # Restore train and disable pretrained weights dir to exercise _PPO_CACHE fallback path
    monkeypatch.setattr(BaselinePPOAgent, "train", orig_train)
    monkeypatch.setenv("CELLGEMMA_PPO_WEIGHTS_DIR", "none")

    # 1. Cache key includes max_steps and backend_name
    r2 = client.post(
        "/api/simulate",
        json={"task": "thyroid_gpnmb", "cell_line": "B-CPAP", "agent": "ppo", "seed": 42, "max_steps": 2},
    )
    r5 = client.post(
        "/api/simulate",
        json={"task": "thyroid_gpnmb", "cell_line": "B-CPAP", "agent": "ppo", "seed": 42, "max_steps": 5},
    )
    assert r2.status_code == 200 and r5.status_code == 200
    assert ("thyroid_gpnmb", "B-CPAP", 42, 2, "mock") in api_mod._PPO_CACHE
    assert ("thyroid_gpnmb", "B-CPAP", 42, 5, "mock") in api_mod._PPO_CACHE

    # 2. Concurrent PPO simulations execute safely without sharing mutable rng/env
    def _run_sim(_idx: int) -> int:
        res = client.post(
            "/api/simulate",
            json={"task": "thyroid_gpnmb", "cell_line": "B-CPAP", "agent": "ppo", "seed": 42, "max_steps": 2},
        )
        return res.status_code

    with ThreadPoolExecutor(max_workers=4) as pool:
        statuses = list(pool.map(_run_sim, range(6)))
    assert statuses == [200] * 6

    # 3. Pre-trained .npz weights bypass synchronous training
    env = api_mod._build_env(
        task_name="thyroid_gpnmb",
        cell_line="B-CPAP",
        max_steps=3,
        backend=api_mod.MockCellGemmaBackend(),
    )
    agent = BaselinePPOAgent(env, config=api_mod._build_ppo_config(42))
    weights_path = agent.save_weights(tmp_path / "thyroid_gpnmb_B-CPAP.npz")
    assert weights_path.exists()

    monkeypatch.setenv("CELLGEMMA_PPO_WEIGHTS_DIR", str(tmp_path))
    monkeypatch.setattr(
        BaselinePPOAgent,
        "train",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("Should not train when .npz exists")),
    )
    r_pre = client.post(
        "/api/simulate",
        json={"task": "thyroid_gpnmb", "cell_line": "B-CPAP", "agent": "ppo", "seed": 11, "max_steps": 3},
    )
    assert r_pre.status_code == 200

    # 4. XSS compound strings are rejected by Pydantic & UI uses safe DOM rendering
    r_xss = client.post(
        "/api/simulate",
        json={
            "task": "thyroid_gpnmb",
            "cell_line": "B-CPAP",
            "agent": "manual",
            "max_steps": 1,
            "manual_action": {"compound": "<script>alert(1)</script>", "dosage": 1.0, "assay": "TARGETED_PANEL_50"},
        },
    )
    assert r_xss.status_code == 422

    html = TEMPLATE_PATH.read_text(encoding="utf-8")
    assert ".innerHTML" not in html
    assert "dosageSelect.disabled=isDeclare" in html
    assert "assaySelect.disabled=isDeclare" in html


def test_vercel_space_url_validation_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import api.index as api_mod

    client = TestClient(api_mod.app)

    # Valid https:// override is honored (with trailing slash normalized)
    monkeypatch.setenv("CELLGEMMA_SPACE_URL", "https://custom-cellgemma.hf.space/")
    res_custom = client.get("/api/health")
    assert res_custom.status_code == 200
    assert res_custom.json()["space_url"] == "https://custom-cellgemma.hf.space"

    # Non-https schemes and malformed URLs are rejected safely in favor of DEFAULT_SPACE_URL
    for unsafe_url in (
        "javascript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "http://insecure-space.example.com",
        "https://bad host with spaces",
        "relative/path",
    ):
        monkeypatch.setenv("CELLGEMMA_SPACE_URL", unsafe_url)
        res_bad = client.get("/api/health")
        assert res_bad.status_code == 200
        assert res_bad.json()["space_url"] == api_mod.DEFAULT_SPACE_URL
