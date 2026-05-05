"""FastAPI route tests."""

from __future__ import annotations


def test_health() -> None:
    from fastapi.testclient import TestClient

    from api.app import app

    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_cell_types() -> None:
    from fastapi.testclient import TestClient

    from api.app import app

    client = TestClient(app)
    r = client.get("/context/cell-types")
    assert r.status_code == 200
    assert "keratinocyte" in r.json()


def test_evaluate_post() -> None:
    from fastapi.testclient import TestClient

    from api.app import app
    from celery.models.safety.safety_scorer import RibozymeIntegrityChecker

    core = RibozymeIntegrityChecker.HDV_CORE
    client = TestClient(app)
    rna = "AUGCCC" + core + "AAAA"
    r = client.post(
        "/evaluate",
        json={"sequence": "MKVLWAIVLFGDWGCVGC", "cell_type": "generic", "rna_sequence": rna},
    )
    assert r.status_code == 200
    body = r.json()
    assert "passes_safety_gate" in body
