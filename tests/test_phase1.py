"""Milestone 1 smoke tests: config validation, directory setup, and web shell API."""

from fastapi.testclient import TestClient

from app import app
from core.config import clear_config_cache, ensure_directories, load_config

client = TestClient(app)


def test_config_loads_and_weights_sum_to_one():
    clear_config_cache()
    cfg = load_config()
    risk = cfg["risk_scoring"]
    assert abs((risk["semantic_weight"] + risk["exact_weight"]) - 1.0) < 1e-6
    assert risk["thresholds"]["low_max"] == 30
    assert risk["thresholds"]["medium_max"] == 65
    assert cfg["semantic_matching"]["model_name"] == "sentence-transformers/all-MiniLM-L6-v2"


def test_ensure_directories_creates_required_paths():
    paths = ensure_directories()
    for key in ("raw_dir", "processed_dir", "references_dir", "private_refs_dir", "index_dir"):
        assert paths[key].exists()
        assert paths[key].is_dir()


def test_health_endpoint():
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["local_inference_only"] is True
    assert body["app"] == "CopyShield AI"


def test_public_config_endpoint_includes_disclaimer():
    res = client.get("/api/config")
    assert res.status_code == 200
    body = res.json()
    assert "Similarity is not proof of copyright infringement" in body["app"]["disclaimer"]
    assert body["exact_matching"]["shingle_sizes"] == [3, 5, 8]
    assert body["semantic_matching"]["default_top_k"] == 5
    assert body["semantic_matching"]["max_top_k"] == 10


def test_root_serves_html_shell():
    res = client.get("/")
    assert res.status_code == 200
    assert "CopyShield" in res.text
    assert "text/html" in res.headers["content-type"]


def test_unknown_api_route_returns_404():
    res = client.get("/api/does-not-exist")
    assert res.status_code == 404
