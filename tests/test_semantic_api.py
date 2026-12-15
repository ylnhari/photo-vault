from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    import api
    return TestClient(api.app)


def test_semantic_status_does_not_load_inference(client):
    with patch("semantic_store.status", return_value={"ready": False, "job": {"running": False}}):
        response = client.get("/api/semantic/status")
    assert response.status_code == 200
    assert response.json()["ready"] is False


def test_semantic_mode_and_generation_reach_backend(client):
    result = {"results": [], "generation": "g", "preview": False}
    with patch("semantic_store.search", return_value=result) as search:
        response = client.post("/api/semantic/search", json={"q": "red umbrella", "mode": "image", "filters": {"year": "2024"}, "generation": "g"})
    assert response.status_code == 200
    assert search.call_args.kwargs["mode"] == "image"
    assert search.call_args.kwargs["filters"] == {"year": "2024"}
    assert search.call_args.kwargs["generation"] == "g"


def test_semantic_unavailable_is_not_empty_result(client):
    from semantic_store import SemanticUnavailable
    with patch("semantic_store.search", side_effect=SemanticUnavailable("Index is unavailable")):
        response = client.post("/api/semantic/search", json={"q": "lake"})
    assert response.status_code == 503
    assert "results" not in response.json()


def test_semantic_bad_filter_returns_422(client):
    with patch("semantic_store.search", side_effect=ValueError("Unsupported search filter")):
        response = client.post("/api/semantic/search", json={"q": "lake", "filters": {"bogus": "x"}})
    assert response.status_code == 422


def test_semantic_duplicate_build_is_409(client):
    from semantic_store import BuildConflict
    with patch("semantic_store.start", side_effect=BuildConflict("Already running")):
        assert client.post("/api/semantic/start").status_code == 409


def test_evaluation_unknown_session_is_404(client):
    with patch("semantic_store.evaluation", side_effect=KeyError("missing")):
        assert client.get("/api/semantic/evaluation/no-such-evaluation").status_code == 404


def test_evaluation_negative_grade_is_422(client):
    with patch("semantic_store.evaluation", side_effect=ValueError("Invalid grade")):
        assert client.put("/api/semantic/evaluation/test", json={"judgments": {"photo": -1}}).status_code == 422


@pytest.mark.parametrize("payload", [{"q": ""}, {"q": "x", "top_k": 1000}, {"q": "x", "filters": []}])
def test_semantic_rejects_malformed_request_without_inference(client, payload):
    with patch("semantic_store.search") as search:
        assert client.post("/api/semantic/search", json=payload).status_code == 422
        search.assert_not_called()


def test_legacy_search_preserves_zero_person_count(client):
    with patch("api.search_images", return_value={"ids": [[]], "metadatas": [[]]}) as search, patch("api._missing_ids_cached", return_value=set()):
        response = client.post("/api/search", json={"q": "lake", "filters": {"person_count": 0}})
    assert response.status_code == 200
    assert search.call_args.kwargs["filters"] == {"person_count": 0}


def test_legacy_search_rejects_nonobject_get_filter(client):
    assert client.get('/api/search', params={"filters": '["weather"]'}).status_code == 400


def test_smart_search_uses_complete_visual_index_without_legacy_import_or_missing_scan(client):
    response = {"ids": [["photo"]], "metadatas": [[{"path": "/synthetic/photo.jpg", "caption": "Red bicycle"}]],
                "search_engine": "local_multimodal", "stale": False}
    with patch("semantic_store.has_active_index", return_value=True), \
         patch("semantic_store.legacy_search", return_value=response), \
         patch("api.search_images") as legacy, patch("api._missing_ids_cached") as scan:
        result = client.post("/api/search", json={"q": "red bicycle"})
    assert result.status_code == 200
    assert result.json()["search_engine"] == "local_multimodal"
    assert result.json()["results"][0]["exists"] is True
    legacy.assert_not_called()
    scan.assert_not_called()


def test_smart_search_does_not_activate_staged_index(client):
    with patch("semantic_store.has_active_index", return_value=False), \
         patch("api.search_images", return_value={"ids": [[]], "metadatas": [[]]}) as legacy, \
         patch("api._missing_ids_cached", return_value=set()):
        result = client.post("/api/search", json={"q": "beach"})
    assert result.status_code == 200
    legacy.assert_called_once()
