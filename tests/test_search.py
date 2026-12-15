import json
import pytest
from unittest.mock import patch, MagicMock


@pytest.fixture(autouse=True)
def _active_test_embedding_profile():
    """Search text tests use a synthetic active profile unless a test overrides it."""
    profile = {"active_model": "test-model", "models": {
        "test-model": {"source": "lm_studio", "dimension": 1, "profile_id": "test-profile"}
    }}
    with patch("search.get_registry", return_value=profile):
        yield


# ── build_where_clause ────────────────────────────────────────────────────────

def test_where_empty_dict_returns_none():
    from search import build_where_clause
    assert build_where_clause({}) is None


def test_where_all_values_returns_none():
    from search import build_where_clause
    assert build_where_clause({"weather": "All", "scene": "All"}) is None


def test_where_single_filter_no_and():
    from search import build_where_clause
    result = build_where_clause({"weather": "sunny"})
    assert result == {"weather": {"$eq": "sunny"}}
    assert "$and" not in result


def test_where_multiple_filters_uses_and():
    from search import build_where_clause
    result = build_where_clause({"weather": "sunny", "scene": "outdoor"})
    assert "$and" in result
    assert len(result["$and"]) == 2


# ── _active_collection ───────────────────────────────────────────────────────

def test_active_collection_degrades_gracefully_with_no_model_selected():
    """db.collection() raises ValueError when no active model is configured
    (so embedding/indexing code can't silently write into an ungoverned
    fallback collection) — but search must still degrade to "no results yet"
    for a fresh install rather than 500ing, so _active_collection opts into
    the allow_default fallback explicitly."""
    from search import _active_collection

    with patch("search.db.collection") as mock_collection:
        _active_collection()
        mock_collection.assert_called_once_with(allow_default=True)


def test_where_skips_empty_string_values():
    from search import build_where_clause
    result = build_where_clause({"weather": "sunny", "scene": ""})
    assert result == {"weather": {"$eq": "sunny"}}


def test_where_skips_none_values():
    from search import build_where_clause
    result = build_where_clause({"weather": "sunny", "scene": None})
    assert result == {"weather": {"$eq": "sunny"}}


def test_where_three_filters():
    from search import build_where_clause
    result = build_where_clause({"weather": "sunny", "scene": "outdoor", "mood": "happy"})
    assert "$and" in result
    assert len(result["$and"]) == 3


def test_where_coerces_person_count_to_int():
    from search import build_where_clause
    result = build_where_clause({"person_count": "2"})
    assert result == {"person_count": {"$eq": 2}}


def test_where_rejects_unparseable_person_count():
    from search import build_where_clause
    with pytest.raises(ValueError, match="person_count"):
        build_where_clause({"person_count": "many"})


def test_where_rejects_unsupported_filter_key():
    from search import build_where_clause
    with pytest.raises(ValueError, match="unsupported search filter"):
        build_where_clause({"embedding_model": "other-model"})


@pytest.mark.parametrize("filters", [
    {"person_count": -1},
    {"person_count": True},
    {"year": 2024},
    {"year": "24"},
    {"month": "13"},
    {"month": "1"},
])
def test_where_rejects_malformed_values(filters):
    from search import build_where_clause
    with pytest.raises(ValueError):
        build_where_clause(filters)


def test_where_preserves_zero_person_count_and_unknown_date_values():
    from search import build_where_clause
    result = build_where_clause({"person_count": "0", "year": "unknown", "month": "unknown"})
    assert result == {"$and": [
        {"person_count": {"$eq": 0}},
        {"year": {"$eq": "unknown"}},
        {"month": {"$eq": "unknown"}},
    ]}


# ── search_images ─────────────────────────────────────────────────────────────

def _mock_collection(count=0, query_result=None):
    col = MagicMock()
    col.count.return_value = count
    col.query.return_value = query_result or {"ids": [[]], "metadatas": [[]]}
    return col


def test_search_empty_collection():
    from search import search_images
    mock_col = _mock_collection(count=0)
    mock_client = MagicMock()
    mock_client.get_or_create_collection.return_value = mock_col

    with patch("search.db.collection", return_value=mock_col), \
         patch("search.get_active_model", return_value="test-model"), \
         patch("search.get_embedding", return_value=([0.1, 0.2], "test-model", "lm_studio")):
        result = search_images("beach")

    assert result == {"ids": [[]], "metadatas": [[]]}
    mock_col.query.assert_not_called()


def test_blank_unfiltered_browse_does_not_call_embedding_provider():
    from search import search_images
    mock_col = _mock_collection(count=3)
    mock_col.get.return_value = {"ids": ["a", "b"], "metadatas": [{}, {}]}
    with patch("search.db.collection", return_value=mock_col), \
         patch("search.get_embedding") as embed:
        result = search_images("")
    assert result["ids"] == [["a", "b"]]
    embed.assert_not_called()
    mock_col.query.assert_not_called()


def test_search_returns_none_when_embedding_fails():
    from search import search_images
    mock_col = _mock_collection(count=5)
    mock_client = MagicMock()
    mock_client.get_or_create_collection.return_value = mock_col

    with patch("search.db.collection", return_value=mock_col), \
         patch("search.get_active_model", return_value="test-model"), \
         patch("search.get_embedding", return_value=(None, "", "error")):
        result = search_images("beach")

    assert result is None


def test_search_passes_where_clause():
    from search import search_images
    mock_col = _mock_collection(count=10, query_result={"ids": [["id1"]], "metadatas": [[{"path": "/a.jpg"}]]})
    mock_client = MagicMock()
    mock_client.get_or_create_collection.return_value = mock_col

    with patch("search.db.collection", return_value=mock_col), \
         patch("search.get_active_model", return_value="test-model"), \
         patch("search.get_embedding", return_value=([0.1], "test-model", "lm_studio")):
        search_images("beach", filters={"weather": "sunny"})

    call_kwargs = mock_col.query.call_args[1]
    assert call_kwargs.get("where") == {"weather": {"$eq": "sunny"}}


def test_search_no_where_when_all_filters():
    from search import search_images
    mock_col = _mock_collection(count=10, query_result={"ids": [["id1"]], "metadatas": [[{"path": "/a.jpg"}]]})
    mock_client = MagicMock()
    mock_client.get_or_create_collection.return_value = mock_col

    with patch("search.db.collection", return_value=mock_col), \
         patch("search.get_active_model", return_value="test-model"), \
         patch("search.get_embedding", return_value=([0.1], "test-model", "lm_studio")):
        search_images("beach", filters={"weather": "All"})

    call_kwargs = mock_col.query.call_args[1]
    assert call_kwargs.get("where") is None


@pytest.mark.parametrize("filter_error", [
    ValueError("invalid where"),
    __import__("chromadb.errors", fromlist=["InvalidArgumentError"]).InvalidArgumentError("invalid where"),
])
def test_search_never_retries_without_where_when_provider_rejects_filter(filter_error):
    """A provider filter rejection propagates; it never triggers a broader retry."""
    from search import search_images
    mock_col = MagicMock()
    mock_col.count.return_value = 5
    mock_col.query.side_effect = filter_error

    with patch("search.db.collection", return_value=mock_col), \
         patch("search.get_active_model", return_value="test-model"), \
         patch("search.get_embedding", return_value=([0.1], "test-model", "lm_studio")), \
         pytest.raises(type(filter_error)):
        search_images("beach", filters={"weather": "sunny"})

    assert mock_col.query.call_count == 1
    assert mock_col.query.call_args.kwargs["where"] == {"weather": {"$eq": "sunny"}}


def test_search_propagates_non_filter_errors():
    """A query failure unrelated to the where clause (e.g. a connection
    error) must NOT be silently downgraded to an unfiltered query — that
    would look like the filter applied when it didn't."""
    from search import search_images
    mock_col = MagicMock()
    mock_col.count.return_value = 5
    mock_col.query.side_effect = RuntimeError("connection reset")

    with patch("search.db.collection", return_value=mock_col), \
         patch("search.get_active_model", return_value="test-model"), \
         patch("search.get_embedding", return_value=([0.1], "test-model", "lm_studio")), \
         pytest.raises(RuntimeError):
        search_images("beach", filters={"weather": "sunny"})


def test_search_filters_by_person():
    """With a text query + person, results are intersected with the person's ANN matches."""
    from search import search_images
    ids = ["img1", "img2"]
    metas = [{"path": "/img1.jpg"}, {"path": "/img2.jpg"}]
    mock_col = _mock_collection(count=2, query_result={"ids": [["img1"]], "metadatas": [[metas[0]] ]})

    with patch("search.db.collection", return_value=mock_col), \
         patch("search.get_active_model", return_value="test-model"), \
         patch("search.get_embedding", return_value=([0.1], "test-model", "lm_studio")), \
         patch("search.get_person_embedding", return_value=[1.0, 0.0]), \
         patch("search.query_person_faces", return_value={"img1"}):
        result = search_images("beach", person="Alice")

    assert result["ids"][0] == ["img1"]
    assert len(result["metadatas"][0]) == 1
    assert mock_col.query.call_args.kwargs["ids"] == ["img1"]


def test_search_person_only_returns_all_matches():
    """Person + no query/filters → fetch all the person's photos from the face index."""
    from search import search_images
    mock_col = _mock_collection(count=5)
    mock_col.get.return_value = {"ids": ["img1", "img3"], "metadatas": [{"path": "/1"}, {"path": "/3"}]}

    with patch("search.db.collection", return_value=mock_col), \
         patch("search.get_active_model", return_value="test-model"), \
         patch("search.get_person_embedding", return_value=[1.0, 0.0]), \
         patch("search.query_person_faces", return_value={"img1", "img3"}):
        result = search_images("", person="Alice")

    assert set(result["ids"][0]) == {"img1", "img3"}
    mock_col.get.assert_called_once()


def test_filter_only_person_browse_constrains_get_before_browse_limit():
    from search import search_images
    mock_col = _mock_collection(count=10001)
    mock_col.get.return_value = {"ids": ["person-match"], "metadatas": [{"weather": "sunny"}]}
    with patch("search.db.collection", return_value=mock_col), \
         patch("search.get_person_embedding", return_value=[1.0, 0.0]), \
         patch("search.query_person_faces", return_value={"person-match", "another-match"}):
        result = search_images("", filters={"weather": "sunny"}, person="A")
    kwargs = mock_col.get.call_args.kwargs
    assert kwargs["ids"] == ["another-match", "person-match"]
    assert kwargs["limit"] == 10000
    assert result["ids"][0] == ["person-match"]


def test_search_uses_active_model_collection():
    from search import search_images
    mock_col = _mock_collection(count=3, query_result={"ids": [["id1"]], "metadatas": [[{"path": "/a.jpg"}]]})
    mock_client = MagicMock()
    mock_client.get_or_create_collection.return_value = mock_col

    # Let the real db.collection() run so the model→collection-name derivation
    # is exercised; only the underlying client is mocked.
    with patch("db.client", return_value=mock_client), \
         patch("search.get_registry", return_value={"active_model": "my-embed-model", "models": {
             "my-embed-model": {"source": "lm_studio", "dimension": 1}
         }}), \
         patch("search.get_embedding", return_value=([0.1], "my-embed-model", "lm_studio")):
        search_images("test")

    col_name_used = mock_client.get_or_create_collection.call_args[1].get("name") or \
                    mock_client.get_or_create_collection.call_args[0][0]
    assert "my_embed_model" in col_name_used


def test_search_filter_only_uses_exhaustive_get_not_query(tmp_path=None):
    """No text query but attribute filters ARE present: must do an exhaustive
    collection.get(where=...) metadata fetch, not a semantic collection.query()
    against a synthetic embedding capped at top_k — the fix for #4. A tiny
    top_k must not truncate the result since get() isn't rank-limited."""
    from search import search_images
    mock_col = _mock_collection(count=500)
    mock_col.get.return_value = {
        "ids": [f"id{i}" for i in range(50)],
        "metadatas": [{"path": f"/{i}.jpg"} for i in range(50)],
    }

    with patch("search.db.collection", return_value=mock_col), \
         patch("search.get_active_model", return_value="test-model"):
        result = search_images("", top_k=5, filters={"weather": "sunny"})

    mock_col.query.assert_not_called()
    where_used = mock_col.get.call_args[1].get("where")
    assert where_used == {"weather": {"$eq": "sunny"}}
    assert len(result["ids"][0]) == 50  # not capped to top_k=5


def test_search_filter_only_with_person_intersects(tmp_path=None):
    """Filters + a person, no text query: exhaustive metadata fetch, then
    narrowed to the person's matched images — still exhaustive, not
    top_k-capped semantic search."""
    from search import search_images
    mock_col = _mock_collection(count=10)
    mock_col.get.return_value = {
        "ids": ["img1", "img3"],
        "metadatas": [{"path": "/1"}, {"path": "/3"}],
    }

    with patch("search.db.collection", return_value=mock_col), \
         patch("search.get_active_model", return_value="test-model"), \
         patch("search.get_person_embedding", return_value=[1.0, 0.0]), \
         patch("search.query_person_faces", return_value={"img1", "img3"}):
        result = search_images("", filters={"weather": "sunny"}, person="Alice")

    mock_col.query.assert_not_called()
    assert set(result["ids"][0]) == {"img1", "img3"}
    assert mock_col.get.call_args.kwargs["ids"] == ["img1", "img3"]


def test_search_person_not_found_flag_for_unregistered_name():
    """A typo'd/unregistered person name is distinguished from a registered
    person with zero matching photos via the person_not_found flag (#7)."""
    from search import search_images
    mock_col = _mock_collection(count=5)
    mock_col.get.return_value = {"ids": [], "metadatas": []}

    with patch("search.db.collection", return_value=mock_col), \
         patch("search.get_active_model", return_value="test-model"), \
         patch("search.get_person_embedding", return_value=None):
        result = search_images("", person="Typo Name")

    assert result["ids"][0] == []
    assert result.get("person_not_found") is True


def test_search_registered_person_zero_matches_no_not_found_flag():
    """A registered person who just has zero matching photos is NOT flagged
    as not-found — that would be misleading."""
    from search import search_images
    mock_col = _mock_collection(count=5)

    with patch("search.db.collection", return_value=mock_col), \
         patch("search.get_active_model", return_value="test-model"), \
         patch("search.get_person_embedding", return_value=[1.0, 0.0]), \
         patch("search.query_person_faces", return_value=set()):
        result = search_images("", person="Real Person")

    assert result["ids"][0] == []
    assert "person_not_found" not in result


def test_search_unavailable_error_raised_on_embedding_failure():
    """_embed_query wraps embedding-backend failures in a clearly-identifiable
    SearchUnavailableError rather than letting an arbitrary provider
    exception propagate (#6)."""
    from search import search_images, SearchUnavailableError
    mock_col = _mock_collection(count=5)

    with patch("search.db.collection", return_value=mock_col), \
         patch("search.get_registry", side_effect=RuntimeError("registry corrupt")), \
         pytest.raises(SearchUnavailableError):
        search_images("beach")


def test_query_embedded_with_active_model():
    """The query vector must come from the ACTIVE model's provider/model, not
    whatever the auto chain would pick — mixed vector spaces break search."""
    from search import search_images
    mock_col = _mock_collection(count=2, query_result={"ids": [["a"]], "metadatas": [[{"path": "/a"}]]})
    reg = {"active_model": "my-embed", "models": {"my-embed": {"source": "lm_studio"}}}
    import search
    search._query_vector_cache.clear()
    with patch("search.db.collection", return_value=mock_col), \
         patch("search.get_registry", return_value=reg), \
         patch("search.get_embedding", return_value=([0.1], "my-embed", "lm_studio")) as ge:
        search_images("beach")
    ge.assert_called_once_with("beach", force_provider="lm_studio", model="my-embed", purpose="query")


def test_query_vector_cache_is_bounded_and_profile_keyed():
    import search
    from search import _embed_query
    search._query_vector_cache.clear()
    info = {"source": "lm_studio", "profile_id": "p1", "dimension": 2}
    with patch("search.get_embedding", return_value=([0.1, 0.2], "m", "lm_studio")) as embed:
        assert _embed_query("  beach   day ", "m", info) == [0.1, 0.2]
        assert _embed_query("beach day", "m", info) == [0.1, 0.2]
        assert _embed_query("beach day", "m", {**info, "profile_id": "p2"}) == [0.1, 0.2]
    assert embed.call_count == 2
    assert len(search._query_vector_cache) == 2
    search._query_vector_cache.clear()


def test_query_person_ids_constrain_chroma_before_top_k():
    from search import search_images
    mock_col = _mock_collection(count=100, query_result={"ids": [["valid"]], "metadatas": [[{}]]})
    with patch("search.db.collection", return_value=mock_col), \
         patch("search.get_registry", return_value={"active_model": "test-model", "models": {
             "test-model": {"source": "lm_studio", "dimension": 1, "profile_id": "p"}
         }}), \
         patch("search.get_embedding", return_value=([0.1], "test-model", "lm_studio")), \
         patch("search.get_person_embedding", return_value=[1.0]), \
         patch("search.query_person_faces", return_value={"valid", "other"}):
        search_images("beach", top_k=1, person="A")
    kwargs = mock_col.query.call_args.kwargs
    assert set(kwargs["ids"]) == {"valid", "other"}
    assert kwargs["n_results"] == 1
