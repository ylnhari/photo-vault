import time
import threading
from collections import OrderedDict

import db
from embeddings import get_embedding, get_active_model, get_registry  # noqa: F401 — get_active_model is a test patch point
from tagger import get_person_embedding
from faces import query_person_faces

# Only scalar fields written by indexer.build_embed_payload and exposed by the
# Smart Search FILTER_ORDER may be used as predicates. Keeping this allowlist
# here prevents arbitrary Chroma metadata access and makes the filter contract
# independent of provider-side schema errors.
_STRING_FILTERS = {
    "year", "month", "place", "weather", "occasion", "festival_name",
    "scene", "group_size", "clothing_style", "mood", "location_type",
    "season", "photo_type",
}
_SEMANTIC_FILTERS = _STRING_FILTERS | {"person_count"}

# Hard cap on the exhaustive metadata-only "browse by filter" fetch (#4).
# ChromaDB's collection.get(where=...) is a direct metadata scan, not a
# vector search, so it isn't naturally rank-limited the way a similarity
# query is — this is just a sane ceiling for a personal-library-scale
# collection so one enormous filter match can't blow up memory/response size.
FILTER_BROWSE_LIMIT = 10000
SEMANTIC_RESULT_LIMIT = 250
_QUERY_CACHE_LIMIT = 128
_query_vector_cache: OrderedDict = OrderedDict()
_query_vector_lock = threading.Lock()


class SearchUnavailableError(Exception):
    """Raised by _embed_query (and therefore search_images) when the
    embedding backend (LM Studio + Gemini fallback chain) cannot be reached
    or fails for a non-connection reason while embedding a search query.
    This means the search backend itself is unavailable — distinct from a
    query that legitimately returns zero results. Callers such as api.py's
    /api/search handlers should catch this specifically and return a clear
    "search is temporarily unavailable" response rather than a raw 500 or a
    misleading empty result set."""


def _embed_query(text: str, model_name: str | None = None,
                 model_info: dict | None = None):
    """Embed a search query IN THE ACTIVE MODEL'S vector space. Letting the
    auto provider chain pick (whatever LM Studio has loaded, or Gemini) can
    produce a vector from a different model than the collection being queried —
    wrong dimension or meaningless distances."""
    try:
        if model_name and model_info:
            profile_key = model_info.get("profile_id") or (
                f"legacy:{model_info.get('source')}:{model_name}:"
                f"{model_info.get('dimension')}"
            )
            normalized = " ".join((text or "").split())
            cache_key = (profile_key, normalized)
            with _query_vector_lock:
                cached = _query_vector_cache.get(cache_key)
                if cached is not None:
                    _query_vector_cache.move_to_end(cache_key)
                    return list(cached)
            vec, returned_model, returned_source = get_embedding(
                text, force_provider=model_info.get("source", "auto"),
                model=model_name, purpose="query",
            )
            if vec is not None and (returned_model != model_name or
                                    returned_source != model_info.get("source")):
                raise RuntimeError("query embedding provider/model differs from active collection")
        else:
            vec, _, _ = get_embedding(text)
            cache_key = None
        if vec is not None and cache_key is not None:
            with _query_vector_lock:
                _query_vector_cache[cache_key] = tuple(vec)
                _query_vector_cache.move_to_end(cache_key)
                while len(_query_vector_cache) > _QUERY_CACHE_LIMIT:
                    _query_vector_cache.popitem(last=False)
    except Exception as e:
        raise SearchUnavailableError(
            f"Could not embed search query {text!r}: {e}"
        ) from e
    return vec


def build_where_clause(filters: dict) -> dict | None:
    if filters is None:
        filters = {}
    if not isinstance(filters, dict):
        raise ValueError("filters must be an object")
    clauses = []
    for key, value in filters.items():
        if key not in _SEMANTIC_FILTERS:
            raise ValueError(f"unsupported search filter: {key}")
        if value is None or value == "" or value == "All":
            continue
        if key == "person_count":
            # Chroma stores person_count as an integer. The UI sends select
            # values as strings, while direct API callers may send JSON ints.
            if isinstance(value, bool):
                raise ValueError("person_count must be a non-negative integer")
            if isinstance(value, str) and value.isascii() and value.isdecimal():
                value = int(value)
            if not isinstance(value, int) or value < 0:
                raise ValueError("person_count must be a non-negative integer")
        else:
            if not isinstance(value, str) or not value.strip() or len(value) > 200:
                raise ValueError(f"{key} must be a non-empty string of at most 200 characters")
            if key == "year" and value != "unknown" and not (len(value) == 4 and value.isascii() and value.isdecimal()):
                raise ValueError("year must be a four-digit year or 'unknown'")
            if key == "month" and value != "unknown" and value not in {
                "01", "02", "03", "04", "05", "06",
                "07", "08", "09", "10", "11", "12",
            }:
                raise ValueError("month must be a two-digit month from 01 to 12 or 'unknown'")
        clauses.append({key: {"$eq": value}})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}

def _active_collection(client=None, model_name=None, model_info=None):
    # allow_default: search must degrade to "no results yet" for a fresh
    # install with no model selected, not raise — db.collection() otherwise
    # raises ValueError here specifically to stop embedding/indexing code
    # from silently writing into an ungoverned fallback collection.
    if model_name and model_info:
        return db.collection(model_name, model_info=model_info)
    return db.collection(allow_default=True)


def _empty_result() -> dict:
    return {"ids": [[]], "metadatas": [[]]}


def _intersect_with_person(result: dict, person_ids: set) -> dict:
    """Narrow a {"ids": [[...]], "metadatas": [[...]]} result down to the
    entries whose id is in person_ids."""
    filtered = _empty_result()
    for i, img_id in enumerate(result["ids"][0]):
        if img_id in person_ids:
            filtered["ids"][0].append(img_id)
            filtered["metadatas"][0].append(result["metadatas"][0][i])
    return filtered


def search_images(query: str, top_k: int = 50, filters: dict = None, person: str = None):
    where_clause = build_where_clause(filters)
    # Only a fully verified, atomically activated generation takes over the
    # existing Smart Search. In-progress previews remain an explicit UI action.
    if (query or "").strip():
        import semantic_store
        if semantic_store.has_active_index():
            try:
                return semantic_store.legacy_search(query, filters, person, top_k)
            except semantic_store.SemanticUnavailable as exc:
                raise SearchUnavailableError(str(exc)) from exc
    # Snapshot registry and collection together once. The active selection may
    # change while an API request is running; this search must use one profile.
    try:
        registry = get_registry()
    except Exception as e:
        raise SearchUnavailableError(f"Could not read embedding registry: {e}") from e
    active_model = registry.get("active_model")
    model_info = registry.get("models", {}).get(active_model)
    if active_model and not model_info:
        raise SearchUnavailableError(
            f"Active embedding model {active_model!r} is missing from the registry"
        )
    collection = _active_collection(model_name=active_model, model_info=model_info)
    if collection.count() == 0:
        return _empty_result()

    # Resolve the person to a set of matching image ids via the face ANN index.
    # A name that isn't in person_map at all (typo/unregistered) and a real,
    # registered person whose face just doesn't match any indexed photo yet
    # both used to collapse into the same "empty result, no explanation" —
    # person_not_found distinguishes the two for the caller.
    person_ids = None
    person_not_found = False
    if person:
        target = get_person_embedding(person)
        if target is None:
            person_not_found = True
            person_ids = set()
        else:
            person_ids = query_person_faces(target)

    q = (query or "").strip()

    def _finish(result: dict) -> dict:
        if person_not_found:
            result["person_not_found"] = True
        return result

    if person is not None and not person_ids:
        return _finish(_empty_result())

    # Person-only browse (no text query, no attribute filters): return ALL of the
    # person's photos straight from the face index — not capped to a semantic top_k.
    if person is not None and not q and not where_clause:
        if not person_ids:
            return _finish(_empty_result())
        got = collection.get(ids=list(person_ids), include=["metadatas"])
        return _finish({"ids": [got["ids"]], "metadatas": [got["metadatas"]]})

    # Filter-only browse (no text query, but attribute filters ARE present,
    # optionally combined with a person filter too): do an EXHAUSTIVE
    # metadata-filtered fetch via collection.get(where=...) rather than a
    # semantic-similarity collection.query() against a synthetic "photo"
    # embedding capped at top_k. The old query() approach silently dropped
    # any real match that didn't happen to rank in the top_k nearest to that
    # arbitrary literal-word vector — this is the most important fix here.
    if not q and where_clause:
        get_args = {"where": where_clause, "include": ["metadatas"],
                    "limit": FILTER_BROWSE_LIMIT}
        if person_ids is not None:
            get_args["ids"] = sorted(person_ids)
        got = collection.get(**get_args)
        result = {"ids": [got["ids"]], "metadatas": [got["metadatas"]]}
        return _finish(result)

    if not q:
        # Browsing the library is a catalog operation; never trigger provider
        # inference for a synthetic word such as "photo".
        got = collection.get(include=["metadatas"], limit=min(FILTER_BROWSE_LIMIT, max(0, top_k)))
        result = {"ids": [got["ids"]], "metadatas": [got["metadatas"]]}
        return _finish(result)
    if not active_model or not model_info:
        raise SearchUnavailableError("No active embedding profile is available for semantic search")
    query_embedding = _embed_query(q, active_model, model_info)
    if query_embedding is None:
        return None

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(max(1, top_k), SEMANTIC_RESULT_LIMIT, collection.count()),
        where=where_clause,
        ids=sorted(person_ids) if person_ids is not None else None,
    )
    return _finish(results)

# Filter values require a full metadata scan of the collection; cache briefly
# keyed on (active model, count) so Search-tab loads don't rescan every time.
# TTL is short (not e.g. 60s) because count alone doesn't change when an
# existing photo's metadata is edited/re-captioned — a longer TTL would let
# stale filter values (e.g. a renamed occasion) linger in the UI.
_FILTER_VALUES_CACHE_TTL = 5
_filter_values_cache = {"key": None, "at": 0.0, "data": {}}


def get_available_filter_values() -> dict:
    """Returns dict of attribute → sorted unique values found in the active collection."""
    try:
        collection = _active_collection()
        n = collection.count()
        if n == 0:
            return {}
        key = (get_active_model(), n)
        if (
            _filter_values_cache["key"] == key
            and time.time() - _filter_values_cache["at"] < _FILTER_VALUES_CACHE_TTL
        ):
            return _filter_values_cache["data"]
        result = db.all_metadatas(collection)
        attrs = ["weather", "occasion", "festival_name", "scene", "group_size", "person_count",
                 "clothing_style", "mood", "location_type", "season", "time_of_day",
                 "photo_type", "year", "month", "place"]
        values = {}
        for attr in attrs:
            seen = set()
            for meta in result["metadatas"]:
                val = meta.get(attr, "")
                if val not in ("unknown", "", None):
                    seen.add(str(val))
            if seen:
                values[attr] = (
                    sorted(seen, key=int) if attr == "person_count" else sorted(seen)
                )
        _filter_values_cache.update({"key": key, "at": time.time(), "data": values})
        return values
    except Exception:
        return {}
