from contextlib import closing, contextmanager
import json
import sqlite3
import subprocess
import threading
import time

import numpy as np
import pytest


@pytest.fixture
def semantic_store(tmp_path, monkeypatch):
    import semantic_store as store

    monkeypatch.setattr(store, "SEMANTIC_DB_PATH", str(tmp_path / "semantic.db"))
    monkeypatch.setattr(store, "IMAGE_CATALOG_PATH", str(tmp_path / "catalog.db"))
    monkeypatch.setattr(store, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(store, "SEMANTIC_DIMENSION", 768)
    monkeypatch.setattr(store, "SEMANTIC_MODEL", "synthetic-model")
    monkeypatch.setattr(store, "SEMANTIC_REVISION", "synthetic-revision")
    monkeypatch.setattr(store, "_snapshot_cache", None)
    monkeypatch.setattr(store, "_catalog_signature_cache", None)
    monkeypatch.setattr(store, "_process", None)
    monkeypatch.setattr(store, "_process_lease", None)
    monkeypatch.setattr(store, "_process_seq", 0)
    monkeypatch.setattr(store, "_pending_processes", [])
    monkeypatch.setattr(store, "document_text", lambda row: row.get("caption_json", ""))
    with sqlite3.connect(store.IMAGE_CATALOG_PATH) as conn:
        conn.execute("CREATE TABLE images (id TEXT PRIMARY KEY, data_json TEXT NOT NULL)")
    return store


def _row(identity, *, caption="a red bicycle", weather="sunny", media_type="image"):
    return {
        "path": f"synthetic://{identity}",
        "filename": f"{identity}.jpg",
        "media_type": media_type,
        "caption_json": json.dumps({"caption": caption, "weather": weather}),
        "metadata": {},
    }


def _catalog_write(store, rows):
    with sqlite3.connect(store.IMAGE_CATALOG_PATH) as conn:
        conn.execute("DELETE FROM images")
        conn.executemany(
            "INSERT OR REPLACE INTO images(id,data_json) VALUES (?,?)",
            [(identity, json.dumps(row)) for identity, row in rows.items()],
        )


def _unit(axis=0, *, sign=1.0):
    vector = np.zeros(768, dtype=np.float32)
    vector[axis] = sign
    return vector


def _seed_generation(store, rows, vectors=None, *, expected=None, status="building", stat=False):
    vectors = vectors or {}
    _catalog_write(store, rows)
    fingerprints = [
        (identity, store.fingerprint(identity, row, stat=stat))
        for identity, row in sorted(rows.items())
    ]
    generation = store.digest([store.profile(), fingerprints])
    expected = len(rows) if expected is None else expected
    photos = sum(row.get("media_type") != "video" for row in rows.values())
    with store.connection() as conn:
        conn.execute(
            "INSERT INTO builds VALUES (?,?,?,?,?,?,?)",
            (generation, store.profile(), status, expected, photos,
             expected - photos, 1.0),
        )
    for identity, row in rows.items():
        vectors_for_row = vectors.get(identity, {})
        fp = dict(fingerprints)[identity]
        store.write_vectors(
            identity, fp,
            vectors_for_row.get("image", [_unit()]),
            vectors_for_row.get("caption"),
            vectors_for_row.get("joint", vectors_for_row.get("image", [_unit()])),
            store.metadata(identity, row),
        )
        with store.connection() as conn:
            conn.execute("INSERT INTO members VALUES (?,?,?)", (generation, identity, fp))
    return generation


def test_activate_requires_complete_generation_and_keeps_partial_unready(semantic_store):
    store = semantic_store
    generation = _seed_generation(
        store, {"one": _row("one")}, expected=2, status="building"
    )
    with pytest.raises(ValueError, match="incomplete"):
        store.activate(generation)
    assert store.status()["ready"] is False


def test_activate_accepts_complete_generation(semantic_store):
    store = semantic_store
    generation = _seed_generation(store, {"one": _row("one")})
    store.activate(generation)
    assert store.status()["ready"] is True
    assert store.status()["active_generation"] == generation


def test_write_vectors_rejects_invalid_dimension_and_nonfinite_values(semantic_store):
    store = semantic_store
    with pytest.raises(ValueError, match="dimension"):
        store.write_vectors("bad", "fp", np.ones(7), None, np.ones(7), {})
    invalid = _unit()
    invalid[3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        store.write_vectors("bad", "fp", invalid, None, invalid, {})


@pytest.mark.parametrize("filters", [
    {"not_a_filter": "x"},
    {"person_count": "three"},
    {"person_count": True},
    {"month": "13"},
])
def test_validate_filters_rejects_malformed_predicates(semantic_store, filters):
    with pytest.raises(ValueError):
        semantic_store.validate_filters(filters)


def test_filtered_person_mask_is_applied_before_rankings(semantic_store, monkeypatch):
    store = semantic_store
    rows = {
        "sunny-person": _row("sunny-person", weather="sunny"),
        "sunny-other": _row("sunny-other", weather="sunny"),
        "rainy-person": _row("rainy-person", weather="rainy"),
    }
    generation = _seed_generation(store, rows)
    store.activate(generation)
    monkeypatch.setattr(store, "query_vector", lambda _query: _unit())
    monkeypatch.setattr("tagger.get_person_embedding", lambda _person: [1.0])
    monkeypatch.setattr("faces.query_person_faces", lambda _target: {"sunny-person", "rainy-person"})

    metas, orders, _ = store.ranked("bicycle", {"weather": "sunny"}, person="A")

    assert [metas[index]["id"] for index in orders["image"]] == ["sunny-person"]
    assert all(metas[index]["id"] != "sunny-other" for index in orders["combined"])


def test_deleted_catalog_rows_and_stale_captions_do_not_score_as_fresh(semantic_store, monkeypatch):
    store = semantic_store
    rows = {"stale": _row("stale"), "deleted": _row("deleted")}
    generation = _seed_generation(store, rows, vectors={
        identity: {"image": [_unit()], "caption": _unit(), "joint": [_unit()]}
        for identity in rows
    })
    store.activate(generation)
    _catalog_write(store, {"stale": _row("stale", caption="a blue car")})
    monkeypatch.setattr(store, "query_vector", lambda _query: _unit())

    data = store.snapshot(generation)
    assert [meta["id"] for meta in data["metas"]] == ["stale"]
    assert data["doc_valid"].tolist() == [False]
    assert data["joint_valid"].tolist() == [False]
    metas, orders, _ = store.ranked("bicycle", generation=generation)
    assert orders["caption"] == []
    assert [metas[index]["id"] for index in orders["image"]] == ["stale"]


def test_snapshot_cache_invalidates_when_catalog_gains_a_row(semantic_store):
    store = semantic_store
    generation = _seed_generation(store, {"one": _row("one")})
    first = store.snapshot(generation)
    _catalog_write(store, {"one": _row("one"), "two": _row("two")})

    second = store.snapshot(generation)

    assert second is not first
    # The new row has no generation member and must not be represented by a
    # fabricated or stale vector while previewing the existing generation.
    assert [meta["id"] for meta in second["metas"]] == ["one"]


def test_noncurrent_incomplete_generation_cannot_be_previewed(semantic_store):
    store = semantic_store
    older = _seed_generation(store, {"older": _row("older")})
    current = _seed_generation(store, {"current": _row("current")})
    with store.connection() as conn:
        store.state_put(conn, "job", {"running": True, "state": "indexing", "generation": current})

    with pytest.raises(store.SemanticUnavailable, match="current staged build"):
        store._resolve_generation(older, preview=True)
    assert store._resolve_generation(current, preview=True)[0] == current


def test_lost_lease_cannot_write_vectors_or_commit_membership(semantic_store):
    store = semantic_store
    with store.connection() as conn:
        store.state_put(conn, "job", {"running": True, "state": "indexing", "lease": "current-lease"})

    with pytest.raises(store.BuildConflict, match="ownership changed"):
        store.write_vectors("orphan", "fp", _unit(), None, _unit(), {}, lease="lost-lease")
    with pytest.raises(store.BuildConflict, match="ownership changed"):
        store.commit_member("generation", "orphan", "fp", "lost-lease")
    with store.connection() as conn:
        assert conn.execute("SELECT count(*) FROM vectors").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM members").fetchone()[0] == 0


def test_video_frame_checkpoint_is_reused_without_model_work(semantic_store):
    store = semantic_store
    with store.connection() as conn:
        store.state_put(conn, "job", {"running": True, "state": "indexing", "lease": "lease-1"})
    image, joint = _unit(4), _unit(8)

    store.write_frame("video", "fp", "frame-key", image, joint, "lease-1")
    reused = store.cached_frame("video", "fp", "frame-key")
    store.write_frame("video", "fp", "frame-key", _unit(9), _unit(10), "lease-1")
    reused_after_duplicate = store.cached_frame("video", "fp", "frame-key")

    assert np.allclose(reused[0], image)
    assert np.allclose(reused[1], joint)
    assert np.allclose(reused_after_duplicate[0], image)
    with store.connection() as conn:
        assert conn.execute("SELECT count(*) FROM frame_cache").fetchone()[0] == 1


def test_lost_lease_cannot_write_video_frame_checkpoint(semantic_store):
    store = semantic_store
    with store.connection() as conn:
        store.state_put(conn, "job", {"running": True, "state": "indexing", "lease": "current"})

    with pytest.raises(store.BuildConflict, match="ownership changed"):
        store.write_frame("video", "fp", "frame-key", _unit(), _unit(), "expired")
    assert store.cached_frame("video", "fp", "frame-key") is None


def test_stat_changed_original_is_skipped_from_rankings(semantic_store, tmp_path, monkeypatch):
    store = semantic_store
    media = tmp_path / "synthetic.jpg"
    media.write_bytes(b"synthetic image bytes")
    row = _row("changed-file")
    row["path"] = str(media)
    generation = _seed_generation(store, {"changed-file": row}, stat=True)
    with store.connection() as conn:
        stored = conn.execute("SELECT metadata FROM vectors WHERE id='changed-file'").fetchone()[0]
        meta = json.loads(stored)
        meta["file_signature"] = store.file_signature(str(media))
        conn.execute("UPDATE vectors SET metadata=? WHERE id='changed-file'", (json.dumps(meta),))
    store.activate(generation)
    previous = media.stat()
    media.write_bytes(b"changed synthetic image bytes")
    import os
    os.utime(media, ns=(previous.st_atime_ns, previous.st_mtime_ns + 2_000_000_000))
    monkeypatch.setattr(store, "query_vector", lambda _query: _unit())

    result = store.search("bicycle", mode="image", generation=generation)

    assert result["results"] == []
    assert result["stale_skipped"] == 1


def test_catalog_changes_mark_active_generation_stale(semantic_store, tmp_path):
    store = semantic_store
    media = tmp_path / "one.jpg"
    media.write_bytes(b"synthetic source")
    row = _row("one")
    row["path"] = str(media)
    generation = _seed_generation(store, {"one": row}, stat=True)
    store.activate(generation, verify_source=True)
    assert store.status()["ready"] is True

    _catalog_write(store, {"one": _row("one"), "two": _row("two")})

    status = store.status()
    assert status["stale"] is True
    assert status["ready"] is False


def test_verify_source_rejects_changed_manifest_before_activation(semantic_store, tmp_path):
    store = semantic_store
    media = tmp_path / "source.jpg"
    media.write_bytes(b"first synthetic image")
    row = _row("source")
    row["path"] = str(media)
    generation = _seed_generation(store, {"source": row}, stat=True)
    previous = media.stat()
    media.write_bytes(b"second synthetic image")
    import os
    os.utime(media, ns=(previous.st_atime_ns, previous.st_mtime_ns + 2_000_000_000))

    with pytest.raises(ValueError, match="Library changed before index publication"):
        store.activate(generation, verify_source=True)
    assert store.status()["ready"] is False


def test_verify_source_activates_matching_synthetic_jpeg(semantic_store, tmp_path):
    from PIL import Image

    store = semantic_store
    media = tmp_path / "matching-source.jpg"
    Image.new("RGB", (3, 2), color=(128, 32, 16)).save(media, format="JPEG")
    row = _row("matching-source")
    row["path"] = str(media)
    generation = _seed_generation(store, {"matching-source": row}, stat=True)

    store.activate(generation, verify_source=True)

    assert store.status()["ready"] is True
    assert store.status()["stale"] is False


def test_video_image_mode_uses_maximum_frame_similarity(semantic_store, monkeypatch):
    store = semantic_store
    rows = {"video": _row("video", media_type="video"), "photo": _row("photo")}
    image_vectors = {
        "video": [_unit(0, sign=-1), _unit(0, sign=1)],
        "photo": [_unit(0, sign=0.8) + _unit(1, sign=0.6)],
    }
    generation = _seed_generation(store, rows, vectors={
        identity: {"image": vectors, "joint": vectors}
        for identity, vectors in image_vectors.items()
    })
    store.activate(generation)
    monkeypatch.setattr(store, "query_vector", lambda _query: _unit())

    metas, orders, _ = store.ranked("scene", generation=generation)

    assert [metas[index]["id"] for index in orders["image"]] == ["video", "photo"]


def test_evaluation_metrics_stay_null_until_entire_pool_is_judged(semantic_store):
    payload = {
        "pool": [{"id": "known-a"}, {"id": "known-b"}],
        "rankings": {"image": ["known-a"], "caption": ["known-b", "known-a"]},
        "judgments": {"known-a": 3},
    }
    metrics, complete = semantic_store.evaluation_metrics(payload)
    assert complete is False
    assert metrics["image"]["precision_at_10"] is None
    assert metrics["image"]["pooled_ndcg_at_10"] is None
    assert metrics["image"]["mrr_at_10"] is None


def test_short_rankings_use_fixed_ten_slot_precision_and_reject_unknown_ids(semantic_store):
    store = semantic_store
    payload = {
        "pool": [{"id": "known-a"}],
        "rankings": {"image": ["known-a"]},
        "judgments": {"known-a": 2},
    }
    metrics, complete = store.evaluation_metrics(payload)
    assert complete is True
    assert metrics["image"]["precision_at_10"] == pytest.approx(0.1)
    assert metrics["image"]["mrr_at_10"] == 1

    with store.connection() as conn:
        conn.execute("INSERT INTO evaluations VALUES (?,?,?)", (
            "eval-1", json.dumps({"pool": [{"id": "known-a"}],
                                  "rankings": {"image": ["known-a"]},
                                  "judgments": {}}), 1.0,
        ))
    with pytest.raises(ValueError, match="pooled photo"):
        store.evaluation("eval-1", {"unknown-id": 2})


def test_status_stale_timeout_clears_lease_and_blocks_old_worker(semantic_store):
    store = semantic_store
    with store.connection() as conn:
        store.state_put(conn, "job", {
            "running": True, "state": "indexing", "lease": "stale-lease",
            "updated_at": time.time() - 700,
        })

    result = store.status()

    assert result["job"]["running"] is False
    assert result["job"]["state"] == "interrupted"
    assert result["job"].get("lease") is None
    assert store.job_update("stale-lease", running=False, state="incomplete") is False
    assert store.status()["job"]["state"] == "interrupted"
    with pytest.raises(store.BuildConflict):
        store.write_vectors("orphan", "fp", _unit(), None, _unit(), {}, lease="stale-lease")
    with pytest.raises(store.BuildConflict):
        store.commit_member("gen", "orphan", "fp", "stale-lease")


def test_status_stale_check_rechecks_under_begin_immediate(semantic_store, monkeypatch):
    store = semantic_store
    with store.connection() as conn:
        store.state_put(conn, "job", {
            "running": True, "state": "indexing", "lease": "live-lease",
            "updated_at": time.time() - 700,
        })

    real_state_get = store.state_get
    calls = {"job": 0}

    def racy_state_get(conn, key, default=None):
        value = real_state_get(conn, key, default)
        if key == "job":
            calls["job"] += 1
            if calls["job"] == 1:
                with closing(sqlite3.connect(store.SEMANTIC_DB_PATH, timeout=20)) as other:
                    other.execute("BEGIN IMMEDIATE")
                    updated = dict(value, updated_at=time.time())
                    other.execute(
                        "INSERT INTO state VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        ("job", json.dumps(updated)),
                    )
                    other.commit()
        return value

    monkeypatch.setattr(store, "state_get", racy_state_get)

    result = store.status()

    assert calls["job"] == 2
    assert result["job"]["running"] is True
    assert result["job"]["state"] == "indexing"
    assert result["job"].get("lease") == "live-lease"


def test_activate_does_not_hold_catalog_write_lock_during_fingerprinting(semantic_store, tmp_path, monkeypatch):
    from PIL import Image

    store = semantic_store
    media = tmp_path / "unlocked.jpg"
    Image.new("RGB", (4, 4), color=(20, 40, 60)).save(media, format="JPEG")
    row = _row("one")
    row["path"] = str(media)
    generation = _seed_generation(store, {"one": row}, stat=True)
    real_fp = store.fingerprint
    checked = []

    def unlocked_fp(identity, item_row, *, stat=True):
        with closing(sqlite3.connect(store.IMAGE_CATALOG_PATH, timeout=0.05)) as other:
            other.execute("BEGIN IMMEDIATE")
            other.rollback()
        checked.append(identity)
        return real_fp(identity, item_row, stat=stat)

    monkeypatch.setattr(store, "fingerprint", unlocked_fp)

    store.activate(generation, verify_source=True)

    assert checked == ["one"]
    assert store.status()["ready"] is True


def test_activate_detects_concurrent_catalog_write_during_fingerprinting(semantic_store, tmp_path, monkeypatch):
    from PIL import Image

    store = semantic_store
    media = tmp_path / "concurrent.jpg"
    Image.new("RGB", (4, 4), color=(80, 40, 20)).save(media, format="JPEG")
    row = _row("one")
    row["path"] = str(media)
    generation = _seed_generation(store, {"one": row}, stat=True)
    real_fp = store.fingerprint

    def mutating_fp(identity, item_row, *, stat=True):
        fp = real_fp(identity, item_row, stat=stat)
        with closing(sqlite3.connect(store.IMAGE_CATALOG_PATH, timeout=0.05)) as other:
            other.execute("BEGIN IMMEDIATE")
            other.execute(
                "INSERT OR REPLACE INTO images(id,data_json) VALUES (?,?)",
                ("two", json.dumps(_row("two"))),
            )
            other.commit()
        return fp

    monkeypatch.setattr(store, "fingerprint", mutating_fp)

    with pytest.raises(store.CatalogChanged, match="Library changed before index publication"):
        store.activate(generation, verify_source=True)
    assert store.status()["ready"] is False


def test_start_env_allowlist_keeps_cache_vars_and_drops_secrets(semantic_store, monkeypatch):
    store = semantic_store
    captured = {}

    monkeypatch.setenv("HOME", "/synthetic/home")
    monkeypatch.setenv("XDG_CACHE_HOME", "/synthetic/xdg-cache")
    monkeypatch.setenv("HF_HOME", "/synthetic/hf-cache")
    monkeypatch.setenv("TORCH_HOME", "/synthetic/torch-cache")
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-secret-do-not-pass")
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: captured.update(env=kwargs["env"]) or object())

    store.start()

    assert captured["env"]["HOME"] == "/synthetic/home"
    assert captured["env"]["XDG_CACHE_HOME"] == "/synthetic/xdg-cache"
    assert captured["env"]["HF_HOME"] == "/synthetic/hf-cache"
    assert captured["env"]["TORCH_HOME"] == "/synthetic/torch-cache"
    assert "GEMINI_API_KEY" not in captured["env"]


def test_legacy_search_handles_deleted_item_between_search_and_snapshot(semantic_store, monkeypatch):
    store = semantic_store
    rows = {"keep": _row("keep"), "gone": _row("gone")}
    generation = _seed_generation(store, rows, vectors={
        identity: {"image": [_unit()], "caption": _unit(), "joint": [_unit()]}
        for identity in rows
    })
    store.activate(generation)
    monkeypatch.setattr(store, "query_vector", lambda _query: _unit())
    real_snapshot = store.snapshot
    calls = {"count": 0}

    def racy_snapshot(gen):
        calls["count"] += 1
        if calls["count"] == 2:
            _catalog_write(store, {"keep": _row("keep")})
            store._snapshot_cache = None
        return real_snapshot(gen)

    monkeypatch.setattr(store, "snapshot", racy_snapshot)

    result = store.legacy_search("bicycle")

    assert result["ids"] == [["keep"]]
    assert [item["id"] for item in result["metadatas"][0]] == ["keep"]


def test_preview_allowed_when_job_interrupted(semantic_store, monkeypatch):
    store = semantic_store
    generation = _seed_generation(store, {"one": _row("one")}, expected=2, status="building")
    with store.connection() as conn:
        store.state_put(conn, "job", {
            "running": True, "state": "indexing", "lease": "lease-1",
            "generation": generation, "updated_at": time.time() - 700,
        })
    assert store.status()["job"]["state"] == "interrupted"
    monkeypatch.setattr(store, "query_vector", lambda _query: _unit())

    result = store.search("bicycle", preview=True)

    assert result["preview"] is True
    assert result["generation"] == generation
    assert [item["id"] for item in result["results"]] == ["one"]


class _FakeProc:
    def __init__(self, returncode=None, *, exit_on_terminate=True, exit_on_kill=True):
        self.returncode = returncode
        self.exit_on_terminate = exit_on_terminate
        self.exit_on_kill = exit_on_kill
        self.wait_calls = 0
        self.terminate_calls = 0
        self.kill_calls = 0

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminate_calls += 1
        if self.exit_on_terminate and self.returncode is None:
            self.returncode = -15

    def kill(self):
        self.kill_calls += 1
        if self.exit_on_kill and self.returncode is None:
            self.returncode = -9

    def wait(self, timeout=None):
        self.wait_calls += 1
        if self.returncode is None:
            raise subprocess.TimeoutExpired("semantic_worker", timeout or 0)
        return self.returncode


def test_status_detects_dead_worker_process_and_marks_interrupted(semantic_store, monkeypatch):
    store = semantic_store
    proc = _FakeProc(returncode=None)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: proc)

    started = store.start()
    lease = started["job"]["lease"]
    assert started["job"]["running"] is True

    proc.returncode = -9
    result = store.status()

    assert result["job"]["running"] is False
    assert result["job"]["state"] == "interrupted"
    assert result["job"].get("lease") is None
    assert proc.wait_calls == 1
    assert store._process is None
    assert store.job_update(lease, running=False, state="incomplete") is False


def test_start_detects_dead_worker_reaps_handle_and_allows_restart(semantic_store, monkeypatch):
    store = semantic_store
    proc1 = _FakeProc(returncode=None)
    proc2 = _FakeProc(returncode=None)
    procs = iter([proc1, proc2])
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: next(procs))

    first = store.start()
    proc1.returncode = -9

    second = store.start()

    assert second["job"]["running"] is True
    assert second["job"]["state"] == "preparing"
    assert second["job"]["lease"] != first["job"]["lease"]
    assert proc1.wait_calls == 1
    assert store._process is proc2


def test_status_and_start_ignore_dead_handle_owned_by_another_api_process(semantic_store, monkeypatch):
    store = semantic_store
    proc1 = _FakeProc(returncode=None)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: proc1)

    store.start()
    proc1.returncode = -9
    with store.connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        store.state_put(conn, "job", {
            "running": True, "state": "indexing", "lease": "other-api-lease",
            "updated_at": time.time(),
        })

    result = store.status()

    assert result["job"]["running"] is True
    assert result["job"]["state"] == "indexing"
    assert result["job"]["lease"] == "other-api-lease"
    assert proc1.wait_calls == 1
    assert store._process is None
    with pytest.raises(store.BuildConflict):
        store.start()


def test_status_stale_timeout_releases_write_lock_before_catalog_signature(semantic_store, tmp_path, monkeypatch):
    from PIL import Image

    store = semantic_store
    media = tmp_path / "active.jpg"
    Image.new("RGB", (4, 4), color=(10, 20, 30)).save(media, format="JPEG")
    row = _row("one")
    row["path"] = str(media)
    generation = _seed_generation(store, {"one": row}, stat=True)
    store.activate(generation, verify_source=True)
    with store.connection() as conn:
        store.state_put(conn, "job", {
            "running": True, "state": "indexing", "lease": "stale-lease",
            "updated_at": time.time() - 700,
        })

    real_sig = store.current_catalog_signature
    checked = []

    def unlocked_sig():
        with closing(sqlite3.connect(store.SEMANTIC_DB_PATH, timeout=0.05)) as other:
            other.execute("BEGIN IMMEDIATE")
            other.rollback()
        checked.append(True)
        return real_sig()

    monkeypatch.setattr(store, "current_catalog_signature", unlocked_sig)

    result = store.status()

    assert checked == [True]
    assert result["job"]["state"] == "interrupted"
    assert result["ready"] is True


def test_status_and_start_do_not_deadlock_across_lock_and_sqlite(semantic_store, monkeypatch):
    store = semantic_store
    proc1 = _FakeProc(returncode=None)
    proc2 = _FakeProc(returncode=None)
    procs = iter([proc1, proc2])
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: next(procs))

    store.start()
    proc1.returncode = -9

    real_connect = sqlite3.connect
    monkeypatch.setattr(
        sqlite3,
        "connect",
        lambda path, *args, **kwargs: real_connect(path, *args, **{**kwargs, "timeout": 0.3}),
    )

    real_state_get = store.state_get
    a_in_begin_immediate = threading.Event()
    b_entered_start = threading.Event()
    calls = {"count": 0}

    def slow_state_get(conn, key, default=None):
        val = real_state_get(conn, key, default)
        if key == "job" and threading.current_thread().name == "status-thread":
            calls["count"] += 1
            if calls["count"] == 2:
                a_in_begin_immediate.set()
                b_entered_start.wait(0.5)
                time.sleep(0.05)
        return val

    monkeypatch.setattr(store, "state_get", slow_state_get)

    results = {}
    errors = []

    def run_status():
        try:
            results["status"] = store.status()
        except Exception as exc:
            errors.append(exc)

    def run_start():
        try:
            assert a_in_begin_immediate.wait(0.5)
            b_entered_start.set()
            results["start"] = store.start()
        except Exception as exc:
            errors.append(exc)

    t_status = threading.Thread(target=run_status, name="status-thread")
    t_start = threading.Thread(target=run_start, name="start-thread")
    with store._lock:
        t_status.start()
        t_start.start()
        t_status.join(timeout=2)
        t_start.join(timeout=2)

    assert not t_status.is_alive()
    assert not t_start.is_alive()
    assert errors == []
    assert results["status"]["job"]["state"] in ("interrupted", "preparing")
    assert results["start"]["job"]["running"] is True


def test_start_preserves_unexited_previous_handle_and_reaps_later(semantic_store, monkeypatch):
    store = semantic_store
    proc1 = _FakeProc(returncode=None)
    proc2 = _FakeProc(returncode=None)
    procs = iter([proc1, proc2])
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: next(procs))

    started = store.start()
    assert store.job_update(started["job"]["lease"], running=False, state="complete") is True

    restarted = store.start()

    assert restarted["job"]["running"] is True
    assert proc1.wait_calls == 0
    assert store._pending_processes == [proc1]
    assert store._process is proc2

    proc1.returncode = 0
    store.status()

    assert proc1.wait_calls == 1
    assert store._pending_processes == []


@pytest.mark.parametrize(
    ("exit_on_terminate", "expected_kills", "expected_waits"),
    [(True, 0, 1), (False, 1, 2)],
)
def test_start_terminates_timed_out_live_worker_and_kills_if_needed(
    semantic_store, monkeypatch, exit_on_terminate, expected_kills, expected_waits
):
    store = semantic_store
    proc1 = _FakeProc(returncode=None, exit_on_terminate=exit_on_terminate, exit_on_kill=True)
    proc2 = _FakeProc(returncode=None)
    procs = iter([proc1, proc2])
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: next(procs))

    first = store.start()
    with store.connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        job = store.state_get(conn, "job", {})
        job["updated_at"] = time.time() - 700
        store.state_put(conn, "job", job)

    second = store.start()

    assert second["job"]["lease"] != first["job"]["lease"]
    assert proc1.terminate_calls == 1
    assert proc1.kill_calls == expected_kills
    assert proc1.wait_calls == expected_waits
    assert store._process is proc2


def test_start_clobber_window_does_not_overwrite_newer_start(semantic_store, monkeypatch):
    store = semantic_store
    proc1 = _FakeProc(returncode=None)
    proc2 = _FakeProc(returncode=None)
    lease_holder = {}
    calls = {"popen": 0}

    def racing_popen(cmd, *args, **kwargs):
        calls["popen"] += 1
        if calls["popen"] == 1:
            lease1 = cmd[-1]
            assert store.job_update(lease1, running=False, state="empty") is True
            second = store.start()
            lease_holder["lease2"] = second["job"]["lease"]
            return proc1
        return proc2

    monkeypatch.setattr(subprocess, "Popen", racing_popen)

    store.start()

    assert store._process is proc2
    assert store._process_lease == lease_holder["lease2"]
    assert store._pending_processes == [proc1]

    proc2.returncode = -9
    status = store.status()

    assert status["job"]["running"] is False
    assert status["job"]["state"] == "interrupted"


def test_start_queues_unkillable_timed_out_worker_in_pending_processes(semantic_store, monkeypatch):
    store = semantic_store
    proc1 = _FakeProc(returncode=None, exit_on_terminate=False, exit_on_kill=False)
    proc2 = _FakeProc(returncode=None)
    procs = iter([proc1, proc2])
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: next(procs))

    store.start()
    with store.connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        job = store.state_get(conn, "job", {})
        job["updated_at"] = time.time() - 700
        store.state_put(conn, "job", job)

    store.start()

    assert proc1.terminate_calls == 1
    assert proc1.kill_calls == 1
    assert proc1.wait_calls == 2
    assert store._pending_processes == [proc1]
    assert store._process is proc2

    proc1.returncode = -9
    store.status()

    assert proc1.wait_calls == 3
    assert store._pending_processes == []


def test_status_does_not_reap_newer_start_handle_from_stale_snapshot(semantic_store, monkeypatch):
    store = semantic_store
    proc1 = _FakeProc(returncode=None)
    proc2 = _FakeProc(returncode=None)
    procs = iter([proc1, proc2])
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: next(procs))

    first = store.start()
    assert store.job_update(first["job"]["lease"], running=False, state="complete") is True
    proc1.returncode = 0

    real_state_get = store.state_get
    raced = {"done": False, "lease2": None}

    def racy_state_get(conn, key, default=None):
        if key == "active" and not raced["done"]:
            raced["done"] = True
            second = store.start()
            raced["lease2"] = second["job"]["lease"]
            proc2.returncode = -9
        return real_state_get(conn, key, default)

    monkeypatch.setattr(store, "state_get", racy_state_get)

    stale_status = store.status()

    assert stale_status["job"]["state"] == "complete"
    assert proc2.wait_calls == 0
    assert store._process is proc2
    assert store._process_lease == raced["lease2"]

    fresh_status = store.status()

    assert fresh_status["job"]["running"] is False
    assert fresh_status["job"]["state"] == "interrupted"
    assert proc2.wait_calls == 1
    assert store._process is None


def test_catalog_reads_support_special_uri_characters(semantic_store, tmp_path, monkeypatch):
    store = semantic_store
    special_dir = tmp_path / "dir #1 %20"
    special_dir.mkdir()
    cat_path = special_dir / "catalog.db"
    with closing(sqlite3.connect(cat_path)) as conn:
        conn.execute("CREATE TABLE images (id TEXT PRIMARY KEY, data_json TEXT NOT NULL)")
        conn.execute("INSERT INTO images(id,data_json) VALUES (?,?)", ("one", json.dumps(_row("one"))))
        conn.commit()
    monkeypatch.setattr(store, "IMAGE_CATALOG_PATH", str(cat_path))

    rows = store.catalog_rows()
    single = store.catalog_row("one")

    assert list(rows) == ["one"]
    assert single["filename"] == "one.jpg"


def test_stale_timeout_boundary_consistent_between_status_and_start(semantic_store, monkeypatch):
    store = semantic_store
    now = 1_700_000_000.0
    monkeypatch.setattr(store.time, "time", lambda: now)
    proc1 = _FakeProc(returncode=None)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: proc1)

    with store.connection() as conn:
        store.state_put(conn, "job", {
            "running": True, "state": "indexing", "lease": "lease-1",
            "updated_at": now - store._JOB_STALE_TIMEOUT_S,
        })

    assert store.status()["job"]["running"] is True
    with pytest.raises(store.BuildConflict):
        store.start()

    now += 0.001
    timed_out = store.status()
    assert timed_out["job"]["running"] is False
    assert timed_out["job"]["state"] == "interrupted"

    with store.connection() as conn:
        store.state_put(conn, "job", {
            "running": True, "state": "indexing", "lease": "lease-2",
            "updated_at": now - store._JOB_STALE_TIMEOUT_S - 0.001,
        })
    started = store.start()
    assert started["job"]["running"] is True
    assert started["job"]["lease"] != "lease-2"


def test_process_lock_and_sqlite_lock_order_never_invert(semantic_store, monkeypatch):
    store = semantic_store
    in_write_tx = [False]

    class _LockOrderCheck:
        def __init__(self, inner):
            self._inner = inner
            self.held = False

        def __enter__(self):
            assert not in_write_tx[0], "_process_lock acquired inside SQLite BEGIN IMMEDIATE"
            self._inner.acquire()
            self.held = True
            return self

        def __exit__(self, *args):
            self.held = False
            self._inner.release()

    lock_proxy = _LockOrderCheck(store._process_lock)
    monkeypatch.setattr(store, "_process_lock", lock_proxy)

    class _CheckedConn:
        def __init__(self, inner):
            self._inner = inner

        def execute(self, sql, *args, **kwargs):
            if sql.strip().upper().startswith("BEGIN IMMEDIATE"):
                assert not lock_proxy.held, "SQLite BEGIN IMMEDIATE executed inside _process_lock"
                in_write_tx[0] = True
            return self._inner.execute(sql, *args, **kwargs)

        def commit(self):
            self._inner.commit()
            in_write_tx[0] = False

        def rollback(self):
            self._inner.rollback()
            in_write_tx[0] = False

        def __getattr__(self, name):
            return getattr(self._inner, name)

    real_connection = store.connection

    @contextmanager
    def checked_connection():
        with real_connection() as conn:
            try:
                yield _CheckedConn(conn)
            finally:
                in_write_tx[0] = False

    monkeypatch.setattr(store, "connection", checked_connection)

    proc1 = _FakeProc(returncode=None)
    proc2 = _FakeProc(returncode=None)
    procs = iter([proc1, proc2])
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: next(procs))

    store.start()
    assert store.status()["job"]["running"] is True
    with pytest.raises(store.BuildConflict):
        store.start()

    proc1.returncode = -9
    assert store.status()["job"]["state"] == "interrupted"

    store.start()
    assert store.status()["job"]["running"] is True


def test_status_reads_single_snapshot_and_ends_transaction(semantic_store, tmp_path, monkeypatch):
    from PIL import Image

    store = semantic_store
    media = tmp_path / "snap.jpg"
    Image.new("RGB", (4, 4), color=(15, 25, 35)).save(media, format="JPEG")
    row = _row("one")
    row["path"] = str(media)
    generation = _seed_generation(store, {"one": row}, stat=True)
    with store.connection() as conn:
        store.state_put(conn, "job", {
            "running": True, "state": "indexing", "lease": "lease-1",
            "generation": generation, "updated_at": time.time(),
        })

    tracked = {"rollback_calls": 0, "in_tx_at_exit": None}
    real_connection = store.connection

    class _TrackedConn:
        def __init__(self, inner):
            self._inner = inner

        def rollback(self):
            tracked["rollback_calls"] += 1
            return self._inner.rollback()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    @contextmanager
    def tracked_connection():
        with real_connection() as conn:
            wrapped = _TrackedConn(conn)
            try:
                yield wrapped
            finally:
                tracked["in_tx_at_exit"] = conn.in_transaction

    real_state_get = store.state_get
    activated = {"done": False}

    def racy_state_get(conn, key, default=None):
        val = real_state_get(conn, key, default)
        if key == "job" and not activated["done"]:
            activated["done"] = True
            monkeypatch.setattr(store, "connection", real_connection)
            monkeypatch.setattr(store, "state_get", real_state_get)
            store.activate(generation, lease="lease-1", verify_source=True)
            store.job_update("lease-1", running=False, state="complete")
        return val

    monkeypatch.setattr(store, "connection", tracked_connection)
    monkeypatch.setattr(store, "state_get", racy_state_get)

    res = store.status()

    assert res["ready"] is False
    assert res["active_generation"] is None
    assert res["job"]["running"] is True
    assert tracked["rollback_calls"] >= 1
    assert tracked["in_tx_at_exit"] is False

    res_after = store.status()
    assert res_after["ready"] is True
    assert res_after["job"]["state"] == "complete"


def test_status_rollback_runs_on_snapshot_error(semantic_store, monkeypatch):
    store = semantic_store
    tracked = {"rollback_calls": 0, "in_tx_at_exit": None}
    real_connection = store.connection

    class _TrackedConn:
        def __init__(self, inner):
            self._inner = inner

        def rollback(self):
            tracked["rollback_calls"] += 1
            return self._inner.rollback()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    @contextmanager
    def tracked_connection():
        with real_connection() as conn:
            try:
                yield _TrackedConn(conn)
            finally:
                tracked["in_tx_at_exit"] = conn.in_transaction

    real_state_get = store.state_get

    def failing_state_get(conn, key, default=None):
        if key == "active":
            raise RuntimeError("snapshot failure")
        return real_state_get(conn, key, default)

    monkeypatch.setattr(store, "connection", tracked_connection)
    monkeypatch.setattr(store, "state_get", failing_state_get)

    with pytest.raises(RuntimeError, match="snapshot failure"):
        store.status()

    assert tracked["rollback_calls"] >= 1
    assert tracked["in_tx_at_exit"] is False


def test_status_interrupted_branch_reads_single_snapshot_on_commit(semantic_store, tmp_path, monkeypatch):
    from PIL import Image

    store = semantic_store
    media = tmp_path / "interrupted-snap.jpg"
    Image.new("RGB", (4, 4), color=(30, 60, 90)).save(media, format="JPEG")
    row = _row("one")
    row["path"] = str(media)
    generation = _seed_generation(store, {"one": row}, stat=True)
    with store.connection() as conn:
        store.state_put(conn, "job", {
            "running": True, "state": "indexing", "lease": "lease-1",
            "generation": generation, "updated_at": time.time() - 700,
        })

    real_connection = store.connection

    class _CommitHookConn:
        def __init__(self, inner):
            self._inner = inner
            self._committed = False

        def commit(self):
            res = self._inner.commit()
            if not self._committed:
                self._committed = True
                monkeypatch.setattr(store, "connection", real_connection)
                store.activate(generation, verify_source=True)
            return res

        def __getattr__(self, name):
            return getattr(self._inner, name)

    @contextmanager
    def hooked_connection():
        with real_connection() as conn:
            yield _CommitHookConn(conn)

    monkeypatch.setattr(store, "connection", hooked_connection)

    res = store.status()

    assert res["job"]["state"] == "interrupted"
    assert res["ready"] is False
    assert res["active_generation"] is None


def test_status_interrupted_branch_reads_single_snapshot_on_rollback(semantic_store, tmp_path, monkeypatch):
    from PIL import Image

    store = semantic_store
    media = tmp_path / "raced-snap.jpg"
    Image.new("RGB", (4, 4), color=(90, 60, 30)).save(media, format="JPEG")
    row = _row("one")
    row["path"] = str(media)
    generation = _seed_generation(store, {"one": row}, stat=True)
    with store.connection() as conn:
        store.state_put(conn, "job", {
            "running": True, "state": "indexing", "lease": "lease-1",
            "generation": generation, "updated_at": time.time() - 700,
        })

    real_connection = store.connection
    real_state_get = store.state_get
    calls = {"job": 0}

    def racy_state_get(conn, key, default=None):
        val = real_state_get(conn, key, default)
        if key == "job":
            calls["job"] += 1
            if calls["job"] == 1:
                with closing(sqlite3.connect(store.SEMANTIC_DB_PATH, timeout=20)) as other:
                    other.execute("BEGIN IMMEDIATE")
                    updated = dict(val, updated_at=time.time())
                    other.execute(
                        "INSERT INTO state VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        ("job", json.dumps(updated)),
                    )
                    other.commit()
        return val

    class _RollbackHookConn:
        def __init__(self, inner):
            self._inner = inner
            self._saw_immediate = False
            self._raced = False

        def execute(self, sql, *args, **kwargs):
            if sql.strip().upper().startswith("BEGIN IMMEDIATE"):
                self._saw_immediate = True
            return self._inner.execute(sql, *args, **kwargs)

        def rollback(self):
            res = self._inner.rollback()
            if self._saw_immediate and not self._raced:
                self._raced = True
                monkeypatch.setattr(store, "connection", real_connection)
                monkeypatch.setattr(store, "state_get", real_state_get)
                store.activate(generation, lease="lease-1", verify_source=True)
                store.job_update("lease-1", running=False, state="complete")
            return res

        def __getattr__(self, name):
            return getattr(self._inner, name)

    @contextmanager
    def hooked_connection():
        with real_connection() as conn:
            yield _RollbackHookConn(conn)

    monkeypatch.setattr(store, "connection", hooked_connection)
    monkeypatch.setattr(store, "state_get", racy_state_get)

    res = store.status()

    assert res["job"]["running"] is True
    assert res["job"]["state"] == "indexing"
    assert res["ready"] is False
    assert res["active_generation"] is None
