from contextlib import closing
import io
import json
import sqlite3
import sys
import time
import types

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def worker_env(tmp_path, monkeypatch):
    import semantic_store as store
    import semantic_worker as worker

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
    monkeypatch.setattr(worker, "_low_priority", lambda: None)

    with closing(sqlite3.connect(store.IMAGE_CATALOG_PATH)) as conn:
        conn.execute("CREATE TABLE images (id TEXT PRIMARY KEY, data_json TEXT NOT NULL)")
        conn.commit()

    encode_calls = []
    init_calls = []
    on_encode = []

    class FakeSentenceTransformer:
        def __init__(self, model_name, **kwargs):
            init_calls.append((model_name, kwargs))

        def encode(self, payload, **kwargs):
            encode_calls.append(payload)
            if on_encode:
                on_encode[0](payload, len(encode_calls))
            vec = np.zeros(768, dtype=np.float32)
            vec[0] = 1.0
            return vec

    fake_torch = types.SimpleNamespace(
        float32="float32",
        set_num_threads=lambda _n: None,
    )
    fake_st = types.SimpleNamespace(SentenceTransformer=FakeSentenceTransformer)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    return types.SimpleNamespace(
        store=store,
        worker=worker,
        tmp_path=tmp_path,
        encode_calls=encode_calls,
        init_calls=init_calls,
        on_encode=on_encode,
    )


def _seed_lease(store, lease="lease-1"):
    with store.connection() as conn:
        store.state_put(conn, "job", {
            "running": True,
            "state": "preparing",
            "lease": lease,
            "total": 0,
            "done": 0,
            "failed": 0,
            "phase": "Preparing library",
            "updated_at": time.time(),
        })
    return lease


def _make_photo(tmp_path, name, caption="a red bicycle"):
    path = tmp_path / f"{name}.jpg"
    Image.new("RGB", (4, 4), color=(128, 64, 32)).save(path, format="JPEG")
    return {
        "path": str(path),
        "filename": f"{name}.jpg",
        "media_type": "image",
        "caption_json": json.dumps({"caption": caption, "weather": "sunny"}),
        "metadata": {},
    }


def _write_catalog(store, rows):
    with closing(sqlite3.connect(store.IMAGE_CATALOG_PATH)) as conn:
        conn.execute("DELETE FROM images")
        conn.executemany(
            "INSERT OR REPLACE INTO images(id,data_json) VALUES (?,?)",
            [(identity, json.dumps(row)) for identity, row in rows.items()],
        )
        conn.commit()


def test_build_complete(worker_env, monkeypatch):
    store, worker, tmp_path = worker_env.store, worker_env.worker, worker_env.tmp_path
    _write_catalog(store, {
        "p1": _make_photo(tmp_path, "p1", "red bicycle"),
        "p2": _make_photo(tmp_path, "p2", "blue lake"),
    })
    real_fp = store.fingerprint
    fp_calls = []

    def counted_fp(identity, row, *, stat=True):
        fp_calls.append(identity)
        return real_fp(identity, row, stat=stat)

    monkeypatch.setattr(store, "fingerprint", counted_fp)
    lease = _seed_lease(store)

    worker.build(lease)

    status = store.status()
    assert status["ready"] is True
    assert status["job"]["running"] is False
    assert status["job"]["state"] == "complete"
    assert status["job"]["done"] == 2
    assert status["job"]["failed"] == 0
    assert status["job"].get("lease") is None
    assert status["index"] == {"photos": 2, "videos": 0, "total": 2}
    assert len(fp_calls) == 6


def test_build_empty(worker_env):
    store, worker = worker_env.store, worker_env.worker
    lease = _seed_lease(store)

    worker.build(lease)

    status = store.status()
    assert status["ready"] is False
    assert status["job"]["running"] is False
    assert status["job"]["state"] == "empty"
    assert worker_env.init_calls == []


def test_build_incomplete(worker_env):
    store, worker, tmp_path = worker_env.store, worker_env.worker, worker_env.tmp_path
    good = _make_photo(tmp_path, "p1", "red bicycle")
    missing = {
        "path": str(tmp_path / "missing.jpg"),
        "filename": "missing.jpg",
        "media_type": "image",
        "caption_json": json.dumps({"caption": "missing photo"}),
        "metadata": {},
    }
    _write_catalog(store, {"p1": good, "p2": missing})
    lease = _seed_lease(store)

    worker.build(lease)

    status = store.status()
    assert status["ready"] is False
    assert status["job"]["running"] is False
    assert status["job"]["state"] == "incomplete"
    assert status["job"]["done"] == 1
    assert status["job"]["failed"] == 1
    with store.connection() as conn:
        ids = [r[0] for r in conn.execute("SELECT id FROM vectors")]
    assert ids == ["p1"]


def test_build_stopped(worker_env):
    store, worker, tmp_path = worker_env.store, worker_env.worker, worker_env.tmp_path
    _write_catalog(store, {
        "p1": _make_photo(tmp_path, "p1"),
        "p2": _make_photo(tmp_path, "p2"),
    })
    lease = _seed_lease(store)

    def stop_on_first(_payload, count):
        if count == 1:
            store.stop()

    worker_env.on_encode.append(stop_on_first)

    worker.build(lease)

    status = store.status()
    assert status["ready"] is False
    assert status["job"]["running"] is False
    assert status["job"]["state"] == "stopped"
    assert status["job"]["done"] == 1
    assert len(worker_env.encode_calls) == 3


def test_build_changed_before_verify(worker_env):
    store, worker, tmp_path = worker_env.store, worker_env.worker, worker_env.tmp_path
    row1 = _make_photo(tmp_path, "p1")
    row2 = _make_photo(tmp_path, "p2")
    _write_catalog(store, {"p1": row1})
    lease = _seed_lease(store)

    def add_row_mid_build(_payload, count):
        if count == 1:
            _write_catalog(store, {"p1": row1, "p2": row2})

    worker_env.on_encode.append(add_row_mid_build)

    worker.build(lease)

    status = store.status()
    assert status["ready"] is False
    assert status["job"]["running"] is False
    assert status["job"]["state"] == "changed"


def test_build_changed_at_activate_race(worker_env, monkeypatch):
    store, worker, tmp_path = worker_env.store, worker_env.worker, worker_env.tmp_path
    row1 = _make_photo(tmp_path, "p1")
    row2 = _make_photo(tmp_path, "p2")
    _write_catalog(store, {"p1": row1})
    lease = _seed_lease(store)
    real_activate = store.activate

    def racy_activate(generation, *, lease=None, verify_source=False):
        _write_catalog(store, {"p1": row1, "p2": row2})
        return real_activate(generation, lease=lease, verify_source=verify_source)

    monkeypatch.setattr(store, "activate", racy_activate)

    worker.build(lease)

    status = store.status()
    assert status["ready"] is False
    assert status["job"]["running"] is False
    assert status["job"]["state"] == "changed"


def test_build_source_changed_during_indexing(worker_env):
    store, worker, tmp_path = worker_env.store, worker_env.worker, worker_env.tmp_path
    row1 = _make_photo(tmp_path, "p1", "initial caption")
    row2 = _make_photo(tmp_path, "p2", "second photo")
    _write_catalog(store, {"p1": row1, "p2": row2})
    lease = _seed_lease(store)

    def mutate_p1(_payload, count):
        if count == 1:
            edited = dict(row1, caption_json=json.dumps({"caption": "edited caption", "weather": "sunny"}))
            _write_catalog(store, {"p1": edited, "p2": row2})

    worker_env.on_encode.append(mutate_p1)

    worker.build(lease)

    status = store.status()
    assert status["ready"] is False
    assert status["job"]["running"] is False
    assert status["job"]["state"] == "incomplete"
    assert status["job"]["done"] == 1
    assert status["job"]["failed"] == 1
    assert status["job"]["last_error"] == "ValueError"
    with store.connection() as conn:
        ids = [r[0] for r in conn.execute("SELECT id FROM vectors")]
    assert ids == ["p2"]


def test_build_stops_immediately_on_build_conflict_and_preserves_interrupted(worker_env):
    store, worker, tmp_path = worker_env.store, worker_env.worker, worker_env.tmp_path
    _write_catalog(store, {
        "p1": _make_photo(tmp_path, "p1"),
        "p2": _make_photo(tmp_path, "p2"),
        "p3": _make_photo(tmp_path, "p3"),
    })
    lease = _seed_lease(store)

    def expire_on_first(_payload, count):
        if count == 1:
            with store.connection() as conn:
                conn.execute("BEGIN IMMEDIATE")
                job = store.state_get(conn, "job", {})
                job["updated_at"] = time.time() - 700
                store.state_put(conn, "job", job)
            timed_out = store.status()
            assert timed_out["job"]["state"] == "interrupted"

    worker_env.on_encode.append(expire_on_first)

    worker.build(lease)

    status = store.status()
    assert len(worker_env.encode_calls) == 3
    assert status["ready"] is False
    assert status["job"]["running"] is False
    assert status["job"]["state"] == "interrupted"
    assert status["job"].get("lease") is None
    with store.connection() as conn:
        assert conn.execute("SELECT count(*) FROM vectors").fetchone()[0] == 0


def test_build_stops_on_build_conflict_when_lease_replaced(worker_env):
    store, worker, tmp_path = worker_env.store, worker_env.worker, worker_env.tmp_path
    _write_catalog(store, {
        "p1": _make_photo(tmp_path, "p1"),
        "p2": _make_photo(tmp_path, "p2"),
    })
    lease = _seed_lease(store, lease="lease-1")

    def takeover_on_first(_payload, count):
        if count == 1:
            with store.connection() as conn:
                conn.execute("BEGIN IMMEDIATE")
                store.state_put(conn, "job", {
                    "running": True,
                    "state": "indexing",
                    "lease": "lease-2",
                    "total": 2,
                    "done": 0,
                    "failed": 0,
                    "phase": "Indexing local media",
                    "updated_at": time.time(),
                })

    worker_env.on_encode.append(takeover_on_first)

    worker.build(lease)

    status = store.status()
    assert len(worker_env.encode_calls) == 3
    assert status["job"]["running"] is True
    assert status["job"]["state"] == "indexing"
    assert status["job"]["lease"] == "lease-2"


def test_build_video_frame_checkpoint_and_resume(worker_env, monkeypatch):
    import video

    store, worker, tmp_path = worker_env.store, worker_env.worker, worker_env.tmp_path
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"synthetic video")

    def _jpeg_bytes(color):
        buf = io.BytesIO()
        Image.new("RGB", (4, 4), color=color).save(buf, format="JPEG")
        return buf.getvalue()

    frames = {0.5: _jpeg_bytes((10, 20, 30)), 1.5: _jpeg_bytes((40, 50, 60))}
    monkeypatch.setattr(video, "search_timestamps", lambda _path, fps=2.0: [0.5, 1.5])
    monkeypatch.setattr(video, "search_frame", lambda _path, ts: frames[ts])

    _write_catalog(store, {
        "v1": {
            "path": str(clip),
            "filename": "clip.mp4",
            "media_type": "video",
            "caption_json": json.dumps({"caption": "sunset waves", "weather": "sunny"}),
            "metadata": {},
        }
    })

    lease1 = _seed_lease(store, lease="lease-video-1")
    worker_env.on_encode.append(lambda _payload, count: store.stop() if count == 3 else None)

    worker.build(lease1)

    stopped = store.status()
    assert stopped["ready"] is False
    assert stopped["job"]["running"] is False
    assert stopped["job"]["state"] == "stopped"
    with store.connection() as conn:
        assert conn.execute("SELECT count(*) FROM frame_cache").fetchone()[0] == 1

    worker_env.encode_calls.clear()
    worker_env.on_encode.clear()
    lease2 = _seed_lease(store, lease="lease-video-2")

    worker.build(lease2)

    resumed = store.status()
    assert resumed["ready"] is True
    assert resumed["job"]["state"] == "complete"
    assert resumed["index"] == {"photos": 0, "videos": 1, "total": 1}
    assert len(worker_env.encode_calls) == 3
    with store.connection() as conn:
        assert conn.execute("SELECT count(*) FROM frame_cache").fetchone()[0] == 2
