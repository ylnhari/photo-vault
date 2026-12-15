"""Local, generation-isolated multimodal retrieval and private evaluation.

This module imports only the standard library and lightweight catalog helpers.
Model and numerical libraries load only when inference/search is requested.
"""
from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sqlite3
import subprocess
import sys
import threading
import time
import uuid

from constants import (SEMANTIC_DB_PATH, SEMANTIC_MODEL, SEMANTIC_REVISION,
                       SEMANTIC_DIMENSION, IMAGE_CATALOG_PATH, DATA_DIR)
from constants import SEMANTIC_VIDEO_FPS
from catalog_db import _resolve_projection_capture

MODES = ("combined", "image", "caption", "joint", "lexical")
FILTER_FIELDS = {"year", "month", "media_type", "place", "weather", "occasion",
                 "scene", "festival_name", "group_size", "person_count", "mood",
                 "clothing_style", "location_type", "season", "photo_type", "time_of_day"}
# Lock order:
# 1. _process_lock is a leaf lock guarding _process, _process_lease, _process_seq,
#    and _pending_processes. Never acquire _lock or open/wait on SQLite (including
#    BEGIN IMMEDIATE) while holding _process_lock, and never acquire _process_lock
#    inside a SQLite BEGIN IMMEDIATE transaction.
# 2. _lock guards only _catalog_signature_cache and _snapshot_cache, and must not
#    be acquired by status()/start() while a SQLite write transaction is open.
_lock = threading.RLock()
_process_lock = threading.Lock()
_model_lock = threading.Lock()
_query_model = None
_query_cache = OrderedDict()
_snapshot_cache = None
_process = None
_process_lease = None
_process_seq = 0
_pending_processes = []
_warm_thread = None
_warm_lock = threading.Lock()
_JOB_STALE_TIMEOUT_S = 600
_SCHEMA = f"gemma2-full-image-caption-joint-768-v2-video{SEMANTIC_VIDEO_FPS:g}fps-scenes-max"


class SemanticUnavailable(RuntimeError):
    pass


class BuildConflict(RuntimeError):
    pass


class CatalogChanged(ValueError):
    pass


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                     separators=(",", ":")).encode()).hexdigest()


@contextmanager
def connection():
    os.makedirs(os.path.dirname(SEMANTIC_DB_PATH), exist_ok=True)
    conn = sqlite3.connect(SEMANTIC_DB_PATH, timeout=20)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS builds (
          generation TEXT PRIMARY KEY, profile TEXT NOT NULL, status TEXT NOT NULL,
          expected INTEGER NOT NULL, photos INTEGER NOT NULL, videos INTEGER NOT NULL,
          created REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS vectors (
          id TEXT NOT NULL, fingerprint TEXT NOT NULL, frames INTEGER NOT NULL,
          image BLOB NOT NULL, caption BLOB, joint BLOB NOT NULL, metadata TEXT NOT NULL,
          PRIMARY KEY(id,fingerprint));
        CREATE TABLE IF NOT EXISTS members (
          generation TEXT NOT NULL, id TEXT NOT NULL, fingerprint TEXT NOT NULL,
          PRIMARY KEY(generation,id));
        CREATE TABLE IF NOT EXISTS evaluations (
          id TEXT PRIMARY KEY, payload TEXT NOT NULL, created REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS frame_cache (
          id TEXT NOT NULL, fingerprint TEXT NOT NULL, frame_key TEXT NOT NULL,
          image BLOB NOT NULL, joint BLOB NOT NULL,
          PRIMARY KEY(id,fingerprint,frame_key));
        """)
        conn.commit()
        yield conn
        conn.commit()
    finally:
        conn.close()


def state_get(conn, key, default=None):
    row = conn.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def state_put(conn, key, value):
    conn.execute("INSERT INTO state VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                 (key, json.dumps(value)))


def _catalog_ro_uri():
    return Path(os.path.abspath(IMAGE_CATALOG_PATH)).as_uri() + "?mode=ro"


def catalog_rows():
    if not os.path.exists(IMAGE_CATALOG_PATH):
        return {}
    # The worker never writes into the production catalog or calls provider code.
    conn = sqlite3.connect(_catalog_ro_uri(), uri=True, timeout=20)
    try:
        return {identity: json.loads(raw) for identity, raw in
                conn.execute("SELECT id,data_json FROM images ORDER BY id")}
    finally:
        conn.close()


def catalog_row(identity):
    conn = sqlite3.connect(_catalog_ro_uri(), uri=True, timeout=20)
    try:
        row = conn.execute("SELECT data_json FROM images WHERE id=?", (identity,)).fetchone()
        return json.loads(row[0]) if row else None
    finally:
        conn.close()


def metadata(identity, row):
    raw = row.get("caption_json") or ""
    try:
        attrs = json.loads(raw) if raw else {}
    except (ValueError, TypeError):
        attrs = {"caption": raw if isinstance(raw, str) else ""}
    if not isinstance(attrs, dict) or attrs.get("error"):
        attrs = {}
    date, canonical, _ = _resolve_projection_capture(row)
    meta = {k: attrs.get(k, "") for k in FILTER_FIELDS}
    meta.update({"id": identity, "path": row.get("path", ""),
                 "filename": row.get("filename") or os.path.basename(row.get("path", "")),
                 "caption": attrs.get("caption", ""), "caption_json": raw,
                 "media_type": row.get("media_type", "image"),
                 "duration_s": row.get("duration_s", 0),
                 "year": canonical[:4] if canonical else "Unknown",
                 "month": canonical[5:7] if canonical else "00",
                 "date": date, "text_in_image": attrs.get("text_in_image", "")})
    meta["place"] = " ".join(str(source.get(key) or "") for source in
                             (attrs, row.get("metadata") or {}, row)
                             for key in ("place", "location", "landmark", "city", "country")).strip()
    return meta


def file_signature(path):
    try:
        info = os.stat(path)
        return [info.st_size, info.st_mtime_ns]
    except OSError:
        return None


def catalog_signature(rows):
    return digest(rows)


_catalog_signature_cache = None


def current_catalog_signature():
    global _catalog_signature_cache
    stamp = _catalog_stamp()
    with _lock:
        if not _catalog_signature_cache or _catalog_signature_cache[0] != stamp:
            _catalog_signature_cache = (stamp, catalog_signature(catalog_rows()))
        return _catalog_signature_cache[1]


def document_text(row):
    # Same caption construction as the established text pipeline; no inference.
    from vision import build_embedding_text, parse_vision_attributes
    raw = row.get("caption_json")
    return build_embedding_text(parse_vision_attributes(raw)) if raw else ""


def fingerprint(identity, row, *, stat=True):
    path = row.get("path", "")
    try:
        info = os.stat(path) if stat else None
        media = [identity, path, info.st_size, info.st_mtime_ns] if info else [identity, path]
    except OSError:
        media = [identity, path, "missing"]
    return digest([SEMANTIC_MODEL, SEMANTIC_REVISION, _SCHEMA, media,
                   document_text(row), metadata(identity, row)])


def profile():
    return digest([SEMANTIC_MODEL, SEMANTIC_REVISION, SEMANTIC_DIMENSION, _SCHEMA])


def _process_exited(proc):
    poll = getattr(proc, "poll", None)
    return callable(poll) and poll() is not None


def _reap_handle(proc):
    wait = getattr(proc, "wait", None)
    if callable(wait):
        try:
            wait(timeout=0)
        except Exception:
            pass


def _reap_locked(reap_active=True):
    global _process, _process_lease
    still_pending = []
    for proc in _pending_processes:
        if _process_exited(proc):
            _reap_handle(proc)
        else:
            still_pending.append(proc)
    _pending_processes[:] = still_pending
    if reap_active and _process is not None and _process_exited(_process):
        _reap_handle(_process)
        _process = None
        _process_lease = None


def _track_pending_locked(proc):
    if proc is not None and callable(getattr(proc, "poll", None)):
        if _process_exited(proc):
            _reap_handle(proc)
        else:
            _pending_processes.append(proc)


def _terminate_process(proc):
    terminate = getattr(proc, "terminate", None)
    if callable(terminate):
        try:
            terminate()
        except Exception:
            pass
    wait = getattr(proc, "wait", None)
    if callable(wait):
        try:
            wait(timeout=2)
            return
        except Exception:
            pass
    kill = getattr(proc, "kill", None)
    if callable(kill):
        try:
            kill()
        except Exception:
            pass
    if callable(wait):
        try:
            wait(timeout=2)
            return
        except Exception:
            pass
    with _process_lock:
        _track_pending_locked(proc)


def _dead_worker(job, proc, proc_lease):
    if not job.get("running") or proc is None:
        return False
    if not proc_lease or proc_lease != job.get("lease"):
        return False
    return _process_exited(proc)


def _job_timed_out(job, now=None):
    current = time.time() if now is None else now
    return bool(job.get("running")) and current - job.get("updated_at", 0) > _JOB_STALE_TIMEOUT_S


def _worker_interrupted(job, proc, proc_lease):
    return _job_timed_out(job) or _dead_worker(job, proc, proc_lease)


def _read_status_snapshot(conn):
    active = state_get(conn, "active")
    build_row = conn.execute("SELECT * FROM builds WHERE generation=?", (active,)).fetchone() if active else None
    build = dict(build_row) if build_row else None
    expected_catalog = state_get(conn, "catalog:"+active) if active else None
    return active, build, expected_catalog


def status():
    with _process_lock:
        _reap_locked(reap_active=False)
        proc, proc_lease = _process, _process_lease
    with connection() as conn:
        conn.execute("BEGIN")
        try:
            job = state_get(conn, "job", {})
            if _worker_interrupted(job, proc, proc_lease):
                conn.rollback()
                conn.execute("BEGIN IMMEDIATE")
                job = state_get(conn, "job", {})
                if _worker_interrupted(job, proc, proc_lease):
                    job.update(running=False, state="interrupted", phase="Resume available")
                    job.pop("lease", None)
                    state_put(conn, "job", job)
                    active, build, expected_catalog = _read_status_snapshot(conn)
                    conn.commit()
                else:
                    active, build, expected_catalog = _read_status_snapshot(conn)
                    conn.rollback()
            else:
                active, build, expected_catalog = _read_status_snapshot(conn)
        finally:
            if conn.in_transaction:
                conn.rollback()
    with _process_lock:
        _reap_locked(reap_active=(
            _process_lease == proc_lease
            and (not job.get("running") or not _process_lease or _process_lease != job.get("lease"))
        ))
    stale = bool(expected_catalog and expected_catalog != current_catalog_signature())
    return {"ready": bool(build and build["status"] == "ready" and build["profile"] == profile() and not stale),
            "stale": stale, "active_generation": active, "model": SEMANTIC_MODEL, "revision": SEMANTIC_REVISION,
            "query_ready": _query_model is not None,
            "query_loading": bool(_warm_thread and _warm_thread.is_alive()),
            "index": {key: build[key] if build else 0 for key in ("photos", "videos")}
                     | {"total": build["expected"] if build else 0},
            "job": {"running": False, "state": "not_started", "total": 0,
                    "done": 0, "failed": 0, "phase": "", "updated_at": 0, **job}}


def has_active_index():
    if not os.path.exists(SEMANTIC_DB_PATH):
        return False
    with connection() as conn:
        active = state_get(conn, "active")
        row = conn.execute("SELECT profile,status FROM builds WHERE generation=?", (active,)).fetchone() if active else None
        return bool(row and row["profile"] == profile() and row["status"] == "ready")


def start():
    global _process, _process_lease, _process_seq
    lease = uuid.uuid4().hex
    with _process_lock:
        _reap_locked(reap_active=False)
        prev_proc, prev_lease = _process, _process_lease
    with connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        old = state_get(conn, "job", {})
        old_lease = old.get("lease")
        was_running = bool(old.get("running"))
        is_stale = _job_timed_out(old)
        is_dead = _dead_worker(old, prev_proc, prev_lease)
        if was_running and not is_stale and not is_dead:
            raise BuildConflict("A local search index build is already running")
        state_put(conn, "job", {"running": True, "state": "preparing", "lease": lease,
                                "total": 0, "done": 0, "failed": 0,
                                "phase": "Preparing library", "updated_at": time.time()})
    to_terminate = None
    with _process_lock:
        _reap_locked(reap_active=True)
        _process_seq += 1
        my_seq = _process_seq
        if _process is not None:
            owned_stale = is_stale and bool(_process_lease) and _process_lease == old_lease
            was_interrupted = not was_running and old.get("state") == "interrupted"
            if (owned_stale or was_interrupted) and not _process_exited(_process):
                to_terminate = _process
            else:
                _track_pending_locked(_process)
            _process = None
            _process_lease = None
    if to_terminate is not None:
        _terminate_process(to_terminate)
    # Inference process inherits no provider credentials. It has an independent
    # model and low process priority so indexing cannot hold up query inference.
    keep = {
        "SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP",
        "USERPROFILE", "LOCALAPPDATA", "APPDATA",
        "HOME", "XDG_CACHE_HOME", "HF_HOME", "TORCH_HOME",
    }
    env = {k: v for k, v in os.environ.items() if k.upper() in keep}
    env.update({"PHOTO_VAULT_DATA_DIR": DATA_DIR, "PHOTO_VAULT_ENV_FILE": "-",
                "PYTHONPATH": os.path.dirname(__file__), "HF_HUB_DISABLE_TELEMETRY": "1",
                "DO_NOT_TRACK": "1", "ANONYMIZED_TELEMETRY": "False",
                "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "4"})
    try:
        proc = subprocess.Popen([sys.executable, "-m", "semantic_worker", lease],
                                cwd=os.path.dirname(__file__), env=env,
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:
        with connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            job = state_get(conn, "job", {})
            if job.get("lease") == lease:
                job.update(running=False, state="failed", phase="Could not start local worker")
                job.pop("lease", None)
                state_put(conn, "job", job)
        raise SemanticUnavailable("Could not start local indexing worker") from None
    with _process_lock:
        if _process_seq == my_seq:
            _process = proc
            _process_lease = lease
        else:
            _track_pending_locked(proc)
    return status()


def stop():
    with connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        job = state_get(conn, "job", {})
        if job.get("running"):
            job.update(stop_requested=True, phase="Stopping after current item")
            state_put(conn, "job", job)
    return status()


def job_update(lease, **values):
    with connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        job = state_get(conn, "job", {})
        if not lease or job.get("lease") != lease or not job.get("running"):
            return False
        job.update(values, updated_at=time.time())
        if values.get("running") is False:
            job.pop("lease", None)
        state_put(conn, "job", job)
        return not job.get("stop_requested", False)


def normalized(vectors):
    import numpy as np
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim not in (1, 2) or array.shape[-1] != SEMANTIC_DIMENSION or array.size == 0:
        raise ValueError("Each embedding must have the recorded dimension")
    array = array.reshape(-1, SEMANTIC_DIMENSION)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if not np.isfinite(array).all() or not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("Embedding vectors must be finite and nonzero")
    return np.ascontiguousarray(array/norms, dtype=np.float32)


def _check_lease(conn, lease):
    if lease is not None:
        job = state_get(conn, "job", {})
        if job.get("lease") != lease or not job.get("running"):
            raise BuildConflict("Indexing ownership changed")


def write_vectors(identity, fp, image, caption, joint, meta, lease=None):
    image = normalized(image)
    joint = normalized(joint)
    if image.shape != joint.shape:
        raise ValueError("Image and joint frames must align")
    caption = normalized(caption) if caption is not None else None
    if caption is not None and len(caption) != 1:
        raise ValueError("A document has exactly one caption vector")
    with connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        _check_lease(conn, lease)
        # Fingerprinted rows are immutable; duplicate resume writes are harmless.
        conn.execute("INSERT OR IGNORE INTO vectors VALUES (?,?,?,?,?,?,?)",
                     (identity, fp, len(image), image.tobytes(),
                      caption.tobytes() if caption is not None else None,
                      joint.tobytes(), json.dumps(meta)))


def commit_member(generation, identity, fp, lease):
    with connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        _check_lease(conn, lease)
        conn.execute("INSERT OR REPLACE INTO members VALUES (?,?,?)", (generation, identity, fp))


def cached_frame(identity, fp, key):
    import numpy as np
    with connection() as conn:
        row = conn.execute("SELECT image,joint FROM frame_cache WHERE id=? AND fingerprint=? AND frame_key=?",
                           (identity, fp, key)).fetchone()
    return tuple(np.frombuffer(blob, dtype=np.float32).copy() for blob in row) if row else None


def write_frame(identity, fp, key, image, joint, lease):
    image, joint = normalized(image), normalized(joint)
    if len(image) != 1 or len(joint) != 1:
        raise ValueError("Each checkpoint contains one sampled frame")
    with connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        _check_lease(conn, lease)
        conn.execute("INSERT OR IGNORE INTO frame_cache VALUES (?,?,?,?,?)",
                     (identity, fp, key, image.tobytes(), joint.tobytes()))


def _check_build_ready(conn, generation):
    build = conn.execute("SELECT * FROM builds WHERE generation=?", (generation,)).fetchone()
    actual = conn.execute("SELECT count(*) FROM members m JOIN vectors v ON m.id=v.id AND m.fingerprint=v.fingerprint WHERE generation=?",
                          (generation,)).fetchone()[0]
    if not build or build["profile"] != profile() or actual != build["expected"] or actual == 0:
        raise ValueError("Cannot activate an incomplete or incompatible index")
    invalid = conn.execute("SELECT count(*) FROM members m JOIN vectors v ON m.id=v.id AND m.fingerprint=v.fingerprint WHERE generation=? AND (v.frames<1 OR length(v.image)!=v.frames*? OR length(v.joint)!=v.frames*? OR (v.caption IS NOT NULL AND length(v.caption)!=?))",
                           (generation, SEMANTIC_DIMENSION*4, SEMANTIC_DIMENSION*4, SEMANTIC_DIMENSION*4)).fetchone()[0]
    if invalid:
        raise ValueError("Cannot activate invalid vector rows")


def activate(generation, lease=None, verify_source=False):
    if not verify_source:
        with connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            _check_lease(conn, lease)
            _check_build_ready(conn, generation)
            conn.execute("UPDATE builds SET status='ready' WHERE generation=?", (generation,))
            state_put(conn, "active", generation)
        return
    with connection() as conn:
        _check_lease(conn, lease)
        _check_build_ready(conn, generation)
    # Fingerprint outside any catalog.db write lock so concurrent catalog writes
    # are never blocked by full-library stats; re-verify cheaply under the lock.
    source = sqlite3.connect(IMAGE_CATALOG_PATH, timeout=20) if os.path.exists(IMAGE_CATALOG_PATH) else None
    try:
        if source is not None:
            source.execute("BEGIN")
            rows = {identity: json.loads(raw) for identity, raw in source.execute("SELECT id,data_json FROM images ORDER BY id")}
            version = source.execute("PRAGMA data_version").fetchone()[0]
            source.rollback()
        else:
            rows = {}
            version = None
        fresh = [(identity, fingerprint(identity, row)) for identity, row in rows.items()]
        if digest([profile(), fresh]) != generation:
            raise CatalogChanged("Library changed before index publication")
        sig = catalog_signature(rows)
        with connection() as conn:
            if source is not None:
                source.execute("BEGIN IMMEDIATE")
                source.execute("SELECT 1 FROM images LIMIT 1").fetchone()
                if source.execute("PRAGMA data_version").fetchone()[0] != version:
                    raise CatalogChanged("Library changed before index publication")
            elif os.path.exists(IMAGE_CATALOG_PATH):
                raise CatalogChanged("Library changed before index publication")
            conn.execute("BEGIN IMMEDIATE")
            _check_lease(conn, lease)
            _check_build_ready(conn, generation)
            state_put(conn, "catalog:"+generation, sig)
            conn.execute("UPDATE builds SET status='ready' WHERE generation=?", (generation,))
            state_put(conn, "active", generation)
    finally:
        if source is not None:
            source.rollback()
            source.close()


def validate_filters(filters):
    if not isinstance(filters, dict):
        raise ValueError("filters must be an object")
    cleaned = {}
    for key, value in filters.items():
        if key not in FILTER_FIELDS:
            raise ValueError(f"Unsupported search filter: {key}")
        if value is None or value == "" or value == "All":
            continue
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise ValueError(f"Invalid value for {key}")
        value = str(value).strip()
        if len(value) > 200:
            raise ValueError(f"Filter {key} is too long")
        if key == "person_count" and (not value.isascii() or not value.isdigit()):
            raise ValueError("person_count must be a nonnegative integer")
        if key == "year" and value.casefold() == "unknown":
            value = "Unknown"
        if key == "year" and value != "Unknown" and not re.fullmatch(r"[0-9]{4}", value):
            raise ValueError("year must contain four digits")
        if key == "month":
            if value.casefold() == "unknown":
                value = "00"
            if not re.fullmatch(r"[0-9]{1,2}", value) or not 0 <= int(value) <= 12:
                raise ValueError("month must be between 00 and 12")
            value = f"{int(value):02d}"
        if key == "media_type" and value not in ("image", "video"):
            raise ValueError("media_type must be image or video")
        cleaned[key] = value
    return cleaned


def matches(meta, filters):
    for key, value in filters.items():
        actual = str(meta.get(key, ""))
        if key == "place":
            # Place is an explicitly substring-matched catalog location field.
            if value.casefold() not in actual.casefold():
                return False
        elif key == "person_count":
            try:
                if int(actual) != int(value):
                    return False
            except ValueError:
                return False
        elif actual.casefold() != value.casefold():
            return False
    return True


def query_vector(text):
    global _query_model
    import numpy as np
    key = (profile(), text)
    with _model_lock:
        if key in _query_cache:
            _query_cache.move_to_end(key)
            return _query_cache[key].copy()
        if _query_model is None:
            try:
                import torch
                from sentence_transformers import SentenceTransformer
                torch.set_num_threads(2)
                os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
                _query_model = SentenceTransformer(SEMANTIC_MODEL, revision=SEMANTIC_REVISION,
                    device="cpu", config_kwargs={"vision_config": None, "audio_config": None},
                    model_kwargs={"torch_dtype": torch.float32}, trust_remote_code=False,
                    local_files_only=True)
            except Exception:
                raise SemanticUnavailable("Local search model is unavailable. Install the multimodal extra and build the search index.") from None
        try:
            result = normalized(_query_model.encode(text, prompt_name="SearchQuery", normalize_embeddings=True))[0]
        except Exception:
            raise SemanticUnavailable("Local query inference failed") from None
        _query_cache[key] = result
        while len(_query_cache) > 128:
            _query_cache.popitem(last=False)
        return np.asarray(result).copy()


def warm_query_async():
    """Warm only on an explicit Discover/index action; never on app startup."""
    global _warm_thread
    with _warm_lock:
        if _query_model is not None or (_warm_thread and _warm_thread.is_alive()):
            return
        def warm():
            try:
                query_vector("local photo search")
            except SemanticUnavailable:
                pass  # Status and real search still report model availability.
        _warm_thread = threading.Thread(target=warm, daemon=True)
        _warm_thread.start()


def _catalog_stamp():
    stamps = []
    for path in (IMAGE_CATALOG_PATH, IMAGE_CATALOG_PATH+"-wal"):
        try:
            stat = os.stat(path)
            stamps.append((stat.st_size, stat.st_mtime_ns))
        except OSError:
            stamps.append(None)
    return tuple(stamps)


def snapshot(generation):
    global _snapshot_cache
    import numpy as np
    stamp = _catalog_stamp()
    with _lock:
        with connection() as conn:
            count = conn.execute("SELECT count(*) FROM members WHERE generation=?", (generation,)).fetchone()[0]
        key = (generation, stamp, count)
        if _snapshot_cache and _snapshot_cache[0] == key:
            return _snapshot_cache[1]
        rows = catalog_rows()
        with connection() as conn:
            stored = conn.execute("SELECT v.* FROM members m JOIN vectors v ON m.id=v.id AND m.fingerprint=v.fingerprint WHERE generation=? ORDER BY m.id",
                                  (generation,)).fetchall()
        metas, image, joint, captions, owners, doc_valid, joint_valid, media_signatures = [], [], [], [], [], [], [], []
        for row in stored:
            current = rows.get(row["id"])
            if current is None:
                continue  # Catalog deletions never resurface through old vectors.
            meta = metadata(row["id"], current)
            old = json.loads(row["metadata"])
            media_signatures.append(old.get("file_signature"))
            i = len(metas)
            metas.append(meta)
            frames = row["frames"]
            image.append(np.frombuffer(row["image"], dtype=np.float32).reshape(frames, SEMANTIC_DIMENSION))
            joint.append(np.frombuffer(row["joint"], dtype=np.float32).reshape(frames, SEMANTIC_DIMENSION))
            owners.extend([i]*frames)
            valid = old.get("caption_json") == meta.get("caption_json") and row["caption"] is not None
            doc_valid.append(valid)
            joint_valid.append(old.get("caption_json") == meta.get("caption_json"))
            captions.append(np.frombuffer(row["caption"], dtype=np.float32) if valid else np.zeros(SEMANTIC_DIMENSION, dtype=np.float32))
        result = {"metas": metas, "image": np.concatenate(image) if image else np.empty((0, SEMANTIC_DIMENSION), dtype=np.float32),
                  "joint": np.concatenate(joint) if joint else np.empty((0, SEMANTIC_DIMENSION), dtype=np.float32),
                  "caption": np.stack(captions) if captions else np.empty((0, SEMANTIC_DIMENSION), dtype=np.float32),
                  "owners": np.asarray(owners, dtype=np.int32), "doc_valid": np.asarray(doc_valid, dtype=bool),
                  "joint_valid": np.asarray(joint_valid, dtype=bool), "file_signatures": media_signatures}
        result["catalog_total"] = len(rows)
        for field in ("image", "joint", "caption"):
            if not np.isfinite(result[field]).all():
                raise SemanticUnavailable("Stored search vectors failed validation")
        _snapshot_cache = (key, result)
        return result


def card(meta):
    return {key: meta.get(key, "") for key in ("id", "filename", "caption", "year", "occasion", "media_type", "duration_s")} | {"exists": True}


def _resolve_generation(generation, preview):
    with connection() as conn:
        job = state_get(conn, "job", {})
        selected = generation or (job.get("generation") if preview else None) or state_get(conn, "active")
        build = conn.execute("SELECT * FROM builds WHERE generation=?", (selected,)).fetchone() if selected else None
        if not build or build["profile"] != profile() or (build["status"] != "ready" and not preview):
            raise SemanticUnavailable("No complete visual search index is available yet")
        if build["status"] != "ready" and (selected != job.get("generation") or
                job.get("state") not in ("indexing", "stopped", "interrupted", "incomplete", "changed", "failed")):
            raise SemanticUnavailable("Only the current staged build is available for preview")
        return selected, dict(build)


def ranked(query, filters=None, person=None, generation=None, preview=False, infer=True):
    import numpy as np
    if not isinstance(query, str) or not query.strip() or len(query) > 500:
        raise ValueError("Enter a search description of 1–500 characters")
    filters = validate_filters(filters or {})
    selected, build = _resolve_generation(generation, preview)
    data = snapshot(selected)
    metas = data["metas"]
    allowed = np.asarray([matches(meta, filters) for meta in metas], dtype=bool)
    person_not_found = False
    if person:
        from tagger import get_person_embedding
        from faces import query_person_faces
        target = get_person_embedding(person)
        person_not_found = target is None
        ids = query_person_faces(target) if target is not None else set()
        allowed &= np.asarray([meta["id"] in ids for meta in metas], dtype=bool)
    vector = query_vector(query.strip()) if infer and allowed.any() else np.zeros(SEMANTIC_DIMENSION, dtype=np.float32)
    scores = {}
    for mode in ("image", "joint"):
        values = np.full(len(metas), -np.inf, dtype=np.float32)
        if len(data[mode]):
            # Preserve brief video scenes by maximum frame similarity.
            np.maximum.at(values, data["owners"], data[mode] @ vector)
        values[~allowed] = -np.inf
        if mode == "joint":
            values[~data["joint_valid"]] = -np.inf
        scores[mode] = values
    values = data["caption"] @ vector
    values[~allowed | ~data["doc_valid"]] = -np.inf
    scores["caption"] = values
    tokens = set(re.findall(r"\w+", query.casefold(), re.UNICODE))
    stopwords = {"a", "an", "the", "of", "in", "at", "on", "with", "and", "to", "for", "is", "photo", "photos", "picture", "pictures"}
    tokens = tokens-stopwords or tokens
    lexical = np.full(len(metas), -np.inf, dtype=np.float32)
    for i, meta in enumerate(metas):
        if not allowed[i]:
            continue
        text = " ".join(str(meta.get(k) or "") for k in ("filename", "caption", "text_in_image", "place")).casefold()
        count = len(tokens & set(re.findall(r"\w+", text, re.UNICODE)))
        if count:
            lexical[i] = count/max(1, len(tokens)) + (1 if query.casefold() in text else 0)
    scores["lexical"] = lexical
    orders = {mode: [int(i) for i in np.argsort(-values, kind="stable") if np.isfinite(values[i])]
              for mode, values in scores.items()}
    freshness = {}
    def fresh(index):
        if index not in freshness:
            expected = data["file_signatures"][index]
            # Legacy/synthetic rows without a signature are handled by their
            # catalog identity; production worker rows always record a signature.
            freshness[index] = expected is None or file_signature(metas[index]["path"]) == expected
        return freshness[index]
    for mode, order in orders.items():
        filtered = []
        for index in order:
            if fresh(index):
                filtered.append(index)
                if len(filtered) == 500:
                    break
        orders[mode] = filtered
    fused = {}
    # Full filtered rankings are exact; bounded independent lists contribute to
    # fusion, avoiding unbounded low-ranked votes and raw-score calibration.
    for mode in ("image", "caption", "lexical"):
        for rank, index in enumerate(orders[mode][:500]):
            fused[index] = fused.get(index, 0) + 1/(60+rank+1)
    orders["combined"] = sorted(fused, key=lambda i: (-fused[i], metas[i]["id"]))
    with connection() as conn:
        expected_catalog = state_get(conn, "catalog:"+selected)
    stale = bool(expected_catalog and expected_catalog != current_catalog_signature())
    return metas, orders, {"generation": selected, "preview": build["status"] != "ready",
                           "indexed": len(metas), "total": data["catalog_total"], "stale": stale,
                           "person_not_found": person_not_found,
                           "stale_skipped": sum(not value for value in freshness.values())}


def search(q, mode="combined", filters=None, person=None, top_k=60, generation=None, preview=False):
    if mode not in MODES:
        raise ValueError("Unsupported search mode")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 250:
        raise ValueError("top_k must be between 1 and 250")
    start_time = time.perf_counter()
    metas, orders, context = ranked(q, filters, person, generation, preview, infer=mode != "lexical")
    return {"results": [card(metas[i]) for i in orders[mode][:top_k]], "query": q,
            "mode": mode, **context, "latency_ms": (time.perf_counter()-start_time)*1000}


def legacy_search(q, filters=None, person=None, top_k=60):
    """Make existing Smart Search use the verified complete composite index."""
    result = search(q, filters=filters, person=person, top_k=min(top_k, 250))
    meta = {item["id"]: item for item in snapshot(result["generation"])["metas"]}
    identities = [item["id"] for item in result["results"] if item["id"] in meta]
    return {"ids": [identities], "metadatas": [[meta[identity] for identity in identities]],
            "stale": result["stale"], "stale_skipped": result["stale_skipped"],
            "indexed": result["indexed"], "total": result["total"],
            "person_not_found": result["person_not_found"], "search_engine": "local_multimodal"}


def evaluation_metrics(payload):
    import math
    judgments = payload["judgments"]
    complete = all(card["id"] in judgments for card in payload["pool"])
    metrics = {}
    for mode, ids in payload["rankings"].items():
        judged = sum(identity in judgments for identity in ids)
        values = {"judged": judged, "total": len(ids), "precision_at_10": None,
                  "pooled_ndcg_at_10": None, "mrr_at_10": None}
        if complete:
            grades = [judgments[identity] for identity in ids]
            values["precision_at_10"] = sum(grade >= 2 for grade in grades)/10
            values["mrr_at_10"] = next((1/(i+1) for i, grade in enumerate(grades) if grade >= 2), 0)
            dcg = sum((2**grade-1)/math.log2(i+2) for i, grade in enumerate(grades))
            ideal = sorted(judgments.values(), reverse=True)[:10]
            idcg = sum((2**grade-1)/math.log2(i+2) for i, grade in enumerate(ideal))
            values["pooled_ndcg_at_10"] = dcg/idcg if idcg else 0
        metrics[mode] = values
    return metrics, complete


def create_evaluation(q, filters=None, person=None, generation=None, preview=False):
    metas, orders, context = ranked(q, filters, person, generation, preview)
    rankings = {mode: [metas[i]["id"] for i in orders[mode][:10]] for mode in MODES}
    pool_ids = set(identity for ids in rankings.values() for identity in ids)
    pool = [card(meta) for meta in metas if meta["id"] in pool_ids]
    if not pool:
        raise ValueError("No indexed results are available to evaluate for these criteria")
    random.SystemRandom().shuffle(pool)
    identity = uuid.uuid4().hex
    payload = {"id": identity, "query": q, **context, "pool": pool,
               "rankings": rankings, "judgments": {}, "filters": filters or {}, "person": person,
               "model": SEMANTIC_MODEL, "revision": SEMANTIC_REVISION}
    payload["metrics"], payload["complete"] = evaluation_metrics(payload)
    with connection() as conn:
        conn.execute("INSERT INTO evaluations VALUES (?,?,?)", (identity, json.dumps(payload), time.time()))
    return payload


def evaluation(identity, judgments=None):
    with connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT payload FROM evaluations WHERE id=?", (identity,)).fetchone()
        if not row:
            raise KeyError("Evaluation not found")
        payload = json.loads(row[0])
        if judgments is not None:
            if not isinstance(judgments, dict):
                raise ValueError("judgments must be an object")
            allowed = {item["id"] for item in payload["pool"]}
            for item, grade in judgments.items():
                if item not in allowed or isinstance(grade, bool) or not isinstance(grade, int) or not 0 <= grade <= 3:
                    raise ValueError("Each judgment must name a pooled photo and a grade from 0 to 3")
            payload["judgments"].update(judgments)
            payload["metrics"], payload["complete"] = evaluation_metrics(payload)
            conn.execute("UPDATE evaluations SET payload=? WHERE id=?", (json.dumps(payload), identity))
        return payload
