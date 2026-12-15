"""Internal background inference worker; all user controls are through the SPA."""
import io
import hashlib
import os
import sys
import threading
import time

import semantic_store as store


def _low_priority():
    try:
        if hasattr(os, "nice"):
            os.nice(10)
        else:
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass  # Priority is a responsiveness hint, never an indexing prerequisite.


def build(lease):
    finished = threading.Event()

    def heartbeat():
        while not finished.wait(10):
            if not store.job_update(lease):
                return

    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        _low_priority()
        rows = store.catalog_rows()
        plan = [(identity, row, store.fingerprint(identity, row)) for identity, row in rows.items()]
        generation = store.digest([store.profile(), [(identity, fp) for identity, _, fp in plan]])
        photos = sum(row.get("media_type") != "video" for _, row, _ in plan)
        if not plan:
            store.job_update(lease, running=False, state="empty", phase="Add photos to the library first")
            return
        with store.connection() as conn:
            conn.execute("INSERT OR IGNORE INTO builds VALUES (?,?,?,?,?,?,?)",
                         (generation, store.profile(), "building", len(plan), photos, len(plan)-photos, time.time()))
        if not store.job_update(lease, generation=generation, total=len(plan), state="indexing", phase="Loading local model"):
            store.job_update(lease, running=False, state="stopped", phase="Stopped; resume available")
            return
        import torch
        from sentence_transformers import SentenceTransformer
        from PIL import Image, ImageOps
        import imaging  # Registers HEIF support and the established pixel limits.
        torch.set_num_threads(4)
        model = SentenceTransformer(store.SEMANTIC_MODEL, revision=store.SEMANTIC_REVISION,
            device="cpu", config_kwargs={"audio_config": None},
            model_kwargs={"torch_dtype": torch.float32}, trust_remote_code=False)
        done = failed = 0
        for identity, row, fp in plan:
            if not store.job_update(lease, done=done, failed=failed, phase="Indexing local media"):
                store.job_update(lease, running=False, state="stopped", phase="Stopped; resume available")
                return
            with store.connection() as conn:
                cached = conn.execute("SELECT 1 FROM vectors WHERE id=? AND fingerprint=?", (identity, fp)).fetchone()
            try:
                if not cached:
                    source_signature = store.file_signature(row["path"])
                    text = store.document_text(row)
                    caption = model.encode(text, prompt_name="Document", normalize_embeddings=True) if text else None
                    image_vectors, joint_vectors, timestamps = [], [], []
                    if row.get("media_type") == "video":
                        from video import search_timestamps, search_frame
                        timestamps = search_timestamps(row["path"], fps=store.SEMANTIC_VIDEO_FPS)
                        for number, timestamp in enumerate(timestamps):
                            if not store.job_update(lease, phase=f"Indexing video frame {number+1} of {len(timestamps)}", done=done, failed=failed):
                                store.job_update(lease, running=False, state="stopped", phase="Stopped; frame checkpoints saved")
                                return
                            frame = search_frame(row["path"], timestamp)
                            key = store.digest([timestamp, hashlib.sha256(frame).hexdigest()])
                            features = store.cached_frame(identity, fp, key)
                            if features is None:
                                with Image.open(io.BytesIO(frame)) as original:
                                    image = ImageOps.exif_transpose(original).convert("RGB")
                                visual = model.encode({"image": image}, normalize_embeddings=True)
                                combined = model.encode({"text": "title: none | text: "+text+" <|image|>", "image": image},
                                                        normalize_embeddings=True) if text else visual
                                store.write_frame(identity, fp, key, visual, combined, lease)
                                features = (visual, combined)
                            image_vectors.append(features[0]); joint_vectors.append(features[1])
                    else:
                        with imaging.safe_open(row["path"]) as original:
                            image = ImageOps.exif_transpose(original).convert("RGB")
                        image_vectors = [model.encode({"image": image}, normalize_embeddings=True)]
                        joint_vectors = [model.encode({"text": "title: none | text: "+text+" <|image|>", "image": image},
                                                      normalize_embeddings=True)] if text else image_vectors
                    # A media/caption change during inference must not be saved as
                    # fresh under the old fingerprint.
                    current = store.catalog_row(identity)
                    if current is None or store.fingerprint(identity, current) != fp:
                        raise ValueError("Source changed during indexing")
                    meta = store.metadata(identity, row)
                    meta["file_signature"] = source_signature
                    meta["frame_times"] = timestamps
                    store.write_vectors(identity, fp, image_vectors, caption, joint_vectors, meta, lease=lease)
                store.commit_member(generation, identity, fp, lease)
                done += 1
            except store.BuildConflict:
                raise
            except Exception as exc:
                failed += 1
                # No personal filenames, paths, captions or provider exception
                # strings are emitted or placed into user-facing status.
                store.job_update(lease, last_error=type(exc).__name__)
        if failed:
            store.job_update(lease, running=False, state="incomplete", done=done, failed=failed,
                             phase="Some items failed; resume to retry")
            return
        if not store.job_update(lease, phase="Verifying coverage", done=done, failed=0):
            store.job_update(lease, running=False, state="stopped", phase="Stopped; resume available")
            return
        current = store.catalog_rows()
        fresh = [(identity, store.fingerprint(identity, row)) for identity, row in current.items()]
        verified = store.digest([store.profile(), fresh])
        if verified != generation:
            store.job_update(lease, running=False, state="changed", phase="Library changed; resume to refresh")
            return
        try:
            store.activate(generation, lease=lease, verify_source=True)
        except ValueError as exc:
            if isinstance(exc, store.CatalogChanged) or "Library changed" in str(exc):
                store.job_update(lease, running=False, state="changed", phase="Library changed; resume to refresh")
                return
            raise
        store.job_update(lease, running=False, state="complete", done=done, failed=0, phase="Visual search ready")
    except store.BuildConflict:
        return
    except Exception as exc:
        store.job_update(lease, running=False, state="failed", phase="Local indexing could not finish",
                         last_error=type(exc).__name__)
    finally:
        finished.set()


if __name__ == "__main__":
    build(sys.argv[1])
