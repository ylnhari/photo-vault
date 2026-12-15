# Photo Vault project instructions

**Agent work split:** Antigravity first, then Codex; spend Claude tokens only when all of those are out. When Antigravity runs out of quota on one Google account, Claude switches Antigravity to the next subscribed account itself and carries on without waiting: sign Antigravity out, start its Google sign-in, complete it in the browser profile already signed in to that account, approve, and continue the work. Move to Codex only after every subscribed Antigravity account is out. Antigravity and Codex build; Claude orchestrates and reviews. Any Claude session starts on Sonnet and moves to Opus only when the task needs it.

## Role
Maintain a Google Photos-like local app: index personal photos, search by face/occasion/weather/year,
browse by timeline and people. UI is a Svelte SPA talking to a FastAPI backend over JSON — no CLI scripts.

## Context
All local, no cloud, no paid APIs. Primary: LM Studio (vision + embeddings) + InsightFace (faces).
Fallback: Gemini free tier for both vision and embeddings when LM Studio is offline.
Optional local integration: an OpenAI-compatible gateway can be configured through the host's
local settings and an explicit model ID. It is never part of the automatic provider chain and is
not required for a clone to run. If a gateway substitutes a vision model, retain the actual model
label with the caption; reject embedding substitution because each vector space needs its own
collection. Keep gateway endpoints, accounts, keys, and sibling-machine documentation out of this
repository.
GEMINI_API_KEY loaded from `.env` via `constants._load_env()` — never hardcoded.
Multi-model embeddings: each model/profile gets its own ChromaDB collection; active model
selected by user in UI; registry stored in `data/embedding_registry.json`. Legacy entries
retain stored collection names and raw preprocessing. New entries record a versioned
retrieval profile, dimension, source, hashed collection identity, and cosine metric.
Route collection access through `db.collection()` so profile checks always apply.
When a local `ports.json` registry is present, resolve this app's port through it via
`constants.SERVER_PORT`; a clone may configure an explicit local port or use the documented
fallback. Never silently hunt for a free port or hardcode a user-specific port in documentation.

## Architecture
Backend (Python, UI-agnostic) + frontend (Svelte SPA). The backend modules are the durable core;
the SPA is the only UI. (The old Streamlit `app.py` was removed in the FastAPI migration.)
```
src/
  api.py          ← FastAPI: JSON endpoints + serves web/dist SPA same-origin;
                    Library/timeline/map/media lookup stay independent of AI imports
  catalog_db.py   ← SQLite JSON catalog + transactional, versioned indexed browse projection
  photo_date.py   ← lightweight canonical EXIF/filename/import capture-date resolver
  serve.py        ← launcher; reads SERVER_PORT, runs uvicorn
  jobs.py         ← background indexing job manager (worker thread, RLock, stop flag,
                    consecutive-failure abort); API polls status(), calls stop()
  vision.py       ← LM Studio first → Gemini fallback; get_image_caption(with_model=True)
                    returns (text, model_label) so the vision model is recorded per caption
  video.py        ← the ONLY home for ffmpeg (bundled imageio-ffmpeg): probe() for
                    duration/dims/codec/capture_time, poster_frame(), extract_frames() for
                    keyframes. Videos are first-class catalog rows (media_type="video"); the
                    photo vision/faces selectors exclude them and the video_vision/video_faces
                    jobs caption/face them from sampled keyframes (aggregated to one caption/
                    one vector per video). Nothing else may shell out to ffmpeg.
  embeddings.py   ← LM Studio first → Gemini gemini-embedding-001 fallback;
                    batch inference, strict vector validation, immutable retrieval profiles
  indexer.py      ← scan + vision + embed + ChromaDB; caption_json + caption_model +
                    caption_history per image; single-item ops (vision_one/embed_one/
                    index_one_full) for the job manager; content fingerprints make stale
                    caption/metadata embeddings pending again; get_missing_files() for health
  search.py       ← semantic search + attribute filters + person face filter;
                    get_available_filter_values() drives data-driven UI filters
  faces.py        ← InsightFace face detection/embedding (CPU + CUDA auto-fallback)
  tagger.py       ← register person from reference images → person_map.json
  clustering.py   ← DBSCAN face clustering
  scanner.py       ← recursive image discovery + EXIF
  ingest.py       ← import & consolidate: staging folder → library (content-hash
                    dedupe incl. videos via media_hashes.json, YYYY/MM layout).
                    media filter ("both"/"photos"/"videos") + videos route to a
                    SEPARATE tree (video_dest, default = a scanned Videos root)
                    so photos/videos can be kept apart — never forced; one mixed
                    folder + "both" also works. Audio/other files are ignored.
  backup.py       ← opportunistic incremental mirror of scan folders + data/ to
                    backup_dest (robocopy on Windows, stdlib mirror elsewhere;
                    photo/video roots additive, data/ strict mirror);
                    status() = availability + staleness
  platformfs.py   ← ALL OS-specific filesystem behavior: picker roots (drives vs
                    mounts), system-dir skip list, dest availability, OS trash
                    (Recycle Bin / Finder / freedesktop) — nothing else may
                    branch on sys.platform for filesystem work
  validator.py    ← LM Studio / Gemini health checks
  ratelimit.py    ← per-provider RPS/RPM/RPH/RPD throttle (user-set in Settings →
                    "rate_limits", 0 = unlimited); acquire() before every provider
                    inference call; sliding in-memory windows; Stop-aware (Cancelled)
  constants.py    ← paths + endpoints + GEMINI_VISION_MODELS + SERVER_PORT + _load_env()
web/
  src/App.svelte  ← lazy screens: Library, Timeline, Map, Albums, People, Manage
  src/lib/        ← api.js (fetch wrapper), PhotoGrid, Lightbox, *Tab.svelte
  dist/           ← built SPA (gitignored), served by FastAPI
data/             ← gitignored: catalog.db, chroma_db/, faces/, thumbs/, person_map.json
tests/            ← pytest; temporary isolated data and mocked providers; benchmark_revamp.py
                    is a development-only synthetic performance harness
```

## API endpoints (all under /api)
library, library/summary, library/facets, health, status, scan, index/start|stop|progress|reset,
search (GET+POST), recent, filters,
timeline, people (GET+POST), models (+models/active), image (GET thumb/full, DELETE),
video (GET, HTTP-range → seekable playback), meta, cleanup-missing. Indexing runs as a
background job — never blocks a request. Job types include video_vision + video_faces.

## Deps (with-deps project)
```bash
make install      # uv sync --extra dev  +  cd web && npm install
make run          # build SPA + serve → http://127.0.0.1:<resolved-port>
make serve        # backend only (no rebuild)
make web          # Vite dev server with hot reload (proxies /api → 8768)
make test         # uv run python -m pytest tests/ -q
```

**Prerequisites (optional — fallback via Gemini):**
- LM Studio at localhost:1234 with a vision model loaded (for image analysis)
- LM Studio with an embedding model loaded (for text embeddings) — same server, different model
- `GEMINI_API_KEY` in `.env` for fallback (free key at https://aistudio.google.com/)
- LM Studio embedding model auto-detected via `/v1/models` endpoint

## Gemini fallback
- Vision: tries `GEMINI_VISION_MODELS` in order (lite → heavier); skips 429/404/503
- Embeddings: `gemini-embedding-001` (single default, no automatic model-space switching)
- Both fall back on connection errors AND non-connection errors — always tries next provider
- `embedding_source` ("lm_studio" or "gemini") + `embedding_model` stored in ChromaDB per image
- Different models produce different vector spaces — each gets its own collection, no mixing

## Local multimodal search

`semantic_store.py` owns a separate ignored SQLite index of pinned EmbeddingGemma 2
image, caption, and joint embeddings plus local relevance judgments. `semantic_worker.py`
is an internal, low-priority background process controlled through `/api/semantic`
and the lazy Discover screen. Query inference uses a separate text-only encoder.
`make install` installs the `multimodal` extra; public weights are downloaded on
first indexing, and media inference stays local. No cloud fallback is permitted
for these vectors. Configuration and paths live in `constants.py`.

Publish only verified complete generations atomically; preserve old indexes.
Interrupted builds resume, failed builds remain explicit, and partial previews
require an explicit request. Full image/text search uses exact normalized cosine
and rank fusion with lexical candidates. Validate filters and constrain person
and metadata before ranking. Exclude changed/deleted media and stale caption
vectors. Existing Smart Search uses the complete visual index once activated.
Pooled relevance metrics require human judgments and do not establish full-library
recall. All tests use synthetic fixtures and mocked models. See
`docs/multimodal-search.md` for the full contract.

## Attributes extracted per photo (single LM Studio/Gemini call at index time)
caption, scene, location_type, weather, season, time_of_day,
occasion, group_size, clothing_style, mood, objects, people_description

## Rules
1. No paid APIs. All AI runs locally or via Gemini free tier.
2. All user interaction through the Svelte SPA via the FastAPI JSON API. No standalone CLI scripts.
3. constants.py is the single source of truth for all paths/port/API config — never hardcode.
4. data/ is gitignored. Never commit it. web/dist and node_modules also gitignored.
5. No auto-commit.
6. GPU optional — onnxruntime falls back to CPU automatically.
7. Indexing runs in jobs.py worker thread; the API never blocks. Stop is honored between photos.
   jobs._lock is an RLock (start() calls status() while holding it).
8. Backend functions return failed-id lists / raise per-image; callers surface, never crash a pass.
9. After editing web/src, rebuild (`make build`) or use `make web` — FastAPI serves web/dist.
10. Keep startup and ordinary browsing independent of AI libraries, provider probes,
    Chroma scans, and per-file filesystem checks. Paginate catalog reads in SQL.
11. Tests must use temporary storage and mocked providers. Set process-level
    `PHOTO_VAULT_DATA_DIR` and `PHOTO_VAULT_ENV_FILE=-` for isolated previews;
    never seed synthetic fixtures into the personal data directory.
12. Embedding content changes require freshness fingerprints; query and document
    preprocessing must match the collection's recorded profile. Do not silently
    change a legacy vector space or select a partially rebuilt replacement index.
