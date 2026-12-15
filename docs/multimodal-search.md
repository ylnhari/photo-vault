# Local multimodal search and relevance evaluation

## Authorized scope

The owner prioritizes relevance, accuracy, responsive browsing, and search UX over indexing throughput. Full local indexing and component changes are authorized. Original media, backups, old indexes, and personal settings remain recoverable. No cloud media upload, paid inference, commit, push, or publication is authorized. Workers access source and synthetic tests only; the primary owns all personal-data operations and integration.

## Implementation contract

Use a local pinned EmbeddingGemma 2 checkpoint with normalized 768-dimensional image, caption, and joint vectors. Native inference libraries remain Python; exact vector scoring uses NumPy/BLAS, avoiding approximate nearest-neighbor recall loss for this library size. A Rust rewrite is optional when measured runtime evidence justifies it. Query and indexing encoders run separately so background image inference does not hold the query model lock. Startup and catalog browsing retain lazy AI imports.

Persist the new index in a separate ignored SQLite store. Immutable content fingerprints and build generations isolate new writes from the last complete generation. Publish a generation atomically only after every expected item succeeds and the source snapshot is unchanged. Interrupted jobs resume from saved vectors. Failures and incomplete coverage are explicit; a preview of partial coverage requires an explicit request. Old production collections are retained.

Search modes: combined (image/caption/lexical rank fusion), image, caption, joint, and lexical. Apply validated person and metadata constraints before ranking every candidate source. Never fall back to an unfiltered query. Current catalog deletes must disappear from results. Stored captions that no longer match the catalog are excluded from caption/joint ranking until refreshed. All model spaces and revisions are isolated.

Index photos from the originals with correct orientation and model-native preprocessing. Videos sample their full duration every half-second and add detected scene transitions. Frames are decoded individually and checkpointed so interrupted jobs can reuse completed frame embeddings. Visual retrieval scores a video by its best matching sampled frame rather than averaging unrelated scenes. Sampling coverage is disclosed; it is not an exhaustive video-content or audio index.

## HTTP contract for frontend

All endpoints are under `/api/semantic` and use the existing API bearer token boundary.

- `GET /status`: `{ready, active_generation, model, revision, index: {total, photos, videos}, job: {running, state, total, done, failed, phase, updated_at}}`.
- `POST /start`: no body required; resumes/indexes the current catalog. Returns status. Conflict is HTTP 409.
- `POST /stop`: stops after current item; returns status.
- `POST /search`: `{q, mode: combined|image|caption|joint|lexical, filters: {}, person: null, top_k: 60, preview: false}`. Optional `generation` pins a ready generation or an explicit preview. Returns `{results, query, mode, generation, preview, indexed, total, latency_ms}`. Each result follows the current PhotoGrid card contract. Unsupported filter/value is 422; missing model/ready index is 503. No raw similarity value is presented as confidence.
- `POST /evaluation`: same q/filters/person/generation/preview, with a pooled top-10 comparison across modes. Returns `{id, query, generation, preview, pool: [cards], judgments: {photo_id: 0|1|2|3}, metrics: {method: {judged, total, precision_at_10, pooled_ndcg_at_10, mrr_at_10}}, complete}`. Pool order is randomized independently of rankings. No judged labels means null metrics. Ratings: 0 irrelevant, 1 weak, 2 relevant, 3 exact. Metrics stay null until the whole pool is judged; relevance threshold is 2.
- `PUT /evaluation/{id}`: `{judgments: {photo_id: 0|1|2|3}}`; validates membership, persists locally, returns refreshed evaluation.
- `GET /evaluation/{id}`: retrieves the saved evaluation.

Evaluation labels and queries stay in ignored local storage. Pooled nDCG measures the judged result pool, not full-library recall. Explicitly label previews and coverage. Users can compare methods without being shown ranking identities during judgment.

## Delegation and verification

Primary owns semantic storage/provider/worker, API integration, real indexing, privacy, and final validation. Native source-only gpt-6-luna workers own a bounded legacy filter fix and a new frontend Discover screen. The current native tool explicitly supports that model; no historical external runner is assumed available. Primary independently reviews each worker's edits. Full backend tests use isolated data, blank secrets, mocked models, and denied networking. Build and frontend tests must pass. Synthetic UI verification precedes opening personal media; personal thumbnails are never captured into tool output.

## Delivery status

Implementation is installed and the authenticated local app is running. Full indexing has started for 26,107 catalog items using the expanded video coverage; this is a running job, not a completed index. The old index remains available until the new generation passes completeness verification. Discover offers an explicit partial-index preview.

Validation on 2026-10-14: 656 backend tests passed, one skipped; 10 frontend tests passed; production build passed with existing unused CSS warnings. Synthetic desktop and mobile UI checks covered search, blind judgments, completed metrics, and layout. During real indexing, cached library-summary requests measured 10–11 ms; this is a narrow endpoint measurement, not a complete UI performance benchmark. Generic local text encoding measured approximately 75 ms warm, with a substantially slower initial model load.

No accuracy improvement is claimed before human relevance judgments. The earlier 48-photo pilot established local technical feasibility and numerical validity only. Indexing throughput is not an acceptance gate. Original media, prior indexes, and settings are retained; no commit or push was performed.
