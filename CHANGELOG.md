# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Living tree (`src/layout.rs`, migrations 0061 and 0062): single, async and batch ingest and `DELETE /api/sources/{id}/documents` accept a router. A known item is updated in the leaf it is in, a new one goes to the nearest leaf, and with `STRATA_SPLIT_FULL_LEAVES=true` (default `false`) a write that finds its leaf full splits it by moving documents with their ids, chunks and vectors. `POST /api/stores/{id}/split` and `/merge` (`strata store split|merge`) do so on request. Ids of a rebuilt tree lead to its successor, and the descriptions of stores strata made follow their documents without a language-model call.
- Origin fields: `origin` (`kind`, `origin_at`, `author`, `container_key`, `thread_key`, `parent_item_key`, `sequence`) on single, async, batch and `PUT` ingest, returned with the document, changed without embedding (migration 0050). `db::siblings` finds a document's related documents by thread, parent and container. `strata backfill-origins` (with `--dry-run`) reads origins from stored documents without embedding.
- `policy.trusted_provider_hosts` in `providers.toml` (default empty, dev and production): exact DNS names a tenant may register as a provider although they resolve to a private or CGNAT address, over https on the default port only. Every other SSRF rule stays, at registration and at connect time. A tenant's registration of the platform's inference-router emits no strata cost event, because the router already meters the call.
- Semantic hierarchy builder (A2): `POST /api/stores/{id}/hierarchy` builds a deterministic, resumable tree from a source root (or `leaf_ids` subset): document vectors from existing chunk embeddings (no re-embed), seeded spherical-k-means leaves under token/chunk budgets, recursive routers, copied documents/chunks/embeddings with exact vectors, bottom-up generated summaries with per-node source digests, and an atomic root-name swap in the final transaction (old tree archived unless `delete_source` deletes it). Plan/summaries checkpoint in `hierarchy_job_*` staging tables (migration 0032); `GET /api/stores/{id}/hierarchy/{job}` reports progress and `POST .../hierarchy/{job}/resume` continues a failed job; `STRATA_HIERARCHY_CONCURRENCY` caps builds per process and builds count toward `STRATA_TENANT_JOBS`.
- Multi-leaf hierarchical retrieval widening (`STRATA_HIERARCHICAL_RERANK_CANDIDATES`, default 100, capped at 200): a routed `route_mode: "hierarchical"` query that selects more than one leaf now fetches and reranks up to `max(STRATA_RERANK_CANDIDATES, STRATA_HIERARCHICAL_RERANK_CANDIDATES)` fused candidates (dense and lexical lists fetch the same pool size), instead of capping the pool at 50 and reranking 20 across a ~50k-document routed scope. The rerank budget is split into provider calls of at most 20 passages (at most two in flight), keeping each call's timeout envelope; a request `rerank_candidates` still clamps down to the deployment budget. Single-leaf hierarchical, exact `leaf_ids` and non-hierarchical routes keep `STRATA_RERANK_CANDIDATES` (default 20).
- `/api/ask` document-context expansion now defaults **on** (`STRATA_ASK_EXPAND_DOCUMENTS=true`): on the ERB weak-category subset it raised combined correctness/completeness from 52.2 to 74.1 (paired correctness 12W/2L, sign p=0.013). Set `STRATA_ASK_EXPAND_DOCUMENTS=false` to restore matched-chunks-only prompts.
- EnterpriseRAG-Bench harness ingest skips a document that normalises to empty (whitespace/control-only) instead of sending it to the store and aborting the whole ingest on the 422.
- Layered/multi-model query plan: when platform knowledge is on, a query targeting the caller's own tree searches every granted readable platform pack alongside it (explicit `leaf_ids` stays exact; an explicit platform root stays pack-scoped), with tenant-over-platform precedence/dedupe unchanged, candidate-level RRF across owner/model groups, and `timings_by_model[].layer` telemetry.
- EnterpriseRAG-Bench `--tree --leaf-manifest`: `semantic_shards.py` clusters document titles (spherical k-means, budget-split leaves, router groups) into a `{dsid, router, leaf}` JSONL manifest, and the harness creates that semantic router/leaf tree and routes each document to its assigned leaf.
- `route_mode: "hierarchical"` (`/api/query`, `/api/ask`): selects leaves from searchable store-summary passages across the tree (`max_leaves`, default 10), exposes matched `summary_hits` and ancestor `bridge` context, and falls back to the existing hybrid route for trees without summaries; the EnterpriseRAG-Bench harness accepts `--route-mode hierarchical` and `--max-leaves`.
- `/api/ask` document-context expansion (`STRATA_ASK_EXPAND_DOCUMENTS`, default off): with it on, every chunk of each retrieved document is added to the answer prompt (bounded by `STRATA_ASK_DOCUMENT_CONTEXT_MAX_CHARS`, default 160000 characters), with ranked hits first and added rows carrying empty scores.
- `POST /api/stores/{id}/summaries/generate`: deterministic extractive summary passages for a store (diverse representative leaf chunks or a router's child labels), embedded and replaced through the same atomic lifecycle as `PUT /api/stores/{id}/summaries`.
- `POST /api/stores/{id}/documents/batch`: ingest 1..=128 documents into one leaf in a single request — batched embed calls (duplicate content embedded once), one write transaction and one ancestor roll-up, per-document `created`/`existing` outcomes; every write transaction now takes a per-tenant advisory lock, so concurrent tree ingests cannot deadlock. The EnterpriseRAG-Bench harness takes `--batch-size`.
- 2026-12-15 benchmark records: final main `ad95c8e` HotpotQA n=150 leaf/hybrid 0.9433 recall@5 / 0.9833 recall@10 / 0.940 (141/150) judge (paired 3W/2L/145T p=1.0 vs 2026-12-14); EnterpriseRAG-Bench 60-question weak-category subset (official scorer) combined 50.13 → 52.59 on `#99` (correctness 70.0 → 70.0, completeness 62.81 → 64.44; paired 5W/5L p=1.0); `#102` measured negative (combined 52.59 → 50.57, document recall 0.857 → 0.948) and reverted in `#104`; full-corpus embed-service ceiling measured ~3.45k tokens/s → ~55–63 h, tree-sharding harness landed in `#101`; see `eval/hotpotqa/RESULTS.md` and `eval/enterpriserag/RESULTS.md`.
- EnterpriseRAG-Bench harness `--tree` / `--leaf-char-budget`: deterministic multi-leaf sharding (root router -> per-source_type routers -> char-budgeted leaves with title-based descriptions), leaf-aware resume, root-routed answers with `routing.leaves` recorded, and recursive cleanup; `meta.json` records the tree summary. `--ingest-only` stops after ingest and keeps the store for a later `--reuse-store` run.
- EnterpriseRAG-Bench harness rigor: `run.py` passes the four retrieval knobs (`--beam`, `--min-score`, `--max-chunks-per-document`, `--rerank-candidates`) and records them, `score.py` keeps a text-free per-question `question_scores` projection (no judge text) and `run.py` annotates each `results.jsonl` row with the official numeric scores for paired tests, and `judge_controls.py` runs ERB's judge positive/negative/citation-only controls with a `--repeat` drift check.
- Benchmark records on the `d001ce2` image (#97): HotpotQA n=150 `multi_hop` recall@5 0.9433 / recall@10 0.9867 / judge 0.9333 (vs 0.9233 / 0.9467 / 0.9267 on the `#94` record; recall paired 7 up/1 down and 12 up/0 down, judge 4W/3L p=1.0); EnterpriseRAG-Bench 500 gold-scope combined 79.55 → 81.05, correctness 83.80 → 85.20, completeness 85.28 → 86.65 (unpaired, same self-graded judge); see `eval/hotpotqa/RESULTS.md` and `eval/enterpriserag/RESULTS.md`.
- HotpotQA live-default record 2026-12-14 (image `sha-f2bc6a3`, judge v2): n=150 paired live default vs single 17W/5L/128T, p=0.0169 (judge 0.9267 vs 0.8467); n=50 matrix under `multi_hop` (leaf 0.980 recall@5, tree/embed 0.940, tree/hybrid 0.930); 0 errors in all 7 cells; see `eval/hotpotqa/RESULTS.md`.
- EnterpriseRAG-Bench 2026-12-14 record: the first official-scorer run (500 questions, gold scope, `multi_hop` live default, `local-llm` judge via `judge_shim.py`): combined correctness×completeness 79.55, correctness 83.80 %, completeness 85.28 %, 500/500 scored; full-corpus ingest is blocked by the 1 M-token leaf guard and a measured 1.0–1.4 docs/s ingest rate (~4–6 days) and is recorded in `eval/enterpriserag/RESULTS.md`.
- `eval/enterpriserag/judge_shim.py`, a loopback Anthropic-Messages bridge that lets ERB's official scorer run against the estate's OpenAI-vLLM endpoint (no external provider key; `local-llm` judge), clamping ERB's hardcoded `max_tokens` 64000.
- `/api/ask` and `/api/ask/stream` report the effective `strategy` (`"single"`, `"scaffold"` or `"multi_hop"`) in the response, and both eval harnesses record it from the reply instead of assuming `single` when no `--strategy` flag is passed.
- A self-contained EnterpriseRAG-Bench harness at `eval/enterpriserag/` (500-question pinned fixture, streaming parquet/zip/ERB-clone corpus loaders, resumable bounded-concurrency ingest, text-free per-question results, ERB answer-schema output, and `metrics_based_eval` scoring via an `--erb-repo` checkout), with offline pytest/ruff/basedpyright CI.
- `/api/ask` and `/api/ask/stream` take an opt-in `strategy: "multi_hop"`: the scaffold plan, then a focused retrieval for each grounded step, whose new documents are merged into the answer's sources (deduped, at most 20 documents) and counted in `scaffold.retrieved`. A failed step query is logged and the ask continues with the sources it has.
- `/api/ask` and `/api/ask/stream` take an opt-in `strategy: "scaffold"` (default `STRATA_ASK_STRATEGY`, `single`): a planning completion lists and grounds the reasoning steps from the sources, then the answer completion receives them as non-citable notes. A planning failure falls back to the single-pass answer and is reported in `scaffold.fallback`; the response gains `scaffold` and `timings_ms.plan`.

### Changed
- Trees made by `POST /api/stores/{id}/hierarchy`, existing ones included, behave differently also with `STRATA_SPLIT_FULL_LEAVES` off:
  - A delivery to the id of a leaf the builder made goes to the leaf of that tree nearest to the document, not always to the leaf named.
  - A `DELETE /api/sources/{id}/documents?except_run=` without `store_id` treats the leaves the builder made below one store as one scope: the empty-sync guard counts once for the tree instead of once per leaf.
  - Ids of a tree that a rebuild replaced lead deliveries to the new tree. `all` and `except_run` prunes that name such an id answer `409 conflict` with the new root; an `item_key` prune removes the item from both trees.
  - The descriptions of the stores the builder made are renewed in the background when their content changes. Stores a caller created keep theirs.
- `GET /api/stores/{id}/documents` of a router lists everything below it; it used to answer an empty page.
- `POST /api/stores/{id}/split` and `strata store split` work whatever `STRATA_SPLIT_FULL_LEAVES` says and turn a leaf a caller created into a router for good. Clients that deliver to it must accept routers first; older versions of strata_ingest do not.
- A `409 conflict` carries `error.retryable`; a store carries `managed` and `superseded_by`. With `source_id`, `GET /api/stores/{id}/documents` lists what a delivery to the store would find. Removing one item by `item_key` follows a delivery in the same way; other prunes never leave the store they name.
- A search that documents moved under is repeated once, or says in `degraded` that some may be missing. `leaf_ids` accepts a leaf that was split since.
- Replacing a document's text keeps the rows of its unchanged chunks: their ids and vectors stay, only their position and page numbers move.
- `strata reembed` and `reembed-copy` write every document's profile vector (no `backfill-profiles` afterwards), and a document renamed or changed while they run ends with the vectors of what it is now (migration 0060). A document write, or a store's new name or description, that was embedded before a model switch and commits after it is refused with `embed_model_mismatch`, and `backfill-titles` and `backfill-profiles` stop with it. A re-embed that writers overtook 8 times keeps its vectors for the next run with the same provider; `strata reembed --fresh` and `POST /api/stores/{id}/reembed?fresh=true` start without them. A run warns when its final switch will block the tenant's writes for longer than 30 s.
- Graph jobs and re-embeds no longer run their whole-tenant statements, or a graph job its wait for another one, under the request statement timeout (`STRATA_DB_STATEMENT_TIMEOUT_MS`).
- `POST /api/stores/{id}/documents/batch` honours `item_key`: a known item is replaced in place and answers `replaced`, as in the single ingest.
- A re-delivery with a new title or source label embeds the title and profile again in the same write (they stayed stale or were cleared before), and `strata backfill-profiles` also repairs profiles made for an earlier title or label.
- The BM25 index follows a source-label change, and `document_changes` is bounded by size on every server, with or without an index (migration 0051). The index format changed: each server rebuilds its BM25 indexes once in the background after the upgrade.
- `/api/ask` answer and scaffold-planning prompts now require evidence-grounded abstention when the sources only partly answer or give related information, cross-document synthesis when no single source holds the complete answer, and explicit coverage of every part of multi-part, counting and comparison questions; citation and prompt-format contracts are unchanged.
- `multi_hop` (#97): each plan step keeps the request's targeting and routes again from the root (a tree-scope step can reach a leaf the first route missed), the merged evidence is reranked against the original question so step-found documents compete for the returned ranking (platform rows keep precedence), and the response's routing record lists every leaf the steps used.

- CI and preflight pin the same `ci-workflows` commit, Dependabot manages the benchmark's `uv` lock, and the changes after the 0.2.0 tag are recorded here (#59).
- Dependency updates: `redis` 1.8.3 → 1.8.4 (#60), and the HotpotQA `uv` group with 4 updates (#63).
- The HotpotQA benchmark harness sends the bearer and `X-Tenant-Id` on every request (so it can run against a deployed, tenant-scoped instance), seeds a root router plus one leaf per Gutenberg book so tree scope has a routing choice, and runs its offline tests in CI (#68).

### Fixed

- The HotpotQA judge treats an answer that states no fact of its own — a bare citation marker, an option letter, a number with no stated fact, or a restatement of the question — as incorrect, so the citation-only control no longer passes on a hallucinated reading (it was 7–9 of 50 against a bound of 0).
- The `thinking` switch's spelling now follows the lane's configured `routed` flag instead of the per-call router identity, which is absent when metering is off: a router lane without metering sent vLLM's `enable_thinking`, the router added its own forced `reasoning_effort`, and vLLM rejected the pair with `400 conflict thinking settings`, turning every `/api/ask` into a 503.
- One document's share of `top_k` can no longer starve the result set: the per-document cap yields to other documents when it would otherwise return fewer than `top_k` rows (#48).
- The metering writer's liveness gauge is read when `/metrics` is scraped, after the recorder exists, instead of before it, so it no longer reports a healthy writer as absent (#49).
- Background jobs owned by a dead process are swept, and the job heartbeat keeps beating while its work is still running rather than stopping at the first panic (#50).
- An asynchronous document ingest commits the document and its job's `done` row in one transaction, so a job can no longer report `done` for a document that rolled back (#51).
- Only one eval per tenant runs at a time across replicas and both eval kinds, so two concurrent requests cannot spend two paid evals (#52).
- The stemmed lexical list is measured as a retrieval outcome: its test asserts every unstemmed lexical match survives, and the plural is found only with the list on (#53).
- A tenant eval refuses a question whose expected document or chunk is outside the named leaf instead of scoring it against another leaf's data (#54).
- The HTTP drain is bounded at 8 s so the metering flush always runs, and a dropped SSE stream cancels the local generation and releases the query permit (#55).
- A panic while writing a single metering row is counted, and an outbox that cannot be counted renders `NaN` instead of a misleading number (#56).
- Licence introspection fails closed when the service omits `revoked`; a provider test's service-side fault answers `200` with `ok: false` (classed `internal`/`misconfigured`) instead of a `5xx`, and the OpenAPI status list for the source-documents delete matches the handler (#57).
- A document larger than the retrieval candidate pool can no longer starve `top_k` past a bounded total, and `rrf_weighted` rejects a weights/list mismatch (#58).
- The eval lock's heartbeat consumes its interval's immediate first tick, so a lock that was just acquired is not re-stamped as stale by its own beat (#65).
- `/api/ask` and the SSE `done` frame return the query's `routing` block — the leaves searched and whether Laya was consulted — the same block `/api/query` returns, instead of dropping it (#66).
- A licences file readable by group/others refuses startup with the file and the `chmod 600` to run, instead of only warning (#67).
- The benchmark's judge preflight asks for a verdict in the grading role the scorer uses, so a working judge is not rejected by a word-association probe (#69).
- A routed chat call sends the inference-router's `enable_reasoning` for `[default.chat] thinking`, instead of vLLM's `chat_template_kwargs.enable_thinking`, which the router's request model drops — so the deployment's `thinking` setting is no longer inert and silent; a direct provider keeps the vLLM spelling.

## [0.2.0] - 2026-12-10

Client-visible changes: the concurrency-cap refusal changed from `409` to `429`
with `Retry-After: 1` (#41); `PUT /api/documents/{id}` is a new route that
replaces a document in place (#37); and these routes are new since 0.1.0:
`GET /api/documents/{id}` (#19), `POST /api/ask/stream` (#20), `GET /ready`
(#31), `DELETE /api/tenant` (#34),
`POST /api/stores/{id}/documents/async` with
`GET /api/stores/{id}/documents/jobs/{job}` (#35),
`POST /api/stores/{id}/reembed` with
`GET /api/stores/{id}/reembed/{job}` (#36), and `GET /api/openapi.json` (#46).
`/api/ask` also gains `documents[]` (the document-level numbering map) and an
optional `instructions` field (#16), and the query contract now reranks every
returned row (#33).

### Added

- `/api/ask` numbers one source per document (`documents[]`) instead of one per chunk, and accepts an optional 16 KiB-bounded `instructions` persona; `citations` stays chunk ids so existing callers keep working (#16).
- `GET /api/documents/{id}` returns a document's source and passages; another tenant's document, or a deleted one, is `404` (#19).
- `POST /api/ask/stream` streams a generation as SSE (`retrieval`, `delta`, `done`); anything that can be a real HTTP status stays a JSON error before the stream starts (#20).
- `GET /ready` answers `200` when a bare `SELECT 1` answers within 2 s and `503` otherwise, and is public like `/health`; non-streaming routes are bounded by `STRATA_REQUEST_TIMEOUT_MS` (default 60000; `/api/ask`, `/api/ask/stream`, `/health`, `/ready` and `/metrics` exempt) and pooled statements by `STRATA_DB_STATEMENT_TIMEOUT_MS` (default 30000, `0` = off) (#31).
- Query results: `max_chunks_per_document` (default 3, `0` = off) caps one document's share of `top_k`; every returned row is reranked; migration 0023 adds a GIN (`jsonb_path_ops`) index on `documents.metadata`; and `rerank_candidates` / `ef_search` / `exact_scan_max_chunks` are per-request knobs clamped down to the deployment value (#33).
- `DELETE /api/tenant` erases a tenant's stores, providers, eval data and copy jobs in one transaction; `confirm` must be the caller's own tenant id (`422`), the platform owner is refused `409`, and billing/outbox rows are never touched (#34).
- `POST /api/stores/{id}/documents/async` answers `202` with a job and `GET /api/stores/{id}/documents/jobs/{job}` reports `running`/`done`/`failed`; migration 0024 adds `ingest_jobs`, and `STRATA_INGEST_CONCURRENCY` (default 2) refuses with a retryable `409` before inserting a row (#35).
- `POST /api/stores/{id}/reembed` runs `Engine::reembed_tree` in a supervised background task and `GET .../reembed/{job}` reports state and counts; one running re-embed per store is enforced by a unique partial index (`409`) (#36).
- `PUT /api/documents/{id}` replaces a document in place, chunking and embedding before one transaction that re-checks the leaf, dedup key and token delta; the id is kept, another document's content in the same store is `409`, another tenant's document `404`, empty text `422` (#37).
- Per-tenant caps: `STRATA_TENANT_QUERY_CONCURRENCY` (default 8) and `STRATA_TENANT_JOBS` (default 4), counted under a per-tenant advisory lock so the cap holds across replicas; over the cap answers `429 too_many_requests` with `Retry-After: 1`. The existing per-process cap refusals now use the same `429` instead of `409` (#41).
- Optional English-stemmed lexical retrieval: migrations 0027/0028 add a stored `chunks.tsv_english` tsvector and GIN index, fused as a third RRF list behind `STRATA_LEXICAL_STEM` (default off; with the flag off the fused input is byte-identical to the two-list fusion) (#44).
- `GET /api/openapi.json` serves a document built from the same handlers the server routes through; a golden test pins 47 operations over 33 path templates (#46).

### Changed

- Project standard: Dependabot for cargo, pip and GitHub Actions, CODEOWNERS and this CHANGELOG (#1).
- Dependency updates: the cargo group with 6 updates (#2); `lru` 0.18.5 → 0.19.0 (#3); `filelock` 4.2.0 → 4.2.1 in `eval/hotpotqa` (#6); a lockfile refresh across the graph (#11); the cargo group with 4 updates (#17); `filelock` 4.2.1 → 4.3.0 (#23); `sha2` 0.11.1 → 0.11.3 (#26); and the paired `metrics` 0.25.1 + `metrics-exporter-prometheus` 0.19.0 bump (#29, superseding #27/#28).
- Licensing documented as opt-in: Apache-2.0 needs no licence key, and the real gate switch and its default are named (#4).
- README rewritten to the project template with badges, a runnable Quick start, a Usage example, Development, Security, Contributing and a top-level Configuration section (#8).
- `auth.rs` SHA-256 documented as a constant-time bearer-token lookup, not password storage; the code-scanning alert was dismissed as a false positive (#9).
- Rust toolchain pinned to 1.100.0 in `rust-toolchain.toml` and the image build (#10).
- CI runs the coding gate on every PR (#12).
- Debian 13 base for both image stages, a dependency refresh and CI redis 8.10.3 (#13).
- CI caches the dependency graph with `Swatinem/rust-cache`, drops the duplicate gate and adds `preflight.yml` (#14).
- Test Postgres moved to 19 (`pgvector 0.8.7-pg19`) in CI, the test harness and docker-compose (#18).
- `/api/ask` cites a web document by its URL instead of a `[n]` marker (#21).
- CI consumes the shared `rust-service` archetype from `ci-workflows` (pinned `4814b43`) through `ci-public.yml` instead of a hand-rolled copy; `preflight.yml` remains the compile loop, and the caller keeps its triggers, concurrency and image smoke (#40).
- A deterministic golden retrieval regression over a fixed five-document corpus asserts top_k, lexical recall, determinism and diversity (#43).
- The six largest modules (`metering`, `routing`, `cli`, `providers::registry`, `config`, `query`) were split along their seams with unchanged public paths (#45).

### Fixed

- `/api/ask/stream` deltas carry the same citation URLs as the terminal `done` frame, holding back an unclosed marker split across deltas (#22).
- A citation marker naming several documents links the ones with an http(s) source and leaves a marker with no linkable document verbatim (#24).
- SSE deltas that do not fit the 64-frame queue are held and coalesced instead of dropped, and the held text is flushed before `done` (#30).
- Bounded the query beam, scoped tenant eval documents in SQL, capped re-embed copies behind `STRATA_REEMBED_COPY_CONCURRENCY` (default 2), made `api::router` return `Result`, and logged the previously silent failures (#32).
- A panic in the metering outbox writer no longer ends billing silently: the write runs in its own task, a panic is logged, counted in `strata_metering_writer_panics_total` and retried with the batch kept; provider metrics (`strata_provider_requests_total`, `strata_provider_duration_seconds`) were added (#42).

### Security

- Test-only cryptographic keys are derived at runtime instead of checked in as literals (#5).
- `certifi` 2026.10.23 clears GHSA-6q48-6c7w-9gw2 (compromised root CAs) (#7).
- `url` 2.5.9 clears RUSTSEC-2026-0592; `clap` 4.6.9 comes with it (#15).
- `serde_json` 1.0.157 clears RUSTSEC-2026-0649/-0650 (#25).
- API hardening: a non-empty non-JSON eval body is `415` instead of silently dropping its fields; every `5xx` logs the detail and answers a generic, actionable message; store bodies use `deny_unknown_fields`; and licence introspection is capped at 8 concurrent per process so an unauthenticated caller cannot amplify requests against the licences service (#38).

## [0.1.0] - 2026-11-14

First public release.
