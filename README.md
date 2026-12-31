# strata-rag

[![CI](https://github.com/nonagenticai/strata_rag/actions/workflows/ci-public.yml/badge.svg)](https://github.com/nonagenticai/strata_rag/actions/workflows/ci-public.yml)
[![Release](https://img.shields.io/github/v/release/nonagenticai/strata_rag)](https://github.com/nonagenticai/strata_rag/releases)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Multi-layer routed RAG: a tree of router/leaf stores on Postgres + pgvector. strata runs no model:
embeddings (bge-m3, 1024 dims) and reranking come from HTTP providers, so it is a CPU-only service.
Every store belongs to one tenant; a query routes down the tree from a root through router stores to
leaves, and a store may bind its own embed, rerank and chat providers.

| | |
|---|---|
| **Runtime** | Rust — edition 2024, toolchain 1.101.0 (`rust-toolchain.toml`) |
| **Depends on** | PostgreSQL 19 + pgvector (`docker-compose.yml`); an embed provider (OpenAI dialect) and a rerank provider (Cohere v2) over HTTP; optional Redis for metering; optional chat provider for `/api/ask` |
| **Runs on** | Docker (CI publishes to GHCR) or Kubernetes; a native binary for local development; API on port 8092 |

## Quick start

```bash
git clone https://github.com/nonagenticai/strata_rag.git
cd strata_rag
docker compose up -d            # PostgreSQL 19 + pgvector on 127.0.0.1:5440
cargo build --locked
```

`strata serve` refuses to start without a `providers.toml`; a minimal dev one (replace the base
URLs and the key with a real provider):

```toml
# providers.toml
region = "eu"
mode = "dev"
[policy]
allowed_dialects = ["openai", "cohere"]

[default.embed]
base_url = "https://api.example.eu/v1"
dialect = "openai"
model = "BAAI/bge-m3"
dims = 1024
api_key = "env:STRATA_DEV_API_KEY"
regions = ["eu"]
zdr = true

[default.rerank]
base_url = "https://api.example.eu/v2"
dialect = "cohere"
model = "BAAI/bge-reranker-v2-m3"
api_key = "env:STRATA_DEV_API_KEY"
regions = ["eu"]
zdr = true
```

```bash
export STRATA_DEV_API_KEY=...                     # your provider key
STRATA_PROVIDERS_FILE=$PWD/providers.toml ./target/debug/strata serve
```

The database URL defaults to the `docker compose` container, so this local run needs no
`STRATA_DATABASE_URL`. The API listens on `127.0.0.1:8092` (`STRATA_BIND`).

## Usage

The probes are unauthenticated; with the dev providers above reachable `/health` answers:

```bash
curl -s http://127.0.0.1:8092/health
{"db":"ok","embed":"ok","rerank":"ok","chat":"unconfigured","laya":"unconfigured"}
```

Each component is `ok`, `down` (with an `*_error` class), `busy`, or `unconfigured`. The CLI runs
the same engine directly against the database:

```bash
TENANT=0190f1b2-0000-7000-8000-000000000001
./target/debug/strata store add --tenant "$TENANT" --kind leaf --name notes \
  --description "Personal notes"
# created leaf notes <store-uuid>
./target/debug/strata ingest --tenant "$TENANT" notes notes.txt
./target/debug/strata query --tenant "$TENANT" "what did I write about ports?"
```

`strata store ls` prints the tree; `strata query --json` prints the full `QueryResponse`;
`strata ask` generates an answer when a chat provider is configured.

## Deploy

strata-rag runs as a container (below). A native binary is for local development.

| | Local (dev) | Docker |
|---|---|---|
| Build | `cargo build --release` | `docker build .` |
| How | `strata serve` with the variables below in the environment | `Dockerfile` |
| Tokenizer | `~/.cache/huggingface` (bge-m3 `tokenizer.json` only, no weights, fetched on first start) | baked into the image at `/usr/share/strata/tokenizer.json` (`STRATA_TOKENIZER_PATH`), sha256-pinned |
| Port | 8092 | 8092 (`EXPOSE 8092`, same port in and out) |

Never use port 8000.

**Cluster:** CI builds and publishes `ghcr.io/<owner>/strata-rag`; the deployment manifests live in
the operator's own gitops repository, not here.

## Configuration

### Providers

Embed, rerank and chat providers come from two layers (spec §4.1, §8.2):

1. **Tenant registrations** — each tenant registers its own providers with
   `PUT /api/tenant/providers` (below); stored in `tenant_providers`, keys encrypted at rest.
2. **Deployment config** — `providers.toml` (`STRATA_PROVIDERS_FILE`, default
   `/etc/strata/providers.toml`): the deployment `region`, `mode`, the dialect policy and, in
   `mode = "dev"` only, default providers. A production deployment has no defaults: a tenant without
   a registration gets `409 provider_not_configured` (naming the capability) on the first call that
   needs it.

```toml
region = "eu"                 # this deployment's region: "eu" | "us"
mode = "dev"                  # "dev" | "production" (production: no [default.*] allowed)

[policy]
allowed_dialects = ["openai", "cohere"]   # embed = openai, rerank = cohere (the only implemented ones)
allow_internal_provider_hosts = false     # dev only (true in production = startup error)
trusted_provider_hosts = []               # dev and production, e.g. ["api.example.com"]; see the SSRF guard below

[default.embed]               # dev only
base_url = "http://127.0.0.1:9131/v1"
dialect = "openai"
model = "BAAI/bge-m3"
# model_id = "BAAI/bge-m3@1024"   # store identity; default "{model}@{dims}"
dims = 1024                   # must be 1024
api_key = "env:MLX_API_KEY"   # env references only; a literal key is a startup error
regions = ["eu"]              # must contain `region`
zdr = true                    # required in an eu deployment
timeout_ms = 30000            # default 30000 (embed) / 10000 (rerank)
concurrency = 8               # concurrent query-path calls to this provider

[default.rerank]              # dev only
base_url = "http://127.0.0.1:9131/v2"
dialect = "cohere"
model = "BAAI/bge-reranker-v2-m3"
api_key = "env:MLX_API_KEY"
regions = ["eu"]
zdr = true

[default.chat]                # dev only, OPTIONAL: /api/ask and query expansion (HyDE)
base_url = "https://api.nonagentic.ai/vllm/v1"   # POST {base_url}/chat/completions (OpenAI)
dialect = "openai"
model = "local-llm"
api_key = "env:VLLM_LICENSE_TOKEN"   # sent as Authorization: Bearer <licence>
regions = ["eu"]
zdr = true
timeout_ms = 15000            # behind care-bus (faq_ask gives up at 18 s); default 60000
thinking = false              # the spelling follows `routed` (below): a routed lane sends the
                              # router's enable_reasoning, any other lane sends vLLM's
                              # chat_template_kwargs.enable_thinking. On, the model can spend the
                              # whole max_tokens budget reasoning; omit = not sent
temperature = 0.2             # omit = not sent (the server's default)
routed = false                # chat only (refused on embed/rerank; tenants cannot set it): true =
                              # base_url is the inference-router, which bills the call: strata sends
                              # X-Effective-Tenant-Id: <tenant>, X-Project-Id (the caller's, else
                              # tenant-level) and the caller's X-App-Id / X-Actor-Id (relayed,
                              # omitted when not sent), and emits no strata-rag-chat event
```

**Chat** (`dialect = "openai"`, no `dims`; optional `thinking` / `temperature`, each sent only
when set, so the request is plain OpenAI `{model, messages, max_tokens}` otherwise; `content` may
come back as a string or an array of text parts): without a chat provider (no
registration, no `[default.chat]`) `/api/ask` and `expand: true` queries answer
`409 provider_not_configured` naming `chat`; plain queries are unaffected. A configured provider
that fails makes `/api/ask` a `503 generation_unavailable` (the message carries the error class)
and degrades expansion to the question alone (`expansion.fallback`), as does an expansion that
takes longer than 5 s. Chat calls are never retried. A tenant chat `timeout_ms` is at most 60000;
the registration probe is one completion with `max_tokens = 1`, bounded by `min(timeout_ms, 30 s)`;
responses are capped at 1 MiB. A stored registration that cannot be used (a refused host, a key
that does not decrypt) fails only the requests that need that capability.

Defaults are validated at startup with the same rules as a registration (except the live probe);
any violation exits non-zero.

| Call | Shape | Body |
|---|---|---|
| embed | OpenAI `POST {base_url}/embeddings` | `{model, input, dimensions: 1024, encoding_format: "float", input_type: "query"\|"document"}` |
| rerank | Cohere v2 `POST {base_url}/rerank` | `{model, query, documents, top_n}` |

`Authorization: Bearer <key>` is sent only when a key is set. 401/403 are `auth`, 408/429/5xx
`retryable` (retried twice with a short backoff; a client timeout is not retried), other 4xx
`invalid_request` (never retried); all surface as 502 `upstream_unavailable`. Each store records the
identity of the model that embedded it (the resolved embed provider's `model_id`, default
`{model}@{dims}`). Querying a tree, ingesting into a leaf, or creating or re-describing a store
answers 409 `embed_model_mismatch` when that store or any of its ancestors (or, for a query, any
store under the start) holds a different identity — so changing a tenant's embed model makes its
existing stores 409 until they are re-embedded.

#### Tenant provider API

`PUT /api/tenant/providers` (same auth and tenant rules as every route) replaces the tenant's set:

```json
{
  "embed":  {"base_url": "https://api.example.eu/v1", "dialect": "openai", "model": "acme-embed",
             "dims": 1024, "regions": ["eu"], "zdr": true, "api_key": "sk-...",
             "model_id": null, "timeout_ms": 30000, "concurrency": 8},
  "rerank": {"base_url": "https://api.example.eu/v2", "dialect": "cohere", "model": "acme-rerank",
             "regions": ["eu"], "zdr": true, "api_key": "sk-..."},
  "chat":   {"base_url": "https://api.example.eu/v1", "dialect": "openai", "model": "acme-chat",
             "regions": ["eu"], "zdr": true, "api_key": "sk-...", "thinking": false,
             "temperature": 0.2}
}
```

- A capability that is `null` or left out is removed.
- `api_key` is write-only. Omitted: the stored key is kept when `base_url` is unchanged; with a new
  `base_url` and a stored key it is `422 api_key_required` (a stored key never goes to a new host).
- Validation, each a `422` with its own `error.code`: `region_not_allowed` (regions must contain the
  deployment region), `zdr_required` (eu), `dims_must_be_1024`, `dialect_not_allowed`,
  `invalid_provider` (URL, model, numbers), `probe_failed` (a live call: one 1-text embed that must
  come back 1024-d and already normalised; one 2-document rerank with valid indices and scores in
  [0, 1]; ≤ 10 s; the message names the provider error class only, never the key or URL).
- A registration identical to the stored one (every setting, and `api_key` omitted or the same key)
  is kept without the live call, so a provider that is down or whose key expired does not block a
  change to, or the removal of, another capability. All other rules, the SSRF guard included, still
  apply to it.
- Needs `STRATA_PROVIDER_KEY`; without it the PUT is `503 provider_key_unconfigured`.
- `base_url` is parsed with `url::Url` (reqwest's parser) and accepted only in canonical form:
  no backslash, whitespace or control characters, no userinfo, query or fragment, and
  `url.as_str()` equal to the input, so the host checked is the host fetched.
- SSRF guard (unless the dev-only `allow_internal_provider_hosts = true`): `base_url` must be
  `https`; its host must not be an IP or name in a non-public range (loopback, 10/8, 172.16/12,
  192.168/16, 169.254/16, 100.64/10, documentation / benchmarking ranges, fc00::/7, fe80::/10,
  2001:db8::/32, Teredo, 6to4 of a blocked IPv4, unspecified, multicast, broadcast), nor a
  single-label name or end in `.local` / `.internal` / `.cluster.local`, and every address it
  resolves to must be public — else `422 provider_host_not_allowed`. Tenant clients also resolve
  through a filtering resolver (no proxy, no redirects), so a name that later re-resolves to an
  internal address fails to connect. `providers.toml` defaults are operator-set and exempt.
- `policy.trusted_provider_hosts` (default empty) lists hosts, such as the platform's own API
  gateway, that a tenant may register although they resolve to a private (10/8, 172.16/12,
  192.168/16, fc00::/7) or CGNAT (100.64/10) address. It lifts only that one rule, only for `https`
  on the default port, and only for the exact name: a subdomain, a trailing dot, another port or
  another name with the same address is refused, at registration and at connect time. Loopback,
  link-local, metadata and unspecified addresses stay refused. An entry is one lowercase DNS name;
  a scheme, port, path, wildcard, uppercase letter, IP address, single label or internal name is a
  startup error.

`DELETE /api/tenant` with `{"confirm":"<your tenant uuid>"}` erases everything the caller's tenant
owns: its stores (and with them documents, chunks and store providers), tenant providers, eval
questions/runs/results, re-embed copy jobs, platform exclusions and its generation row. It answers
`{stores, documents, chunks}`. **Metering/outbox rows are billing records and are never purged.**
The `confirm` value must be the caller's own tenant id (`422` otherwise), because the route is
irreversible. The deployment's platform owner (`STRATA_PLATFORM_OWNER`) is refused with `409`: it
owns the shared packs.

`GET /api/tenant/providers` (and the PUT's answer) shows per capability `source`
(`tenant` | `default` | `unconfigured`); a registration adds `base_url, dialect, model, model_id,
dims, regions, zdr, timeout_ms, concurrency, has_api_key, updated_at`, a dev default only
`dialect, model, dims` (never where it runs). No read returns a key.

`POST /api/tenant/providers/test` tries one provider without saving it: body = a registration plus
`capability` (`embed` | `rerank` | `chat`); minimal `{capability, dialect, base_url, model,
api_key?}` (`regions`, `zdr`, embed `dims` default to what the deployment accepts — the save still
enforces them). Same validation, SSRF guard and live probe as the PUT; nothing is stored, cached or
metered (no cost event: a probe is not a tenant's use). `api_key` omitted = the tenant's stored key
of that capability when `base_url` is unchanged, else `422 secret_required_for_new_host`. Answers
200 `{ok, capability, model, latency_ms, dims?, error_class?, detail}` for every probe outcome
that is not the caller's fault. A failing provider is `ok: false` with its error class (`auth`,
`retryable`, `invalid_request`, `invalid_response`, `timeout`). A failure inside the service —
a database or key-store error, or an unset `STRATA_PROVIDER_KEY` — is also `ok: false`, with
class `internal` for a transient fault (retry) or `misconfigured` for a permanent deployment
fault an operator must fix (do not retry); neither is a 5xx. 422 for an invalid body or a
refused host. No answer carries the key, the URL, or the service's error text.

A tenant's `timeout_ms` is at most 30000 (embed) / 15000 (rerank). Provider responses are read up
to a cap (embed: texts × 1024 × 24 bytes + 64 KiB; rerank: 1 MiB); a longer body is an
`invalid_response` and is never parsed.

Resolution per request: the tenant's registration, else the dev default, else 409. Built clients are
cached per (tenant, capability) and checked against the row's `updated_at` on every request, so a PUT
on any replica takes effect on the next request everywhere. Each resolved provider keeps its own
query slots (`concurrency`) and ingest slots (`STRATA_PROVIDER_BULK_CONCURRENCY`, capped at
`concurrency`).

#### Store providers and re-embed copy

A store may bind its own embed / rerank / chat provider (`store_providers`, migrations 0016 and
0017; chat per store since D92). Every request acting on a store (create a child, re-describe,
ingest, query or ask from it as start, `strata reembed`) resolves per capability: the store's own registration → the
nearest ancestor's → the tenant's → the dev default → 409 `provider_not_configured`.

- `GET /api/stores/{id}/providers`: `{store_id, embed_model, embed, rerank, chat}`, each capability with
  `source` (`store` | `ancestor` + `from_store` | `tenant` | `default` | `unconfigured`) and the
  settings as in the tenant view. Never a key.
- `PUT /api/stores/{id}/providers` `{embed?, rerank?, chat?}`: the same body, validation, SSRF
  guard and key rules as the tenant PUT, and a live probe of every registration, changed or not
  (chat with its optional `thinking` / `temperature`; any other field is `422 invalid_input`); a
  capability left out is removed (inherited again). An `embed` whose model identity differs from the store's
  `embed_model` is `409 embed_model_mismatch`, unless the store is empty (no documents, no child
  stores) and its ancestors already hold that model: the store is then re-tagged with the new
  model and its description embedded again by the new provider.
- `DELETE /api/stores/{id}/providers`: removes the store's own registrations.
- `POST /api/stores/{id}/reembed-copy` `{"target_store": "<uuid>"}` → `202` with the job
  `{job, source_store, target_store, embed_model, state: "running", chunks_done, chunks_total,
  started_at}`. A background task re-embeds every document of `id`'s subtree into the target with
  the target's providers: the descendants are mirrored under the target (kind, name, description),
  documents are copied with their provenance, every chunk text is embedded again, all in one
  transaction at the end. The target must be another store of the same kind, empty, outside the
  source's subtree (`422 invalid_target`) and in its resolved model (`409 embed_model_mismatch`);
  one copy per target at a time (`409 conflict`), one process runs at most
  `STRATA_REEMBED_COPY_CONCURRENCY` copies (default 2) and one tenant at most
  `STRATA_TENANT_JOBS` background jobs (default 4): past either, the request is a retryable
  `429 too_many_requests` and no job row is created. The source is not changed, and keeps taking
  writes (D91): after the snapshot pass, delta passes embed what the source gained meanwhile
  (new, changed or renamed documents, new or renamed stores) until the final transaction, holding the target and the
  source subtree locked, finds nothing new; it then writes the copy and marks the job `done`.
  A document deleted from the source before that is not copied. At most 8 passes; a source that
  never holds still fails the job `conflict: re-embed copy did not converge ...` with nothing
  written. Only a request starts a copy. With `"copy_vectors": true` (default false) the copy
  reuses the source's vectors (chunk embeddings, store description vectors; delta passes too)
  instead of embedding again: no provider call, for a rerank- or chat-only change. It needs the
  target to resolve to the source's embed model, else `409 embed_model_mismatch` (no job). The
  job carries `copy_vectors` (migration 0018).
- `GET /api/stores/{id}/reembed-copy/{job}` → the job; `state` `running` | `done` | `failed`
  (`error`). A running job whose process stopped beating for 60 s is marked `failed`
  (`interrupted`) by the server itself — at startup, every 30 s, and on every submit — so a
  crashed process never keeps a tenant at its job cap.
- `POST /api/stores/{id}/reembed[?fresh=true]` → `202` with the job
  `{job, store_id, kind: "reembed", state: "running", source: "reembed", chunks, started_at,
  detail}`. A background task re-embeds the whole tree **in place** with the tenant's current
  embed provider — every chunk, document title and profile, and store description, the rollups recomputed and the tree
  re-tagged, all in one transaction at the end, so queries answer in the old model until it
  finishes. `{id}` must be the tree's root (`422 invalid_input` otherwise); one re-embed per
  store at a time (`409 conflict`, not retryable), one process runs at most
  `STRATA_REEMBED_COPY_CONCURRENCY` re-embeds and one tenant at most `STRATA_TENANT_JOBS`
  background jobs (`429 too_many_requests`, retryable). The job row carries no work: a job that
  reads `interrupted` is retried by sending the request again.
- `GET /api/stores/{id}/reembed/{job}` → the job; `done` adds
  `detail: {stores, chunks, embed_model}`, `failed` carries `error`. Tenant- and store-scoped, and
  it does not answer an ingest job's id (nor the ingest route a re-embed's).

The agent's flow to move a store to another model: create an empty root, `PUT` its providers with
the new embed (re-tag), `POST .../reembed-copy` from the old root into it, poll the job, then query
with `root_id` = the new root. To switch a tree to a new provider **in place** instead, `PUT` the
tree's providers and `POST .../reembed` on its root.

Keys at rest: AES-256-GCM under `STRATA_PROVIDER_KEY` (base64 of 32 random bytes:
`openssl rand -base64 32`), a random 96-bit nonce per write, `tenant || capability` (a store
row: `tenant || store || capability`) as associated data (a ciphertext moved to another row does
not decrypt). A process finding stored keys without
`STRATA_PROVIDER_KEY` refuses to start. `/health` probes the dev defaults only (`unconfigured` in
production), never a tenant's registration.

### Store summaries

A store node (router or leaf) may carry ordered searchable summary passages, kept apart from its
leaf chunks (`store_summaries`, migration 0031): multiple short passages per node avoid the
dilution of one mean/profile vector, and the small node index is exact-searchable across levels
(see `docs/architecture/tree-store-layout.md`).

| route | effect |
|---|---|
| `PUT /api/stores/{id}/summaries` | Body `{"summaries":[{"text":"..."}]}` replaces the store's summary passages atomically (at most 32, each ≤4096 bytes; empty list clears). Texts are trimmed and embedded with the store's resolved embed provider/model; the write re-checks the store, provider lineage and published-platform-pack writability under the store lock. |
| `GET /api/stores/{id}/summaries` | `{store_id, summaries: [{id, store_id, kind, ord, text, embed_model}]}` in kind/ord order. |
| `DELETE /api/stores/{id}/summaries` | Clears the store's summary passages (`204`). |

`reembed` re-embeds store summaries into the new model in the same transaction; `reembed-copy`
copies them to the mirror (re-embedding, or reusing vectors when `copy_vectors` is set). Summary
search is exact (`db::summaries::search`) and owner-scoped like chunk search; the multi-level query
planner is wired to it in the next architecture unit.

### Semantic hierarchy builder

`POST /api/stores/{id}/hierarchy` builds a new tree from the documents of `id`'s tree (the source
must be a root of the caller's, outside a published platform pack) in the background and answers
`202` with a job. It is deterministic and resumable: document vectors are the normalised means of
the existing chunk embeddings (nothing is re-embedded), spherical k-means (seeded) clusters the
documents into leaves under both the token and chunk budgets, leaf centroids are recursively
clustered into routers of at most `router_fanout` children, and summary passages are generated
bottom-up (leaf summaries from sampled source chunks, router summaries from child labels; both use
the same extractive format as `POST .../summaries/generate`).

The body is all optional: `leaf_ids` (subset of the source root's leaves to copy), `leaf_max_tokens`
(default and maximum `STRATA_LEAF_MAX_TOKENS`), `leaf_max_chunks` (default 5000, ≤ 1000000),
`router_fanout` (default 8, 2–64), `seed` (default 7) and `delete_source` (default `false`). A
document over either leaf budget is `422 invalid_input` before any job row is written. Planning and
summary generation checkpoint into `hierarchy_job_*` staging tables (`migrations/0032`), so a failed
or killed process writes nothing to the live tree and `POST /api/stores/{id}/hierarchy/{job}/resume`
continues from the persisted phase (`vectorize`, `cluster`, `summaries`, `finalize`). If the source
tree changes after the checkpoint, resume fails `409 conflict` and writes nothing.

`GET /api/stores/{id}/hierarchy/{job}` reports `state` (`running`/`done`/`failed`), `phase`,
`documents_done`/`documents_total`, `nodes_done`/`nodes_total`, `target_root` when done,
`embed_model`, the resolved options, `error?`, and timestamps. Another tenant's job is `404`; a
running job whose process stopped beating reads `failed` (`interrupted`). The final transaction
locks the source subtree, re-checks its digest, inserts the new stores, documents, chunks with
their original embeddings and generated summaries (with a per-node `source_digest`), recomputes
the rollups, and swaps the root atomically: the new tree takes the source root's name, while the
old tree is retained under an archived `"{name} (previous {job})"` root unless `delete_source` is
true, in which case the old tree is deleted in the same transaction. A failed finalize rolls the
whole transaction back, leaving the source and store set untouched. Builds count toward
`STRATA_TENANT_JOBS`, are capped per process by `STRATA_HIERARCHY_CONCURRENCY` (default 1, `429`
when full), reject a source whose leaf embed model differs from the tenant's resolved model
(`409 embed_model_mismatch`), and never copy another tenant's documents.

### Environment

| Variable | Notes |
|---|---|
| `STRATA_DATABASE_URL` | Postgres with pgvector. Default `postgres://strata_rag:strata_rag@127.0.0.1:5440/strata_rag`, which is the local `strata-rag-db` container from `docker-compose.yml`. A production DB follows one service, one DB, one user (`strata_rag` on a Postgres you provision; the pgvector extension must be available there). |
| `STRATA_DB_MAX_CONNECTIONS` / `STRATA_DB_IDLE_TIMEOUT_S` / `STRATA_DB_MAX_LIFETIME_S` | Postgres pool: connections per process (default 16; the pgbouncer `pool_size` must cover this × (replicas + surge)), seconds an idle connection is kept (default 120; keep it below pgbouncer `server_idle_timeout` 240 and postgres `idle_session_timeout` 600, or the server closes it first and the next query fails with EOF), seconds before any connection is recycled (default 1800, ≥ the idle timeout). |
| `STRATA_EXACT_SCAN_MAX_CHUNKS` | Leaf sets whose every leaf is at most this many chunks are searched exactly in buckets (default 5000, 0–1000000; 0 = always HNSW). A leaf over the threshold uses HNSW. See [Search index](#search-index). |
| `STRATA_TOKENIZER_PATH` | Local bge-m3 `tokenizer.json` to use instead of the hf-hub cache/download. Unset (native default) = hf-hub; set in the image. A missing or unreadable file fails startup naming this variable. |
| `STRATA_BIND` | Default `127.0.0.1:8092`. Use the host's LAN IP for access from other hosts. |
| `STRATA_METRICS_BIND` | Optional second listener serving only `GET /metrics` (no auth, no API routes; every other path is 404), e.g. `0.0.0.0:8093`, so Prometheus can scrape without reaching the (mTLS) API port. Unset or empty (default) = disabled; must differ from `STRATA_BIND`. `/metrics` stays on the API port too. |
| `STRATA_API_TOKENS` | Comma-separated `<tenant-uuid>:<token>` (tenant-pinned) or `*:<token>` (multi-tenant service caller) entries; see [Tenants](#tenants). Required when `STRATA_BIND` is not loopback: the service refuses to start without them. A bare token, a nil or invalid uuid, or a repeated token is a startup error. |
| `STRATA_LICENSE_INTROSPECT_URL` | Licence-token auth: the licences service's full `POST /license/introspect` URL. Set = a bearer matching no `STRATA_API_TOKENS` entry is introspected there and accepted when the licence is active and its app key is in `STRATA_LICENSE_APP_KEYS`; the caller acts for the licence's tenant (see [Tenants](#tenants)). An unknown or inactive licence is `401`; an active licence of an app not in that list is `403 licence_app_not_allowed`; the licences service unreachable or answering non-2xx = `503 licence_unavailable` (fail closed). Also satisfies the non-loopback auth requirement. Unset = off (static tokens only). |
| `STRATA_LICENSE_APP_KEYS` | Comma-separated app keys whose licences are accepted. Default `strata-rag`. |
| `STRATA_LICENSE_CACHE_S` / `STRATA_LICENSE_TIMEOUT_MS` | Seconds an accepted licence token is reused without re-introspecting (default 30, 0–60; 0 = every request; cached by token SHA-256, at most 4096 entries; rejections are never cached), so a revoked licence stops working within this window / timeout of one introspect call (default 3000). |
| `STRATA_TENANT` | CLI only: the tenant uuid every engine command acts for (same as `--tenant`). |
| `STRATA_LICENSES_FILE` | File holding `LAYA_LICENSE_TOKEN` / `VLLM_LICENSE_TOKEN` (default `~/.config/strata-rag/licenses.env`). Missing is fine; on Unix a file carrying any group/other permission bit (mode not `600`, i.e. readable by another local account) is a startup error naming the file and the `chmod 600` to run — the file holds bearer tokens. |
| `STRATA_PROVIDERS_FILE` | The deployment's `providers.toml` (see [Providers](#providers)). Default `/etc/strata/providers.toml`. Missing or invalid: startup fails. The flat `STRATA_EMBED_*` / `STRATA_RERANK_*` variables are gone. |
| `STRATA_PROVIDER_KEY` | Base64 of the 32-byte key sealing tenant provider keys. Secret. Required for `PUT /api/tenant/providers` and whenever a stored key exists. |
| `STRATA_BULK_EMBED_BATCH` / `STRATA_PROVIDER_BULK_CONCURRENCY` | Texts per ingest embed request (default 32) / concurrent ingest embed requests per embed provider (default 2). |
| `STRATA_HNSW_EF_SEARCH` | `hnsw.ef_search` for the dense search (default 100, 1–1000). See [Search index](#search-index). |
| `STRATA_RERANK_CANDIDATES` / `STRATA_HIERARCHICAL_RERANK_CANDIDATES` | Fused rows fetched and cross-encoder-scored (default 20; floored at `top_k`, capped at `MAX_CANDIDATES` = 1000; single-leaf, `leaf_ids` and non-hierarchical searches). Multi-leaf `route_mode: "hierarchical"` or `"flat"` uses `max(STRATA_RERANK_CANDIDATES, STRATA_HIERARCHICAL_RERANK_CANDIDATES)` (hierarchical default 100, 1–1000), and a rerank budget above 20 is split into provider calls of at most 20 passages. See [Hierarchical routing](#hierarchical-routing). |
| `STRATA_GRAPH_AUGMENT` | Query-time graph augmentation default when a request omits `graph` (default `false`; `graph: true` on the request enables it per query). Requires a built graph (`POST /api/stores/{id}/graph`). |
| `STRATA_DOC_RERANK` / `STRATA_DOC_RERANK_DOCS` / `STRATA_DOC_RERANK_CHUNKS` | Document-level rerank refinement (default `false`, `20` documents, `10` chunks per document). After the chunk-level rerank, the top `DOCS` documents by their best chunk score are re-scored over up to `CHUNKS` of their chunks (the chunks already in the rerank window count toward the cap), and results are ordered one document at a time by the document's best chunk score. A document whose answer sits in a chunk other than the one that fused into the rerank window (a summary section, a later section of the same record) is then ranked by the chunk that actually answers. `DOCS` is 0–200, `CHUNKS` 1–64; values outside are a startup error. |
| `STRATA_SHORT_ANSWER_EXTRACT` | After `/api/ask` generates an answer, one bounded chat call re-extracts the trailing `Short answer:` span from the numbered sources and the prose answer using the source's full-noun-phrase conventions (default `false`; the prose body is always kept; a `NOT_FOUND`, empty, failed or timed-out reply keeps the original answer). Only the non-streaming `/api/ask` runs the pass. |
| `STRATA_CANDIDATE_POOL` | Fused candidate-pool budget (default 50, 1–`MAX_CANDIDATES` = 1000). With `max_chunks_per_document: 1` a wide pool retrieves at document level: hundreds of distinct candidate documents are fused by RRF, and the best `rerank_candidates` are cross-encoder-scored. A request's `candidate_pool` clamps down to this value. |
| `STRATA_MIN_RERANK_SCORE` | Drop results whose cross-encoder rerank score is below this value (default `0` = no cutoff, within [0, 1]). Applied before the `top_k` cut, so `top_k` stays a ceiling and a query may return fewer results. A request's `min_rerank_score` overrides it; the cutoff applies to the raw rerank score before platform precedence penalties. No effect with `STRATA_FUNNEL`. |
| `STRATA_FUNNEL` | `true` answers queries and asks through the document funnel (default `false`): every signal searches all documents in scope, the best are scored passage by passage, a chat call judges which of them answer, and a question that needs several documents gets one extra search for what is missing. The routing, leaf-search, expansion and `STRATA_LLM_RERANK*` settings have no effect then. At scale, run `strata backfill-chunk-vectors` before switching it on. Set `STRATA_LEXICAL_INDEX_DIR` with it, or every response reports BM25 as degraded. A response names what failed in `degraded`, and with `"trace": true` in the request what each stage saw in `trace`. |
| `STRATA_FUNNEL_RETRIEVE_DOCS`, `STRATA_FUNNEL_SCORE_DOCS`, `STRATA_FUNNEL_JUDGE_DOCS` | How many documents the funnel keeps from retrieval, scores with the cross-encoder and shows to the judge (default 4000, 600 and 40; each at most the one before it, at most 20000 and 100 for the first and last). |
| `STRATA_FUNNEL_CONTEXT_CHARS` | Characters of document text the funnel puts into an answer prompt (default 60000, 1000 to 1000000); twice that for a question that needs several documents. |
| `STRATA_FUNNEL_BUDGET_MS` | How long the funnel may look for the sources of an answer (default 90000, at least 1000). `/api/query` takes `STRATA_REQUEST_TIMEOUT_MS` less a tenth (at least 2 s, at most half) instead. When the time runs out, the best ranking so far is used and `degraded` names what was cut or skipped; `trace` shows the budget (`budget_ms`) and what did not start (`skipped`). A benchmark sets both high; above the default the limits of the single stages grow with it, and what reaches a limit is still in `degraded`. |
| `STRATA_LEXICAL_INDEX_DIR` | Writable directory for the per-tenant whole-document BM25 indexes (unset = off). Derived from Postgres through `document_changes` (migrations 0038 and 0051) by `strata serve` every 5 s; that log keeps about a million changes whether or not an index reads it, and an index that was away for longer is rebuilt; ephemeral storage is fine, a missing index is rebuilt and queries keep the base ranking until it is ready. Its list is fused into the final ranking by reciprocal rank, for queries that read only the tenant's own leaves. |
| `STRATA_LEXICAL_STEM` | Fuse an English-stemmed lexical list as a third RRF list (default `false`), so `cranes` matches `crane`. English-only; non-English text still matches through the `simple` `tsv`. Measured on the live corpus (1,949 chunks): five sample queries go 773 → 1,057 chunk-hits (+284, +37%); irregular plurals Snowball does not conflate (wolf/wolves) are not matched. Requires migrations 0027 (stored `chunks.tsv_english` column, a one-time heap rewrite) and 0028 (its GIN index). Enabling it later costs no rewrite. See [Search index](#search-index). |
| `STRATA_QUERY_EMBED_CACHE` | Query vectors kept in the LRU (default 1024, ~4 KiB each; 0 = off). See [Query-embedding cache](#query-embedding-cache). |
| `STRATA_ASK_STRATEGY` | The ask strategy a request that names none uses: `single` (default), `scaffold` or `multi_hop` (a planning completion, then the answer; see [Pages and citations](#pages-and-citations)). An unknown value is a startup error. |
| `STRATA_ASK_EXPAND_DOCUMENTS` | Include every chunk of each retrieved document in the `/api/ask` prompt (default `true`), not only the matched chunks; bounded by `STRATA_ASK_DOCUMENT_CONTEXT_MAX_CHARS` (default `160000`). |
| `STRATA_TENANT_QUERY_CONCURRENCY` | Concurrent `POST /api/query`, `/api/ask` and `/api/ask/stream` requests one tenant may run in one process (default 8). The next one is `429 too_many_requests` with `Retry-After: 1`; another tenant is unaffected. The permit is held for the whole request, including the whole SSE stream, and freed when the client disconnects; a dropped stream cancels the local generation, and the provider stops when it sees the connection reset. |
| `STRATA_TENANT_JOBS` | Background jobs (async ingest, `POST /api/stores/{id}/reembed`, `/reembed-copy`, `/hierarchy`) one tenant may have running (default 4). The next submit is `429 too_many_requests` with `Retry-After: 1`. Counted in the database under a per-tenant lock, so the cap holds across replicas. |
| `STRATA_HIERARCHY_CONCURRENCY` | Concurrent semantic hierarchy builds one process runs (default 1). A further build is `429 too_many_requests`; a resume shares the same cap. |
| `METERING_REDIS_URL` | billing's Redis (`redis://...`), and the metering switch: set = every process records cost events in `metering_outbox`, `strata serve` drains them to this Redis. Secret (may carry a password). Unset = no cost events. See [Metering](#metering). |
| `STRATA_PLATFORM_OWNER` / `STRATA_PLATFORM_LICENSES` / `STRATA_PLATFORM_PENALTY` | Platform knowledge: see [Tenants](#tenants) and [Platform knowledge](#platform-knowledge). |
| `METERING_STREAM` | Stream the cost events go to. Default `billing:costs`; set it explicitly in the deployment (billing's emitter guide). |

Other tuning knobs are in `.env.example`.

## Reference

### Docker

Base images are `debian:13-slim` from Docker Hub, pinned by digest in the `Dockerfile`. There is no
glibc Rust image, so the builder is `debian:13-slim` with Rust installed through rustup, and the
runtime is `debian:13-slim`. The image runs as uid 65532 and has a `HEALTHCHECK` on `/live`.
`/live` is the liveness and startup probe: `200 {"live":true}` whenever the listener answers, with
no database query and no provider probe — a kubelet probe firing every 10–20 s must not become
recurring embed/rerank traffic (it would keep an idle provider runtime, such as the MLX text host
on mini2, from parking). The listener binds only after the engine has connected and migrated the
database, so a 200 also means startup finished.

`/health` is the component report: 200 with a per-component JSON body (`db`, `embed`, `rerank`,
`chat`, `laya`; `embed` / `rerank` / `chat` are the dev default providers, `unconfigured` in
production or without that default — `chat` replaced the old `vllm` component and checks
`GET {base_url}/models`; a down provider adds `embed_error` / `rerank_error` / `chat_error` with
its error class). It answers from the cached report and starts no provider probe on a poll (the
first call after start runs one initial probe), so a health poll from a kubelet or another service
cannot keep an idle provider runtime from parking. `GET /health?probe=true` runs a fresh probe
when `STRATA_HEALTH_CACHE_S` is due, so real dependency checking stays available on demand.

`/ready` is the readiness probe: `200 {"ready":true,"db":"ok"}` when the database answers a bare
`SELECT 1` within 2 s, `503 {"ready":false,"db":"down"}` otherwise. It deliberately does not run the
provider probes — a probe firing every 10 s must not become recurring embed/rerank traffic — so a
pod whose database is gone leaves the Ready endpoints instead of staying in.

`GET /api/openapi.json` is the OpenAPI 3 document for the running server (public, no token). It is
generated from the same `routes!`/`#[utoipa::path]` declarations that serve traffic, so every served
route is described and a route added without an annotation does not compile.

`STRATA_REQUEST_TIMEOUT_MS` (default `60000`) bounds every non-streaming route; past it the API
answers `408 {"error":{"code":"request_timeout",...}}`. `/api/ask`, `/api/ask/stream`, `/health`,
`/ready`, `/live`, `/metrics` and `/api/openapi.json` are exempt (a long answer or a probe is not
a hung request).
`STRATA_DB_STATEMENT_TIMEOUT_MS` (default `30000`, `0` = off) sets `statement_timeout` on every
pooled connection; the migration connection runs without it, so a rewrite migration is not cut
short.

Every error is `{"error":{"code","message"}}`. A 409 with code `conflict` also has
`error.retryable`: `true` when another writer was in the way and the same request may succeed when
it is sent again, `false` when it never will. A 4xx message is specific; a **5xx body is always
generic** — `internal server error`, `upstream service unavailable; retry` (502) or `service
temporarily unavailable; retry` (503) — while the full error goes to the log, so a provider name or
upstream text never reaches a client. Unknown JSON fields on a store body are `422 invalid_input`
rather than silently ignored.

```sh
docker build -t strata-rag .
docker run -d --name strata-rag -p 127.0.0.1:8092:8092 --read-only \
  -e STRATA_DATABASE_URL=postgres://... -e STRATA_API_TOKENS=... \
  -e STRATA_PROVIDER_KEY=... -v "$PWD/providers.toml:/etc/strata/providers.toml:ro" strata-rag
```

### Consumers

care-bus reaches the service through `STRATA_RAG_URL`, the base URL without a trailing path. Use
`http://127.0.0.1:8092` on the same host, or `http://<host-ip>:8092` from another host,
and send one of the `STRATA_API_TOKENS` as a bearer token.

### Tenants

Every store belongs to one tenant (a uuid); its documents and chunks belong to it too. Every
route but `/health` acts for exactly one tenant and never reads or changes another tenant's
data. Another tenant's store or document id answers `404 not_found`, the same as an id that does
not exist.

| caller | tenant |
|---|---|
| `<tenant-uuid>:<token>` | that tenant. `X-Tenant-Id` is optional; if sent, it must name the same tenant (otherwise `403 tenant_mismatch`). |
| `*:<token>` | `X-Tenant-Id: <tenant-uuid>` is required (otherwise `400 tenant_required`). |
| licence token (`STRATA_LICENSE_INTROSPECT_URL` set) | the licence's `tenant_id`. `X-Tenant-Id` is optional; if sent, it must name the same tenant (otherwise `403 tenant_mismatch`). |
| no tokens configured (loopback only) | `X-Tenant-Id` is required, as with `*`. |

`X-Tenant-Id` takes the bare tenant uuid. It does not take a licence token or a `Bearer ...`
value: those, a malformed uuid, and the nil uuid answer `400 invalid_tenant`. A missing or wrong
bearer token is `401` first.

A tenant may hold several root stores (one tree per embedding model, see "Store providers and
re-embed copy"); names are unique among siblings within a tenant, roots included. `GET
/api/stores` lists the caller's stores only. `/api/query` and `/api/ask` route from `root_id`
(which must be one of the caller's stores, else 404), or without it from the caller's only root;
a caller with more than one root and no `root_id` gets `409 ambiguous_root` (D90), as does a
tenant `/api/eval`. `DELETE
/api/sources/{source_id}/documents` prunes only the caller's documents of that source.
`/api/eval` scores the caller's stores.

The CLI takes `--tenant <uuid>` (or `STRATA_TENANT`) on every command except `serve`.

**Platform owner.** `STRATA_PLATFORM_OWNER` (a non-nil uuid; invalid = startup error) names the
tenant that owns [platform knowledge](#platform-knowledge). Its stores are ordinary stores of that
tenant; the curator writes with an ordinary `<platform-uuid>:<token>` entry. Unset = platform
knowledge off: every `/api/platform/*` route is 404 and queries behave as before.
`STRATA_PLATFORM_LICENSES` (comma list, default
`CC0-1.0,PDDL-1.0,public-domain,CC-BY-4.0,CC-BY-SA-4.0,OGL-UK-3.0,ODC-BY-1.0`) is the licence
allow-list for platform ingest; `STRATA_PLATFORM_PENALTY` (default 0.05, 0–1) is the default
platform score penalty. The only cross-tenant read is a published pack (below).

### Hierarchical routing

A routed query (`root_id`, `root_ids`, or the tenant's only root) may set `route_mode:
"hierarchical"` (default remains `"hybrid"`). The server embeds the question in each target's
model and ranks the leaves under the root by every signal that can name one: the store-summary
passages nearest to the question and each expansion query (a router's passage names the leaves below
it), the leaves of the documents whose title or profile vector is nearest, and the leaves of the
documents the whole-document BM25 index finds (`STRATA_LEXICAL_INDEX_DIR`). The best leaf of each
signal gets a place, up to half the budget; reciprocal rank fills the rest, up to `max_leaves`
(default 32, capped at `MAX_QUERY_STORES`). A root with no more leaves than that is read whole. A
root without summaries uses the vector/laya route in their place. Selected leaves then run the
normal leaf-scoped chunk search (exact buckets for bounded leaves, see
[Search index](#search-index)), fusion and rerank. The response's `routing` carries `summary_hits`
(matched node summaries, up to 16) and `bridge` (ancestor summaries on the selected leaves' paths,
up to 16); both are omitted when empty.

Generated summaries (`POST /api/stores/{id}/summaries/generate` and the hierarchy builder) follow
their content: `strata serve` rewrites them for stores that changed, at most once per 10 minutes and
store, and writes them for new leaves of a summarised branch. Summaries a caller `PUT` are left alone.

`max_leaves` is ignored by non-hierarchical modes.

`route_mode: "flat"` searches **every leaf under the root** with no routing at all (rank globally,
read locally): no summary or vector route, no laya call, `beam`/`min_score`/`max_leaves` ignored.
It is the full-corpus mode: the dense search uses the HNSW index over the whole leaf set (the exact
bucket path is capped at 64 leaves / 250k chunks so a corpus-wide search does not issue thousands
of exact scans), the lexical leg switches to an AND cascade over the question's content lexemes
(an OR tsquery matches most of a multi-million-chunk table and cannot be ranked in time), and a
document-title lexical list (the `documents_title_tsv_idx` GIN index, migration 0033) is fused in.
A flat query with more than one leaf widens the rerank budget like a hierarchical route; combine it
with `max_chunks_per_document: 1`, a wide `STRATA_CANDIDATE_POOL` and `top_k` for document-level
retrieval.

A routed hierarchical query that selects **more than one leaf** widens the fused candidate pool and
rerank budget to `max(STRATA_RERANK_CANDIDATES, STRATA_HIERARCHICAL_RERANK_CANDIDATES)` (default
100, capped at `MAX_CANDIDATES` = 1000): the dense and lexical lists each fetch that many rows, the
pool is RRF-fused, and the cross-encoder scores up to that many fetched candidates before `top_k`
is cut. This is the fix for the measured full-corpus EnterpriseRAG-Bench gap (511,794 documents,
1,772 leaves, `max_leaves=256`, ~50k-document routed pool, `top_k=10`): summary routing reached
the dense ceiling (0.704 document recall) while the 20-candidate path returned 0.447, because a
gold document deeper in the dense/lexical recall@50–100 range never entered the rerank window.
Every provider rerank call still carries at most 20 passages (`RERANK_BATCH_SIZE`), with at most
two batches in flight per search, so the per-call latency/timeout envelope is unchanged and the
rerank cost is bounded by `MAX_CANDIDATES`. A request's `rerank_candidates` still clamps down to
the deployment budget. Single-leaf hierarchical routes, exact `leaf_ids` searches and all
non-hierarchical routes keep `STRATA_RERANK_CANDIDATES` (default 20), so leaf-scoped and HotpotQA
behaviour is unchanged.

### Knowledge graph

The service can build a lightweight entity graph in plain PostgreSQL (no graph-database extension,
migrations `0034_store_graph.sql`, `0035_entity_relations.sql` and `0063_graph_documents.sql`):

- `entities` — canonical entities per tenant (title entity, identifier tokens, capitalized phrases;
  deterministic extraction, no LLM), with `doc_freq`, `idf`, `community_id`, `degree`, `pagerank`;
- `document_entities` — which entities a document mentions;
- `entity_relations` — typed **directed** edges `source_entity_id -> target_entity_id` with a
  normalized verb/qualifier (`relation`, e.g. `leads`, `works_with`, `managed`) and a strength
  (`strength > 0`), extracted deterministically from sentence-level verb patterns (passive voice
  flips the direction);
- `graph_documents` — the documents whose links and relations are those of their current text, and
  the version of the extraction rules that made them (migration 0063);
- `graph_jobs` — resumable background build (entity extraction checkpointed by document id, then
  co-occurrence analytics: Leiden communities via `leiden-rs`, weighted PageRank and degree on a
  bounded `petgraph` graph).

A job reads only the documents that are new or changed since their last extraction (all of them the
first time after migration 0063, or when the extraction rules change), replaces their links and
relations, and removes entities no document mentions any more. `documents_total` counts those
documents. A document whose text, title or source label changes loses its links and relations in the
same transaction and has none until the next job, so a query never follows a link of the old text;
nothing starts that job by itself.

Start, inspect and resume builds with `POST /api/stores/{id}/graph`,
`GET /api/stores/{id}/graph/{job}` and `POST /api/stores/{id}/graph/{job}/resume` (or
`strata graph --tenant <id> --store <name> --wait`). Queries and asks accept `graph: true` (or the
deployment default `STRATA_GRAPH_AUGMENT=true`): the top retrieved documents are used as seeds,
non-hub entities of those documents find co-occurrence bridge documents in the searched leaves,
and those bridge chunks are reranked against the question and merged into the result (fail-soft,
tenant-scoped, document filters respected, skipped on mixed tenant/platform layers).

### Query filters

`/api/query` and `/api/ask` take optional document filters. Both are applied in SQL during the
candidate search, so a filtered query still returns `top_k` hits whenever enough documents match:

| field | rule |
|---|---|
| `source_ids` | non-empty list (at most 1000): only chunks of documents whose `source_id` is one of them |
| `metadata` | JSON object: only chunks of documents whose `metadata` contains it (`@>`), e.g. `{"lang":"en"}` |

Ranking knobs (all optional; a request can only make a search cheaper or narrower than the
deployment's configuration):

| field | rule |
|---|---|
| `max_chunks_per_document` | at most this many chunks of any one document in the result (default 3; `0` = no cap) — diversity, so `top_k` is not several passages of one document |
| `rerank_candidates` | cross-encoder budget and fused candidate pool, floored at `top_k` (every returned row is reranked) and capped at the deployment budget: `STRATA_RERANK_CANDIDATES` (default 20), or `max(STRATA_RERANK_CANDIDATES, STRATA_HIERARCHICAL_RERANK_CANDIDATES)` (default 100) on a multi-leaf hierarchical route, hard cap `MAX_CANDIDATES` = 1000 |
| `ef_search` | `hnsw.ef_search` for this query, at most the deployment's `STRATA_HNSW_EF_SEARCH` |
| `exact_scan_max_chunks` | exact-scan cutoff for this query, at most the deployment's `STRATA_EXACT_SCAN_MAX_CHUNKS` (`0` = always HNSW) |

Platform precedence fields (see [Platform knowledge](#platform-knowledge)):

| field | rule |
|---|---|
| `supersedes` | topic keys added to the shadow set: platform hits whose document `topic_keys` overlap it are dropped before rerank |
| `platform_penalty` | subtracted from each platform hit's reranked score (default `STRATA_PLATFORM_PENALTY`) |
| `platform_min_score` | platform hits below it (after the penalty) are dropped (default none) |

Every result carries `layer` (`"tenant"` / `"platform"`) and, for platform hits, `pack`
(`"<key>@<version>"`); `/api/ask` labels each source `(tenant: …)` / `(platform <key>@<v>: …)`.

CLI: `strata query --tenant <uuid> "q" --source-id a --source-id b --metadata '{"lang":"en"}'`.

### Async ingest

`POST /api/stores/{id}/documents/async` takes exactly the body of `POST .../documents` and answers
`202` with the job (`{job, store_id, state: "running", source, chunks: 0, started_at}`) instead of
waiting for the chunk + embed + insert — for a document large enough that a proxy would cut the
connection at its ~100 s idle timeout. `GET /api/stores/{id}/documents/jobs/{job}` reports it:
`state` `running` | `done` (`chunks`) | `failed` (`error`); a running job whose process stopped
beating for 60 s is marked `failed` (`interrupted`) by the server itself — at startup, every 30 s,
and on every submit — so a crashed process never keeps a tenant at its job cap. A job swept
`failed` while a new document was still being embedded creates nothing: the document and the job's
`done` row are one transaction, so sending the ingest again is the retry. One process runs
at most
`STRATA_INGEST_CONCURRENCY` ingests (default 2) and one tenant at most `STRATA_TENANT_JOBS`
background jobs (default 4); past either, the request is a retryable `429 too_many_requests` with
`Retry-After: 1`, and no job row is created. Another tenant's job id is `404`.

### Document sources and re-sync

Each document can carry its caller-side provenance. Send these fields in the JSON ingest body of
`POST /api/stores/{id}/documents` (`source_id` and `source_run` also work as query params with a
`text/plain` body):

| field | rule |
|---|---|
| `source_id` | the source the document came from (for example a care-bus source). Trimmed, 1–200 chars |
| `source_run` | the sync run that delivered it. Same limits; only allowed together with `source_id` (422 otherwise) |
| `item_key` | the item's stable name at the source (a page URL, a record's primary key), 1–2000 chars; needs `source_id`. See "Item keys" |
| `metadata` | the source's mapped fields. Must be a JSON object (422 otherwise), at most 64 KiB as JSON (413). Absent means `{}` |
| `origin` | JSON only. `{kind, origin_at, author, container_key, thread_key, parent_item_key, sequence}`, all optional. See "Origin" |
| `topic_keys` | JSON only. Topic keys the document covers (platform documents), at most 32 keys of 128 chars; stored sorted, deduplicated |
| `supersedes` | JSON only. Topic keys the document overrides (tenant documents shadowing platform ones); same limits |
| `provenance` | JSON only. `{source_url, license, retrieved_at}` (non-blank, `retrieved_at` RFC 3339), stored as `metadata.provenance`. Required in a platform store, with a licence on `STRATA_PLATFORM_LICENSES` (422 otherwise) |

`text` and the fields above are the whole body: an unknown JSON field is `422 invalid_input`
rather than silently ignored, so a misspelt `source_id` cannot quietly bypass dedup.

The three source fields come back in the ingest response, in each item of
`GET /api/stores/{id}/documents` (filter with `?source_id=`, which works with `cursor` and covers the
stores a delivery to `{id}` would; without the filter, `{id}` and everything below it), and in
each `results[]` hit of `/api/query` and `/api/ask`. `topic_keys` and `supersedes` come back in
the ingest response and in each item of `GET /api/stores/{id}/documents`, always as arrays (`[]`
when unset).

If identical text is ingested again into the same store under the **same** `source_id`, its chunks
are not re-embedded. The existing document takes the request's `source` label. It also takes
`source_run`, `metadata` and `origin` (each replaced whole, not merged) and `title` when the request
sends them; a field the request leaves out keeps its stored value, so a re-delivery never erases a
run. A new title or label also gets new title and profile vectors, in the same write. The answer is
`200 {"status":"existing",...}`.

**Item keys:** with an `item_key`, a document is that item of the source, whatever its text says. A
known key with new text replaces the document in place (`200 {"status":"replaced",...}`, same id);
only chunks whose text changed are embedded. With unchanged text the answer is `existing`. Two items
with the same text are two documents. The first keyed delivery of a text the source already stored
without a key names that document. When the origin deletes one item,
`DELETE /api/sources/{source_id}/documents?item_key=<key>` removes only that one, so a change feed
needs no full re-sync.

All of this is the same for `POST /api/stores/{id}/documents/batch`, document by document in request
order: a later document of the batch meets the earlier ones as if they were already stored.

**Origin:** where the document sits in its own system, so a question that needs several related
documents can find the others from one of them (`document_origins`, migration 0050).

| field | rule |
|---|---|
| `kind` | what it is there (`message`, `issue`, `page`), 1–200 chars |
| `origin_at` | when it was written there: RFC 3339, or `YYYY-MM-DD` (midnight UTC). Returned in UTC |
| `author` | 1–200 chars |
| `container_key` | the channel, project, repository or folder it is in, 1–500 chars |
| `thread_key` | the conversation it belongs to, 1–500 chars |
| `parent_item_key` | the `item_key` of the item it hangs under, in the same source; needs `source_id` |
| `sequence` | its place in the thread or container, an integer; it orders before `origin_at` |

Keys are compared as they are, across all of the tenant's sources: give a key a prefix when two
systems could use the same one. Changing only the origin embeds nothing. `"origin": {}` clears it,
and also tells the backfill below to leave the document alone.

Documents ingested without an origin can get one from what is stored of them:

```bash
strata backfill-origins --tenant <uuid> [--store <uuid-or-path>] [--batch-size 256] [--dry-run]
```

It reads the title, source label, metadata and first lines, makes no embedding call, and writes in
short batches; it can be stopped and run again at any time. `metadata` keys named like the fields
above win. Otherwise it knows the source labels `slack` (channel, file time), `gmail` (header:
author, date, conversation), `hubspot` (company), `fireflies`, `google_drive` and `confluence` (a
`Date:` line), `jira` and `linear` (only the kind); a form it does not know stays empty.
`--dry-run` prints per source type how many documents would have each field. An origin the caller
gave is never changed; one that was read this way is dropped when an ingest changes the title, label
or text it came from.

**Cross-source dedupe (documents without an item key):** a store keeps one copy of any given content. If the text is already
stored there under a **different** source (or under no source), the answer is that existing
document, unchanged, with **its own** `source_id`, `source_run` and `metadata`. It is not re-tagged
to the new source. Callers should compare the `source_id` they get back with the one they sent. A
mismatch means another source owns the content, and pruning that owning source deletes the
document.

**Delivering to a tree:** `{id}` may be any store, so a connector needs only the root's id. An item
that is already in a leaf below it is updated there; a new document goes to the leaf nearest to it.
A leaf without room (`STRATA_LEAF_MAX_TOKENS`) answers `409 leaf_full`. With
`STRATA_SPLIT_FULL_LEAVES=true` (default `false`) it is split in two by subject first, by moving
documents with their ids, chunks and vectors: nothing is embedded again. A leaf you created becomes
the router above the two parts, so its id keeps meaning what it held; switch this on only when every
client accepts a router as the store it delivers to. `leaf_full` is then left for a text larger than
a whole leaf. After a rebuild, deliveries to ids of the old tree go to the new one. A leaf with an
embedding provider of its own takes deliveries only under its own id.
`POST /api/stores/{id}/split` and `POST /api/stores/{id}/merge` (`strata store split`,
`strata store merge`) split a leaf, or join small leaves that strata made, on request. The
descriptions of the stores strata made are renewed in the background from their documents' titles.

**Before you split on request:** the route and the command work whatever `STRATA_SPLIT_FULL_LEAVES`
says. A leaf you created becomes a router and never a leaf again, so a client that delivers to it and
accepts only stores of kind `leaf`, as older versions of strata_ingest do, can no longer sync. Update
such clients first.

A leaf a caller made becomes a router when it is split: `DELETE /api/stores/{id}` then needs
`recursive=true` (else `409 has_children`), and in `leaf_ids` its id stands for its present leaves.
Such a split is one transaction, in which the tenant's other writes wait: measured 9 s for a full
default leaf of 2,000 documents (3,000 chunks of 1024 dimensions, indexes over 21,000 chunks), and
longer in larger indexes. A split of a leaf that strata made commits about every 2 s, so writes go
on in between. A write that waits longer than `STRATA_DB_STATEMENT_TIMEOUT_MS` gets a `409 conflict`
with `retryable: true`.

A search that documents moved under runs once more when there is time for it; otherwise, or when they
move again, its answer has an entry in `degraded` that says some may be missing. This costs a search
one read by primary key.

During a rolling deploy across migrations 0061 and 0062, a server of the version before can leave a
store's totals wrong when it deletes while a new one splits (the next split or merge of that leaf
counts them again), and a tree it rebuilds is not marked as strata's own: old ids do not lead to it,
and its leaves are neither split into neighbours nor merged. Rebuild and split after the deploy.

Migrations 0061 to 0063 change tables that are written to all the time. Each gives up its lock after
3 s, so writes behind it go on, and the starting server tries again, 20 times in all; then it exits
and has to be started again. A write transaction that stays open for minutes keeps it from starting.

Re-sync recipe for a source `S`:

1. Pick a new run id `R`, then ingest every current document of `S` with `source_id=S`,
   `source_run=R`. Unchanged documents are only re-tagged; new or changed ones are embedded.
2. `DELETE /api/sources/S/documents?except_run=R` deletes the documents of `S` that do not carry
   `R` (documents that were removed or changed at the source). The answer is
   `200 {"deleted":n,"kept":m,"stores":[leaf ids],"refused_stores":[]}`.

The old documents stay searchable throughout. The prune runs one locked transaction per scope,
each with its own empty-sync guard. A scope is a leaf you created, or everything strata made below
one of your stores. If a scope holds documents of `S` but none of them carries `R`, it is left
untouched and listed in `refused_stores`, because its sync most likely failed. When any scope is
refused, the answer is `409 empty_sync_run`. Its body still carries `deleted`, `kept`, `stores` and
`refused_stores` next to `error`, because others may have been pruned. `allow_empty=true` turns the
guard off. `store_id=<uuid>` limits the prune to that store and everything below it, as one scope:
name the store you deliver to. Unlike a delivery, a prune never goes to another store than the one
named: for a store of a tree that a rebuild replaced the answer is a 409 `conflict` that names the
new tree. `item_key=<key>` instead removes one item, and with `store_id` it looks wherever a delivery
of that item to the same store would. For a store of a replaced tree that is the new tree, and the
copy in the replaced tree is removed too. Without `store_id` it removes the item from every store of
the tenant, all replaced trees included. To delete every document of a source, send `all=true`
instead of `except_run`.
Exactly one of the two is required, otherwise the answer is 422. An unknown source answers
`{"deleted":0,...}`.

CLI equivalents:
`strata ingest <store> <path> --source-id S --source-run R --metadata '{"url":"..."}'`
and `strata source prune S (--except-run R | --all) [--store <store>] [--allow-empty]`.

### Platform knowledge

Platform knowledge (spec `docs/superpowers/specs/2026-10-20-platform-knowledge-design.md`) is
knowledge every tenant may read, owned by `STRATA_PLATFORM_OWNER`. A **pack** is a numbered,
immutable version `key@version` of one platform root store (`key`: 1–6 `/`-separated segments
of `[a-z0-9_-]`, e.g. `industry/retail`).

- **Draft**: visible and writable to the platform owner only. **Published**: frozen: any write
  into the pack's subtree (ingest, document or store delete, store create/update, reembed,
  reembed-copy target, provider binding) is `409 pack_published`. A new version is a new root
  registered as `version + 1`; callers pin `key@version` and strata never moves a pin.
- **Retired**: hidden from other tenants' listing, still queryable by `root_id` for existing pins;
  the curator may then delete its root (which drops the pack row; a draft's root likewise).
- **Exclusions**: a tenant excluded from a prefix (`industry/retail`) loses that key and every
  key below it, segment-wise, in all versions.
- **Reads**: with platform knowledge on, a query targeting the caller's tree (an implicit root,
  `root_id`, or `root_ids` of the caller's own roots) searches the caller's tree **and** every
  granted readable pack's root in one plan; an explicit `leaf_ids` set searches exactly the
  leaves it names. Pack stores can also be named directly in `root_ids` / `leaf_ids` (leaf ids
  from `GET /api/platform/packs/{key}/{version}/stores`). `timings_by_model` reports each
  owner/model group with its `layer`; groups fuse at candidate level by RRF and never compare
  scores across models.
- **Precedence (tenant wins)**: shadowing by `supersedes` (the caller's searched documents plus the
  request), then `platform_penalty` / `platform_min_score` after rerank, then dropping a platform
  hit that near-duplicates a kept tenant hit (word-5-shingle Jaccard ≥ 0.8).

| Method & path | Who | |
|---|---|---|
| `GET /api/platform/packs` | any tenant | readable packs `{key, version, root_id, published_at, retired_at}`; the owner sees drafts and retired too |
| `POST /api/platform/packs` | owner | `{key, version, root_id}` → 201 draft. Root of the owner's, no parent (404 / 422 `invalid_target`); taken → 409 `duplicate_name` |
| `POST /api/platform/packs/{key}/{version}/publish` | owner | freeze (idempotent) |
| `POST /api/platform/packs/{key}/{version}/retire` | owner | hide from listing (idempotent; a draft → 422) |
| `GET /api/platform/packs/{key}/{version}/stores` | any tenant | the pack root's subtree `{pack, root_id, stores: [{id, parent_id, kind, name, path, embed_model, chunk_count}]}` ordered by `path` (names from the pack root), so its leaves can go in `leaf_ids`. Same rule as a query: published (retired included) and not excluded; the owner sees drafts; else 404 |
| `GET /api/platform/exclusions` | tenant | the caller's exclusions |
| `PUT /api/platform/exclusions` | tenant | `{key_prefix, reason}` upsert |
| `DELETE /api/platform/exclusions?key_prefix=` | tenant | 204, or 404 when absent |

`{key}` is URL-encoded (`industry%2Fretail`). Owner-only routes answer other tenants `403 forbidden`.

### Migrations

0050 and 0051 (origins, change log floor) only create empty tables and replace trigger functions:
they take no lock on an existing table, whatever its size.

`migrations/` is applied at startup; never edit a shipped file. A migration that writes `stores`
rows and then runs `ALTER TABLE stores` must `SET CONSTRAINTS stores_bump_generation IMMEDIATE`
between the two (or split them), or it fails with 55006 on any non-empty database: see
[`migrations/README.md`](migrations/README.md).

0022 (platform knowledge) adds `platform_packs`, `platform_exclusions` and
`documents.topic_keys` / `supersedes` (`text[]`, default `{}`, GIN-indexed); it writes no rows.
0027 adds `chunks.tsv_english`, an English-stemmed `GENERATED ... STORED` tsvector, and 0028 its
GIN index, behind the opt-in `STRATA_LEXICAL_STEM` list. They are split because sqlx runs each file
in one transaction: 0027's `ADD COLUMN ... GENERATED ... STORED` rewrites `chunks` under `ACCESS
EXCLUSIVE` (reads and writes blocked; ~0.16 s per 1000 rows, sub-second at the current 1,949
chunks, 26–32 s at 200k), and 0028's `CREATE INDEX` builds in a separate transaction under `SHARE`
(reads continue, writes block; ~3.2 s at 200k). See `.env.example` for the cost.

### Search index

Chunk embeddings carry an HNSW index (`vector_cosine_ops`, migration 0009). A database restored
from a dump whose index set does not match the migrations can miss it — the 2026-12-17 EnterpriseRAG
bench store recorded migration 0009 while serving dense search from a low-probe IVFFlat index
(`chunks_embedding_ivfflat`), and the HNSW query settings have no effect on that index. Run
`strata ensure-indexes --drop-ivfflat` on such a database: it creates any missing or invalid
`chunks_embedding_hnsw` / `documents_title_embedding_hnsw` concurrently and drops legacy IVFFlat
chunk-embedding indexes once a valid HNSW index exists (see [Title embeddings](#title-embeddings) for the command
line). The dense search runs in
a short transaction with `SET LOCAL hnsw.iterative_scan = relaxed_order` and `hnsw.ef_search =
STRATA_HNSW_EF_SEARCH`: the index returns neighbours before the tenant / store / document filters,
and the iterative scan keeps walking the graph until the filters have passed enough rows, so a leaf
holding 3% of the chunks still gets its full 50 candidates. The rows are re-sorted by distance
afterwards.

That alone fails small leaf sets on a big shared index: the planner estimates the leaf filter at
~5,040 rows whatever its real size, so it always takes the index, and the filtered iterative scan
stops on its memory budget first. At ~1M chunks a 61-chunk tenant leaf set got recall@10 0.66–0.71
and 75–82% short results (`scripts/scale_harness/out/tables.md`). So a leaf set whose every leaf holds at most
`STRATA_EXACT_SCAN_MAX_CHUNKS` (default 5000) is searched exactly even when the leaves together
exceed the threshold: the selected leaves are packed into exact-scan buckets (each at most the
threshold, read from `stores.content_chunks`, kept exact by migration 0020's triggers), each bucket
runs the same statement with `SET LOCAL enable_indexscan = off` (bitmap on `chunks_store_idx` +
sort; recall 1.0, p95 ~6 ms in the harness), and the bucket candidate lists merge by similarity. A
leaf over the threshold keeps the HNSW path for the group. `timings_by_model[].path` says which
path each model took (`"exact"` / `"hnsw"`), and `strata_dense_search_groups_total{path}` counts them.

The lexical list is Postgres full-text over `chunks.tsv`, a `simple`-config tsvector (migration
0001): exact lexemes, URLs/hosts kept whole, matches in any language, but `cranes` does not match
`crane`. `STRATA_LEXICAL_STEM` (default off) adds a second, English-stemmed lexical list over
`chunks.tsv_english` (`to_tsvector('english', text)`, migrations 0027/0028) and fuses it as one
more RRF list at equal weight (`search::LEXICAL_STEM_WEIGHT`), so either word form finds both. The
unstemmed list still runs and is fused alongside, so a stemmed match only adds candidates.

Measured on the live corpus (1,949 chunks, read-only) the english list lifts five sample queries
from 773 to 1,057 chunk-hits (+284, +37%): `answer` 73→187, `deadline` 23→39, `organisation`
351→379, `password` 137→168, `request` 189→284. A synthetic 200-row corpus confirmed 9 of 10
lemma pairs gain 8 rows each, but `wolf`/`wolves` gains **zero** — Snowball stems them to `wolf`
and `wolv`, so irregular plurals are not conflated. That is the one limitation: this is English
Snowball stemming, not full lemmatisation. The flag stays **off by default**; the column and GIN
index exist either way, so toggling the flag never rewrites the table (0027 does that once).

### Title embeddings

Every ingested document also embeds its title and source label — `(title.unwrap_or("") + " " +
source).trim()`, cut to 500 characters — with the same embed provider as its chunks, stored in
`documents.title_embedding` (`vector(1024)`, HNSW index `documents_title_embedding_hnsw`,
migration 0036). The query reuses the original query vector (`q_vecs[0]`) per embedding-model
group, looks up the nearest document title vectors, maps each matching document to its lowest-`ord`
chunk, and fuses that list as one more RRF list (`search::TITLE_DENSE_WEIGHT` = 1.0); only positive
cosine similarities enter the list. Documents with a NULL title embedding are skipped, so a
database that has not been backfilled behaves as before (the title list contributes no rows). A
same-source re-delivery that changes the title or source label embeds both the title and the profile
(title, label and leading text, migration 0037) again in the same write. `strata reembed` re-embeds
both along with the tree's chunks and summaries, and `reembed-copy` gives them to the copy.

Backfill `documents.title_embedding` for documents that already exist (resumable and idempotent:
only NULL rows are read and updated; `--store` accepts a uuid or a name path and covers that
store's subtree):

```bash
strata backfill-titles --tenant <uuid> [--store <uuid-or-path>] [--batch-size 256]
```

`strata backfill-profiles` takes the same options and does the same for the profile vectors. It also
repairs a profile that was made for an earlier title or label; `--refresh` recomputes all of them.
Both stop with `embed_model_mismatch` when `strata reembed` gives the tree another model while they
run; what they had written by then has been re-embedded with the rest.

Ensure the dense HNSW indexes exist (creating missing ones concurrently — run it outside a
transaction; a large table takes a while) and optionally drop legacy IVFFlat chunk-embedding
indexes so the planner uses HNSW:

```bash
strata ensure-indexes [--drop-ivfflat]
```

Migration 0040 adds `chunk_vectors`, a compact half-precision copy of the chunk vectors for exact
scans; triggers keep it current. On a database that already holds chunks, fill it once (resumable,
safe while others write; needs about 2.8 KB of disk per chunk). Do this before setting
`STRATA_FUNNEL` on a large database. Until it completes, every vector search of the funnel reads the
full vectors in `chunks`. On a large corpus that can take longer than a search may last, and then the
signal is missing from the ranking and named in `degraded`.

```bash
strata backfill-chunk-vectors [--batch-size 2000]
```

### Re-embedding after a provider switch

A store records the model that made its vectors, and query / ingest refuse a tree whose model differs
from the tenant's current embed provider (`409 embed_model_mismatch`). To move a tree to the new
provider:

```bash
strata reembed --tenant <uuid> --store <root name or uuid> [--batch 256] [--fresh]
```

It embeds every chunk, every document's title and profile (bulk lane) and every store description
with the current provider first, then
in one transaction writes the vectors, recomputes the content / profile rollups and tags the whole
tree with the new model. Queries keep answering 409 until it commits, then 200, in every serving
process too: each process's routing cache checks the tenant's `store_generations` row (bumped at
commit of every store write, migration 0010) on every query and reloads when it moved, so no
restart is needed after a CLI run or a write on another replica. Only the root is
accepted: re-embedding a subtree under an ancestor in the old model would mix vector spaces in the
ancestor's rollup. A tree re-embedded in its own model keeps taking writes: documents added or
changed meanwhile are embedded by another pass before the switch, at most 8 passes. The vectors wait
in `reembed_staging`, not in memory. A run that writers overtook every time ends with a retryable
`conflict`; its vectors stay for 7 days, and the next run of the same tree with the same provider
(endpoint and model) embeds only what is missing or changed. When the server behind the same URL and
model name makes other vectors now, start afresh: `--fresh`, or `?fresh=true` on
`POST /api/stores/{id}/reembed`.

**The switch locks the whole tree, and every write of the tenant waits for it.** A write that waits
longer than `STRATA_DB_STATEMENT_TIMEOUT_MS` (30 s) fails; queries go on. The time goes into the
vector indexes, about 10 ms per chunk and per document (measured with 20,000 chunks; a larger index
is slower): 3,000 chunks take 30 s, a million some hours. A run logs a warning with its estimate
before it embeds anything. Re-embed a large tree when nothing needs to be written, or pause the
writers.

### Query-embedding cache

Query vectors are kept in an LRU keyed by tenant, embed provider lane, embed model and the
normalised query text (NFC, whitespace collapsed), `STRATA_QUERY_EMBED_CACHE` entries. A repeated
question makes no embed call (and so emits no cost event); `providers.embed.cached` is `true` in its
response. Re-registering a provider starts a fresh lane, so its old vectors are never served.

### Metering

With `METERING_REDIS_URL` set (the one switch), every provider call that does work records one cost
event for billing's stream (`METERING_STREAM`, `XADD ... MAXLEN ~ 100000`), following billing-service
`docs/EMITTER_GUIDE.md`: embed (query and ingest), rerank and chat (`/api/ask`, query expansion).
Health and registration probes, and query-cache hits, record nothing. The deployment's
`metering-redis-url` secret exists, so a deploy of this version records and delivers from the first
request.

Events go through an outbox, the `metering_outbox` table (migration 0011, the commonpractice model):

- **Every paid call gets a row as it returns**, independent of any business transaction: the event
  goes on a bounded in-memory queue (100 000 events, allocated as it fills; the request never waits
  on the database) and one batch writer INSERTs up to 256 events per statement, at most 200 ms after
  the first. An ingest that rolls back, or a reembed that fails or is killed half-way, has already
  recorded every call it paid for. A transient INSERT failure (Postgres down) keeps the batch and
  retries (100 ms doubling to 5 s); a batch Postgres refuses is retried row by row, and a row refused
  on its own is logged with its payload and dropped (counted), so it never blocks later events.
  Each INSERT runs in its own task: a panic inside one is logged at ERROR with the panic message,
  counted in `strata_metering_writer_panics_total`, and the batch is kept and retried. The writer
  used to be spawned with its `JoinHandle` dropped, so a single panic ended billing writes for the
  life of the process with nothing logged; `strata_metering_writer_alive` is now 1 for as long as
  it runs and 0 only at shutdown.
- **Every process flushes the queue before it exits**: a CLI command when it ends; `strata serve`
  after a graceful shutdown bounds the HTTP drain at 8 s, then flushes FIRST, then stops the
  drainer after one last pass (8 s + 10 s + 10 s = 28 s, inside the pod's 30 s
  `terminationGracePeriodSeconds`).
- **`strata serve` runs the drainer**: it claims due pending rows in one committed statement
  (`FOR UPDATE SKIP LOCKED` plus a 60 s lease on `next_attempt_at`, so any number of replicas drain
  without taking the same row), XADDs them in one pipeline with no database transaction open, then
  marks each row sent or reschedules it (1 s doubling to 5 min). An unreadable row is rescheduled on
  its own; the rest of the batch goes on. The drainer backs off after a failed pass; failures are
  logged at most once per 30 s with their count. Sent rows are deleted after 7 days. A CLI process
  records but never drains: its rows wait for a serving replica. Rows are written whether or not
  Redis is reachable.

Delivery is at least once (a crash between an XADD and the marking re-sends those rows once the
lease runs out); billing deduplicates on `event_key`, which is made once when the call is recorded
and stored in the row. What can still be lost: events still in the in-memory queue when the process
dies WITHOUT a graceful shutdown (crash, OOM kill, SIGKILL) — about the last 200 ms of calls while
Postgres is up, and every call made while Postgres was unreachable — plus events dropped because the
queue was full or Postgres refused the row. A committed row survives crashes, restarts and Redis
outages.

`/health` carries the backlog when metering is on: `metering.outbox_pending`,
`metering.outbox_oldest_pending_age_s` (an old pending row is undelivered spend),
`metering.queued` (in memory, not yet in the outbox) and `metering.dropped_total` (since start).

The attribution headers are taken as sent: strata does not verify `X-Actor-Id` (nor `X-App-Id`,
`X-License-Id`, `X-Project-Id`) against the caller's token, so they are only as trustworthy as the
caller holding a `STRATA_API_TOKENS` token. Billing adjudicates licence and project ownership on
ingest; the actor is recorded as asserted.

| Field | Value |
|---|---|
| `cost_source` | `strata-rag` (the emitting service) |
| `service_key` | `strata-rag-embed` / `strata-rag-rerank` / `strata-rag-chat` |
| `provider`, `model` | short provider name from the endpoint host (`mlx-api`, `voyageai`, `vllm`) and the model sent to it |
| `funding` | `tenant_byo` (+ `usage_extra.byo = true`) for a tenant-registered provider; `local_gpu` for self-hosted endpoints (internal / private hosts, vLLM); else `platform_external` |
| `tenant_id` | the request's tenant |
| `project_id` | `X-Project-Id` when the caller sends it, else billing's tenant-level project id (the tenant uuid's hex digits reversed) |
| `app_id` | `X-App-Id` when sent: the calling app's licences-registry key (`agent`, `care-bus`), relayed verbatim (one value, printable ASCII, at most 128 chars), else empty |
| `actor_id`, `license_id` | `X-Actor-Id`, `X-License-Id` when sent (uuids), else empty |
| `input_tokens`, `output_tokens`, `quantity_unit` | `tokens` for embed and chat (counted with strata's bge-m3 tokenizer; `usage_extra.tokens_counted_by` says so), `passages` for rerank (`usage_extra.tokens` adds the token count) |
| `event_key`, `latency_ms`, `timestamp` | a uuid v7 made when the call is recorded (kept in the outbox row, so every re-delivery carries it), the provider call's wall time, RFC 3339 UTC |

A call that is metered where it is served gets no strata event, or its tokens would count twice: a
deployment default with `routed = true`, and a tenant's registration of the platform's
inference-router (`https://api.nonagentic.ai/inference-router/...`), which bills the licence token
the call carries. Every other registration, the gateway's other services included, keeps its event.

Platform stores: their ingest and re-embed run under the platform owner's token, so the platform
pays. At query time the question embed for platform leaves uses the platform owner's provider for
that pack's model: the event's `tenant_id` is the calling tenant (attribution) and `funding` is
`local_gpu` / `platform_external`, never `tenant_byo`. Rerank and chat stay the caller's.

Query and ask responses carry `providers` next to `timings_ms`: the provider and model of each stage
(`embed`, `rerank`, and `chat` when expansion or generation ran).

### Pages and citations

strata-ingest's bundles mark each page with a `<!-- page:N -->` line. The chunker records the
first and last page each chunk spans (`page_start` / `page_end`; `null` for text without page
anchors, such as audio transcripts, records or plain text, and for chunks ingested before
migration 0007). Every `/api/query` and `/api/ask` result carries them, together with the chunk's
`ord` in its document and the document's `title` and `source`, so a citation can say
"Survey, p. 2–3".

`/api/ask` returns an additive `short_answer` when the answer ends with a `Short answer: <span>`
line (the prompt asks for one): the minimal span with citation markers, markdown emphasis,
wrapping quotes and a trailing period stripped, at most 300 characters. The line is removed from
`answer`; an over-long span leaves the text untouched and `short_answer` absent. HotpotQA's
official EM/F1 is scored on this span.

`/api/ask` numbers **documents, not chunks**: one numbered source per document, with every
retrieved chunk of that document (in `ord` order) under the same number, and the document's merged
page span in the label. The prompt shows the model `[n] (store / path · Title · p. 2–3)`; the
answer cites `[n]`.

The response carries `documents`, the numbering map (`number`, `document_id`, `store_path`,
`layer`, `pack?`, `source`, `title`, `page_start`, `page_end`, `chunk_ids`). `citations` stays a
list of **chunk** ids — all the retrieved chunks of each cited document, in first-mention document
order — so a caller that only reads `citations` keeps working. `results` is unchanged: every
retrieved chunk, in rank order.

In the **answer text**, a marker is resolved where it can be: when every document the marker names
has an http(s) `source` (a page strata-ingest fetched from the web carries its final URL as the
source), `[n]` becomes the URL in parentheses — `(https://example.org/article)` — and a document
already shown is not repeated, so a later marker for it is removed. The URL always comes from
`documents`, never from the model. A marker naming a document without a URL (an uploaded file) and
every bracket that is not a citation (`[2026]`, `[x]`, `[5]` over four documents) is left exactly
as it was, for a client that renders markers itself. `citations` and `documents` are unaffected:
markers are parsed before the rewrite. `/api/ask/stream` applies the same rewrite to its
`delta` frames — a marker split across deltas is held until it is complete — so a consumer that
renders preview text never shows a marker, and the deltas concatenate to exactly the answer the
`done` frame carries.

A caller may pass `instructions` (at most 16 KiB): the job's persona, prepended to the system
message before strata's fixed citation rules. Omit it and the prompt is exactly the default one.
The default system prompt requires citations on every statement, evidence-grounded abstention
(including when sources only partly answer or discuss related information), synthesis across
documents when no single source holds the complete answer, and checking every part of a
multi-part, counting or comparison question.

A caller may also pass `strategy` (`"single"`, the default, `"scaffold"` or `"multi_hop"`) to make
the answer two-pass. With `"scaffold"`, one planning completion breaks the question into at most three
ordered steps and answers each strictly from the numbered sources (an ungrounded step is left `null`),
and the answer completion then receives those steps as **reasoning notes** — explicitly not sources
and not citable — alongside the same numbered sources; numbering, markers and URL rewriting are
unchanged. `"multi_hop"` runs that same plan and then, for each grounded step, a focused retrieval
over the same leaves (by the step's sub-question); the documents it adds are merged into the answer's
sources, deduped by chunk and capped at 20 documents in all, and the count of added documents is
reported as `scaffold.retrieved` (omitted when 0). The response then carries `scaffold` (`steps`,
the planner's `ms`, and `fallback` when
planning failed and the answer ran single-pass anyway — a planning failure never fails the ask) and
`timings_ms.plan`; both are absent on the single path. The deployment default is
`STRATA_ASK_STRATEGY`, which a request field overrides. The scaffold costs one extra chat
completion per ask; multi-hop adds one retrieval per step. The response also reports the effective
`strategy` (`"single"`, `"scaffold"` or `"multi_hop"`) that actually ran — the requested value or
the server's default — so a caller never has to assume which one the deployment chose.

### Tenant eval questions

`POST /api/eval` with no body, or with only `modes` / `beam` / `min_score` /
`allow_foreign_stores`, is unchanged: it scores the server's question file
(`STRATA_EVAL_QUESTIONS`) and stores nothing. A body must be sent as `application/json` — a
non-empty body without that content type is `415 unsupported_media_type`, never silently replaced
by the defaults. A tenant can also keep its own golden questions
(migration 0012, at most 200 per tenant) and score those:

| Route | Body / answer |
|---|---|
| `GET /api/eval/questions` | `{"items":[Question],"next":null}`, oldest first |
| `POST /api/eval/questions` | `QuestionInput` → 201 `Question` |
| `PATCH /api/eval/questions/{id}` | any `QuestionInput` fields (absent = keep, `null` = clear) → `Question` |
| `DELETE /api/eval/questions/{id}` | 204 |
| `POST /api/eval/questions/import` | CSV (`text/csv`) or `{"questions":[QuestionInput]}` → 201 `{"added","total"}`; all or nothing |
| `POST /api/eval` | `{"source":"tenant"}` (all stored), `{"question_ids":[...]}` or `{"questions":[QuestionInput]}` (inline, not stored), plus `root_id` (alias `store_id`), `modes`, `beam`, `min_score` → 202 `EvalRunSummary` (`status: "running"`) + `Location: /api/eval/runs/{id}` |
| `GET /api/eval/runs?limit=&cursor=` | `{"items":[EvalRunSummary],"next"}`, newest first (limit 20, max 100) |
| `GET /api/eval/runs/{id}` | `EvalRun` with `results` |

`QuestionInput` is `{query, expected_document?, expected_leaf?, expected_document_ids?,
expected_chunk_ids?, expected_text?}`; `Question` adds `id, created_by, created_at, updated_at`
(`created_by` is the request's `X-Actor-Id`). A result is a hit when it matches **any** expectation:
`expected_document` (document title, `source`, or the source's file name), one of
`expected_document_ids` / `expected_chunk_ids`, or `expected_text` contained in the chunk text
(case- and whitespace-insensitive). At least one is required. `expected_leaf` (a leaf id, a name
path `lib/sea`, or a unique leaf name) only feeds `leaf_accuracy`. The CSV header names `query`
and any of the expectation columns (any order, other columns ignored); ids in a cell are
separated by `;`, `|` or spaces.

A tenant run is **asynchronous** (migration 0014): one query per question per mode makes a
200-question hybrid run take minutes, longer than a proxy (Cloudflare: ~100 s) keeps a request
open. `POST /api/eval` checks the request and the questions, stores the run as `running` and
answers 202 at once with its summary and `Location: /api/eval/runs/{id}`; a background task,
independent of the client connection, scores it. Poll `GET /api/eval/runs/{id}` (every ~2 s)
until `status` is no longer `running`:

- `running`: `finished_at`, `took_ms`, `verdict`, `reports` are `null`, `results` is `[]`;
  `progress: {done, total}` counts question × mode outcomes scored (written about once a second).
- `completed`: `verdict`, `reports` and all `results`, stored together when scoring ends;
  `progress.done == progress.total`.
- `failed`: `error` says why (a provider error's message; `internal server error` for an
  internal one, detail in the server log), `finished_at` / `took_ms` set, `verdict` / `reports`
  `null`, `results` `[]`.

One eval per tenant at a time, across replicas and across both kinds (migration `0030`,
`eval_locks`): a tenant run refused by a concurrent one is 409 `eval_running`, and the built-in
eval answers 409 `conflict` as before. The `eval_runs_one_running` partial index covers stored
tenant runs; the built-in eval stores no run, so for it the `eval_locks` row is the lock.

A run's worker beats while it scores: about once a second it stamps the run's `heartbeat_at`
(migration 0015; not part of the API) together with its progress. A `running` run whose heartbeat
is older than `EVAL_STALE_AFTER` (60 s, `src/db/eval.rs`) lost its worker (its process died) and is
marked `failed` with error `interrupted`: swept by every API process at start and every
`EVAL_SWEEP_EVERY` (30 s), and lazily for the tenant on `GET /api/eval/runs`,
`GET /api/eval/runs/{id}` and `POST /api/eval`, so a dead run can neither read `running` nor block
the tenant's next run for longer than the threshold. A run whose worker still beats is never swept,
so a rolling update's new pod leaves the old pod's run alone. A worker whose run was swept stops at
its next beat, and its final write is conditional on `status = 'running'`: the `failed` row stands.
The built-in path (no body / no tenant source) is unchanged: synchronous 200, nothing stored.

`EvalRun` is `{id, source ("tenant"|"inline"), root_id, modes, beam, min_score, status
("running"|"completed"|"failed"), error, progress {done, total}, verdict, started_by, started_at,
finished_at, took_ms, questions, reports}` (`questions` is a snapshot, so editing or deleting a
question never changes an old run; `reports` are the same `ModeReport` rows as the built-in eval:
`recall_at_1/5/10`, `leaf_accuracy`, laya counts), and with `results`
`[{index, question_id, mode, rank, leaf_hit}]` on `GET /api/eval/runs/{id}`.
`EvalRunSummary` (the list item, and the 202 answer) is `EvalRun` without the `questions`
snapshot and `results`, with `question_count` (how many questions the run evaluated) in its place:
`{id, source, root_id, modes, beam, min_score, status, error, progress, verdict, started_by,
started_at, finished_at, took_ms, question_count, reports}`.

Errors: 409 `question_exists` (same query, case-insensitive), 422 `too_many_questions`, 409
`eval_not_ready` (no questions, or a question names a leaf, document or chunk that is not in the
evaluated tree: each is listed), 404 for a `question_ids` entry or `root_id` that is not the
tenant's (all answered by the `POST` itself, before any run is stored), 409 `eval_running` while
another eval of the tenant runs (the built-in eval's own refusal stays 409 `conflict`).

## Development

```bash
cargo build --locked
cargo test --locked          # integration tests start an ephemeral pgvector Postgres
cargo test --doc --locked
cargo fmt --all -- --check
cargo clippy --all-targets --locked -- -D warnings
```

The integration tests use Docker (testcontainers) unless `TEST_DATABASE_URL` points at a
pgvector-enabled database. CI (`.github/workflows/ci-public.yml`) is one call to
`nonagenticai/ci-workflows/.github/workflows/rust-service.yml`, which runs the same checks —
`cargo fmt`, `clippy -D warnings`, nextest plus doctests, `cargo audit` — and the two tree
scanners (secret scan and private-reference scan). The gates are shared on purpose: a fix
lands once, in the archetype, and every public Rust repository gets it.

## Security

Report vulnerabilities privately through the repository's Security tab — see
[`SECURITY.md`](SECURITY.md). Do not open a public issue for a security problem.

## Contributing

Issues and pull requests are welcome. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for this
repository's workflow and the
[organisation-wide rules](https://github.com/nonagenticai/.github/blob/main/CONTRIBUTING.md);
test and lint commands are in **Development** above. Commits carry DCO sign-off.

## Licensing

The code in this repository is Apache-2.0 and needs no licence key to build, test or run.
Licence-token authentication is **optional**: it is off while `STRATA_LICENSE_INTROSPECT_URL`
is unset, and static `STRATA_API_TOKENS` keep working. With the URL set, an unknown bearer is
introspected against the licences service and denied if introspection fails.

The licensing stack is public too — [`licenses`](https://github.com/nonagenticai/licenses) (entitlements, plans and tokens) and [`license-authz`](https://github.com/nonagenticai/license-authz) (the Envoy `ext_authz` enforcement point). Neither is required to run this code.

## License

Apache 2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
