-- Semantic hierarchy builder (A2): a resumable, deterministic job that clusters a source tree's
-- documents into a new tree of leaves and routers, copies documents/chunks/vectors without
-- re-embedding, generates summaries bottom-up, and atomically swaps the root in its final
-- transaction.
--
-- The job row carries the options, the source digest the plan was built from, the phase
-- checkpoint and the final target root. The `hierarchy_job_*` tables are the job's staged plan
-- and outputs: vectors (document means of the source chunk embeddings), plan nodes, document ->
-- leaf assignments, and generated summaries with their embeddings. They are scratch space for
-- the job; a failed job keeps them so a resume continues from the checkpoint, and a committed
-- finalize transaction removes them. Staging writes are outside the live `stores`/`documents`/
-- `chunks` tables, so a build is invisible and changes nothing in the source tree until the
-- final swap transaction.
--
-- LOCKING: new tables in their own migration. Forward-only; there is no down migration. No
-- `stores` rows are written here, so the 0010 generation-trigger trap does not apply.
CREATE TABLE hierarchy_jobs (
  id              uuid        PRIMARY KEY,
  tenant          uuid        NOT NULL,
  source_store    uuid        NOT NULL,
  source_name     text        NOT NULL,
  state           text        NOT NULL CHECK (state IN ('running', 'done', 'failed')),
  phase           text        NOT NULL DEFAULT 'vectorize'
                              CHECK (phase IN ('vectorize', 'cluster', 'summaries', 'finalize', 'done')),
  leaf_ids        uuid[]      NOT NULL CHECK (cardinality(leaf_ids) > 0),
  leaf_max_tokens bigint      NOT NULL CHECK (leaf_max_tokens >= 1),
  leaf_max_chunks bigint      NOT NULL CHECK (leaf_max_chunks >= 1),
  router_fanout   integer     NOT NULL CHECK (router_fanout >= 2),
  seed            bigint      NOT NULL,
  delete_source   boolean     NOT NULL DEFAULT false,
  embed_model     text        NOT NULL,
  source_digest   bytea       NOT NULL,
  target_root     uuid,
  documents_total integer     NOT NULL DEFAULT 0 CHECK (documents_total >= 0),
  documents_done  integer     NOT NULL DEFAULT 0 CHECK (documents_done >= 0),
  nodes_total     integer     NOT NULL DEFAULT 0 CHECK (nodes_total >= 0),
  nodes_done      integer     NOT NULL DEFAULT 0 CHECK (nodes_done >= 0),
  error           text,
  started_at      timestamptz NOT NULL DEFAULT now(),
  heartbeat_at    timestamptz NOT NULL DEFAULT now(),
  finished_at     timestamptz,
  CONSTRAINT hierarchy_jobs_tenant_not_nil
    CHECK (tenant <> '00000000-0000-0000-0000-000000000000'::uuid),
  CONSTRAINT hierarchy_jobs_state CHECK (
    (state = 'running' AND finished_at IS NULL AND error IS NULL)
    OR (state = 'done' AND finished_at IS NOT NULL AND error IS NULL)
    OR (state = 'failed' AND finished_at IS NOT NULL AND error IS NOT NULL)
  ),
  CONSTRAINT hierarchy_jobs_phase_state CHECK (
    state <> 'done' OR phase = 'done'
  )
);
CREATE INDEX hierarchy_jobs_tenant_idx ON hierarchy_jobs (tenant, id);
-- One running build per source store, enforced here and not only by the handler.
CREATE UNIQUE INDEX hierarchy_jobs_one_running_source
  ON hierarchy_jobs (source_store) WHERE state = 'running';
CREATE INDEX hierarchy_jobs_heartbeat_idx ON hierarchy_jobs (heartbeat_at);

-- Document vectors of the planned source snapshot: the normalised mean of each document's
-- existing chunk embeddings (no model calls), with the document's budget inputs and content hash.
CREATE TABLE hierarchy_job_vectors (
  job_id           uuid        NOT NULL REFERENCES hierarchy_jobs(id) ON DELETE CASCADE,
  document_id      uuid        NOT NULL,
  title            text        NOT NULL DEFAULT '',
  token_count      integer     NOT NULL CHECK (token_count >= 0),
  chunk_count      integer     NOT NULL CHECK (chunk_count >= 0),
  content_hash_hex text        NOT NULL,
  embedding        vector(1024) NOT NULL,
  PRIMARY KEY (job_id, document_id)
);

-- Planned target tree nodes (parent-first `ord`), their deterministic names/descriptions,
-- content centroids, budget totals and per-node source digests. `desc_vec` is filled in the
-- summaries phase before the final transaction.
CREATE TABLE hierarchy_job_nodes (
  job_id        uuid        NOT NULL REFERENCES hierarchy_jobs(id) ON DELETE CASCADE,
  node_key      text        NOT NULL,
  parent_key    text,
  kind          text        NOT NULL CHECK (kind IN ('router', 'leaf')),
  name          text        NOT NULL,
  description   text        NOT NULL,
  ord           integer     NOT NULL CHECK (ord >= 0),
  token_count   bigint      NOT NULL DEFAULT 0 CHECK (token_count >= 0),
  chunk_count   bigint      NOT NULL DEFAULT 0 CHECK (chunk_count >= 0),
  centroid      vector(1024) NOT NULL,
  desc_vec      vector(1024),
  source_digest bytea       NOT NULL,
  PRIMARY KEY (job_id, node_key)
);
CREATE INDEX hierarchy_job_nodes_ord_idx ON hierarchy_job_nodes (job_id, ord);

-- Document -> planned leaf assignment.
CREATE TABLE hierarchy_job_docs (
  job_id      uuid NOT NULL REFERENCES hierarchy_jobs(id) ON DELETE CASCADE,
  document_id uuid NOT NULL,
  leaf_key    text NOT NULL,
  PRIMARY KEY (job_id, document_id)
);
CREATE INDEX hierarchy_job_docs_leaf_idx ON hierarchy_job_docs (job_id, leaf_key, document_id);

-- Generated summary passages (text + embedding) per planned node, written before the final
-- transaction so the new tree and its summaries appear atomically.
CREATE TABLE hierarchy_job_summaries (
  job_id      uuid        NOT NULL REFERENCES hierarchy_jobs(id) ON DELETE CASCADE,
  node_key    text        NOT NULL,
  ord         integer     NOT NULL CHECK (ord >= 0),
  text        text        NOT NULL CHECK (char_length(text) > 0),
  embedding   vector(1024) NOT NULL,
  embed_model text        NOT NULL,
  PRIMARY KEY (job_id, node_key, ord)
);
