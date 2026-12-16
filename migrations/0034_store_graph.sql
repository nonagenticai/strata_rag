-- Knowledge-graph layer: tenant-scoped entities extracted deterministically from documents and
-- their chunks, document -> entity links with weights, and the resumable graph build job.
--
-- `entities` is unique per (tenant, norm) so extraction in different stores of one tenant shares
-- the same entity row (and its document frequency). `document_entities` links documents to the
-- entities found in them. `graph_jobs` checkpoints the background job (`last_document_id`),
-- carries its phase (`extract` -> `analyze` -> `done`) and at most one queued/running job per
-- store via a partial unique index.
--
-- LOCKING: new tables in their own migration. Forward-only; there is no down migration. No
-- `stores` rows are written here, so the 0010 generation-trigger trap does not apply.
CREATE TABLE entities (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant uuid NOT NULL,
    norm text NOT NULL,
    name text NOT NULL,
    kind text NOT NULL DEFAULT 'term',
    doc_freq bigint NOT NULL DEFAULT 0,
    idf real NOT NULL DEFAULT 0,
    community_id bigint,
    degree integer,
    pagerank real,
    UNIQUE (tenant, norm)
);
CREATE INDEX entities_tenant_df_idx ON entities (tenant, doc_freq);
CREATE TABLE document_entities (
    document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    entity_id uuid NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    weight real NOT NULL DEFAULT 1.0,
    PRIMARY KEY (document_id, entity_id)
);
CREATE INDEX document_entities_entity_idx ON document_entities (entity_id);
CREATE TABLE graph_jobs (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant uuid NOT NULL,
    store_id uuid NOT NULL,
    state text NOT NULL DEFAULT 'queued',
    phase text NOT NULL DEFAULT 'extract',
    documents_total bigint NOT NULL DEFAULT 0,
    documents_done bigint NOT NULL DEFAULT 0,
    last_document_id uuid,
    entities_total bigint NOT NULL DEFAULT 0,
    edges_total bigint NOT NULL DEFAULT 0,
    communities_total bigint NOT NULL DEFAULT 0,
    error text,
    heartbeat_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CHECK (state IN ('queued','running','done','failed','interrupted'))
);
CREATE UNIQUE INDEX graph_jobs_one_running_per_store ON graph_jobs (store_id) WHERE state IN ('queued','running');
