-- Async ingest (`POST /api/stores/{id}/documents/async`): the request answers 202 with a job id
-- and the chunk + embed + insert runs in the background, for a document a proxy would cut at its
-- ~100 s idle timeout. Same lifecycle as reembed_copy_jobs (0016): a heartbeat while it runs, and
-- a running row whose process stopped beating reads failed ("interrupted").
CREATE TABLE ingest_jobs (
  id           uuid PRIMARY KEY,
  tenant       uuid NOT NULL,
  store_id     uuid NOT NULL REFERENCES stores(id) ON DELETE CASCADE,
  state        text NOT NULL CHECK (state IN ('running','done','failed')),
  source       text NOT NULL,
  chunks       integer NOT NULL DEFAULT 0,
  error        text,
  started_at   timestamptz NOT NULL DEFAULT now(),
  heartbeat_at timestamptz NOT NULL DEFAULT now(),
  finished_at  timestamptz,
  CONSTRAINT ingest_jobs_tenant_not_nil
    CHECK (tenant <> '00000000-0000-0000-0000-000000000000'::uuid),
  CONSTRAINT ingest_jobs_chunks CHECK (chunks >= 0),
  CONSTRAINT ingest_jobs_state CHECK (
    (state = 'running' AND finished_at IS NULL AND error IS NULL)
    OR (state = 'done' AND finished_at IS NOT NULL AND error IS NULL)
    OR (state = 'failed' AND finished_at IS NOT NULL AND error IS NOT NULL)
  )
);
CREATE INDEX IF NOT EXISTS ingest_jobs_tenant_idx ON ingest_jobs (tenant, id);
