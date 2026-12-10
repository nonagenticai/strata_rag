-- `ingest_jobs` carries a second kind of background job: `POST /api/stores/{id}/reembed` runs
-- `Engine::reembed_tree` in the background and answers 202, exactly as the async ingest does.
-- A third job table would duplicate the heartbeat/stale lifecycle (`reembed_copy_jobs` 0016 is a
-- different operation: a copy into another store), so the row gains a `kind` and a free-form
-- `detail` for the outcome (stores, embed model).
ALTER TABLE ingest_jobs ADD COLUMN IF NOT EXISTS kind text NOT NULL DEFAULT 'ingest';
ALTER TABLE ingest_jobs ADD COLUMN IF NOT EXISTS detail jsonb NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE ingest_jobs ADD CONSTRAINT ingest_jobs_kind
  CHECK (kind IN ('ingest', 'reembed'));

-- One running re-embed per store, enforced here and not only by the handler: two concurrent
-- `reembed_tree` runs on the same tree would race the staging rows and the model switch.
CREATE UNIQUE INDEX IF NOT EXISTS ingest_jobs_one_running_reembed
  ON ingest_jobs (store_id) WHERE kind = 'reembed' AND state = 'running';
