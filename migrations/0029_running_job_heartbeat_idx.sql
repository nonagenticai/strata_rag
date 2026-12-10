-- The stale-job sweep (`Engine::sweep_stale_jobs`: at startup, on every submit, and every
-- JOB_SWEEP_EVERY) reads exactly the `running` rows of both job tables. Those rows are bounded per
-- tenant by `STRATA_TENANT_JOBS`, but the tables also hold every finished job, which nothing
-- deletes: without an index the sweep scans that history every 30 s. These partial indexes make it
-- proportional to the running jobs instead.
--
-- LOCKING: a plain (non-CONCURRENT) CREATE INDEX takes SHARE on the table for the build: reads
-- continue, writes block, for the build only. The partial predicate keeps both indexes tiny, and
-- the estate's job tables hold thousands of rows, so each build is sub-second. Forward-only; there
-- is no down migration.
CREATE INDEX IF NOT EXISTS ingest_jobs_running_heartbeat_idx
  ON ingest_jobs (heartbeat_at) WHERE state = 'running';
CREATE INDEX IF NOT EXISTS reembed_copy_jobs_running_heartbeat_idx
  ON reembed_copy_jobs (heartbeat_at) WHERE state = 'running';
