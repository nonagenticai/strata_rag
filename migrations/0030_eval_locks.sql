-- One eval at a time per tenant, across replicas and across **both** kinds. A tenant eval already
-- stores a `running` row (`eval_runs_one_running`), but the built-in eval (`POST /api/eval` over
-- the server's own questions) stores no run at all, so a row check cannot see it and the
-- per-process eval slot cannot see another replica. This table is the cross-process lock for both.
--
-- A row and not a Postgres advisory lock: the service's connections go through PgBouncer, which
-- runs `pool_mode = transaction`, where a session-level advisory lock is not held for the session a
-- client thinks it has. A row is a committed marker, which is exactly what the other replicas read.
--
-- Liveness is a heartbeat, as for the background jobs: the holder stamps `heartbeat_at` every
-- `db::eval::EVAL_LOCK_BEAT`; a row whose stamp is older than `EVAL_LOCK_STALE_AFTER` is reclaimed
-- by the next `try_acquire` (its process died without releasing). Recovery is therefore ~90 s, the
-- same order as the run sweep, and never a fixed lockout.
--
-- `id` is the acquisition's generation: release deletes `WHERE tenant AND id`, so a holder that
-- was preempted (its heartbeat lapsed, another replica took the row) cannot delete its successor's.
--
-- LOCKING: a new, empty table in its own migration. Forward-only; there is no down migration.
CREATE TABLE IF NOT EXISTS eval_locks (
  tenant       uuid        PRIMARY KEY,
  id           uuid        NOT NULL,
  acquired_at  timestamptz NOT NULL DEFAULT now(),
  heartbeat_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT eval_locks_tenant_not_nil
    CHECK (tenant <> '00000000-0000-0000-0000-000000000000'::uuid)
);
CREATE INDEX IF NOT EXISTS eval_locks_heartbeat_idx ON eval_locks (heartbeat_at);
