-- One paid eval at a time per tenant, across replicas — for **both** kinds. A tenant eval already
-- stores a `running` row (`eval_runs_one_running`), but the built-in eval (`POST /api/eval` over
-- the server's own questions) stores no run at all, so a row check cannot see it and the per-process
-- eval slot cannot see another replica. This table is the cross-process lock for both.
--
-- A row and not a Postgres advisory lock: the service's connections go through PgBouncer, which
-- runs `pool_mode = transaction`, where a session-level advisory lock is not held for the session
-- a client thinks it has. A row is held by the transaction that writes it, so it needs no session.
--
-- `expires_at` is the crash recovery: a process that dies without releasing leaves a row that the
-- next `try_acquire` takes over (`WHERE expires_at < now()`), and expired rows of other tenants are
-- deleted opportunistically. The TTL is generous (`db::eval::EVAL_LOCK_TTL`, 3 h) because it is
-- only a safety net; a normal run deletes its row when it finishes.
--
-- LOCKING: a new, empty table in its own migration; the CREATE INDEX is on a table with no rows.
-- Forward-only; there is no down migration.
CREATE TABLE IF NOT EXISTS eval_locks (
  tenant      uuid        PRIMARY KEY,
  acquired_at timestamptz NOT NULL DEFAULT now(),
  expires_at  timestamptz NOT NULL,
  CONSTRAINT eval_locks_tenant_not_nil
    CHECK (tenant <> '00000000-0000-0000-0000-000000000000'::uuid)
);
CREATE INDEX IF NOT EXISTS eval_locks_expires_idx ON eval_locks (expires_at);
