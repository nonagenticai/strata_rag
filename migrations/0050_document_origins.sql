-- Where a document came from in its own system: the thread, channel or folder it belongs to, its
-- author, date and place in the order (`crate::db::documents::Origin`). A question that needs
-- several related documents finds one of them by content and the others through these keys
-- (`crate::db::siblings`).
--
-- A side table, not columns of `documents`: that table has two HNSW indexes and four GIN indexes,
-- and an update of an indexed column re-inserts the row into every one of them. Filling 500k rows
-- there would rebuild the vector graphs in place; here it touches three small btrees.
--
-- Locks: none on an existing table. The table and its indexes are created empty, and replacing a
-- trigger function only writes the catalog. For the same reason `document_id` has no foreign key
-- (adding one locks `documents` against writes and waits for every open write transaction); the
-- delete trigger of 0038 removes the row instead, in the transaction that deletes the document.
CREATE TABLE document_origins (
  document_id     uuid PRIMARY KEY,
  -- Copies of the document's own columns, so an index can hold them. A document never moves to
  -- another store, nor a store to another tenant.
  store_id        uuid NOT NULL,
  tenant          uuid NOT NULL,
  source_id       text,
  kind            text,
  origin_at       timestamptz,
  author          text,
  container_key   text,
  thread_key      text,
  parent_item_key text,
  sequence        bigint,
  -- Read from the document's text by the backfill, not given by the caller: a later ingest may
  -- drop it and a later backfill may correct it.
  inferred        boolean NOT NULL,
  -- The order inside a thread or container: by sequence, else by date, else by id. The filled
  -- columns let a row comparison walk the index from any document in both directions.
  seq_key         bigint NOT NULL
    GENERATED ALWAYS AS (coalesce(sequence, 9223372036854775807)) STORED,
  at_key          timestamptz NOT NULL
    GENERATED ALWAYS AS (coalesce(origin_at, 'infinity'::timestamptz)) STORED,
  -- An item key may be 2000 characters, more than a btree entry holds.
  parent_ref      text
    GENERATED ALWAYS AS (md5(source_id || chr(10) || parent_item_key)) STORED
);
CREATE INDEX document_origins_thread_idx
  ON document_origins (tenant, thread_key, seq_key, at_key, document_id) INCLUDE (store_id)
  WHERE thread_key IS NOT NULL;
CREATE INDEX document_origins_parent_idx
  ON document_origins (tenant, parent_ref, seq_key, at_key, document_id) INCLUDE (store_id)
  WHERE parent_ref IS NOT NULL;
CREATE INDEX document_origins_container_idx
  ON document_origins (tenant, container_key, seq_key, at_key, document_id) INCLUDE (store_id)
  WHERE container_key IS NOT NULL;

CREATE OR REPLACE FUNCTION document_changes_log() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  IF TG_OP = 'DELETE' THEN
    INSERT INTO document_changes (document_id) SELECT id FROM old_rows;
    DELETE FROM document_origins o USING old_rows r WHERE o.document_id = r.id;
  ELSE
    INSERT INTO document_changes (document_id) SELECT id FROM new_rows;
  END IF;
  RETURN NULL;
END;
$$;
