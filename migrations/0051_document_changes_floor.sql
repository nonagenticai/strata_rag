-- The change log of 0038 was trimmed by age, and only by a process with a BM25 index: without one
-- it grew for ever. It is now trimmed by size (`crate::lexical_index::trim_changes`), and `xid`
-- says from where it is complete: every change with an `xid` at or above it is still in the log. A
-- reader whose position is below it has missed changes and rebuilds.
--
-- It starts at this transaction's horizon, because an earlier trim may have removed anything below.
--
-- Locks: none on an existing table; the function is replaced in the catalog.
CREATE TABLE document_changes_floor (
  only_row boolean PRIMARY KEY DEFAULT true CHECK (only_row),
  xid      xid8 NOT NULL
);
INSERT INTO document_changes_floor (xid) VALUES (pg_snapshot_xmin(pg_current_snapshot()));

-- The BM25 index holds the source label with the title, so a new label is a change too.
CREATE OR REPLACE FUNCTION document_changes_log_update() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  INSERT INTO document_changes (document_id)
  SELECT n.id FROM new_rows n JOIN old_rows o ON o.id = n.id
  WHERE n.content_hash IS DISTINCT FROM o.content_hash
     OR n.title IS DISTINCT FROM o.title
     OR n.source IS DISTINCT FROM o.source
     OR n.store_id IS DISTINCT FROM o.store_id;
  RETURN NULL;
END;
$$;
