-- Change log of `documents` for derived indexes (`crate::lexical_index`). Written by a trigger in
-- the writing transaction, so every path that creates, replaces or deletes a document (API, CLI,
-- cascades from a store) is covered and a rolled-back write leaves no row.
--
-- `xid` orders readers, not `seq`: a sequence value is taken before its transaction commits, so a
-- reader that remembered the highest `seq` would skip a lower one committed later. Every row whose
-- `xid` is below `pg_snapshot_xmin(pg_current_snapshot())` is final, so a reader consumes
-- half-open xid ranges up to that horizon and never misses or repeats one.
CREATE TABLE document_changes (
  seq         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  xid         xid8 NOT NULL DEFAULT pg_current_xact_id(),
  document_id uuid NOT NULL,
  changed_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX document_changes_xid_idx ON document_changes (xid);
CREATE INDEX document_changes_changed_at_idx ON document_changes (changed_at);

CREATE FUNCTION document_changes_log() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  IF TG_OP = 'DELETE' THEN
    INSERT INTO document_changes (document_id) SELECT id FROM old_rows;
  ELSE
    INSERT INTO document_changes (document_id) SELECT id FROM new_rows;
  END IF;
  RETURN NULL;
END;
$$;

-- A trigger with a transition table takes one event and no column list, hence three triggers.
CREATE TRIGGER document_changes_insert AFTER INSERT ON documents
  REFERENCING NEW TABLE AS new_rows
  FOR EACH STATEMENT EXECUTE FUNCTION document_changes_log();
CREATE TRIGGER document_changes_delete AFTER DELETE ON documents
  REFERENCING OLD TABLE AS old_rows
  FOR EACH STATEMENT EXECUTE FUNCTION document_changes_log();

-- Updates that change neither text nor title (a source_run refresh, a title or profile embedding
-- backfill over the whole table) must not cause a reindex.
CREATE FUNCTION document_changes_log_update() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  INSERT INTO document_changes (document_id)
  SELECT n.id FROM new_rows n JOIN old_rows o ON o.id = n.id
  WHERE n.content_hash IS DISTINCT FROM o.content_hash
     OR n.title IS DISTINCT FROM o.title
     OR n.store_id IS DISTINCT FROM o.store_id;
  RETURN NULL;
END;
$$;
CREATE TRIGGER document_changes_update AFTER UPDATE ON documents
  REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows
  FOR EACH STATEMENT EXECUTE FUNCTION document_changes_log_update();
