-- The entity graph follows the documents. A document's rows in `document_entities` and
-- `entity_relations` are what `crate::graph` extracted from its text, title and source label, so
-- they are wrong from the moment one of those changes. The trigger below removes them in the
-- transaction that changes the document: a query never follows a link of the old text, and the
-- document has no links until the next graph job.
--
-- A row here says that a document's links are those of its current text. A graph job extracts the
-- documents that have none, and those whose row names other extraction rules
-- (`crate::graph::EXTRACTOR`). It is empty at first: links from before this migration may be
-- stale, and the first job over a store replaces them all.
--
-- Keyed by document only. A document that moves to another store of its tenant keeps its id, its
-- links and its row.
--
-- Locks: the foreign key and the trigger take a SHARE ROW EXCLUSIVE lock on `documents`, held until
-- this file commits; no table is read or rewritten under it. The lock waits for open write
-- transactions, and every later write would wait behind it, so it gives up after 3 s and
-- `db::connect` runs the file again (as 0061).
SET LOCAL lock_timeout = '3s';

CREATE TABLE graph_documents (
  document_id uuid PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
  extractor   integer NOT NULL
);

-- A function and trigger of their own, not a part of `document_changes_log_update` (0051): that
-- one also logs a move to another store, which must keep the links.
CREATE FUNCTION graph_forget_changed() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
  changed uuid[];
BEGIN
  SELECT array_agg(n.id) INTO changed
    FROM new_rows n JOIN old_rows o ON o.id = n.id
   WHERE n.content_hash IS DISTINCT FROM o.content_hash
      OR n.title IS DISTINCT FROM o.title
      OR n.source IS DISTINCT FROM o.source;
  -- a vector backfill updates every document and changes none of these
  IF changed IS NOT NULL THEN
    DELETE FROM entity_relations WHERE document_id = ANY(changed);
    DELETE FROM document_entities WHERE document_id = ANY(changed);
    DELETE FROM graph_documents WHERE document_id = ANY(changed);
  END IF;
  RETURN NULL;
END;
$$;
CREATE TRIGGER graph_forget_changed AFTER UPDATE ON documents
  REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows
  FOR EACH STATEMENT EXECUTE FUNCTION graph_forget_changed();
