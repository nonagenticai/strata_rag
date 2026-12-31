-- The chunk vectors in a table of their own, in half precision, for exact scans.
--
-- `chunks.embedding` is vector(1024), stored out of line: scoring a chunk costs a TOAST lookup, and
-- those lookups take most of the time of an exact scan. Here the vector sits in the row itself
-- (halfvec, STORAGE PLAIN, three rows to a page), so a scan reads the table front to back and
-- nothing else. `chunks.embedding` stays the source of truth; this is a copy that triggers keep.
--
-- The migration runs at start-up, so it must take no time on a large database: it copies nothing.
-- `strata backfill-chunk-vectors` copies the chunks that were there before, and records in
-- `chunk_vectors_complete` that the table can be read. Until then searches read `chunks`.
CREATE TABLE chunk_vectors (
  chunk_id    uuid PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
  document_id uuid NOT NULL,
  store_id    uuid NOT NULL,
  embedding   halfvec(1024) NOT NULL
);
ALTER TABLE chunk_vectors ALTER COLUMN embedding SET STORAGE PLAIN;
CREATE INDEX chunk_vectors_store_idx ON chunk_vectors (store_id);
CREATE INDEX chunk_vectors_document_idx ON chunk_vectors (document_id);

-- One row once every chunk has its vector. The triggers keep it true from then on.
CREATE TABLE chunk_vectors_complete (
  only_row     boolean PRIMARY KEY DEFAULT true CHECK (only_row),
  completed_at timestamptz NOT NULL DEFAULT now()
);

-- Statement-level like the triggers of 0020, so every writer of `chunks` keeps the copy: ingest,
-- re-embedding, raw SQL. Deletes, cascades included, follow the foreign key.
CREATE FUNCTION chunk_vectors_inserted() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  INSERT INTO chunk_vectors (chunk_id, document_id, store_id, embedding)
  SELECT id, document_id, store_id, embedding::halfvec(1024) FROM new_chunks;
  RETURN NULL;
END;
$$;

-- An upsert, because the backfill may not have reached the chunk yet. A chunk never changes
-- document or store (see 0020), so only a changed vector is written.
CREATE FUNCTION chunk_vectors_updated() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  INSERT INTO chunk_vectors (chunk_id, document_id, store_id, embedding)
  SELECT n.id, n.document_id, n.store_id, n.embedding::halfvec(1024)
    FROM new_chunks n JOIN old_chunks o ON o.id = n.id
   WHERE n.embedding IS DISTINCT FROM o.embedding
  ON CONFLICT (chunk_id) DO UPDATE SET embedding = EXCLUDED.embedding;
  RETURN NULL;
END;
$$;

CREATE TRIGGER chunk_vectors_inserted
  AFTER INSERT ON chunks REFERENCING NEW TABLE AS new_chunks
  FOR EACH STATEMENT EXECUTE FUNCTION chunk_vectors_inserted();
CREATE TRIGGER chunk_vectors_updated
  AFTER UPDATE ON chunks REFERENCING OLD TABLE AS old_chunks NEW TABLE AS new_chunks
  FOR EACH STATEMENT EXECUTE FUNCTION chunk_vectors_updated();

-- A database without chunks has nothing to copy. The locks taken above hold off writers until
-- this commits, so no chunk can slip in between.
INSERT INTO chunk_vectors_complete (only_row) SELECT true WHERE NOT EXISTS (SELECT 1 FROM chunks);
