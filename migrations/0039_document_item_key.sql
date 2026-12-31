-- The identity of a document at its origin: (source_id, item_key) names one page, record or file of
-- a source, whatever its text says today. A re-delivery with the same key replaces that document in
-- place; without a key a document keeps its old identity, its text.
--
-- Two items of a source may carry the same text (a mirrored page, two empty records). Each is its
-- own document, so that changing or deleting one leaves the other: the one-text-per-leaf rule now
-- holds only for documents without a key.
ALTER TABLE documents
  ADD COLUMN item_key text,
  ADD CONSTRAINT documents_item_key_needs_source CHECK (item_key IS NULL OR source_id IS NOT NULL),
  DROP CONSTRAINT documents_store_id_content_hash_key;

CREATE UNIQUE INDEX documents_unkeyed_text_idx ON documents (store_id, content_hash)
  WHERE item_key IS NULL;
CREATE INDEX documents_text_idx ON documents (store_id, content_hash);
CREATE UNIQUE INDEX documents_item_idx ON documents (store_id, source_id, item_key)
  WHERE item_key IS NOT NULL;
