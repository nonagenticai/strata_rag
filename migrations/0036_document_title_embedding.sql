-- Document-level title + source embedding: the same embed provider that embeds chunks also embeds
-- `(title || ' ' || source)` once per document, so a document whose title is a strong match is found
-- even when its chunk embeddings dilute the signal. NULL until written by ingest, reembed or the
-- `backfill-titles` command; pgvector's HNSW index skips NULL rows, so documents without a title
-- vector take no part in the ANN scan.
--
-- Plain (not partial) index, like 0009's `chunks_embedding_hnsw`: not CONCURRENTLY because
-- migrations run in a transaction, and the column is vector(1024), within HNSW's 2000-dim limit.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS title_embedding vector(1024);
CREATE INDEX IF NOT EXISTS documents_title_embedding_hnsw ON documents USING hnsw (title_embedding vector_cosine_ops);
