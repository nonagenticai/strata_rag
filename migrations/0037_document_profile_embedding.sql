-- Document-level profile embedding: title + source + leading content, embedded once per document
-- by `strata backfill-profiles` (and available to the query-time dense list alongside the title
-- vector). halfvec halves the ANN memory over 511k+ documents; NULL rows are skipped by HNSW.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS profile_text text;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS profile_embedding halfvec(1024);
SET LOCAL max_parallel_maintenance_workers = 0;
SET LOCAL maintenance_work_mem = '256MB';
CREATE INDEX IF NOT EXISTS documents_profile_embedding_hnsw
    ON documents USING hnsw (profile_embedding halfvec_cosine_ops);
