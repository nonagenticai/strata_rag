-- A metadata filter (`documents.metadata @> $1`) on a chunk search. Without this index the
-- containment test is evaluated per joined document row inside the HNSW scan; `jsonb_path_ops`
-- indexes exactly the `@>` operator the filtered statements use, so the planner can resolve the
-- matching document ids first.
CREATE INDEX IF NOT EXISTS documents_metadata_gin ON documents USING gin (metadata jsonb_path_ops);
