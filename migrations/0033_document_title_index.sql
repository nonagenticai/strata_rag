-- Expression GIN index over a document's title and source label. Enterprise documents (tickets,
-- PRs, emails, pages) carry a short descriptive title; a flat corpus search can match titles
-- without re-embedding chunks. Matches the expression used by the title lexical search.
CREATE INDEX IF NOT EXISTS documents_title_tsv_idx ON documents
    USING gin (to_tsvector('simple', coalesce(title, '') || ' ' || source));
