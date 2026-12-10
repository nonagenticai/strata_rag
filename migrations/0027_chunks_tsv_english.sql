-- English-stemmed full-text column + GIN index for the optional third lexical list
-- (`STRATA_LEXICAL_STEM`, default off; see `search::search_groups_ef` and `db::search`).
--
-- `chunks.tsv` (0001) stays the 'simple' config: exact lexemes, URLs/hosts kept whole, matches in
-- any language. This column is the stemmed opinion: `to_tsvector('english', text)` reduces
-- "cranes" to "crane", so a query for either form finds both. It is English-only: non-English
-- text keeps using `tsv`, and the stemmed list is simply fused alongside it, so turning the flag
-- on never removes the unstemmed matches.
--
-- REWRITE COST (a generated column is a table rewrite). `ADD COLUMN ... GENERATED ... STORED` on
-- a populated table rewrites the whole heap and holds ACCESS EXCLUSIVE for the entire rewrite:
-- reads AND writes of `chunks` are blocked while every row's `to_tsvector('english', text)` is
-- computed and stored. On a ~1M-chunk table (a few GB of chunk text) expect the rewrite in the
-- order of tens of seconds to a few minutes on SSD. The index build below is NOT CONCURRENTLY
-- (migrations run in one transaction), so it takes SHARE afterwards: reads continue, writes block,
-- for a similar order. Plan a maintenance window, or ship this migration ahead of enabling the
-- flag: enabling `STRATA_LEXICAL_STEM` later costs no rewrite because the column and index already
-- exist. Forward-only; there is no down migration.
ALTER TABLE chunks
  ADD COLUMN tsv_english tsvector
  GENERATED ALWAYS AS (to_tsvector('english', text)) STORED;

CREATE INDEX chunks_tsv_english_idx ON chunks USING gin (tsv_english);
