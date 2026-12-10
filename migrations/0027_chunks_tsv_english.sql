-- English-stemmed full-text column for the optional third lexical list
-- (`STRATA_LEXICAL_STEM`, default off; see `search::search_groups_ef` and `db::search`).
--
-- `chunks.tsv` (0001) stays the 'simple' config: exact lexemes, URLs/hosts kept whole, matches in
-- any language. This column is the stemmed opinion: `to_tsvector('english', text)` reduces
-- "cranes" to "crane", so a query for either form finds both. It is English-only: non-English
-- text keeps using `tsv`, and the stemmed list is simply fused alongside it, so turning the flag
-- on never removes the unstemmed matches. Irregular plurals that Snowball does not conflate
-- (e.g. wolf/wolves) are NOT matched — a measured limitation, not a bug.
--
-- WHY: on the live corpus (1,949 chunks) the english list lifts five sample queries from 773 to
-- 1,057 chunk-hits (+284, +37%): answer 73->187, deadline 23->39, organisation 351->379,
-- password 137->168, request 189->284. Still opt-in: keep `STRATA_LEXICAL_STEM` off by default.
--
-- LOCKING — this file is the REWRITE ONLY (`ADD COLUMN ... GENERATED ... STORED` on a populated
-- table rewrites the whole heap) and holds ACCESS EXCLUSIVE for the entire rewrite, so **reads
-- AND writes of `chunks` block** while every row's `to_tsvector('english', text)` is computed and
-- stored. Measured on scratch data: ~0.16 s ALTER per 1000 rows, i.e. sub-second at the current
-- 1,949 chunks; at 200k rows ~26-32 s (heap 191 MB -> 488 MB). At ~1M chunks expect minutes.
-- The GIN index is built in a SEPARATE migration, 0028, so its SHARE lock (reads continue,
-- writes block) is a different transaction and is NOT held behind this rewrite. See 0028.
-- Plan a maintenance window for this file, or ship it ahead of enabling the flag: enabling
-- `STRATA_LEXICAL_STEM` later costs no rewrite because the column already exists.
-- Forward-only; there is no down migration.
ALTER TABLE chunks
  ADD COLUMN tsv_english tsvector
  GENERATED ALWAYS AS (to_tsvector('english', text)) STORED;
