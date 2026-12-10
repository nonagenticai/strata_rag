-- Drop the per-statement dense running sum of a leaf's chunk vectors (introduced by 0020).
--
-- `stores.content_sum float8[]` (1024 dims = 8 KB) was rewritten wholesale by
-- strata_float8_axpy on every chunks INSERT / DELETE / UPDATE statement: an 8 KB TOAST
-- rewrite (plus WAL) per statement per leaf, whether the statement touched one chunk or a
-- thousand. The sum is derived data, and `recompute_node` runs once per ingest anyway, so
-- it now computes the leaf mean directly from the chunks (`avg(embedding)`: pgvector's
-- float8 accumulator, the same value the running sum held). That removes the dense write
-- and the three chunk-vector trigger functions entirely.
--
-- The cheap counts stay. `content_chunks` is read at query time by
-- `db::search::leaf_set_chunks` to choose the exact dense path, so it must stay exact
-- without a scan; the same statement-level transition-table triggers now do a bigint
-- increment instead of the axpy. `content_tokens` (documents triggers, untouched) feeds
-- `recompute_node`.
--
-- Forward-only and safe on a live table: the triggers and functions are dropped before the
-- column they reference. DROP COLUMN is a catalog-only change (no table rewrite) under a
-- brief ACCESS EXCLUSIVE lock on `stores`; the dropped values' TOAST space is reclaimed by
-- autovacuum. This migration writes no `stores` row, so the 0010 deferred generation
-- trigger cannot block the ALTER.

DROP TRIGGER IF EXISTS chunks_content_inserted ON chunks;
DROP TRIGGER IF EXISTS chunks_content_deleted ON chunks;
DROP TRIGGER IF EXISTS chunks_content_updated ON chunks;

DROP FUNCTION IF EXISTS chunks_content_inserted();
DROP FUNCTION IF EXISTS chunks_content_deleted();
DROP FUNCTION IF EXISTS chunks_content_updated();
DROP FUNCTION IF EXISTS strata_float8_axpy(float8[], real[], float8);

ALTER TABLE stores DROP COLUMN IF EXISTS content_sum;

-- content_chunks, kept exactly as before but as a scalar increment. A chunk never changes
-- store (0001 pins it to its document's store; documents never move), so an UPDATE cannot
-- change the count and has no trigger.
CREATE OR REPLACE FUNCTION chunks_count_inserted() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  UPDATE stores s
     SET content_chunks = s.content_chunks + d.n
    FROM (SELECT store_id, count(*) AS n FROM new_chunks GROUP BY store_id) d
   WHERE s.id = d.store_id;
  RETURN NULL;
END;
$$;

CREATE OR REPLACE FUNCTION chunks_count_deleted() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  -- a store deleted in this transaction (the cascade of a store delete) matches no row here
  UPDATE stores s
     SET content_chunks = greatest(s.content_chunks - d.n, 0)
    FROM (SELECT store_id, count(*) AS n FROM old_chunks GROUP BY store_id) d
   WHERE s.id = d.store_id;
  RETURN NULL;
END;
$$;

DROP TRIGGER IF EXISTS chunks_count_inserted ON chunks;
CREATE TRIGGER chunks_count_inserted
  AFTER INSERT ON chunks REFERENCING NEW TABLE AS new_chunks
  FOR EACH STATEMENT EXECUTE FUNCTION chunks_count_inserted();
DROP TRIGGER IF EXISTS chunks_count_deleted ON chunks;
CREATE TRIGGER chunks_count_deleted
  AFTER DELETE ON chunks REFERENCING OLD TABLE AS old_chunks
  FOR EACH STATEMENT EXECUTE FUNCTION chunks_count_deleted();
