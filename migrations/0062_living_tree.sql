-- What a tree has to know about itself to change its own layout (`crate::layout`).
--
-- `managed`: strata made this store and may rename it, describe it, split it or merge it away. A
-- store a caller created keeps its id, name and description.
-- `described_at`: when a managed store's description was last made; NULL when it needs one.
-- `superseded_by`: set on the root of a tree that a rebuild replaced. Deliveries to it go to the
-- new tree. Deleting the new tree clears it, which puts the old one back in service.
--
-- `last_move`: `store_generations.moves` when documents last left or entered this store. A search
-- that read the tree at an earlier count and searched this store may have missed them.
-- `filled_from`, `moved_xid`, `moved_at`: the stores its documents came from, and the last
-- transaction that brought some. A BM25 index that has not applied that transaction yet has them
-- under the old store.
--
-- `stores` holds one row per store, so the constraint check and the backfill below are short. The
-- order matters: no ALTER of `stores` may follow a write to it in one migration (0010).
SET LOCAL lock_timeout = '3s'; -- as in 0061
ALTER TABLE stores
  ADD COLUMN managed       boolean NOT NULL DEFAULT false,
  ADD COLUMN described_at  timestamptz,
  ADD COLUMN superseded_by uuid REFERENCES stores(id) ON DELETE SET NULL,
  ADD COLUMN last_move     bigint NOT NULL DEFAULT 0,
  ADD COLUMN filled_from   uuid[] NOT NULL DEFAULT '{}',
  ADD COLUMN moved_xid     xid8,
  ADD COLUMN moved_at      timestamptz;
CREATE INDEX stores_superseded_idx ON stores (superseded_by) WHERE superseded_by IS NOT NULL;

-- The trees built so far. The builder inserts a tree in one transaction, so its stores have the
-- root's `created_at` to the microsecond; a store that a caller added later, whatever its name, has
-- not and stays the caller's. Their descriptions are the builder's.
WITH RECURSIVE built AS (
  SELECT s.id, s.created_at FROM stores s
   WHERE s.id IN (SELECT target_root FROM hierarchy_jobs WHERE state = 'done')
  UNION ALL
  SELECT s.id, s.created_at FROM stores s
    JOIN built b ON s.parent_id = b.id AND s.created_at = b.created_at
)
UPDATE stores s SET managed = true, described_at = s.updated_at
  FROM built b WHERE s.id = b.id AND s.name ~ '^(leaf|router)-[0-9]+$';

UPDATE stores s SET superseded_by = j.target_root
  FROM hierarchy_jobs j
 WHERE j.state = 'done' AND j.source_store = s.id AND s.parent_id IS NULL
   AND s.name LIKE '% (previous ' || replace(j.id::text, '-', '') || '%'
   AND EXISTS (SELECT 1 FROM stores t WHERE t.id = j.target_root);
