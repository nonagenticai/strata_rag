-- What a tree has to know about itself to change its own layout (`crate::layout`).
--
-- `managed`: strata made this store and may rename it, describe it, split it or merge it away. A
-- store a caller created keeps its id, name and description.
-- `described_at`: when a managed store's description was last made; NULL when it needs one.
-- `superseded_by`: set on the root of a tree that a rebuild replaced. Deliveries to it go to the
-- new tree. Deleting the new tree clears it, which puts the old one back in service.
--
-- `stores` holds one row per store, so the constraint check and the backfill below are short. The
-- order matters: no ALTER of `stores` may follow a write to it in one migration (0010).
ALTER TABLE stores
  ADD COLUMN managed       boolean NOT NULL DEFAULT false,
  ADD COLUMN described_at  timestamptz,
  ADD COLUMN superseded_by uuid REFERENCES stores(id) ON DELETE SET NULL;
CREATE INDEX stores_superseded_idx ON stores (superseded_by) WHERE superseded_by IS NOT NULL;

-- The trees built so far, by the names the builder gives. Their descriptions are the builder's.
WITH RECURSIVE built AS (
  SELECT s.id FROM stores s
   WHERE s.parent_id IN (SELECT target_root FROM hierarchy_jobs WHERE state = 'done')
  UNION ALL
  SELECT s.id FROM stores s JOIN built b ON s.parent_id = b.id
)
UPDATE stores s SET managed = true, described_at = s.updated_at
  FROM built b WHERE s.id = b.id AND s.name ~ '^(leaf|router)-[0-9]+$';

UPDATE stores s SET superseded_by = j.target_root
  FROM hierarchy_jobs j
 WHERE j.state = 'done' AND j.source_store = s.id AND s.parent_id IS NULL
   AND s.name LIKE '% (previous ' || replace(j.id::text, '-', '') || '%'
   AND EXISTS (SELECT 1 FROM stores t WHERE t.id = j.target_root);
