-- `strata reembed` stages the title and profile vectors of a document too, and has to know at the
-- final write whether the document is still the one they were made from.
--
--   text       the profile text the vector was made from; the final write stores both
--   made_from  the document's text, title and source label as one digest
--              (`crate::db::documents::made_from!`)
--
-- A document without a title, or a profile, has a row without a vector.
--
-- Locks: scratch rows only; both changes write the catalog and read no table that holds data. They
-- wait for a re-embed whose final transaction is open.
ALTER TABLE reembed_staging
  ALTER COLUMN embedding DROP NOT NULL,
  ADD COLUMN text text,
  ADD COLUMN made_from text;
