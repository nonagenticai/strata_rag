-- Searchable summary passages attached to a store node (router or leaf).
--
-- The A0 architecture decision (docs/architecture/tree-store-layout.md) separates the node index
-- from the leaf chunk index: small bounded leaves are searched by exact chunk scans, while a
-- small, globally searchable set of summary passages selects leaves and supplies global/bridge
-- context. A store may own several passages; a single mean/profile vector dilutes a
-- heterogeneous store.
--
-- `ord` is 0-based within (store_id, kind); a replacement writes a new set for the store
-- atomically. Embeddings use the store's resolved embed model, recorded here for diagnostics and
-- model-space checks. `source_digest` is the digest of the child/document state a generated
-- summary came from (NULL for a caller-supplied passage). Tenant/platform ownership is the
-- store's (`stores.tenant`), so every query joins through `stores` and the same authorized
-- store-ID predicate as chunks.
--
-- LOCKING: a new, empty table in its own migration. Forward-only; there is no down migration.
CREATE TABLE IF NOT EXISTS store_summaries (
  id            uuid        PRIMARY KEY,
  store_id      uuid        NOT NULL REFERENCES stores(id) ON DELETE CASCADE,
  kind          text        NOT NULL DEFAULT 'summary'
                            CHECK (kind IN ('summary', 'description', 'concept')),
  ord           integer     NOT NULL CHECK (ord >= 0),
  text          text        NOT NULL CHECK (char_length(text) > 0),
  embedding     vector(1024) NOT NULL,
  embed_model   text        NOT NULL,
  source_digest bytea,
  created_at    timestamptz NOT NULL DEFAULT now(),
  updated_at    timestamptz NOT NULL DEFAULT now(),
  UNIQUE (store_id, kind, ord)
);
CREATE INDEX IF NOT EXISTS store_summaries_store_idx ON store_summaries (store_id);
