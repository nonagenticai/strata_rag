-- A document may move to another leaf, with its id, chunks and vectors. Until now it could not
-- (0001), so a full leaf stayed full and a tree kept the layout it was built with. `crate::layout`
-- splits and merges leaves with it.
--
-- Moving is one UPDATE of `documents.store_id`; the triggers below carry everything that holds a
-- copy of the store along, in the same statement: `chunks`, `chunk_vectors`, `document_origins`
-- and the running sums of both leaves (0020). The change log of 0038 already records it, so the
-- BM25 indexes follow.
--
-- Locks: replacing a function only writes the catalog. No existing row is rewritten. The ALTER at the
-- end gives up after 3 s rather than block every reader behind a long transaction; `db::connect`
-- then runs the migration again.
SET LOCAL lock_timeout = '3s';

-- A move stays inside one owner and one vector space: a chunk keeps its vector.
CREATE OR REPLACE FUNCTION documents_store_must_be_leaf() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
  target stores;
  origin stores;
BEGIN
  SELECT * INTO target FROM stores WHERE id = NEW.store_id;
  IF target.kind IS NOT NULL AND target.kind <> 'leaf' THEN
    RAISE EXCEPTION 'store % is a %; documents must be in a leaf', NEW.store_id, target.kind;
  END IF;
  IF TG_OP = 'UPDATE' AND NEW.store_id IS DISTINCT FROM OLD.store_id THEN
    SELECT * INTO origin FROM stores WHERE id = OLD.store_id;
    IF target.tenant IS DISTINCT FROM origin.tenant
       OR target.embed_model IS DISTINCT FROM origin.embed_model THEN
      RAISE EXCEPTION 'document % cannot move from store % to %: another tenant or embedding model',
        OLD.id, OLD.store_id, NEW.store_id;
    END IF;
  END IF;
  RETURN NEW;
END;
$$;

CREATE OR REPLACE FUNCTION documents_content_updated() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  UPDATE stores s
     SET content_tokens = s.content_tokens + d.t
    FROM (SELECT x.store_id, sum(x.tokens)::bigint AS t
            FROM new_documents n JOIN old_documents o ON o.id = n.id
           CROSS JOIN LATERAL (VALUES (n.store_id, n.token_count::bigint),
                                      (o.store_id, -o.token_count::bigint)) AS x(store_id, tokens)
           WHERE n.token_count <> o.token_count OR n.store_id <> o.store_id
           GROUP BY x.store_id) d
   WHERE s.id = d.store_id;
  IF EXISTS (SELECT 1 FROM new_documents n JOIN old_documents o ON o.id = n.id
              WHERE n.store_id <> o.store_id) THEN
    UPDATE chunks c SET store_id = n.store_id
      FROM new_documents n WHERE c.document_id = n.id AND c.store_id <> n.store_id;
    UPDATE document_origins r SET store_id = n.store_id
      FROM new_documents n WHERE r.document_id = n.id AND r.store_id <> n.store_id;
  END IF;
  RETURN NULL;
END;
$$;

CREATE OR REPLACE FUNCTION chunks_content_updated() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  UPDATE stores s
     SET content_sum = strata_float8_axpy(
                         strata_float8_axpy(s.content_sum, d.added::real[], 1),
                         d.removed::real[], -1)
    FROM (SELECT n.store_id, sum(n.embedding) AS added, sum(o.embedding) AS removed
            FROM new_chunks n JOIN old_chunks o ON o.id = n.id
           WHERE n.store_id = o.store_id AND n.embedding IS DISTINCT FROM o.embedding
           GROUP BY n.store_id) d
   WHERE s.id = d.store_id;
  IF EXISTS (SELECT 1 FROM new_chunks n JOIN old_chunks o ON o.id = n.id
              WHERE n.store_id <> o.store_id) THEN
    UPDATE stores s
       SET content_sum    = CASE WHEN s.content_chunks - d.n <= 0 THEN NULL
                                 ELSE strata_float8_axpy(s.content_sum, d.total::real[], -1) END,
           content_chunks = greatest(s.content_chunks - d.n, 0)
      FROM (SELECT o.store_id, sum(o.embedding) AS total, count(*) AS n
              FROM new_chunks n JOIN old_chunks o ON o.id = n.id
             WHERE n.store_id <> o.store_id GROUP BY o.store_id) d
     WHERE s.id = d.store_id;
    UPDATE stores s
       SET content_sum    = strata_float8_axpy(s.content_sum, d.total::real[], 1),
           content_chunks = s.content_chunks + d.n
      FROM (SELECT n.store_id, sum(n.embedding) AS total, count(*) AS n
              FROM new_chunks n JOIN old_chunks o ON o.id = n.id
             WHERE n.store_id <> o.store_id GROUP BY n.store_id) d
     WHERE s.id = d.store_id;
  END IF;
  RETURN NULL;
END;
$$;

CREATE OR REPLACE FUNCTION chunk_vectors_updated() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  INSERT INTO chunk_vectors (chunk_id, document_id, store_id, embedding)
  SELECT n.id, n.document_id, n.store_id, n.embedding::halfvec(1024)
    FROM new_chunks n JOIN old_chunks o ON o.id = n.id
   WHERE n.store_id <> o.store_id OR n.embedding IS DISTINCT FROM o.embedding
  ON CONFLICT (chunk_id) DO UPDATE
     SET store_id = EXCLUDED.store_id, embedding = EXCLUDED.embedding;
  RETURN NULL;
END;
$$;

-- A leaf whose documents have moved out may become the router above them: its id then still names
-- everything it held. A router never becomes a leaf.
CREATE OR REPLACE FUNCTION stores_kind_immutable() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  IF NEW.kind <> OLD.kind
     AND (NEW.kind = 'leaf' OR EXISTS (SELECT 1 FROM documents WHERE store_id = OLD.id)) THEN
    RAISE EXCEPTION 'store % kind is immutable (% -> %)', OLD.id, OLD.kind, NEW.kind;
  END IF;
  RETURN NEW;
END;
$$;

-- Counts the commits that moved documents. A search chooses its leaves first and reads them in
-- several statements: when this moved in between, it looked in the wrong leaves.
ALTER TABLE store_generations ADD COLUMN moves bigint NOT NULL DEFAULT 0;
