//! Stage 2: asks every signal at once, over everything the caller may read.
//!
//! No search waits for another and none is narrowed by a chosen leaf. The nearest leaves are only
//! one more signal. A search that fails is an entry that names the loss, so the others still answer.

use std::collections::HashSet;

use futures_util::future::join_all;
use sqlx::PgPool;
use sqlx::types::Json;
use uuid::Uuid;

use super::passages::{self, Selection, Shape};
use super::{Candidate, Degraded, DocumentHit, RankedList, Signal, Stage};
use crate::db::search::{ChunkFilter, Owners};
use crate::db::siblings::{Sibling, siblings};
use crate::engine::Engine;
use crate::error::{Result, StrataError};
use crate::inference::InferenceHandle;
use crate::lexical_index::LexicalIndexes;
use crate::search::DenseGroup;
use crate::tenant::Tenant;

/// The leaves the leaf signal looks into.
const NEAR_LEAVES: usize = 8;
/// Documents the leaf signal takes from them.
const LEAF_DEPTH: usize = 200;
/// The BM25 index does not know the request's filter, so a filtered search reads this much deeper.
const FILTERED_DEPTH: usize = 10;

/// One started search: its list, or what was lost.
pub type Search = std::result::Result<RankedList, Degraded>;

/// The leaves in scope that share an embedding model and an owner, and the providers for them.
pub struct Group {
    pub model: String,
    /// The caller, or the platform owner for its packs.
    pub owner: Tenant,
    pub inf: InferenceHandle,
    pub leaves: Vec<Uuid>,
}

/// Everything one question may read.
pub struct Reader<'a> {
    pub engine: &'a Engine,
    pub caller: Tenant,
    pub owners: Owners,
    /// Every readable leaf, once. No group is empty.
    pub groups: Vec<Group>,
    pub filter: ChunkFilter,
    /// Platform documents that the caller's own knowledge replaces. No search returns them.
    pub replaced: HashSet<Uuid>,
}

/// Per group of the reader the vectors of the searched texts, in the order of the texts. None for a
/// group whose provider failed.
pub type Vectors = Vec<Vec<Vec<f32>>>;

pub struct Searched {
    pub searches: Vec<Search>,
    pub vectors: Vectors,
}

impl Reader<'_> {
    pub fn pool(&self) -> &PgPool {
        &self.engine.pool
    }

    /// Searches for each of `texts` with every signal, to `depth` documents a list. The lists carry
    /// the variants `first`, `first + 1`, ... The leaf signal serves only variant 0, the question.
    pub async fn search(&self, texts: &[String], first: usize, depth: usize) -> Searched {
        if texts.is_empty() {
            return Searched {
                searches: Vec::new(),
                vectors: vec![Vec::new(); self.groups.len()],
            };
        }
        let (mut searches, by_vector) = tokio::join!(
            self.by_words(texts, first, depth),
            join_all(
                self.groups
                    .iter()
                    .map(|group| self.by_vector(group, texts, first, depth))
            ),
        );
        let mut vectors = Vec::with_capacity(by_vector.len());
        for (found, of_group) in by_vector {
            searches.extend(found);
            vectors.push(of_group);
        }
        for list in searches.iter_mut().flatten() {
            list.hits.retain(|h| !self.replaced.contains(&h.document));
        }
        Searched { searches, vectors }
    }

    /// The chunk, title, profile and leaf signals of one group.
    async fn by_vector(
        &self,
        group: &Group,
        texts: &[String],
        first: usize,
        depth: usize,
    ) -> (Vec<Search>, Vec<Vec<f32>>) {
        let embedded = self
            .engine
            .query_cache
            .embed_queries_for(self.caller, group.owner, &group.inf, texts.to_vec())
            .await;
        let vectors = match embedded {
            Ok(vectors) => vectors,
            Err(err) => return (vec![Err(lost("vector", &err))], Vec::new()),
        };
        let question = if first == 0 { vectors.first() } else { None };
        let (chunks, documents, leaf) = tokio::join!(
            nearest_documents(
                self.pool(),
                self.owners,
                &group.leaves,
                &vectors,
                depth,
                &self.filter
            ),
            nearest_titles_and_profiles(
                self.pool(),
                self.owners,
                &group.leaves,
                &vectors,
                depth,
                &self.filter
            ),
            self.by_leaf(group, question),
        );
        let mut searches = lists(Signal::Chunk, first, chunks, "chunk");
        match documents {
            Ok(found) => {
                searches.extend(lists(Signal::Title, first, Ok(found.titles), "title"));
                searches.extend(lists(Signal::Profile, first, Ok(found.profiles), "profile"));
            }
            Err(err) => searches.push(Err(lost("title and profile", &err))),
        }
        searches.extend(leaf);
        (searches, vectors)
    }

    /// The nearest documents of the leaves whose summaries are nearest to the question. `None` when
    /// that says nothing new: the group has few leaves, or they have no summaries.
    async fn by_leaf(&self, group: &Group, question: Option<&Vec<f32>>) -> Option<Search> {
        let question = question.filter(|_| group.leaves.len() > NEAR_LEAVES)?;
        let found = self.near_leaves(group, question).await;
        match found {
            Ok(hits) if hits.is_empty() => None,
            Ok(hits) => Some(Ok(RankedList {
                signal: Signal::Leaf,
                variant: 0,
                hits,
            })),
            Err(err) => Some(Err(lost("leaf", &err))),
        }
    }

    async fn near_leaves(&self, group: &Group, question: &[f32]) -> Result<Vec<DocumentHit>> {
        // a leaf has a few summaries, and any of them may be the near one
        let summaries = crate::db::summaries::search(
            self.pool(),
            self.owners,
            &group.leaves,
            question,
            &group.model,
            4 * NEAR_LEAVES as i64,
        )
        .await?;
        let mut near: Vec<Uuid> = Vec::new();
        for summary in summaries {
            if near.len() < NEAR_LEAVES && !near.contains(&summary.store_id) {
                near.push(summary.store_id);
            }
        }
        let question = [question.to_vec()];
        let lists = nearest_documents(
            self.pool(),
            self.owners,
            &near,
            &question,
            LEAF_DEPTH,
            &self.filter,
        )
        .await?;
        Ok(lists.into_iter().next().unwrap_or_default())
    }

    /// Whole-document BM25: one search per text in the index of every owner in scope.
    async fn by_words(&self, texts: &[String], first: usize, depth: usize) -> Vec<Search> {
        let Some(index) = &self.engine.lexical else {
            return vec![Err(degraded(
                "BM25 is off: STRATA_LEXICAL_INDEX_DIR is not set",
            ))];
        };
        let mut leaves: Vec<(Tenant, Vec<Uuid>)> = Vec::new();
        for group in &self.groups {
            match leaves.iter_mut().find(|(owner, _)| *owner == group.owner) {
                Some((_, all)) => all.extend(&group.leaves),
                None => leaves.push((group.owner, group.leaves.clone())),
            }
        }
        let mut searches = Vec::new();
        for (owner, leaves) in &leaves {
            for (i, text) in texts.iter().enumerate() {
                searches.push(self.bm25(index, *owner, leaves, text, first + i, depth));
            }
        }
        join_all(searches).await
    }

    async fn bm25(
        &self,
        index: &LexicalIndexes,
        owner: Tenant,
        leaves: &[Uuid],
        text: &str,
        variant: usize,
        depth: usize,
    ) -> Search {
        let read = if self.filter.is_empty() {
            depth
        } else {
            depth * FILTERED_DEPTH
        };
        let found = match index.search(owner, leaves, text, read).await {
            Ok(Some(found)) => found,
            Ok(None) => return Err(degraded("the BM25 index is not built yet")),
            Err(err) => return Err(lost("BM25", &err)),
        };
        // The index follows the database a few seconds behind, and it does not know the filter. The
        // database has the last word on what may be read.
        let documents: Vec<Uuid> = found.iter().map(|(document, _)| *document).collect();
        let readable = readable_documents(
            self.pool(),
            self.owners.ids(),
            leaves,
            &documents,
            &self.filter,
        )
        .await
        .map_err(|err| lost("BM25", &err))?;
        Ok(RankedList {
            signal: Signal::Lexical,
            variant,
            hits: found
                .into_iter()
                .filter(|(document, _)| readable.contains(document))
                .take(depth)
                .map(|(document, score)| DocumentHit {
                    document,
                    chunk: None,
                    score,
                })
                .collect(),
        })
    }

    /// The passages of `candidates` for `question`, whose vector is the first of each group in
    /// `vectors`, followed by those of `rewrites`.
    pub async fn passages(
        &self,
        question: &str,
        rewrites: &[String],
        vectors: &[Vec<Vec<f32>>],
        candidates: &[Candidate],
    ) -> Selection {
        let groups: Vec<DenseGroup<'_>> = self
            .groups
            .iter()
            .zip(vectors)
            .map(|(group, q_vecs)| DenseGroup {
                leaves: &group.leaves,
                q_vecs,
            })
            .collect();
        let request = passages::Request {
            owners: self.owners,
            groups: &groups,
            filter: &self.filter,
            question,
            rewrites,
            shape: Shape::default(),
        };
        passages::select(self.pool(), request, candidates).await
    }

    /// Up to `limit` related documents for each of `documents`, whatever their text says.
    pub async fn related(&self, documents: &[Uuid], limit: usize) -> Result<Vec<Sibling>> {
        let mut found = siblings(
            self.pool(),
            self.owners,
            &self.leaves(),
            documents,
            limit,
            &self.filter,
        )
        .await?;
        found.retain(|s| !self.replaced.contains(&s.document));
        Ok(found)
    }

    /// Those of `documents` that belong to the platform owner.
    pub async fn platform(&self, documents: &[Uuid]) -> Result<HashSet<Uuid>> {
        let Some(owner) = self.owners.platform else {
            return Ok(HashSet::new());
        };
        readable_documents(
            self.pool(),
            vec![owner.id()],
            &self.leaves(),
            documents,
            &self.filter,
        )
        .await
    }

    fn leaves(&self) -> Vec<Uuid> {
        self.groups
            .iter()
            .flat_map(|group| group.leaves.iter().copied())
            .collect()
    }
}

/// One list per text; one entry for all of them when their common statement failed.
fn lists(
    signal: Signal,
    first: usize,
    found: Result<Vec<Vec<DocumentHit>>>,
    what: &str,
) -> Vec<Search> {
    match found {
        Ok(lists) => lists
            .into_iter()
            .enumerate()
            .map(|(i, hits)| {
                Ok(RankedList {
                    signal,
                    variant: first + i,
                    hits,
                })
            })
            .collect(),
        Err(err) => vec![Err(lost(what, &err))],
    }
}

/// The error itself goes to the log only: a reason reaches the client.
fn lost(what: &str, err: &StrataError) -> Degraded {
    tracing::warn!(error = %err, search = what, "a retrieval search failed");
    degraded(&format!("the {what} search failed"))
}

fn degraded(reason: &str) -> Degraded {
    Degraded {
        stage: Stage::Candidates,
        reason: reason.to_string(),
    }
}

/// Those of `documents` that lie in `leaves` of `owners` and pass `filter`.
async fn readable_documents(
    pool: &PgPool,
    owners: Vec<Uuid>,
    leaves: &[Uuid],
    documents: &[Uuid],
    filter: &ChunkFilter,
) -> Result<HashSet<Uuid>> {
    let ids: Vec<Uuid> = sqlx::query_scalar(
        "SELECT d.id FROM documents d JOIN stores s ON s.id = d.store_id \
         WHERE d.id = ANY($1) AND d.store_id = ANY($2) AND s.tenant = ANY($3) \
           AND ($4::text[] IS NULL OR d.source_id = ANY($4)) \
           AND ($5::jsonb IS NULL OR d.metadata @> $5) \
           AND ($6::text[] IS NULL OR d.source = ANY($6))",
    )
    .bind(documents)
    .bind(leaves)
    .bind(owners)
    .bind(filter.source_ids.as_deref())
    .bind(filter.metadata.as_ref().map(Json))
    .bind(filter.sources.as_deref())
    .fetch_all(pool)
    .await?;
    Ok(ids.into_iter().collect())
}

/// The documents of `owner` in `leaves` about one of `topics`.
pub async fn documents_about(
    pool: &PgPool,
    owner: Tenant,
    leaves: &[Uuid],
    topics: &[String],
) -> Result<HashSet<Uuid>> {
    if leaves.is_empty() || topics.is_empty() {
        return Ok(HashSet::new());
    }
    let ids: Vec<Uuid> = sqlx::query_scalar(
        "SELECT d.id FROM documents d JOIN stores s ON s.id = d.store_id \
         WHERE d.topic_keys && $1::text[] AND d.store_id = ANY($2) AND s.tenant = $3",
    )
    .bind(topics)
    .bind(leaves)
    .bind(owner.id())
    .fetch_all(pool)
    .await?;
    Ok(ids.into_iter().collect())
}

// TO BE REPLACED by `crate::db::vectors` (slice document-funnel/vectors), whose two functions have
// these names, arguments and results: delete everything below and import them. These read every
// vector in scope once per query vector, which is exact but too slow for a large store.

struct TitleProfileHits {
    titles: Vec<Vec<DocumentHit>>,
    profiles: Vec<Vec<DocumentHit>>,
}

/// `$1` the vector, `$2` leaves, `$3` owners, `$4`-`$6` the filter, `$7` the depth.
macro_rules! scope {
    () => {
        "d.store_id = ANY($2) AND s.tenant = ANY($3) \
         AND ($4::text[] IS NULL OR d.source_id = ANY($4)) \
         AND ($5::jsonb IS NULL OR d.metadata @> $5) \
         AND ($6::text[] IS NULL OR d.source = ANY($6))"
    };
}
macro_rules! nearest_by {
    ($distance:literal, $column:literal) => {
        concat!(
            "SELECT d.id, NULL::uuid, 1 - (",
            $distance,
            ") FROM documents d JOIN stores s ON s.id = d.store_id WHERE ",
            $column,
            " IS NOT NULL AND ",
            scope!(),
            " ORDER BY ",
            $distance,
            ", d.id LIMIT $7"
        )
    };
}

const CHUNKS_SQL: &str = concat!(
    "SELECT document_id, id, 1 - distance FROM ( \
       SELECT DISTINCT ON (c.document_id) c.document_id, c.id, c.embedding <=> $1 AS distance \
       FROM chunks c JOIN documents d ON d.id = c.document_id JOIN stores s ON s.id = d.store_id \
       WHERE ",
    scope!(),
    " ORDER BY c.document_id, c.embedding <=> $1, c.id) n \
     ORDER BY distance, document_id LIMIT $7"
);
// `+ 0` keeps the planner off the vector indexes, which would miss documents
const TITLES_SQL: &str = nearest_by!("(d.title_embedding <=> $1) + 0", "d.title_embedding");
const PROFILES_SQL: &str = nearest_by!(
    "(d.profile_embedding <=> $1::halfvec) + 0",
    "d.profile_embedding"
);

async fn nearest_documents(
    pool: &PgPool,
    owners: Owners,
    leaves: &[Uuid],
    queries: &[Vec<f32>],
    depth: usize,
    filter: &ChunkFilter,
) -> Result<Vec<Vec<DocumentHit>>> {
    let mut lists = Vec::with_capacity(queries.len());
    for query in queries {
        lists.push(nearest(pool, CHUNKS_SQL, owners, leaves, query, depth, filter).await?);
    }
    Ok(lists)
}

async fn nearest_titles_and_profiles(
    pool: &PgPool,
    owners: Owners,
    leaves: &[Uuid],
    queries: &[Vec<f32>],
    depth: usize,
    filter: &ChunkFilter,
) -> Result<TitleProfileHits> {
    let (mut titles, mut profiles) = (Vec::new(), Vec::new());
    for query in queries {
        titles.push(nearest(pool, TITLES_SQL, owners, leaves, query, depth, filter).await?);
        profiles.push(nearest(pool, PROFILES_SQL, owners, leaves, query, depth, filter).await?);
    }
    Ok(TitleProfileHits { titles, profiles })
}

async fn nearest(
    pool: &PgPool,
    sql: &'static str,
    owners: Owners,
    leaves: &[Uuid],
    query: &[f32],
    depth: usize,
    filter: &ChunkFilter,
) -> Result<Vec<DocumentHit>> {
    let rows: Vec<(Uuid, Option<Uuid>, f64)> = sqlx::query_as(sql)
        .bind(pgvector::Vector::from(query.to_vec()))
        .bind(leaves)
        .bind(owners.ids())
        .bind(filter.source_ids.as_deref())
        .bind(filter.metadata.as_ref().map(Json))
        .bind(filter.sources.as_deref())
        .bind(i64::try_from(depth).unwrap_or(i64::MAX))
        .fetch_all(pool)
        .await?;
    Ok(rows
        .into_iter()
        .map(|(document, chunk, similarity)| DocumentHit {
            document,
            chunk,
            score: similarity as f32,
        })
        .collect())
}
