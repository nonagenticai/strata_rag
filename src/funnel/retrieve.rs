//! Stage 2: asks every signal, over everything the caller may read.
//!
//! None is narrowed by a chosen leaf; the nearest leaves are only one more signal. A search that
//! fails is an entry that names the loss, so the others still answer.
//!
//! All vectors of a group are compared in one scan, because reading the rows is what costs. BM25
//! waits for nothing.

use std::collections::HashSet;
use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::future::join_all;
use sqlx::PgPool;
use sqlx::types::Json;
use tokio::sync::{Semaphore, SemaphorePermit};
use tokio::time::timeout;
use uuid::Uuid;

use super::budget::Budget;
use super::listing::{self, ListingSpec};
use super::passages::{self, Selection, Shape};
use super::{Candidate, Degraded, DocumentHit, RankedList, Signal, Stage};
use crate::db::begin_within;
use crate::db::search::{ChunkFilter, Owners};
use crate::db::siblings::{Sibling, siblings};
use crate::db::vectors::{nearest_documents, nearest_titles_and_profiles};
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
/// Longest time for one search, waiting for a connection included, or this part of a large budget.
const SEARCH_LIMIT: Duration = Duration::from_secs(30);
const SEARCH_SHARE: u32 = 3;
/// The same for choosing the passages.
const PASSAGES_LIMIT: Duration = Duration::from_secs(20);
const PASSAGES_SHARE: u32 = 5;
/// Longest time for a listing enumeration, waiting for a connection included.
const LISTING_LIMIT: Duration = Duration::from_secs(30);
/// Its share of a large budget, as one search.
const LISTING_SHARE: u32 = 3;
/// Database connections one question holds at a time; the passages are read over as many.
const CONNECTIONS: usize = 4;

/// The connections all questions together may hold: three quarters of the pool. A question waits
/// here, for as long as its budget allows, and not in the pool, which gives up after a few seconds
/// and would lose the search. The rest of the pool stays free for everything else.
#[derive(Clone)]
pub struct Connections {
    slots: Arc<Semaphore>,
    size: usize,
}

impl Connections {
    pub fn of(pool: &PgPool) -> Self {
        let size = (pool.options().get_max_connections() as usize * 3 / 4).max(1);
        Self {
            slots: Arc::new(Semaphore::new(size)),
            size,
        }
    }
}

/// Leave to use the database, and for how long.
struct Turn<'a> {
    _question: SemaphorePermit<'a>,
    _all: SemaphorePermit<'a>,
    within: Duration,
}

impl Turn<'_> {
    async fn run<T>(self, what: &str, read: impl Future<Output = Result<T>>) -> Reading<T> {
        match timeout(self.within, read).await {
            Ok(Ok(found)) => Ok(found),
            Ok(Err(err)) => Err(lost(what, &err)),
            Err(_) => Err(late(what)),
        }
    }
}

type Reading<T> = std::result::Result<T, Degraded>;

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
    pub budget: Budget,
    /// This question's share of the connections, from [`own_connections`].
    pub connections: Semaphore,
}

/// The connections of one question.
pub fn own_connections() -> Semaphore {
    Semaphore::new(CONNECTIONS)
}

/// Per group of the reader the vectors of the searched texts, in the order of the texts. None for a
/// group whose provider failed.
pub type Vectors = Vec<Vec<Vec<f32>>>;

#[derive(Default)]
pub struct Searched {
    pub searches: Vec<Search>,
    pub vectors: Vectors,
    /// The documents found in the platform owner's leaves.
    pub platform: HashSet<Uuid>,
}

impl Reader<'_> {
    pub fn pool(&self) -> &PgPool {
        &self.engine.pool
    }

    fn search_limit(&self) -> Duration {
        self.budget.stretch(SEARCH_LIMIT, SEARCH_SHARE)
    }

    /// Waits for `connections` of this question's and of all questions' connections.
    async fn turn(&self, what: &str, connections: usize, limit: Duration) -> Reading<Turn<'_>> {
        let limit = self.budget.stage(limit).ok_or_else(|| late(what))?;
        let started = Instant::now();
        let all = &self.engine.funnel_connections;
        let count = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        let permits = async {
            // always in this order, so two questions never wait for each other
            let question = self.connections.acquire_many(count(connections)).await;
            let shared = all.slots.acquire_many(count(connections.min(all.size)));
            Some((question.ok()?, shared.await.ok()?))
        };
        let Ok(Some((question, shared))) = timeout(limit, permits).await else {
            return Err(late(what));
        };
        Ok(Turn {
            _question: question,
            _all: shared,
            within: limit.saturating_sub(started.elapsed()),
        })
    }

    /// Searches for each of `texts` with every signal, to `depth` documents a list. The lists carry
    /// the variants `first`, `first + 1`, ... The leaf signal serves only variant 0, the question.
    pub async fn search(&self, texts: &[String], first: usize, depth: usize) -> Searched {
        let (words, mut found) = tokio::join!(
            self.by_words(texts, first, depth),
            self.by_vectors(texts, first, depth),
        );
        found.add(words);
        found
    }

    /// The chunk, title, profile and leaf signals: per group one scan of the chunks and one of the
    /// documents for all `texts`.
    pub async fn by_vectors(&self, texts: &[String], first: usize, depth: usize) -> Searched {
        let mut found = Searched::default();
        if texts.is_empty() {
            found.vectors = vec![Vec::new(); self.groups.len()];
            return found;
        }
        let groups = self.groups.iter();
        let searched = join_all(groups.map(|g| self.by_vector(g, texts, first, depth))).await;
        for (group, (searches, vectors)) in searched.into_iter().enumerate() {
            found.extend(self, group, searches);
            found.vectors.push(vectors);
        }
        found
    }

    async fn by_vector(
        &self,
        group: &Group,
        texts: &[String],
        first: usize,
        depth: usize,
    ) -> (Vec<Search>, Vec<Vec<f32>>) {
        let Some(limit) = self.budget.stage(self.search_limit()) else {
            return (vec![Err(late("vector"))], Vec::new());
        };
        let embedding = self.engine.query_cache.embed_queries_for(
            self.caller,
            group.owner,
            &group.inf,
            texts.to_vec(),
        );
        let vectors = match timeout(limit, embedding).await {
            Ok(Ok(vectors)) => vectors,
            Ok(Err(err)) => return (vec![Err(lost("vector", &err))], Vec::new()),
            Err(_) => return (vec![Err(late("vector"))], Vec::new()),
        };
        let question = if first == 0 { vectors.first() } else { None };
        let chunks = async {
            let turn = self.turn("chunk", 1, self.search_limit()).await?;
            let within = turn.within;
            let (pool, leaves) = (self.pool(), &group.leaves);
            let read = nearest_documents(
                pool,
                self.owners,
                leaves,
                &vectors,
                depth,
                &self.filter,
                within,
            );
            turn.run("chunk", read).await
        };
        let documents = async {
            let what = "title and profile";
            let turn = self.turn(what, 1, self.search_limit()).await?;
            let within = turn.within;
            let (pool, leaves) = (self.pool(), &group.leaves);
            let read = nearest_titles_and_profiles(
                pool,
                self.owners,
                leaves,
                &vectors,
                depth,
                &self.filter,
                within,
            );
            turn.run(what, read).await
        };
        let (chunks, documents, leaf) =
            tokio::join!(chunks, documents, self.by_leaf(group, question));
        let mut searches = lists(Signal::Chunk, first, chunks);
        match documents {
            Ok(found) => {
                searches.extend(lists(Signal::Title, first, Ok(found.titles)));
                searches.extend(lists(Signal::Profile, first, Ok(found.profiles)));
            }
            Err(lost) => searches.push(Err(lost)),
        }
        searches.extend(leaf);
        (searches, vectors)
    }

    /// The nearest documents of the leaves whose summaries are nearest to the question. `None` when
    /// that says nothing new: the group has few leaves, or they have no summaries.
    async fn by_leaf(&self, group: &Group, question: Option<&Vec<f32>>) -> Option<Search> {
        let question = question.filter(|_| group.leaves.len() > NEAR_LEAVES)?;
        let found = async {
            let turn = self.turn("leaf", 1, self.search_limit()).await?;
            let within = turn.within;
            turn.run("leaf", self.near_leaves(group, question, within))
                .await
        };
        match found.await {
            Ok(hits) if hits.is_empty() => None,
            Ok(hits) => Some(Ok(RankedList {
                signal: Signal::Leaf,
                variant: 0,
                group: 0,
                hits,
            })),
            Err(lost) => Some(Err(lost)),
        }
    }

    async fn near_leaves(
        &self,
        group: &Group,
        question: &[f32],
        within: Duration,
    ) -> Result<Vec<DocumentHit>> {
        let started = Instant::now();
        let mut tx = begin_within(self.pool(), within).await?;
        // a leaf has a few summaries, and any of them may be the near one
        let summaries = crate::db::summaries::search(
            &mut *tx,
            self.owners,
            &group.leaves,
            question,
            &group.model,
            4 * NEAR_LEAVES as i64,
        )
        .await?;
        tx.commit().await?;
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
            within.saturating_sub(started.elapsed()),
        )
        .await?;
        Ok(lists.into_iter().next().unwrap_or_default())
    }

    /// Whole-document BM25: one search per text for every group, in the index of its owner.
    pub async fn by_words(&self, texts: &[String], first: usize, depth: usize) -> Searched {
        let mut found = Searched::default();
        if texts.is_empty() {
            return found;
        }
        let Some(index) = &self.engine.lexical else {
            let off = "BM25 is off: STRATA_LEXICAL_INDEX_DIR is not set";
            found.searches.push(Err(degraded(off)));
            return found;
        };
        for (at, group) in self.groups.iter().enumerate() {
            let searches = texts
                .iter()
                .enumerate()
                .map(|(i, text)| self.bm25(index, group, text, first + i, depth));
            found.extend(self, at, join_all(searches).await);
        }
        found
    }

    async fn bm25(
        &self,
        index: &LexicalIndexes,
        group: &Group,
        text: &str,
        variant: usize,
        depth: usize,
    ) -> Search {
        let (owner, leaves) = (group.owner, &group.leaves);
        let read = if self.filter.is_empty() {
            depth
        } else {
            depth * FILTERED_DEPTH
        };
        let limit = self
            .budget
            .stage(self.search_limit())
            .ok_or_else(|| late("BM25"))?;
        let found = match timeout(limit, index.search(owner, leaves, text, read)).await {
            Ok(Ok(Some(found))) => found,
            Ok(Ok(None)) => return Err(degraded("the BM25 index is not built yet")),
            Ok(Err(err)) => return Err(lost("BM25", &err)),
            Err(_) => return Err(late("BM25")),
        };
        // The index follows the database a few seconds behind, and it does not know the filter. The
        // database has the last word on what may be read.
        let documents: Vec<Uuid> = found.iter().map(|(document, _)| *document).collect();
        let turn = self.turn("BM25", 1, self.search_limit()).await?;
        let owners = self.owners.ids();
        let (filter, within) = (&self.filter, turn.within);
        let read = readable_documents(self.pool(), owners, leaves, &documents, filter, within);
        let readable = turn.run("BM25", read).await?;
        Ok(RankedList {
            signal: Signal::Lexical,
            variant,
            group: 0,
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
    /// `vectors`, followed by those of `rewrites`; at most `per_document` of each. `None` when no
    /// time is left for them.
    pub async fn passages(
        &self,
        question: &str,
        rewrites: &[String],
        vectors: &[Vec<Vec<f32>>],
        candidates: &[Candidate],
        per_document: usize,
    ) -> Option<Selection> {
        let limit = self.budget.stretch(PASSAGES_LIMIT, PASSAGES_SHARE);
        let turn = self.turn("passage", CONNECTIONS, limit).await.ok()?;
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
            shape: Shape {
                per_document,
                ..Shape::default()
            },
            until: Instant::now() + turn.within,
        };
        timeout(
            turn.within,
            passages::select(self.pool(), request, candidates),
        )
        .await
        .ok()
    }

    /// The documents in scope that match `spec`, newest first, at most
    /// [`listing::LISTING_MAX_DOCUMENTS`] (one more may be returned, to tell the cap was reached).
    /// A failure is reported against [`Stage::Listing`], never as a search that was cut.
    pub async fn listing(&self, spec: &ListingSpec) -> Reading<Vec<Uuid>> {
        let what = "listing";
        let limit = self.budget.stretch(LISTING_LIMIT, LISTING_SHARE);
        let turn = match self.turn(what, 1, limit).await {
            Ok(turn) => turn,
            Err(mut lost) => {
                lost.stage = Stage::Listing;
                return Err(lost);
            }
        };
        let leaves: Vec<Uuid> = self
            .groups
            .iter()
            .flat_map(|group| group.leaves.iter().copied())
            .collect();
        let mut replaced: Vec<Uuid> = self.replaced.iter().copied().collect();
        replaced.sort();
        let read = listing::documents(
            self.pool(),
            self.owners,
            &leaves,
            &self.filter,
            &replaced,
            spec,
            turn.within,
        );
        match turn.run(what, read).await {
            Err(mut lost) => {
                lost.stage = Stage::Listing;
                Err(lost)
            }
            found => found,
        }
    }

    /// Up to `limit` related documents for each of `documents`, whatever their text says.
    pub async fn related(&self, documents: &[Uuid], limit: usize) -> Reading<Vec<Sibling>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let what = "related documents";
        let turn = self.turn(what, 1, self.search_limit()).await?;
        let leaves: Vec<Uuid> = self
            .groups
            .iter()
            .flat_map(|group| group.leaves.iter().copied())
            .collect();
        let (pool, filter) = (self.pool(), &self.filter);
        let within = turn.within;
        let read = siblings(pool, self.owners, &leaves, documents, limit, filter, within);
        let mut found = turn.run(what, read).await?;
        found.retain(|s| !self.replaced.contains(&s.document));
        Ok(found)
    }
}

impl Searched {
    /// Adds the searches of the group at `group`, whose number its lists get here, without the documents the caller has replaced.
    fn extend(&mut self, reader: &Reader<'_>, group: usize, mut searches: Vec<Search>) {
        let owner = reader.groups[group].owner;
        for list in searches.iter_mut().flatten() {
            list.group = group;
            list.hits.retain(|h| !reader.replaced.contains(&h.document));
            if reader.owners.platform == Some(owner) && owner != reader.caller {
                self.platform.extend(list.hits.iter().map(|h| h.document));
            }
        }
        self.searches.extend(searches);
    }

    /// Adds the searches of `other`, which has no vectors.
    pub fn add(&mut self, other: Searched) {
        self.searches.extend(other.searches);
        self.platform.extend(other.platform);
    }
}

/// One list per text; one entry for all of them when their common statement failed.
fn lists(signal: Signal, first: usize, found: Reading<Vec<Vec<DocumentHit>>>) -> Vec<Search> {
    match found {
        Ok(lists) => lists
            .into_iter()
            .enumerate()
            .map(|(i, hits)| {
                Ok(RankedList {
                    signal,
                    variant: first + i,
                    group: 0,
                    hits,
                })
            })
            .collect(),
        Err(lost) => vec![Err(lost)],
    }
}

/// The error itself goes to the log only: a reason reaches the client.
fn lost(what: &str, err: &StrataError) -> Degraded {
    tracing::warn!(error = %err, search = what, "a retrieval search failed");
    degraded(&format!("the {what} search failed"))
}

fn late(what: &str) -> Degraded {
    degraded(&format!("the {what} search ran out of time"))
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
    within: Duration,
) -> Result<HashSet<Uuid>> {
    let mut tx = begin_within(pool, within).await?;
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
    .fetch_all(&mut *tx)
    .await?;
    tx.commit().await?;
    Ok(ids.into_iter().collect())
}

/// The documents of `owner` in `leaves` about one of `topics`. The database stops the statement
/// after `within`.
pub async fn documents_about(
    pool: &PgPool,
    owner: Tenant,
    leaves: &[Uuid],
    topics: &[String],
    within: Duration,
) -> Result<HashSet<Uuid>> {
    if leaves.is_empty() || topics.is_empty() {
        return Ok(HashSet::new());
    }
    let mut tx = begin_within(pool, within).await?;
    let ids: Vec<Uuid> = sqlx::query_scalar(
        "SELECT d.id FROM documents d JOIN stores s ON s.id = d.store_id \
         WHERE d.topic_keys && $1::text[] AND d.store_id = ANY($2) AND s.tenant = $3",
    )
    .bind(topics)
    .bind(leaves)
    .bind(owner.id())
    .fetch_all(&mut *tx)
    .await?;
    tx.commit().await?;
    Ok(ids.into_iter().collect())
}
