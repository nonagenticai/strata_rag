//! Whole-document BM25 over a tantivy index derived from Postgres.
//!
//! Postgres full-text ranking (`ts_rank_cd`) has no inverse document frequency and is bounded here
//! by AND cascades on a large corpus, so a rare, decisive term counts no more than a common one.
//! Measured on 50 hard EnterpriseRAG-Bench questions (511,962 documents) against the saved
//! pipeline ranking: fusing this list by reciprocal rank finds a gold document in the top 50 for
//! 27 questions instead of 21 (one lost), 20 instead of 15 in the top 20.
//!
//! The index is a projection, never a source of truth: one directory per tenant (so document
//! frequencies are the tenant's own and nothing of one tenant can influence another's ranking),
//! built from `documents` / `chunks` and kept current from `document_changes` (migration 0038). That
//! log is bounded ([`trim_changes`]); an index behind its floor (migration 0051) is rebuilt. It
//! can be deleted at any time; the next sync rebuilds it. A tenant whose index is not built yet
//! gets `None` from [`LexicalIndexes::search`] and keeps the pre-existing ranking.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tantivy::collector::TopDocs;
use tantivy::query::{BooleanQuery, ConstScoreQuery, Occur, Query, TermQuery, TermSetQuery};
use tantivy::schema::{
    Field, IndexRecordOption, STORED, STRING, Schema, TextFieldIndexing, TextOptions, Value,
};
use tantivy::tokenizer::{
    Language, LowerCaser, RemoveLongFilter, SimpleTokenizer, Stemmer, TextAnalyzer, TokenStream,
};
use tantivy::{Index, IndexReader, IndexWriter, ReloadPolicy, TantivyDocument, Term};
use uuid::Uuid;

use crate::db::search::{ChunkFilter, Owners, fetch_chunks};
use crate::error::{Result, StrataError};
use crate::inference::InferenceHandle;
use crate::precedence::Layer;
use crate::search::{
    DenseGroup, ScoredChunk, Scores, is_question_stopword, rerank_batched, rerank_passage_doc,
};
use crate::tenant::Tenant;

/// How often a serving process applies new `document_changes`.
pub const SYNC_EVERY: Duration = Duration::from_secs(5);
/// Rows [`trim_changes`] lets `document_changes` grow to. An index that was away for longer than
/// these changes is rebuilt, which a change of this many documents is worth anyway.
pub const CHANGES_KEPT: i64 = 1_000_000;
/// Rows one [`trim_changes`] deletes at most.
const TRIM_BATCH: i64 = 50_000;
/// An idle index still commits its position this often, so a restart does not find it below the
/// change log's floor.
const IDLE_COMMIT_S: u64 = 3600;
/// Bump when the schema, the tokenizer or the indexed text changes: older directories rebuild.
const FORMAT: &str = "2";
/// Documents read from Postgres per round trip.
const READ_BATCH: i64 = 500;
/// tantivy's arena for the one writer thread; its minimum is 15 MB.
const WRITER_BYTES: usize = 64_000_000;
const TOKENIZER: &str = "strata_en";

/// Documents the list contributes to the fusion (the measured depth).
const FUSE_DOCS: usize = 200;
/// Read this many times more when a request filter is applied after the index search.
const FILTER_OVERFETCH: usize = 10;
/// The reciprocal-rank constant of the measured fusion.
const FUSE_K: f32 = 60.0;

fn index_error(e: impl std::fmt::Display) -> StrataError {
    StrataError::Io(std::io::Error::other(format!("lexical index: {e}")))
}

fn now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[derive(Clone, Copy)]
struct Fields {
    id: Field,
    store: Field,
    title: Field,
    body: Field,
}

fn schema() -> (Schema, Fields) {
    let mut b = Schema::builder();
    let id = b.add_text_field("id", STRING | STORED);
    let store = b.add_text_field("store", STRING);
    let words = TextOptions::default().set_indexing_options(
        TextFieldIndexing::default()
            .set_tokenizer(TOKENIZER)
            .set_index_option(IndexRecordOption::WithFreqs),
    );
    let title = b.add_text_field("title", words.clone());
    let body = b.add_text_field("body", words);
    (
        b.build(),
        Fields {
            id,
            store,
            title,
            body,
        },
    )
}

/// Alphanumeric words, lowercased and stemmed. Digits are kept: ticket numbers and versions are
/// the most selective terms a question has. Stopwords stay in the index (document lengths are then
/// the real ones) and are left out of the question instead ([`query_terms`]).
fn analyzer() -> TextAnalyzer {
    TextAnalyzer::builder(SimpleTokenizer::default())
        .filter(RemoveLongFilter::limit(80))
        .filter(LowerCaser)
        .filter(Stemmer::new(Language::English))
        .build()
}

/// Where an index stands: every change with `xid < horizon` is applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Position {
    horizon: u64,
    committed_at: u64,
}

impl Position {
    fn payload(self) -> String {
        format!("{FORMAT}|{}|{}", self.horizon, self.committed_at)
    }

    /// `None` for a payload of another format or a damaged one: the index is rebuilt.
    fn parse(payload: &str) -> Option<Self> {
        let mut parts = payload.split('|');
        if parts.next()? != FORMAT {
            return None;
        }
        let horizon = parts.next()?.parse().ok()?;
        let committed_at = parts.next()?.parse().ok()?;
        parts.next().is_none().then_some(Position {
            horizon,
            committed_at,
        })
    }
}

struct TenantIndex {
    index: Index,
    reader: IndexReader,
    fields: Fields,
    position: Position,
}

impl TenantIndex {
    fn from_index(index: Index, fields: Fields, position: Position) -> Result<Self> {
        index.tokenizers().register(TOKENIZER, analyzer());
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()
            .map_err(index_error)?;
        Ok(TenantIndex {
            index,
            reader,
            fields,
            position,
        })
    }

    fn handle(&self) -> Handle {
        Handle {
            reader: self.reader.clone(),
            fields: self.fields,
            horizon: self.position.horizon,
        }
    }
}

/// A store that documents of a searched leaf came from, and the transaction that brought the last of
/// them (`stores.filled_from`, `stores.moved_xid`). An index that has not applied it yet has them
/// under this store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MovedFrom {
    pub store: Uuid,
    pub xid: i64,
}

/// One document as it is indexed.
#[derive(Debug, Clone, sqlx::FromRow)]
struct IndexedDocument {
    id: Uuid,
    store_id: Uuid,
    title: String,
    body: String,
}

/// The index readers of one tenant, cheap to clone into a blocking search.
#[derive(Clone)]
struct Handle {
    reader: IndexReader,
    fields: Fields,
    /// `Position::horizon`: the changes before it are in the index.
    horizon: u64,
}

/// Every tenant's index under one directory.
pub struct LexicalIndexes {
    dir: PathBuf,
    ready: RwLock<HashMap<Uuid, Handle>>,
    /// Owned by the sync; a second concurrent sync waits instead of opening a second writer.
    open: tokio::sync::Mutex<HashMap<Uuid, TenantIndex>>,
}

impl LexicalIndexes {
    pub fn new(dir: PathBuf) -> Self {
        LexicalIndexes {
            dir,
            ready: RwLock::new(HashMap::new()),
            open: tokio::sync::Mutex::new(HashMap::new()),
        }
    }

    /// Whether `tenant` has an index to search.
    pub fn is_ready(&self, tenant: Tenant) -> bool {
        self.handle(tenant).is_some()
    }

    fn handle(&self, tenant: Tenant) -> Option<Handle> {
        self.ready
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&tenant.id())
            .cloned()
    }

    fn publish(&self, tenant: Uuid, handle: Handle) {
        self.ready
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .insert(tenant, handle);
    }

    fn retract(&self, tenant: Uuid) {
        self.ready
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&tenant);
    }

    /// Runs [`Self::sync`] until the process ends. A failed round is logged and retried: the
    /// already published indexes keep answering, at most as stale as the failure is long.
    pub async fn run(self: Arc<Self>, pool: sqlx::PgPool) {
        let mut tick = tokio::time::interval(SYNC_EVERY);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tick.tick().await;
            if let Err(e) = self.sync(&pool).await {
                tracing::warn!(error = %e, "lexical index sync failed; retrying");
            }
        }
    }

    /// Brings every tenant's index up to the database: opens or builds missing ones, applies the
    /// change log to the others, and drops the index of a tenant that has no documents left. One
    /// tenant's failure does not stop the others; the first error is returned at the end.
    pub async fn sync(&self, pool: &sqlx::PgPool) -> Result<()> {
        let mut open = self.open.lock().await;
        let tenants: Vec<Uuid> = sqlx::query_scalar(
            "SELECT DISTINCT s.tenant FROM stores s \
             WHERE EXISTS (SELECT 1 FROM documents d WHERE d.store_id = s.id)",
        )
        .fetch_all(pool)
        .await?;
        let live: HashSet<Uuid> = tenants.iter().copied().collect();
        let gone: Vec<Uuid> = open.keys().copied().filter(|t| !live.contains(t)).collect();
        for tenant in gone {
            open.remove(&tenant);
            self.retract(tenant);
            remove_dir(self.dir.join(tenant.to_string())).await?;
        }
        let mut first_error = None;
        for tenant in tenants {
            if let Err(e) = self.sync_tenant(pool, &mut open, tenant).await {
                tracing::warn!(%tenant, error = %e, "lexical index: tenant sync failed");
                first_error.get_or_insert(e);
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    async fn sync_tenant(
        &self,
        pool: &sqlx::PgPool,
        open: &mut HashMap<Uuid, TenantIndex>,
        tenant: Uuid,
    ) -> Result<()> {
        let path = self.dir.join(tenant.to_string());
        if let std::collections::hash_map::Entry::Vacant(slot) = open.entry(tenant) {
            let horizon = db_horizon(pool).await?;
            let found = {
                let path = path.clone();
                blocking(move || Ok(open_existing(&path, horizon))).await?
            };
            let index = match found {
                Some(index) => index,
                None => build(pool, tenant, path.clone()).await?,
            };
            slot.insert(index);
        }
        let Some(index) = open.get_mut(&tenant) else {
            return Ok(());
        };
        let horizon = db_horizon(pool).await?;
        // The floor and the changes are read in one snapshot: a trim commits its floor before it
        // deletes, so a snapshot that misses a deleted row sees the floor above it.
        let (floor, changed): (String, Vec<Uuid>) = sqlx::query_as(
            "SELECT (SELECT xid::text FROM document_changes_floor), \
                    ARRAY(SELECT DISTINCT document_id FROM document_changes \
                          WHERE xid >= $1::text::xid8 AND xid < $2::text::xid8)",
        )
        .bind(index.position.horizon.to_string())
        .bind(horizon.to_string())
        .fetch_one(pool)
        .await?;
        if index.position.horizon < floor.parse().map_err(index_error)? {
            tracing::info!(%tenant, "lexical index: behind the change log; rebuilding");
            // the published reader answers from the old files until the new index replaces it
            open.remove(&tenant);
            let index = build(pool, tenant, path).await?;
            self.publish(tenant, index.handle());
            open.insert(tenant, index);
            return Ok(());
        }
        let now = now_s();
        if !changed.is_empty() || now.saturating_sub(index.position.committed_at) >= IDLE_COMMIT_S {
            let position = Position {
                horizon,
                committed_at: now,
            };
            apply(pool, tenant, index, changed, position).await?;
            index.position = position;
        } else {
            index.position.horizon = horizon;
        }
        self.publish(tenant, index.handle());
        Ok(())
    }

    /// `tenant`'s documents in `leaves` ranked by BM25 for `text`, best first; `None` while the
    /// tenant has no index. A question without a searchable term answers an empty list.
    ///
    /// The index is a few seconds behind the database. Documents that moved into `leaves` since are
    /// found where it still has them, in a store of `moved_from`; documents of that store that did
    /// not move come with them, so twice `limit` are answered then. The caller checks in the
    /// database where a document is.
    pub async fn search(
        &self,
        tenant: Tenant,
        leaves: &[Uuid],
        moved_from: &[MovedFrom],
        text: &str,
        limit: usize,
    ) -> Result<Option<Vec<(Uuid, f32)>>> {
        let Some(handle) = self.handle(tenant) else {
            return Ok(None);
        };
        if leaves.is_empty() || limit == 0 {
            return Ok(Some(Vec::new()));
        }
        let (mut stores, text) = (leaves.to_vec(), text.to_string());
        let behind = moved_from
            .iter()
            .filter(|m| u64::try_from(m.xid).is_ok_and(|xid| xid >= handle.horizon))
            .map(|m| m.store);
        stores.extend(behind);
        let limit = if stores.len() > leaves.len() {
            limit * 2
        } else {
            limit
        };
        blocking(move || search_index(&handle, &stores, &text, limit))
            .await
            .map(Some)
    }
}

async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<T> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(index_error)?
}

async fn remove_dir(path: PathBuf) -> Result<()> {
    match tokio::fs::remove_dir_all(&path).await {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
        _ => Ok(()),
    }
}

/// Every transaction below this id has ended, so its `document_changes` rows are visible or gone.
async fn db_horizon(pool: &sqlx::PgPool) -> Result<u64> {
    let xmin: String = sqlx::query_scalar("SELECT pg_snapshot_xmin(pg_current_snapshot())::text")
        .fetch_one(pool)
        .await?;
    xmin.parse().map_err(index_error)
}

/// Deletes the oldest `document_changes` once there are more than `keep`, down to nine tenths of it,
/// at most `TRIM_BATCH` rows a call; returns how many went. Every serving process runs this,
/// whether or not it has an index: the trigger writes the log either way.
///
/// No reader can miss a change: the floor rises first, in its own transaction, and stays at or
/// below the horizon under which every transaction has ended. A reader that finds the floor above
/// its position knows the log no longer covers it (`LexicalIndexes::sync`).
pub async fn trim_changes(pool: &sqlx::PgPool, keep: i64) -> Result<u64> {
    // An overestimate, since sequences have gaps, but it reads two index entries. The row at the
    // offset decides below.
    let over: bool = sqlx::query_scalar(
        "SELECT coalesce(max(seq) - min(seq) >= $1, false) FROM document_changes",
    )
    .bind(keep)
    .fetch_one(pool)
    .await?;
    if !over {
        return Ok(0);
    }
    sqlx::query(
        "UPDATE document_changes_floor f SET xid = c.xid FROM ( \
           SELECT least(k.xid, pg_snapshot_xmin(pg_current_snapshot())) AS xid \
           FROM (SELECT xid FROM document_changes ORDER BY xid DESC OFFSET $1 LIMIT 1) k) c \
         WHERE f.xid < c.xid",
    )
    .bind(keep - keep / 10)
    .execute(pool)
    .await?;
    let deleted = sqlx::query(
        "DELETE FROM document_changes WHERE seq IN ( \
           SELECT seq FROM document_changes \
           WHERE xid < (SELECT xid FROM document_changes_floor) \
           ORDER BY xid LIMIT $1 FOR UPDATE SKIP LOCKED)",
    )
    .bind(TRIM_BATCH)
    .execute(pool)
    .await?;
    Ok(deleted.rows_affected())
}

/// The index in `path` when it can be continued, else `None` (missing, damaged, another format, or
/// ahead of the database, which was then restored or replaced). Whether the change log still
/// covers it is checked with the changes themselves.
fn open_existing(path: &std::path::Path, horizon: u64) -> Option<TenantIndex> {
    let index = Index::open_in_dir(path).ok()?;
    let (expected, fields) = schema();
    if index.schema() != expected {
        return None;
    }
    let position = Position::parse(&index.load_metas().ok()?.payload?)?;
    if position.horizon > horizon {
        return None;
    }
    TenantIndex::from_index(index, fields, position).ok()
}

/// A new index of all of `tenant`'s documents. The horizon is read before the documents: a change
/// committed while this reads is at or above it and is applied again by the next round.
async fn build(pool: &sqlx::PgPool, tenant: Uuid, path: PathBuf) -> Result<TenantIndex> {
    let horizon = db_horizon(pool).await?;
    let started = std::time::Instant::now();
    remove_dir(path.clone()).await?;
    tokio::fs::create_dir_all(&path).await?;
    let position = Position {
        horizon,
        committed_at: now_s(),
    };
    let (index, mut writer) = blocking(move || {
        let (schema, fields) = schema();
        let index = Index::create_in_dir(&path, schema).map_err(index_error)?;
        let index = TenantIndex::from_index(index, fields, position)?;
        let writer = new_writer(&index.index)?;
        Ok((index, writer))
    })
    .await?;
    let mut after = Uuid::nil();
    let mut documents = 0usize;
    loop {
        let ids: Vec<Uuid> = sqlx::query_scalar(
            "SELECT d.id FROM documents d JOIN stores s ON s.id = d.store_id \
             WHERE s.tenant = $1 AND d.id > $2 ORDER BY d.id LIMIT $3",
        )
        .bind(tenant)
        .bind(after)
        .bind(READ_BATCH)
        .fetch_all(pool)
        .await?;
        let Some(last) = ids.last() else { break };
        after = *last;
        let docs = read_documents(pool, tenant, &ids).await?;
        documents += docs.len();
        let fields = index.fields;
        writer = blocking(move || {
            add_documents(&writer, fields, &docs)?;
            Ok(writer)
        })
        .await?;
    }
    let reader = index.reader.clone();
    blocking(move || commit(writer, position, &reader)).await?;
    tracing::info!(
        %tenant,
        documents,
        ms = started.elapsed().as_millis() as u64,
        "lexical index built"
    );
    Ok(index)
}

/// Replaces the `changed` documents that are still `tenant`'s, removes the others.
async fn apply(
    pool: &sqlx::PgPool,
    tenant: Uuid,
    index: &TenantIndex,
    changed: Vec<Uuid>,
    position: Position,
) -> Result<()> {
    let handle = index.index.clone();
    let mut writer = blocking(move || new_writer(&handle)).await?;
    let fields = index.fields;
    for ids in changed.chunks(READ_BATCH as usize) {
        let docs = read_documents(pool, tenant, ids).await?;
        let ids = ids.to_vec();
        writer = blocking(move || {
            for id in &ids {
                writer.delete_term(Term::from_field_text(fields.id, &id.to_string()));
            }
            add_documents(&writer, fields, &docs)?;
            Ok(writer)
        })
        .await?;
    }
    let reader = index.reader.clone();
    blocking(move || commit(writer, position, &reader)).await
}

fn new_writer(index: &Index) -> Result<IndexWriter> {
    index
        .writer_with_num_threads(1, WRITER_BYTES)
        .map_err(index_error)
}

fn add_documents(writer: &IndexWriter, fields: Fields, docs: &[IndexedDocument]) -> Result<()> {
    for d in docs {
        let mut doc = TantivyDocument::default();
        doc.add_text(fields.id, d.id.to_string());
        doc.add_text(fields.store, d.store_id.to_string());
        doc.add_text(fields.title, &d.title);
        doc.add_text(fields.body, &d.body);
        writer.add_document(doc).map_err(index_error)?;
    }
    Ok(())
}

fn commit(mut writer: IndexWriter, position: Position, reader: &IndexReader) -> Result<()> {
    let mut prepared = writer.prepare_commit().map_err(index_error)?;
    prepared.set_payload(&position.payload());
    prepared.commit().map_err(index_error)?;
    writer.wait_merging_threads().map_err(index_error)?;
    reader.reload().map_err(index_error)
}

/// A document's searchable text: the title heads the body as well as having its own field (the
/// measured recipe); the source label joins the title, as in the Postgres title search.
async fn read_documents(
    pool: &sqlx::PgPool,
    tenant: Uuid,
    ids: &[Uuid],
) -> Result<Vec<IndexedDocument>> {
    Ok(sqlx::query_as(
        "SELECT d.id, d.store_id, \
                concat_ws(' ', d.title, d.source) AS title, \
                concat_ws(E'\\n', d.title, \
                    (SELECT string_agg(c.text, E'\\n' ORDER BY c.ord) FROM chunks c \
                     WHERE c.document_id = d.id)) AS body \
         FROM documents d JOIN stores s ON s.id = d.store_id \
         WHERE d.id = ANY($1) AND s.tenant = $2",
    )
    .bind(ids)
    .bind(tenant)
    .fetch_all(pool)
    .await?)
}

/// The distinct index terms of a question, without its function words.
fn query_terms(text: &str) -> Vec<String> {
    let content = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty() && !is_question_stopword(&w.to_lowercase()))
        .collect::<Vec<_>>()
        .join(" ");
    let mut analyzer = analyzer();
    let mut stream = analyzer.token_stream(&content);
    let mut seen = HashSet::new();
    let mut terms = Vec::new();
    while stream.advance() {
        let term = stream.token().text.clone();
        if seen.insert(term.clone()) {
            terms.push(term);
        }
    }
    terms
}

fn search_index(
    handle: &Handle,
    leaves: &[Uuid],
    text: &str,
    limit: usize,
) -> Result<Vec<(Uuid, f32)>> {
    let terms: Vec<(Occur, Box<dyn Query>)> = query_terms(text)
        .iter()
        .flat_map(|t| {
            [handle.fields.title, handle.fields.body].map(|field| {
                let term = Term::from_field_text(field, t);
                let query: Box<dyn Query> =
                    Box::new(TermQuery::new(term, IndexRecordOption::WithFreqs));
                (Occur::Should, query)
            })
        })
        .collect();
    if terms.is_empty() {
        return Ok(Vec::new());
    }
    let scope = TermSetQuery::new(
        leaves
            .iter()
            .map(|l| Term::from_field_text(handle.fields.store, &l.to_string())),
    );
    // The scope only filters: scored 0 so it does not shift the BM25 score.
    let query = BooleanQuery::new(vec![
        (Occur::Must, Box::new(BooleanQuery::new(terms))),
        (
            Occur::Must,
            Box::new(ConstScoreQuery::new(Box::new(scope), 0.0)),
        ),
    ]);
    let searcher = handle.reader.searcher();
    let hits = searcher
        .search(&query, &TopDocs::with_limit(limit).order_by_score())
        .map_err(index_error)?;
    let mut out = Vec::with_capacity(hits.len());
    for (score, address) in hits {
        let doc: TantivyDocument = searcher.doc(address).map_err(index_error)?;
        let id = doc
            .get_first(handle.fields.id)
            .and_then(|v| v.as_str())
            .and_then(|s| Uuid::parse_str(s).ok())
            .ok_or_else(|| index_error("a document without an id"))?;
        out.push((id, score));
    }
    Ok(out)
}

/// The chunk nearest the question's own vector of each document in `$1`, in the given order,
/// restricted to the searched leaves and the request's document filter.
const REPRESENTATIVE_SQL: &str = "SELECT d.id, c.id \
    FROM unnest($1::uuid[]) WITH ORDINALITY AS t(id, n) \
    JOIN documents d ON d.id = t.id \
    JOIN stores s ON s.id = d.store_id \
    JOIN LATERAL (SELECT id FROM chunks WHERE document_id = d.id AND NOT (id = ANY($8)) \
                  ORDER BY embedding <=> $2, ord, id LIMIT 1) c ON true \
    WHERE d.store_id = ANY($3) AND s.tenant = $4 \
      AND ($5::text[] IS NULL OR d.source_id = ANY($5)) \
      AND ($6::jsonb IS NULL OR d.metadata @> $6) \
      AND ($7::text[] IS NULL OR d.source = ANY($7)) \
    ORDER BY t.n";

/// What one fusion needs from the search it refines.
pub struct Fusion<'a> {
    pub tenant: Tenant,
    pub question: &'a str,
    pub groups: &'a [DenseGroup<'a>],
    /// For [`LexicalIndexes::search`].
    pub moved_from: &'a [MovedFrom],
    pub filter: &'a ChunkFilter,
    pub top_k: usize,
    pub min_rerank_score: f32,
    pub doc_prefix: bool,
    pub rerank_concurrency: usize,
}

/// Fuses the tenant's BM25 document list into the ranked `hits` by reciprocal rank. A document
/// already present moves by its rank in both lists; an absent one enters with the chunk nearest
/// the question and that chunk's own cross-encoder score (dropped below `min_rerank_score`, like
/// any other row). `hits` is returned unchanged while the tenant has no index.
pub async fn fuse(
    indexes: &LexicalIndexes,
    pool: &sqlx::PgPool,
    inf: &InferenceHandle,
    hits: Vec<ScoredChunk>,
    f: Fusion<'_>,
) -> Result<Vec<ScoredChunk>> {
    let leaves: Vec<Uuid> = f
        .groups
        .iter()
        .flat_map(|g| g.leaves.iter().copied())
        .collect();
    let limit = if f.filter.is_empty() {
        FUSE_DOCS
    } else {
        FUSE_DOCS * FILTER_OVERFETCH
    };
    let Some(ranked) = indexes
        .search(f.tenant, &leaves, f.moved_from, f.question, limit)
        .await?
    else {
        return Ok(hits);
    };
    if ranked.is_empty() {
        return Ok(hits);
    }
    let scores: HashMap<Uuid, f32> = ranked.iter().copied().collect();
    let ids: Vec<Uuid> = ranked.iter().map(|(id, _)| *id).collect();
    let mut chunk_of: HashMap<Uuid, Uuid> = HashMap::new();
    // Each group compares with the vector its own embedding model made.
    for g in f.groups {
        let Some(q) = g.q_vecs.first() else { continue };
        let rows: Vec<(Uuid, Uuid)> = sqlx::query_as(REPRESENTATIVE_SQL)
            .bind(&ids)
            .bind(pgvector::Vector::from(q.clone()))
            .bind(g.leaves)
            .bind(f.tenant.id())
            .bind(f.filter.source_ids.as_deref())
            .bind(f.filter.metadata.as_ref().map(sqlx::types::Json))
            .bind(f.filter.sources.as_deref())
            .bind(f.filter.exclude_chunks.as_slice())
            .fetch_all(pool)
            .await?;
        chunk_of.extend(rows);
    }
    let order: Vec<Uuid> = ids
        .into_iter()
        .filter(|id| chunk_of.contains_key(id))
        .take(FUSE_DOCS)
        .collect();
    let present: HashSet<Uuid> = hits.iter().map(|h| h.chunk.document_id).collect();
    // A new document past rank `top_k` cannot beat `top_k` rows already ranked above it, and only
    // fills room when the hits are short: `top_k` additions always suffice.
    let added: Vec<Uuid> = order
        .iter()
        .filter(|id| !present.contains(id))
        .take(f.top_k)
        .copied()
        .collect();
    let base = hits.len();
    let mut rows = hits;
    rows.extend(added_rows(pool, inf, &f, &added, &chunk_of, &scores).await?);
    Ok(fuse_ranks(rows, base, &order, f.top_k))
}

async fn added_rows(
    pool: &sqlx::PgPool,
    inf: &InferenceHandle,
    f: &Fusion<'_>,
    documents: &[Uuid],
    chunk_of: &HashMap<Uuid, Uuid>,
    scores: &HashMap<Uuid, f32>,
) -> Result<Vec<ScoredChunk>> {
    if documents.is_empty() {
        return Ok(Vec::new());
    }
    let chunk_ids: Vec<Uuid> = documents
        .iter()
        .filter_map(|d| chunk_of.get(d).copied())
        .collect();
    let chunks = fetch_chunks(pool, Owners::from(f.tenant), &chunk_ids).await?;
    if chunks.is_empty() {
        return Ok(Vec::new());
    }
    let passages: Vec<String> = chunks
        .iter()
        .map(|c| {
            rerank_passage_doc(
                &c.source,
                c.title.as_deref(),
                &c.metadata,
                &c.text,
                f.doc_prefix,
            )
        })
        .collect();
    let reranked = rerank_batched(inf, f.question, &passages, f.rerank_concurrency).await?;
    Ok(chunks
        .into_iter()
        .zip(reranked)
        .filter(|(_, s)| f.min_rerank_score <= 0.0 || *s >= f.min_rerank_score)
        .map(|(chunk, s)| ScoredChunk {
            scores: Scores {
                dense: None,
                lexical: scores.get(&chunk.document_id).copied(),
                // `f32::MIN` marks a batch the provider failed: unscored, not irrelevant
                rerank: (s > f32::MIN).then_some(s),
            },
            layer: Layer::Tenant,
            chunk,
        })
        .collect())
}

/// Orders `rows` by `1/(K + position)` for the first `base` rows (the ranking being refined) plus
/// `1/(K + rank)` for a document's first row when the document is in `order`. Ties keep the
/// refined ranking's order. Cut to `top_k`.
fn fuse_ranks(
    rows: Vec<ScoredChunk>,
    base: usize,
    order: &[Uuid],
    top_k: usize,
) -> Vec<ScoredChunk> {
    let rank: HashMap<Uuid, usize> = order.iter().enumerate().map(|(i, id)| (*id, i)).collect();
    let mut credited: HashSet<Uuid> = HashSet::new();
    let mut scored: Vec<(f32, ScoredChunk)> = rows
        .into_iter()
        .enumerate()
        .map(|(i, row)| {
            let mut score = if i < base {
                1.0 / (FUSE_K + i as f32)
            } else {
                0.0
            };
            let doc = row.chunk.document_id;
            if let Some(r) = rank.get(&doc)
                && credited.insert(doc)
            {
                score += 1.0 / (FUSE_K + *r as f32);
            }
            (score, row)
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    scored.truncate(top_k);
    scored.into_iter().map(|(_, row)| row).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::search::ChunkText;

    fn row(doc: u128) -> ScoredChunk {
        ScoredChunk {
            chunk: ChunkText {
                chunk_id: Uuid::from_u128(doc + 1000),
                document_id: Uuid::from_u128(doc),
                store_id: Uuid::nil(),
                owner: Uuid::nil(),
                ord: 0,
                text: String::new(),
                page_start: None,
                page_end: None,
                source: String::new(),
                title: None,
                source_id: None,
                source_run: None,
                metadata: serde_json::Map::new(),
                topic_keys: Vec::new(),
            },
            scores: Scores {
                dense: None,
                lexical: None,
                rerank: None,
            },
            layer: Layer::Tenant,
        }
    }

    fn docs(rows: &[ScoredChunk]) -> Vec<u128> {
        rows.iter().map(|r| r.chunk.document_id.as_u128()).collect()
    }

    fn ids(docs: &[u128]) -> Vec<Uuid> {
        docs.iter().map(|d| Uuid::from_u128(*d)).collect()
    }

    #[test]
    fn a_document_ranked_by_both_lists_moves_ahead_of_one_ranked_by_one() {
        let out = fuse_ranks(vec![row(1), row(2), row(3)], 3, &ids(&[3]), 3);
        assert_eq!(docs(&out), vec![3, 1, 2]);
    }

    #[test]
    fn a_lexical_only_document_displaces_the_tail_not_the_head() {
        // 9 is lexical rank 0: 1/60 ties base row 0 (kept first) and beats rows 1 and 2.
        let out = fuse_ranks(vec![row(1), row(2), row(3), row(9)], 3, &ids(&[9]), 3);
        assert_eq!(docs(&out), vec![1, 9, 2]);
    }

    #[test]
    fn a_documents_second_chunk_gets_no_second_lexical_vote() {
        let out = fuse_ranks(vec![row(1), row(2), row(2)], 3, &ids(&[2]), 3);
        assert_eq!(docs(&out), vec![2, 1, 2]);
    }

    #[test]
    fn query_terms_are_stemmed_distinct_and_keep_numbers() {
        assert_eq!(
            query_terms("What are the cranes at dock 4711, crane 4711?"),
            vec!["crane", "dock", "4711"]
        );
        assert!(query_terms("the of and").is_empty());
    }

    #[test]
    fn a_position_round_trips_and_another_format_is_refused() {
        let p = Position {
            horizon: 42,
            committed_at: 1_000,
        };
        assert_eq!(Position::parse(&p.payload()), Some(p));
        assert_eq!(Position::parse("1|42|1000"), None, "another format");
        assert_eq!(Position::parse("garbage"), None);
    }
}
