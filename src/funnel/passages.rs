//! Picks the short passages of each candidate that the cross-encoder reads.
//!
//! The scored passage decides where a document ends up, so two choices are made with care. Which
//! chunks: the one nearest the question, the one that holds its rare terms, and the ones the
//! rewrites agree on. Which part of a chunk: the window that carries most of the question's
//! distinctive terms, cut where a sentence or at least a word ends.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::time::{Duration, Instant};

use futures_util::future::join_all;
use sqlx::PgPool;
use tantivy::tokenizer::{
    Language, LowerCaser, SimpleTokenizer, Stemmer, TextAnalyzer, TokenStream,
};
use unicode_segmentation::UnicodeSegmentation;
use uuid::Uuid;

use super::{Candidate, Degraded, Passage, Stage};
use crate::db::passages::{ChunkBody, ChunkMatch, MAX_TERMS, Scope, chunk_bodies, match_chunks};
use crate::db::search::{ChunkFilter, Owners};
use crate::search::{DenseGroup, is_question_stopword};
use crate::text::normalize;

/// Documents compared in one statement, chunks read in one, and statements in flight at once.
const DOCUMENTS_PER_READ: usize = 500;
const CHUNKS_PER_READ: usize = 1_000;
const READS_AT_ONCE: usize = 4;

/// More passages than this cost the cross-encoder more than they were seen to add.
pub const MAX_PER_DOCUMENT: usize = 3;
/// Tokens of a title that head a passage; a longer one would crowd out the passage itself.
const TITLE_TOKENS: usize = 40;

/// Identifiers, numbers, names and quoted phrases count this much more than plain words.
const DISTINCTIVE: f32 = 2.0;
/// A term only a rewrite has is a guess about the answer's wording: it breaks ties and guides a
/// window where the question's own words are absent, but does not outweigh them.
const FROM_REWRITE: f32 = 0.3;
/// What a term is still worth once the title or an earlier passage of the document showed it.
const ALREADY_SHOWN: f32 = 0.25;
/// Terms read from the question and its rewrites together; a long rewrite stops here.
const TERMS: usize = 128;
/// A quoted phrase of more words than this is a sentence, not a name to match.
const PHRASE_WORDS: usize = 8;
/// A "word" longer than this (a hash, a blob) may be cut inside, every `LONG_WORD / 2` graphemes.
const LONG_WORD: usize = 24;

/// How many passages a document gets, and how long they are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    /// At most this many passages per document (1 to [`MAX_PER_DOCUMENT`]).
    pub per_document: usize,
    /// Tokens of a passage besides its title, estimated for the bge-m3 tokenizer.
    pub window_tokens: usize,
}

impl Default for Shape {
    fn default() -> Self {
        Self {
            per_document: 2,
            window_tokens: 60,
        }
    }
}

/// What the passages are chosen for, and what the caller may read.
#[derive(Debug, Clone, Copy)]
pub struct Request<'a> {
    pub owners: Owners,
    /// The authorised leaves by embedding model, each with the vectors that model made:
    /// `q_vecs[0]` of the question, then one for each rewrite.
    pub groups: &'a [DenseGroup<'a>],
    pub filter: &'a ChunkFilter,
    pub question: &'a str,
    pub rewrites: &'a [String],
    pub shape: Shape,
    /// The database stops every read at this moment.
    pub until: Instant,
}

impl Request<'_> {
    fn left(&self) -> Duration {
        self.until.saturating_duration_since(Instant::now())
    }
}

/// The passages in the candidates' order, a document's best guess first, and what went unread.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Selection {
    pub passages: Vec<Passage>,
    pub degraded: Vec<Degraded>,
}

/// Selects the passages of `candidates`. A document that gives none is counted in
/// [`Selection::degraded`]; a failed read costs only the documents of that read.
pub async fn select(pool: &PgPool, request: Request<'_>, candidates: &[Candidate]) -> Selection {
    let mut listed = HashSet::new();
    let candidates: Vec<&Candidate> = candidates
        .iter()
        .filter(|c| listed.insert(c.document))
        .collect();
    let terms = Terms::new(request.question, request.rewrites);
    let mut failed: HashSet<Uuid> = HashSet::new();

    let matches = read_matches(pool, &request, &candidates, &terms, &mut failed).await;
    let long = matches.values().flatten().filter(|m| m.cut).count();
    let picks = pick_chunks(&candidates, matches, &terms, request.shape.per_document);
    let bodies = read_bodies(pool, &request, &picks, &mut failed).await;

    // Cutting thousands of chunks takes long enough to hold up other requests on this thread.
    let shape = request.shape;
    let passages = tokio::task::spawn_blocking(move || cut(terms, picks, bodies, shape))
        .await
        .unwrap_or_else(|e| {
            tracing::error!(error = %e, "passages: cutting the windows failed");
            failed.extend(candidates.iter().map(|c| c.document));
            Vec::new()
        });

    let read: HashSet<Uuid> = passages.iter().map(|p| p.document).collect();
    let without = candidates
        .iter()
        .filter(|c| !read.contains(&c.document) && !failed.contains(&c.document))
        .count();
    let all = candidates.len();
    let degraded = [
        (failed.len(), "were not read completely: a read failed"),
        (
            without,
            "have no passage: out of scope, filtered out or gone",
        ),
        (long, "are too long to compare whole; their first part was"),
    ]
    .into_iter()
    .filter(|(n, _)| *n > 0)
    .map(|(n, what)| Degraded {
        stage: Stage::Passages,
        reason: format!("{n} of {all} documents {what}"),
    })
    .collect();
    Selection { passages, degraded }
}

/// The documents one statement compares, and the chunks retrieval named for them.
struct Batch {
    documents: Vec<Uuid>,
    named: Vec<Uuid>,
}

async fn read_matches(
    pool: &PgPool,
    request: &Request<'_>,
    candidates: &[&Candidate],
    terms: &Terms,
    failed: &mut HashSet<Uuid>,
) -> HashMap<Uuid, Vec<ChunkMatch>> {
    let texts = terms.for_postgres();
    let batches: Vec<Batch> = candidates
        .chunks(DOCUMENTS_PER_READ)
        .map(|batch| Batch {
            documents: batch.iter().map(|c| c.document).collect(),
            named: batch.iter().filter_map(|c| c.chunk).collect(),
        })
        .collect();
    // Only the group whose leaf holds a document returns it, so its chunks are compared with the
    // vectors of the model that embedded them.
    let reads: Vec<(&DenseGroup<'_>, &Batch)> = request
        .groups
        .iter()
        .flat_map(|group| batches.iter().map(move |batch| (group, batch)))
        .collect();
    let mut matches: HashMap<Uuid, Vec<ChunkMatch>> = HashMap::new();
    for wave in reads.chunks(READS_AT_ONCE) {
        let results = join_all(wave.iter().map(|(group, batch)| {
            let scope = Scope {
                owners: request.owners,
                leaves: group.leaves,
                filter: request.filter,
            };
            match_chunks(
                pool,
                scope,
                &batch.documents,
                &batch.named,
                group.q_vecs,
                &texts,
                request.left(),
            )
        }))
        .await;
        for ((_, batch), result) in wave.iter().zip(results) {
            match result {
                Ok(rows) => {
                    for row in rows {
                        matches.entry(row.document).or_default().push(row);
                    }
                }
                Err(e) => {
                    tracing::warn!(error = %e, "passages: comparing chunks failed");
                    failed.extend(&batch.documents);
                }
            }
        }
    }
    matches
}

async fn read_bodies(
    pool: &PgPool,
    request: &Request<'_>,
    picks: &[(Uuid, Vec<Pick>)],
    failed: &mut HashSet<Uuid>,
) -> HashMap<Uuid, ChunkBody> {
    let leaves: Vec<Uuid> = request
        .groups
        .iter()
        .flat_map(|g| g.leaves.iter().copied())
        .collect();
    let scope = Scope {
        owners: request.owners,
        leaves: &leaves,
        filter: request.filter,
    };
    let (documents, chunks): (Vec<Uuid>, Vec<Uuid>) = picks
        .iter()
        .flat_map(|(document, picks)| picks.iter().map(move |p| (*document, p.chunk)))
        .unzip();
    let reads: Vec<(&[Uuid], &[Uuid])> = documents
        .chunks(CHUNKS_PER_READ)
        .zip(chunks.chunks(CHUNKS_PER_READ))
        .collect();
    let mut bodies = HashMap::new();
    for wave in reads.chunks(READS_AT_ONCE) {
        let results = join_all(
            wave.iter()
                .map(|(_, chunks)| chunk_bodies(pool, scope, chunks, request.left())),
        )
        .await;
        for ((documents, _), result) in wave.iter().zip(results) {
            match result {
                Ok(rows) => bodies.extend(rows.into_iter().map(|b| (b.chunk, b))),
                Err(e) => {
                    tracing::warn!(error = %e, "passages: reading chunk texts failed");
                    failed.extend(*documents);
                }
            }
        }
    }
    bodies
}

/// How much a term found in `with` of `chunks` chunks tells them apart. The chunks counted are the
/// candidates' own: a word they all share says nothing about which of them answers.
fn rarity(chunks: usize, with: usize) -> f32 {
    (1.0 + chunks as f32 / (1 + with) as f32).ln()
}

/// A chosen chunk of a document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Pick {
    chunk: Uuid,
    /// Chosen only because there was room, not because a signal pointed at it.
    spare: bool,
}

fn pick_chunks(
    candidates: &[&Candidate],
    mut matches: HashMap<Uuid, Vec<ChunkMatch>>,
    terms: &Terms,
    per_document: usize,
) -> Vec<(Uuid, Vec<Pick>)> {
    let sent = terms.sent();
    let mut with = vec![0usize; sent.len()];
    let mut chunks = 0;
    for row in matches.values().flatten() {
        chunks += 1;
        for (bit, n) in with.iter_mut().enumerate() {
            *n += usize::from((row.terms >> bit) & 1 == 1);
        }
    }
    let weights: Vec<f32> = sent
        .iter()
        .zip(&with)
        .map(|(term, with)| term.boost * rarity(chunks, *with))
        .collect();
    let distinctive = sent
        .iter()
        .enumerate()
        .filter(|(_, term)| term.boost >= DISTINCTIVE)
        .fold(0i64, |bits, (bit, _)| bits | (1 << bit));
    candidates
        .iter()
        .filter_map(|c| {
            let rows = matches.remove(&c.document)?;
            Some((
                c.document,
                choose(&rows, &weights, distinctive, per_document),
            ))
        })
        .collect()
}

/// The chunks of one document to read, the most promising first.
fn choose(
    chunks: &[ChunkMatch],
    weights: &[f32],
    distinctive: i64,
    per_document: usize,
) -> Vec<Pick> {
    let limit = per_document.clamp(1, MAX_PER_DOCUMENT);
    // Without a usable vector every chunk is equally far and the reading order decides.
    let far = |c: &ChunkMatch, vector: usize| {
        c.distances
            .get(vector)
            .copied()
            .filter(|d| !d.is_nan())
            .unwrap_or(f32::INFINITY)
    };
    let nearer = |a: &ChunkMatch, b: &ChunkMatch, vector: usize| {
        far(a, vector)
            .total_cmp(&far(b, vector))
            .then(a.ord.cmp(&b.ord))
            .then(a.chunk.cmp(&b.chunk))
    };
    let weight = |c: &ChunkMatch| -> f32 {
        weights
            .iter()
            .enumerate()
            .filter(|(bit, _)| (c.terms >> bit) & 1 == 1)
            .map(|(_, w)| w)
            .sum()
    };
    let Some(nearest) = chunks.iter().min_by(|a, b| nearer(a, b, 0)) else {
        return Vec::new();
    };
    let mut order = vec![nearest.chunk];
    // The chunk with the rarest question terms, when it holds more than the nearest one does. It
    // leads when it has an identifier, number or name the nearest lacks: with one passage a
    // document, that is the better evidence.
    let worded = chunks.iter().min_by(|a, b| {
        weight(b)
            .total_cmp(&weight(a))
            .then_with(|| nearer(a, b, 0))
    });
    if let Some(worded) = worded.filter(|w| weight(w) > weight(nearest)) {
        let at = if worded.terms & !nearest.terms & distinctive != 0 {
            0
        } else {
            1
        };
        order.insert(at, worded.chunk);
    }
    // Then the chunks nearest the rewrites, those that most of them agree on first.
    let rewrites = 1..chunks.iter().map(|c| c.distances.len()).max().unwrap_or(0);
    let mut agreed: Vec<(&ChunkMatch, usize, f32)> = Vec::new();
    for vector in rewrites {
        let Some(near) = chunks.iter().min_by(|a, b| nearer(a, b, vector)) else {
            continue;
        };
        let distance = far(near, vector);
        match agreed.iter_mut().find(|(c, _, _)| c.chunk == near.chunk) {
            Some((_, votes, best)) => {
                *votes += 1;
                *best = best.min(distance);
            }
            None => agreed.push((near, 1, distance)),
        }
    }
    agreed.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then(a.2.total_cmp(&b.2))
            .then_with(|| nearer(a.0, b.0, 0))
    });
    for (chunk, _, _) in agreed {
        if !order.contains(&chunk.chunk) {
            order.push(chunk.chunk);
        }
    }
    let mut picks: Vec<Pick> = order
        .iter()
        .take(limit)
        .map(|chunk| Pick {
            chunk: *chunk,
            spare: false,
        })
        .collect();
    // The answer is often in the second nearest chunk; with room left, it is read as well.
    let mut rest: Vec<&ChunkMatch> = chunks
        .iter()
        .filter(|c| !order.contains(&c.chunk))
        .collect();
    rest.sort_by(|a, b| nearer(a, b, 0));
    picks.extend(rest.iter().take(limit - picks.len()).map(|c| Pick {
        chunk: c.chunk,
        spare: true,
    }));
    picks
}

/// Whether `c` belongs to a script written without spaces between words.
fn is_unspaced(c: char) -> bool {
    matches!(c,
        '\u{0E00}'..='\u{0EFF}'     // Thai, Lao
        | '\u{1000}'..='\u{109F}'   // Myanmar
        | '\u{1780}'..='\u{17FF}'   // Khmer
        | '\u{3040}'..='\u{30FF}'   // Hiragana, Katakana
        | '\u{3400}'..='\u{4DBF}'
        | '\u{4E00}'..='\u{9FFF}'
        | '\u{F900}'..='\u{FAFF}'
        | '\u{20000}'..='\u{3FFFF}')
}

/// The words of `text` as byte ranges: runs of letters and digits. Text of a script without spaces
/// gives every pair of neighbouring characters instead, so a shared word shows up as shared pairs.
fn words(text: &str) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut word: Option<usize> = None;
    // The last character of an unspaced run, and whether a pair already holds it.
    let mut last: Option<(usize, bool)> = None;
    for (at, c) in text.char_indices() {
        let unspaced = c.is_alphanumeric() && is_unspaced(c);
        let spaced = c.is_alphanumeric() && !unspaced;
        if !spaced && let Some(start) = word.take() {
            out.push(start..at);
        }
        if !unspaced && let Some((start, false)) = last.take() {
            out.push(start..at);
        }
        if unspaced {
            if let Some((start, _)) = last {
                out.push(start..at + c.len_utf8());
            }
            last = Some((at, last.is_some()));
        } else if spaced && word.is_none() {
            word = Some(at);
        }
    }
    if let Some(start) = word {
        out.push(start..text.len());
    }
    if let Some((start, false)) = last {
        out.push(start..text.len());
    }
    out
}

/// One thing of the question to look for: a word, or several words in a row (an identifier, a
/// date, a quoted name).
#[derive(Debug, Clone, PartialEq)]
struct Term {
    words: Vec<u32>,
    text: String,
    boost: f32,
    /// In the question itself, not only in a rewrite.
    asked: bool,
}

/// Where a term stands in a text.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Hit {
    term: usize,
    at: Range<usize>,
}

struct Terms {
    /// Lowercased and stemmed like the lexical index and `chunks.tsv_english`.
    stemmer: TextAnalyzer,
    stems: HashMap<String, u32>,
    /// Words met in chunks, with their stem's number if the question has it: a word is stemmed
    /// once however many chunks repeat it.
    met: HashMap<String, Option<u32>>,
    all: Vec<Term>,
    /// The terms that begin with a word.
    begin: HashMap<u32, Vec<usize>>,
}

impl Terms {
    fn new(question: &str, rewrites: &[String]) -> Self {
        let mut terms = Terms {
            stemmer: TextAnalyzer::builder(SimpleTokenizer::default())
                .filter(LowerCaser)
                .filter(Stemmer::new(Language::English))
                .build(),
            stems: HashMap::new(),
            met: HashMap::new(),
            all: Vec::new(),
            begin: HashMap::new(),
        };
        terms.read(&normalize(question), true);
        // The most telling terms come first: Postgres is sent a limited number. The sort is
        // stable, so equals keep the question's order.
        terms.all.sort_by(|a, b| b.boost.total_cmp(&a.boost));
        for rewrite in rewrites {
            terms.read(&normalize(rewrite), false);
        }
        for (i, term) in terms.all.iter().enumerate() {
            terms.begin.entry(term.words[0]).or_default().push(i);
        }
        terms
    }

    fn read(&mut self, text: &str, asked: bool) {
        for quoted in text.split(['"', '“', '”']).skip(1).step_by(2) {
            if (2..=PHRASE_WORDS).contains(&words(quoted).len()) {
                self.add(quoted, DISTINCTIVE, asked);
            }
        }
        let mut sentence_starts = true;
        for raw in text.split_whitespace() {
            let starts = sentence_starts;
            sentence_starts = raw.ends_with(['.', '?', '!', ':']);
            let token = raw.trim_matches(|c: char| !c.is_alphanumeric());
            let capitals = token.chars().filter(|c| c.is_uppercase()).count();
            let named = capitals >= 2 || (!starts && token.starts_with(char::is_uppercase));
            let numbered = token.contains(char::is_numeric);
            let parts = words(token);
            let identifier = parts.len() > 1
                && token.contains(['-', '_', '.', '/', '@', ':'])
                && !token.contains(is_unspaced);
            if identifier {
                let telling = named || numbered || token.contains(['_', '.', '/', '@']);
                self.add(token, if telling { DISTINCTIVE } else { 1.0 }, asked);
                // "v2.4.1" and "2.4.1" are the same version.
                if let Some(bare) = token.strip_prefix(['v', 'V']) {
                    if bare.starts_with(|c: char| c.is_ascii_digit()) {
                        self.add(bare, DISTINCTIVE, asked);
                    }
                } else if token.chars().all(|c| c.is_ascii_digit() || c == '.') {
                    self.add(&format!("v{token}"), DISTINCTIVE, asked);
                }
            }
            for part in parts {
                let part = &token[part];
                let single = part.chars().nth(1).is_none();
                // A lone digit means something by itself ("phase 3") but not as a piece of an
                // identifier; a lone letter never does.
                let noise = single
                    && !part.contains(is_unspaced)
                    && (identifier || !part.contains(char::is_numeric));
                if noise || is_question_stopword(&part.to_lowercase()) {
                    continue;
                }
                let telling = !identifier && (named || numbered);
                self.add(part, if telling { DISTINCTIVE } else { 1.0 }, asked);
            }
        }
    }

    fn add(&mut self, text: &str, boost: f32, asked: bool) {
        if self.all.len() >= TERMS {
            return;
        }
        let mut numbers = Vec::new();
        for word in words(text) {
            let stem = self.stem(&text[word]);
            let next = self.stems.len() as u32;
            numbers.push(*self.stems.entry(stem).or_insert(next));
        }
        if numbers.is_empty() || self.all.iter().any(|t| t.words == numbers) {
            return;
        }
        self.all.push(Term {
            words: numbers,
            text: text.to_string(),
            boost: if asked { boost } else { boost * FROM_REWRITE },
            asked,
        });
    }

    fn stem(&mut self, word: &str) -> String {
        let mut stream = self.stemmer.token_stream(word);
        if stream.advance() {
            stream.token().text.clone()
        } else {
            word.to_lowercase()
        }
    }

    /// The question's terms whose presence Postgres reports, in the order of the bits. A script
    /// without spaces is left out: its full-text parser takes a whole clause for one word.
    fn sent(&self) -> Vec<&Term> {
        self.all
            .iter()
            .filter(|t| t.asked && !t.text.contains(is_unspaced))
            .take(MAX_TERMS)
            .collect()
    }

    fn for_postgres(&self) -> Vec<String> {
        self.sent().iter().map(|t| t.text.clone()).collect()
    }

    /// Every place a term stands in `text`, by where it starts.
    fn hits(&mut self, text: &str) -> Vec<Hit> {
        let mut found: Vec<(usize, u32, Range<usize>)> = Vec::new();
        for (n, at) in words(text).into_iter().enumerate() {
            let word = &text[at.clone()];
            let number = match self.met.get(word) {
                Some(number) => *number,
                None => {
                    let stem = self.stem(word);
                    let number = self.stems.get(&stem).copied();
                    self.met.insert(word.to_string(), number);
                    number
                }
            };
            if let Some(number) = number {
                found.push((n, number, at));
            }
        }
        let mut hits = Vec::new();
        for (i, (n, number, at)) in found.iter().enumerate() {
            for &term in self.begin.get(number).into_iter().flatten() {
                let words = &self.all[term].words;
                let whole = words.iter().enumerate().all(|(k, word)| {
                    found
                        .get(i + k)
                        .is_some_and(|(m, other, _)| *m == n + k && other == word)
                });
                if whole {
                    hits.push(Hit {
                        term,
                        at: at.start..found[i + words.len() - 1].2.end,
                    });
                }
            }
        }
        hits
    }
}

/// Estimated tokens of one word, run of spaces or mark. Within 16% of the bge-m3 tokenizer on
/// English, German, Russian, Chinese, Japanese, code and identifiers; Thai is overestimated.
/// Counting exactly would mean tokenizing every chunk to use a sixth of it.
fn tokens(word: &str) -> usize {
    let n = word.chars().count();
    match word.chars().next() {
        None => 0,
        Some(c) if c.is_whitespace() => 0,
        Some(c) if !c.is_alphanumeric() => 1,
        Some(c) if is_unspaced(c) => n,
        Some(_) if word.contains(char::is_numeric) => n.div_ceil(2),
        Some(_) => 1 + (n - 1) / 6,
    }
}

/// The places `text` may be cut, as `(byte offset, tokens up to the next one)`: word boundaries,
/// and between graphemes inside a word too long to keep whole.
fn cuts(text: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for (at, word) in text.split_word_bound_indices() {
        if word.chars().nth(LONG_WORD).is_none() {
            out.push((at, tokens(word)));
            continue;
        }
        let graphemes: Vec<(usize, &str)> = word.grapheme_indices(true).collect();
        for part in graphemes.chunks(LONG_WORD / 2) {
            let start = part[0].0;
            let end = part.last().map_or(start, |(i, g)| i + g.len());
            out.push((at + start, tokens(&word[start..end])));
        }
    }
    out
}

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The first line of a document's passages; `None` for a document without a title.
fn heading(title: Option<&str>) -> Option<String> {
    let title = one_line(title?);
    let mut used = 0;
    let end = cuts(&title)
        .into_iter()
        .find(|(_, tokens)| {
            used += tokens;
            used > TITLE_TOKENS
        })
        .map_or(title.len(), |(at, _)| at);
    let title = title[..end].trim();
    (!title.is_empty()).then(|| title.to_string())
}

/// The chunk text a window is cut from: without page anchors, and without the title a first chunk
/// often repeats, which the passage already starts with.
fn body(text: &str, title: Option<&str>) -> Body {
    let title = title.map(one_line);
    let mut opening = true;
    let mut kept = String::new();
    let mut lines = Vec::new();
    let mut chars = 0;
    for stored in text.split_inclusive('\n') {
        let start = chars;
        chars += stored.chars().count();
        let line = stored.trim();
        if line.starts_with("<!--") && line.ends_with("-->") {
            continue;
        }
        let first = opening && !line.is_empty();
        opening &= line.is_empty();
        if first && title.as_deref() == Some(line.trim_start_matches('#').trim()) {
            continue;
        }
        lines.push((kept.len(), start));
        kept.push_str(stored);
    }
    if kept.trim().is_empty() {
        kept = text.to_string();
        lines = vec![(0, 0)];
    }
    let lead = kept.len() - kept.trim_start().len();
    let opens = lines.partition_point(|(start, _)| *start <= lead) - 1;
    let (start, stored) = lines[opens];
    lines[opens].1 = stored + kept[start..lead].chars().count();
    Body {
        text: kept.trim().to_string(),
        lines: lines[opens..]
            .iter()
            .map(|&(start, stored)| (start.saturating_sub(lead), stored))
            .collect(),
    }
}

/// What [`body`] kept of a chunk.
struct Body {
    text: String,
    /// Where each line kept starts: the byte in `text` and the character in the stored text.
    lines: Vec<(usize, usize)>,
}

impl Body {
    /// The place in the stored text, in characters, of the bytes `at` of `text`, which neither
    /// start nor end with whitespace.
    fn stored(&self, at: Range<usize>) -> Range<usize> {
        let character = |byte: usize| {
            let line = self.lines.partition_point(|(start, _)| *start <= byte) - 1;
            let (start, stored) = self.lines[line];
            stored + self.text[start..byte].chars().count()
        };
        character(at.start)..character(at.end)
    }
}

/// A chunk text being cut into windows that never overlap. Positions are indexes into `starts`.
struct Windows {
    body: Body,
    hits: Vec<Hit>,
    /// Byte offsets of the pieces, then the end of the text.
    starts: Vec<usize>,
    /// Tokens before each piece, then all of them.
    before: Vec<usize>,
    /// The sentence each piece is in.
    sentence: Vec<usize>,
    /// What no window has taken yet.
    free: Vec<Range<usize>>,
}

struct Window {
    /// Its place in the stored text, in characters.
    at: Range<usize>,
    text: String,
    terms: HashSet<usize>,
}

/// What a window is worth: the terms' weights and those the reader has already seen.
struct Worth<'a> {
    terms: &'a [Term],
    weights: &'a [f32],
    shown: &'a HashSet<usize>,
    budget: usize,
}

impl Windows {
    fn new(body: Body, hits: Vec<Hit>) -> Self {
        let text = body.text.as_str();
        let sentences: Vec<usize> = text
            .split_sentence_bound_indices()
            .map(|(at, _)| at)
            .collect();
        let (mut starts, mut before, mut sentence) = (Vec::new(), vec![0], Vec::new());
        let (mut total, mut current) = (0, 0);
        for (at, tokens) in cuts(text) {
            while sentences.get(current + 1).is_some_and(|next| *next <= at) {
                current += 1;
            }
            total += tokens;
            starts.push(at);
            before.push(total);
            sentence.push(current);
        }
        let pieces = starts.len();
        starts.push(text.len());
        Windows {
            body,
            hits,
            starts,
            before,
            sentence,
            free: std::iter::once(0..pieces).collect(),
        }
    }

    fn cost(&self, range: &Range<usize>) -> usize {
        self.before[range.end] - self.before[range.start]
    }

    fn sentence_start(&self, piece: usize) -> usize {
        let own = self.sentence[piece];
        self.sentence.partition_point(|s| *s < own)
    }

    fn sentence_end(&self, piece: usize) -> usize {
        let own = self.sentence[piece];
        self.sentence.partition_point(|s| *s <= own)
    }

    /// The pieces that hold the bytes `at`.
    fn pieces(&self, at: &Range<usize>) -> Range<usize> {
        let first = self.starts.partition_point(|s| *s <= at.start) - 1;
        first..self.starts.partition_point(|s| *s < at.end)
    }

    /// Takes the best window left: the one around the most weight of distinct terms, or without
    /// any term the opening of the longest stretch left. With `fresh`, only a window that shows a
    /// term of the question not shown before counts.
    fn take(&mut self, worth: &Worth<'_>, fresh: bool) -> Option<Window> {
        let (core, room) = match self.best_core(worth, fresh) {
            Some(found) => found,
            None if fresh => return None,
            None => self.opening()?,
        };
        let stretch = self.free.remove(room);
        let window = self.grow(core, &stretch, worth.budget);
        for rest in [stretch.start..window.start, window.end..stretch.end] {
            if self.cost(&rest) > 0 {
                self.free.push(rest);
            }
        }
        self.free.sort_by_key(|r| r.start);
        let terms = self
            .hits
            .iter()
            .filter(|h| {
                let at = self.pieces(&h.at);
                at.start >= window.start && at.end <= window.end
            })
            .map(|h| h.term)
            .collect();
        let (start, end) = (self.starts[window.start], self.starts[window.end]);
        let cut = &self.body.text[start..end];
        let start = end - cut.trim_start().len();
        Some(Window {
            at: self.body.stored(start..start + cut.trim().len()),
            text: one_line(cut),
            terms,
        })
    }

    /// The span from a first to a last term within the budget that is worth most, and the free
    /// stretch it lies in. Equal worth: the tighter span, then the earlier one.
    fn best_core(&self, worth: &Worth<'_>, fresh: bool) -> Option<(Range<usize>, usize)> {
        let mut best: Option<(f32, usize, Range<usize>, usize)> = None;
        for (room, stretch) in self.free.iter().enumerate() {
            let inside: Vec<(usize, Range<usize>)> = self
                .hits
                .iter()
                .map(|h| (h.term, self.pieces(&h.at)))
                .filter(|(_, at)| at.start >= stretch.start && at.end <= stretch.end)
                .collect();
            for (i, (_, first)) in inside.iter().enumerate() {
                let mut core = first.clone();
                let mut held: Vec<usize> = Vec::new();
                let mut value = 0.0;
                for (term, at) in &inside[i..] {
                    let wider = core.start..core.end.max(at.end);
                    if !held.is_empty() && self.cost(&wider) > worth.budget {
                        break;
                    }
                    core = wider;
                    if !held.contains(term) {
                        held.push(*term);
                        value += worth.weights[*term]
                            * if worth.shown.contains(term) {
                                ALREADY_SHOWN
                            } else {
                                1.0
                            };
                    }
                }
                let new = |t: &usize| worth.terms[*t].asked && !worth.shown.contains(t);
                if fresh && !held.iter().any(new) {
                    continue;
                }
                let cost = self.cost(&core);
                if best
                    .as_ref()
                    .is_none_or(|(v, c, _, _)| value > *v || (value == *v && cost < *c))
                {
                    best = Some((value, cost, core, room));
                }
            }
        }
        best.map(|(_, _, core, room)| (core, room))
    }

    fn opening(&self) -> Option<(Range<usize>, usize)> {
        let mut longest: Option<(usize, usize)> = None;
        for (room, stretch) in self.free.iter().enumerate() {
            let cost = self.cost(stretch);
            if cost > longest.map_or(0, |(c, _)| c) {
                longest = Some((cost, room));
            }
        }
        let (_, room) = longest?;
        let mut stretch = self.free[room].clone();
        let first = stretch.find(|p| self.cost(&(*p..p + 1)) > 0)?;
        Some((first..first + 1, room))
    }

    /// Widens `core` inside `room` to whole sentences while they fit, the following one first. A
    /// sentence too long for the budget is cut at words, equally far on both sides.
    fn grow(&self, core: Range<usize>, room: &Range<usize>, budget: usize) -> Range<usize> {
        let mut window = self.sentence_start(core.start).max(room.start)
            ..self.sentence_end(core.end - 1).min(room.end);
        if self.cost(&window) > budget {
            return self.grow_by_words(core, &window, budget);
        }
        loop {
            let before = window.clone();
            if window.end < room.end {
                let wider = window.start..self.sentence_end(window.end).min(room.end);
                if self.cost(&wider) <= budget {
                    window = wider;
                }
            }
            if window.start > room.start {
                let wider = self.sentence_start(window.start - 1).max(room.start)..window.end;
                if self.cost(&wider) <= budget {
                    window = wider;
                }
            }
            if window == before {
                break;
            }
        }
        // A short line beside a long sentence says too little alone: take part of the sentence.
        if self.cost(&window) * 2 < budget {
            window = self.grow_by_words(window, room, budget);
        }
        window
    }

    fn grow_by_words(
        &self,
        mut window: Range<usize>,
        room: &Range<usize>,
        budget: usize,
    ) -> Range<usize> {
        loop {
            let before = window.clone();
            let wider = window.start..window.end + 1;
            if window.end < room.end && self.cost(&wider) <= budget {
                window = wider;
            }
            if window.start > room.start {
                let wider = window.start - 1..window.end;
                if self.cost(&wider) <= budget {
                    window = wider;
                }
            }
            if window == before {
                return window;
            }
        }
    }
}

/// Cuts the windows of every document's chosen chunks.
fn cut(
    mut terms: Terms,
    picks: Vec<(Uuid, Vec<Pick>)>,
    mut bodies: HashMap<Uuid, ChunkBody>,
    shape: Shape,
) -> Vec<Passage> {
    struct Document {
        id: Uuid,
        heading: Option<String>,
        shown: HashSet<usize>,
        chunks: Vec<(Pick, Windows)>,
    }
    let mut with = vec![0usize; terms.all.len()];
    let mut read = 0;
    let mut documents = Vec::with_capacity(picks.len());
    for (id, picks) in picks {
        let mut document = Document {
            id,
            heading: None,
            shown: HashSet::new(),
            chunks: Vec::with_capacity(picks.len()),
        };
        for pick in picks {
            let Some(chunk) = bodies.remove(&pick.chunk) else {
                continue;
            };
            if document.chunks.is_empty() {
                document.heading = heading(chunk.title.as_deref());
                let title = document.heading.as_deref().unwrap_or_default();
                document.shown = terms.hits(title).into_iter().map(|h| h.term).collect();
            }
            let text = body(&chunk.text, chunk.title.as_deref());
            let hits = terms.hits(&text.text);
            read += 1;
            for term in hits.iter().map(|h| h.term).collect::<HashSet<_>>() {
                with[term] += 1;
            }
            document.chunks.push((pick, Windows::new(text, hits)));
        }
        documents.push(document);
    }
    let weights: Vec<f32> = terms
        .all
        .iter()
        .zip(&with)
        .map(|(term, with)| term.boost * rarity(read, *with))
        .collect();

    let limit = shape.per_document.clamp(1, MAX_PER_DOCUMENT);
    let mut passages = Vec::new();
    for mut document in documents {
        let mut shown = document.shown;
        let mut out: Vec<(Uuid, Window)> = Vec::new();
        let mut take = |out: &mut Vec<(Uuid, Window)>,
                        (pick, windows): &mut (Pick, Windows),
                        fresh: bool|
         -> bool {
            if out.len() == limit {
                return false;
            }
            let worth = Worth {
                terms: &terms.all,
                weights: &weights,
                shown: &shown,
                budget: shape.window_tokens.max(1),
            };
            let Some(window) = windows.take(&worth, fresh) else {
                return false;
            };
            shown.extend(&window.terms);
            // Neighbouring chunks overlap, so the same sentences can be cut twice.
            if !window.text.is_empty() && !out.iter().any(|(_, w)| w.text.contains(&window.text)) {
                out.push((pick.chunk, window));
            }
            true
        };
        // One window of every chunk a signal pointed at. When that is a single one, the second
        // passage comes from a spare chunk that holds a term of the question or a rewrite: two
        // parts of one chunk leave the rest of the document unread. Then other parts of the first
        // chunks that show more of the question; then the spare chunks; then whatever is left.
        for chunk in document.chunks.iter_mut().filter(|(p, _)| !p.spare) {
            take(&mut out, chunk, false);
        }
        let worth_reading = |(p, w): &&mut (Pick, Windows)| p.spare && !w.hits.is_empty();
        for chunk in document.chunks.iter_mut().filter(worth_reading) {
            if out.len() >= 2 {
                break;
            }
            take(&mut out, chunk, false);
        }
        for chunk in document.chunks.iter_mut().filter(|(p, _)| !p.spare) {
            while take(&mut out, chunk, true) {}
        }
        for chunk in document.chunks.iter_mut().filter(|(p, _)| p.spare) {
            take(&mut out, chunk, false);
        }
        loop {
            let mut any = false;
            for chunk in &mut document.chunks {
                any |= take(&mut out, chunk, false);
            }
            if !any {
                break;
            }
        }
        passages.extend(out.into_iter().map(|(chunk, window)| Passage {
            document: document.id,
            chunk,
            at: window.at,
            text: match &document.heading {
                Some(heading) => format!("{heading}\n{}", window.text),
                None => window.text,
            },
        }));
    }
    passages
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILLER: &str = "The quarterly newsletter thanks every volunteer for a pleasant season. ";

    fn id(n: u128) -> Uuid {
        Uuid::from_u128(n)
    }

    fn shape(per_document: usize, window_tokens: usize) -> Shape {
        Shape {
            per_document,
            window_tokens,
        }
    }

    /// The passages of one document whose `chunks` were all pointed at by a signal.
    fn passages(
        question: &str,
        rewrites: &[&str],
        title: Option<&str>,
        chunks: &[&str],
        shape: Shape,
    ) -> Vec<String> {
        let all = chunks.len();
        passages_with_spares(question, rewrites, title, chunks, all, shape)
            .into_iter()
            .map(|p| p.text)
            .collect()
    }

    /// [`passages`] when a signal pointed at the first `pointed` chunks only.
    fn passages_with_spares(
        question: &str,
        rewrites: &[&str],
        title: Option<&str>,
        chunks: &[&str],
        pointed: usize,
        shape: Shape,
    ) -> Vec<Passage> {
        let rewrites: Vec<String> = rewrites.iter().map(|r| r.to_string()).collect();
        let picks = (0..chunks.len())
            .map(|n| Pick {
                chunk: id(n as u128),
                spare: n >= pointed,
            })
            .collect();
        let bodies = chunks
            .iter()
            .enumerate()
            .map(|(n, text)| {
                let chunk = id(n as u128);
                let body = ChunkBody {
                    chunk,
                    title: title.map(str::to_string),
                    text: text.to_string(),
                };
                (chunk, body)
            })
            .collect();
        cut(
            Terms::new(question, &rewrites),
            vec![(id(99), picks)],
            bodies,
            shape,
        )
    }

    fn length(text: &str) -> usize {
        cuts(text).iter().map(|(_, n)| n).sum()
    }

    fn chunk(ord: i32, distances: &[f32], terms: i64) -> ChunkMatch {
        ChunkMatch {
            document: id(99),
            chunk: id(ord as u128),
            ord,
            distances: distances.to_vec(),
            terms,
            cut: false,
        }
    }

    fn chosen(chunks: &[ChunkMatch], weights: &[f32], distinctive: i64, n: usize) -> Vec<u128> {
        choose(chunks, weights, distinctive, n)
            .iter()
            .map(|p| p.chunk.as_u128())
            .collect()
    }

    #[test]
    fn the_nearest_chunk_is_chosen_wherever_it_stands() {
        let chunks: Vec<ChunkMatch> = (0..8)
            .map(|ord| chunk(ord, &[if ord == 5 { 0.1 } else { 0.5 }], 0))
            .collect();
        assert_eq!(chosen(&chunks, &[], 0, 1), [5]);
        // With room left the next nearest follow, in reading order when equally near.
        assert_eq!(chosen(&chunks, &[], 0, 3), [5, 0, 1]);
        assert_eq!(chosen(&chunks, &[], 0, 9).len(), MAX_PER_DOCUMENT);
    }

    #[test]
    fn the_chunk_with_the_rare_terms_joins_and_leads_when_they_are_distinctive() {
        let chunks = [
            chunk(0, &[0.1], 0b001),
            chunk(1, &[0.2], 0b001),
            chunk(5, &[0.6], 0b100),
        ];
        let weights = [0.2, 0.2, 3.0];
        assert_eq!(chosen(&chunks, &weights, 0, 2), [0, 5]);
        assert_eq!(chosen(&chunks, &weights, 0b100, 1), [5]);
        // Nothing more than the nearest chunk has: the second nearest takes the room.
        let plain = [chunk(0, &[0.1], 0b1), chunk(1, &[0.2], 0b1)];
        assert_eq!(chosen(&plain, &weights, 0, 2), [0, 1]);
    }

    #[test]
    fn rewrites_choose_the_chunk_most_of_them_agree_on() {
        let chunks = [
            chunk(0, &[0.1, 0.9, 0.9, 0.9], 0),
            chunk(1, &[0.2, 0.1, 0.8, 0.8], 0),
            chunk(2, &[0.9, 0.8, 0.3, 0.3], 0),
        ];
        assert_eq!(chosen(&chunks, &[], 0, 2), [0, 2]);
        assert_eq!(chosen(&chunks, &[], 0, 3), [0, 2, 1]);
    }

    #[test]
    fn a_missing_or_undefined_distance_is_the_farthest() {
        let chunks = [chunk(0, &[f32::NAN], 0), chunk(1, &[0.9], 0)];
        assert_eq!(chosen(&chunks, &[], 0, 1), [1]);
        assert_eq!(
            chosen(&[chunk(3, &[], 0), chunk(2, &[], 0)], &[], 0, 1),
            [2]
        );
        assert!(chosen(&[], &[], 0, 1).is_empty());
    }

    #[test]
    fn the_window_holds_the_matched_terms_and_whole_sentences() {
        let answer = "Berth PORT-4821 reopens on 14 March after the crane repair.";
        let text = format!("{}{answer} {}", FILLER.repeat(20), FILLER.repeat(20));
        let out = passages(
            "When does berth PORT-4821 reopen?",
            &[],
            Some("Harbour log"),
            &[&text],
            shape(1, 60),
        );
        assert_eq!(out.len(), 1);
        let window = out[0].strip_prefix("Harbour log\n").expect("title first");
        assert!(window.contains(answer), "{window}");
        assert!(length(window) <= 60, "{window}");
        assert!(window.starts_with("The quarterly") && window.ends_with("season."));
        // Context on both sides of the match.
        assert!(!window.starts_with("Berth") && !window.ends_with("repair."));
    }

    #[test]
    fn an_identifier_outweighs_repeated_common_words() {
        let common = "The port office reports on port traffic and port fees every week. ";
        let text = format!(
            "{}Case PORT-4821 was settled. {}",
            common.repeat(10),
            FILLER.repeat(10)
        );
        let out = passages(
            "What does the port office report on PORT-4821?",
            &[],
            None,
            &[&text],
            shape(1, 20),
        );
        assert!(out[0].contains("PORT-4821"), "{out:?}");
    }

    #[test]
    fn a_version_matches_with_and_without_its_v() {
        for (asked, written) in [("v2.14.3", "2.14.3"), ("2.14.3", "v2.14.3")] {
            let text = format!(
                "{}Release {written} fixes it. {}",
                FILLER.repeat(9),
                FILLER.repeat(9)
            );
            let out = passages(
                &format!("what changed in {asked}?"),
                &[],
                None,
                &[&text],
                shape(1, 20),
            );
            assert!(out[0].contains(written), "{out:?}");
        }
    }

    #[test]
    fn inflected_words_match() {
        let text = format!("{}Two cranes were inspected. {}", FILLER.repeat(9), FILLER);
        let out = passages("who inspects a crane", &[], None, &[&text], shape(1, 20));
        assert!(out[0].contains("cranes were inspected"), "{out:?}");
    }

    #[test]
    fn a_long_sentence_is_cut_at_words_around_the_match() {
        let text = format!(
            "{}magnetometer {}",
            "alpha ".repeat(300),
            "omega ".repeat(300)
        );
        let out = passages("which magnetometer", &[], None, &[&text], shape(1, 21));
        let words: Vec<&str> = out[0].split(' ').collect();
        assert!(
            words
                .iter()
                .all(|w| ["alpha", "magnetometer", "omega"].contains(w))
        );
        let before = words.iter().filter(|w| **w == "alpha").count();
        let after = words.iter().filter(|w| **w == "omega").count();
        assert!(before > 5 && before.abs_diff(after) <= 1, "{out:?}");
        assert!(length(&out[0]) <= 21);
    }

    #[test]
    fn without_shared_words_the_rewrites_guide_the_window() {
        let answer = "Staff may stay home when a child is ill.";
        let text = format!("{}{answer} {}", FILLER.repeat(9), FILLER.repeat(9));
        let question = "parental absence policy";
        let guided = passages(
            question,
            &["employees stay home with an ill child"],
            None,
            &[&text],
            shape(1, 25),
        );
        assert!(guided[0].contains(answer), "{guided:?}");
        // With nothing to go by: the opening, and with room for more the part after it.
        let numbered: String = (0..40).map(|n| format!("Item {n} is blue. ")).collect();
        let blind = passages(question, &[], None, &[&numbered], shape(2, 20));
        assert_eq!(blind.len(), 2);
        assert!(blind[0].starts_with("Item 0 is blue."), "{blind:?}");
        let last = blind[0].matches("Item").count();
        assert!(
            blind[1].starts_with(&format!("Item {last} is blue.")),
            "{blind:?}"
        );
    }

    #[test]
    fn a_long_chunk_gives_a_second_window_for_what_the_first_lacks() {
        let text = format!(
            "The Aurora budget is 40 crates. {}The Borealis deadline is in May. {}",
            FILLER.repeat(15),
            FILLER.repeat(3)
        );
        let question = "What are the Aurora budget and the Borealis deadline?";
        let out = passages(question, &[], None, &[&text], shape(2, 20));
        assert_eq!(out.len(), 2, "{out:?}");
        let all = out.join("|");
        assert!(all.contains("Aurora budget") && all.contains("Borealis deadline"));
    }

    #[test]
    fn a_passage_knows_its_place_in_the_stored_text() {
        let stored = format!(
            "\n  <!-- page 1 -->\r\n# Größe der Anlage\r\n\r\n  {filler}\n<!-- page 2 -->\n\
             Die Höhe  beträgt\r\n\t7 ½ Meter – 起重机.\n{filler}",
            filler = FILLER.repeat(4)
        );
        let of = |question: &str, title| {
            let chunks = [stored.as_str()];
            passages_with_spares(question, &[], title, &chunks, 1, shape(3, 12))
        };
        for title in [Some("Größe der Anlage"), None] {
            let got = of("Welche Höhe beträgt die Anlage in Meter?", title);
            assert_eq!(got.len(), 3);
            for passage in &got {
                let length = passage.at.end - passage.at.start;
                let there: String = stored.chars().skip(passage.at.start).take(length).collect();
                let text = passage.text.trim_start_matches("Größe der Anlage\n");
                assert_eq!(one_line(&there.replace("<!-- page 2 -->", "")), text);
                assert_eq!(there.trim(), there);
            }
        }
        // a chunk of nothing but what is left out is read as it is
        let only = passages_with_spares("x", &[], None, &[" <!-- é -->"], 1, shape(1, 12));
        assert_eq!(only[0].at, 1..11);
        assert_eq!(only[0].text, "<!-- é -->");
    }

    #[test]
    fn the_second_passage_comes_from_another_chunk_that_says_something() {
        let first = format!(
            "The Aurora budget is 40 crates. {}The curfew is nine. {}",
            FILLER.repeat(15),
            FILLER.repeat(3)
        );
        let question = "What are the deadline and the curfew of the Aurora budget?";
        let chunks_of = |second: &str, n: usize| -> Vec<Uuid> {
            let chunks = [first.as_str(), second];
            passages_with_spares(question, &[], None, &chunks, 1, shape(n, 20))
                .iter()
                .map(|p| p.chunk)
                .collect()
        };
        let telling = format!("{}Its deadline moved to May. {FILLER}", FILLER.repeat(9));
        assert_eq!(chunks_of(&telling, 2), [id(0), id(1)]);
        // With room for a third, the first chunk still shows what its first window lacks.
        assert_eq!(chunks_of(&telling, 3), [id(0), id(1), id(0)]);
        assert_eq!(chunks_of(&telling, 1), [id(0)]);
        // Nothing of the question in the other chunk: the first one has more to say.
        assert_eq!(chunks_of(FILLER, 2), [id(0), id(0)]);
        // Nor does a chunk that only repeats what was read take a place.
        let repeated = "The Aurora budget is 40 crates.";
        assert_eq!(chunks_of(repeated, 2), [id(0), id(0)]);
    }

    #[test]
    fn terms_the_title_shows_do_not_hold_the_window() {
        let text = format!(
            "The Aurora programme began early. {}Its curfew is nine. {}",
            FILLER.repeat(15),
            FILLER.repeat(3)
        );
        let out = passages(
            "What is the curfew of Aurora?",
            &[],
            Some("Aurora"),
            &[&text],
            shape(1, 20),
        );
        assert!(out[0].contains("curfew is nine"), "{out:?}");
    }

    #[test]
    fn overlapping_chunks_do_not_repeat_a_window() {
        let same = "The kiln fires at noon.";
        let out = passages(
            "when does the kiln fire",
            &[],
            None,
            &[same, same],
            shape(3, 60),
        );
        assert_eq!(out, [same]);
    }

    #[test]
    fn page_anchors_and_a_repeated_title_do_not_use_the_window() {
        let text = "<!-- page:3 -->\n# Kiln rules\n\nThe kiln fires at noon.";
        let out = passages(
            "when does it fire",
            &[],
            Some("Kiln rules"),
            &[text],
            shape(1, 60),
        );
        assert_eq!(out, ["Kiln rules\nThe kiln fires at noon."]);
        // A chunk that is nothing but its title still speaks.
        let out = passages("kiln", &[], None, &["# Kiln rules"], shape(1, 60));
        assert_eq!(out, ["# Kiln rules"]);
        // Nothing to say at all.
        assert!(passages("kiln", &[], None, &["  \n "], shape(1, 60)).is_empty());
    }

    #[test]
    fn text_without_spaces_is_matched_and_cut_between_characters() {
        let filler = "\u{4ECA}\u{5929}\u{5929}\u{6C14}\u{5F88}\u{597D}".repeat(40);
        let term = "\u{8D77}\u{91CD}\u{673A}";
        let text = format!("{filler}{term}{filler}");
        let out = passages(&format!("{term}?"), &[], None, &[&text], shape(1, 21));
        assert!(out[0].contains(term), "{out:?}");
        assert!(text.contains(&out[0]));
        assert!((15..=21).contains(&out[0].chars().count()), "{out:?}");
    }

    #[test]
    fn any_text_and_any_budget_give_a_piece_of_the_text() {
        let texts = [
            "e\u{301}\u{302}\u{303} caf\u{e9} na\u{ef}ve \u{1F469}\u{200D}\u{1F680} ok",
            "\u{E01}\u{E32}\u{E23}\u{E15}\u{E23}\u{E27}\u{E08} crane \u{E2A}\u{E2D}\u{E1A}",
            "\u{915}\u{94D}\u{937}\u{93F} crane\u{3002}\u{8D77}\u{91CD}a\u{673A}",
            "crane",
            "\u{202E}crane\u{0} \u{FEFF}--- ???",
        ];
        let blob = "x9\u{e9}".repeat(400);
        for text in texts.into_iter().chain([blob.as_str()]) {
            let flat = one_line(text);
            for budget in 0..12 {
                for n in 1..=3 {
                    let question = "crane caf\u{e9} \u{8D77}\u{91CD}";
                    let out = passages(question, &[], None, &[text], shape(n, budget));
                    assert!(!out.is_empty() && out.len() <= n);
                    assert!(out.iter().all(|p| flat.contains(p.as_str())), "{out:?}");
                }
            }
        }
    }

    #[test]
    fn a_very_long_title_is_shortened() {
        let title = "ledger ".repeat(500);
        let out = passages("kiln", &[], Some(&title), &["The kiln."], shape(1, 60));
        let (head, body) = out[0].split_once('\n').expect("a title line");
        assert!(length(head) <= TITLE_TOKENS && head.ends_with("ledger"));
        assert_eq!(body, "The kiln.");
    }

    #[test]
    fn question_terms_know_what_is_distinctive() {
        let terms = Terms::new(
            "Did Mara Lind close PORT-4821 in the \"north basin\" yesterday?",
            &[],
        );
        let boost = |text: &str| {
            let found = terms.all.iter().find(|t| t.text == text);
            found.map(|t| t.boost)
        };
        for telling in ["Mara", "Lind", "PORT-4821", "north basin"] {
            assert_eq!(boost(telling), Some(DISTINCTIVE), "{telling}");
        }
        for plain in ["close", "4821", "yesterday"] {
            assert_eq!(boost(plain), Some(1.0), "{plain}");
        }
        assert_eq!(boost("the"), None);
        // The telling ones are the first Postgres is asked about.
        assert_eq!(terms.for_postgres()[0], "north basin");
    }
}
