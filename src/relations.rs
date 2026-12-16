//! Typed, directed, weighted relation edges between entities: deterministic extraction of
//! verb-qualified relations from document text and persistence into `entity_relations`.
//!
//! No LLM, no regex: sentences are split on `. ! ? ; \n`, tokenised into lowercased word tokens,
//! and entity mentions are matched as whole-token sequences (greedily longest match). For each
//! pair of consecutive distinct mentions within one sentence, the words strictly between them
//! (at most 10 tokens) are scanned for a curated verb/qualifier or a suffix-heuristic verb.
//! Direction is left -> right, except the passive pattern `X is <verb>ed by Y`, which flips to
//! `Y -> X` with the observed verb form. Strength is the verb confidence plus a small bonus per
//! additional occurrence, capped at 2.0.

use std::collections::{BTreeMap, HashMap};

use serde::Serialize;
use sqlx::PgConnection;
use uuid::Uuid;

use crate::error::Result;
use crate::tenant::Tenant;

/// Maximum number of word tokens strictly between two mentions for them to be related.
const MAX_GAP_TOKENS: usize = 10;
/// Upper bound on a relation's strength.
const MAX_RELATION_STRENGTH: f32 = 2.0;
/// Strength added per additional occurrence of the same (source, target, relation).
const OCCURRENCE_BONUS: f32 = 0.25;
/// Curated strong verb confidence.
const STRONG_VERB_STRENGTH: f32 = 1.0;
/// Suffix-heuristic or uncurated verb confidence.
const WEAK_VERB_STRENGTH: f32 = 0.6;
/// Generic connector (auxiliary/copula) confidence.
const GENERIC_CONNECTOR_STRENGTH: f32 = 0.5;

/// One directed, verb-qualified, weighted relation edge extracted from a document. `source` and
/// `target` are normalised entity keys matching `entities.norm`; `relation` is a lowercase
/// snake_case verb/qualifier.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ExtractedRelation {
    pub source: String,
    pub target: String,
    pub relation: String,
    pub strength: f32,
}

/// One relation edge with `source`/`target` resolved to `entities.id` and its document id.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedRelation {
    pub document_id: Uuid,
    pub source_entity_id: Uuid,
    pub target_entity_id: Uuid,
    pub relation: String,
    pub strength: f32,
}

const STOPWORDS: &[&str] = &[
    "a", "about", "after", "all", "also", "an", "and", "any", "are", "as", "at", "be", "been",
    "before", "being", "between", "both", "but", "by", "can", "could", "did", "do", "does",
    "during", "each", "few", "for", "from", "had", "has", "have", "he", "her", "here", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "just", "may", "might", "more", "most",
    "must", "my", "no", "not", "of", "on", "only", "or", "other", "our", "over", "shall", "she",
    "should", "so", "some", "such", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "those", "through", "to", "too", "under", "very", "was", "we", "were",
    "what", "when", "where", "which", "who", "whom", "why", "will", "with", "within", "without",
    "would", "you", "your",
];

/// Auxiliaries that mark a passive construction when a `by` closes the gap.
const PASSIVE_AUXILIARIES: &[&str] = &["is", "are", "was", "were", "be", "been", "being", "am"];

/// Generic connectors: accepted as a verb between mentions, at lower confidence.
const GENERIC_CONNECTORS: &[&str] = &[
    "is", "are", "was", "were", "has", "have", "had", "be", "been", "being", "do", "does", "did",
    "am",
];

/// Curated English verb lexicon (base forms, common inflections and irregular past forms). An
/// observed token of the text is the relation label; this list only grants it strong confidence
/// (and allows suffix-stripped bases such as `managed -> manage` to be recognised as strong).
const STRONG_VERBS: &[&str] = &[
    "act",
    "add",
    "address",
    "adopt",
    "allocate",
    "allow",
    "answer",
    "approve",
    "archive",
    "assign",
    "attack",
    "authorize",
    "base",
    "block",
    "bring",
    "broke",
    "build",
    "built",
    "buy",
    "bought",
    "call",
    "cancel",
    "cause",
    "certify",
    "change",
    "check",
    "choose",
    "chose",
    "claim",
    "clean",
    "close",
    "collect",
    "come",
    "communicate",
    "compare",
    "complete",
    "configure",
    "confirm",
    "connect",
    "contain",
    "control",
    "convert",
    "copy",
    "cover",
    "create",
    "cut",
    "define",
    "delete",
    "deliver",
    "deploy",
    "depend",
    "describe",
    "design",
    "detect",
    "develop",
    "disable",
    "distribute",
    "document",
    "download",
    "draft",
    "draw",
    "drew",
    "drive",
    "drove",
    "edit",
    "enable",
    "enforce",
    "ensure",
    "evaluate",
    "execute",
    "expand",
    "export",
    "extend",
    "extract",
    "feed",
    "fetch",
    "file",
    "filter",
    "find",
    "fit",
    "fix",
    "follow",
    "forward",
    "found",
    "gave",
    "generate",
    "get",
    "give",
    "got",
    "grant",
    "grew",
    "group",
    "grow",
    "handle",
    "have",
    "held",
    "hit",
    "hold",
    "host",
    "identify",
    "ignore",
    "implement",
    "import",
    "include",
    "increase",
    "index",
    "initiate",
    "install",
    "integrate",
    "introduce",
    "invalidate",
    "invoke",
    "issue",
    "join",
    "keep",
    "kept",
    "knew",
    "know",
    "launch",
    "lead",
    "learn",
    "leave",
    "led",
    "let",
    "limit",
    "link",
    "list",
    "load",
    "lock",
    "log",
    "lose",
    "lost",
    "made",
    "maintain",
    "make",
    "manage",
    "map",
    "mark",
    "match",
    "measure",
    "meet",
    "merge",
    "met",
    "migrate",
    "modify",
    "monitor",
    "move",
    "name",
    "need",
    "notify",
    "obtain",
    "open",
    "operate",
    "optimize",
    "order",
    "organize",
    "override",
    "own",
    "package",
    "paid",
    "parse",
    "patch",
    "pay",
    "perform",
    "persist",
    "pick",
    "plan",
    "point",
    "post",
    "prepare",
    "present",
    "preserve",
    "prevent",
    "print",
    "process",
    "produce",
    "promote",
    "protect",
    "provide",
    "publish",
    "push",
    "put",
    "query",
    "queue",
    "ran",
    "read",
    "receive",
    "recognize",
    "recommend",
    "record",
    "recover",
    "reduce",
    "reference",
    "refresh",
    "register",
    "reject",
    "release",
    "remove",
    "rename",
    "render",
    "replace",
    "reply",
    "report",
    "request",
    "require",
    "reserve",
    "resolve",
    "respond",
    "restart",
    "restore",
    "restrict",
    "return",
    "reveal",
    "review",
    "revoke",
    "rotate",
    "route",
    "run",
    "said",
    "save",
    "saw",
    "scan",
    "schedule",
    "search",
    "see",
    "select",
    "send",
    "sent",
    "separate",
    "serve",
    "set",
    "share",
    "show",
    "shut",
    "sign",
    "sit",
    "skip",
    "sort",
    "spawn",
    "specify",
    "spoke",
    "spread",
    "split",
    "start",
    "stop",
    "store",
    "stream",
    "submit",
    "subscribe",
    "succeed",
    "suggest",
    "summarize",
    "supply",
    "support",
    "sync",
    "take",
    "target",
    "tell",
    "test",
    "told",
    "took",
    "track",
    "train",
    "transform",
    "translate",
    "trigger",
    "trust",
    "try",
    "turn",
    "unpack",
    "update",
    "upload",
    "use",
    "validate",
    "verify",
    "wait",
    "watch",
    "win",
    "won",
    "work",
    "wore",
    "works",
    "wrap",
    "write",
    "wrote",
];

/// Multi-word verb/qualifier phrases mapped to their snake_case relation label.
const QUALIFIER_PHRASES: &[(&[&str], &str, f32)] = &[
    (&["is", "a", "part", "of"], "part_of", 1.0),
    (&["is", "an", "instance", "of"], "instance_of", 1.0),
    (&["is", "based", "on"], "based_on", 1.0),
    (&["is", "part", "of"], "part_of", 1.0),
    (&["is", "a", "member", "of"], "member_of", 1.0),
    (&["is", "a"], "is_a", 0.5),
    (&["is", "an"], "is_a", 0.5),
    (&["part", "of"], "part_of", 1.0),
    (&["depends", "on"], "depends_on", 1.0),
    (&["depends", "upon"], "depends_on", 1.0),
    (&["works", "with"], "works_with", 1.0),
    (&["works", "for"], "works_for", 1.0),
    (&["works", "at"], "works_at", 1.0),
    (&["collaborates", "with"], "collaborates_with", 1.0),
    (&["integrates", "with"], "integrates_with", 1.0),
    (&["based", "on"], "based_on", 1.0),
    (&["belongs", "to"], "belongs_to", 1.0),
    (&["connected", "to"], "connected_to", 1.0),
    (&["connects", "to"], "connects_to", 1.0),
    (&["related", "to"], "related_to", 1.0),
    (&["reports", "to"], "reports_to", 1.0),
    (&["member", "of"], "member_of", 1.0),
    (&["located", "in"], "located_in", 1.0),
    (&["leads", "to"], "leads_to", 1.0),
    (&["responsible", "for"], "responsible_for", 1.0),
    (&["provides", "to"], "provides_to", 1.0),
];

/// Extracts typed, directed, weighted relations between the document's entities. Deterministic
/// and pure. `entities` are the document's `(normalized_name, weight)` pairs as returned by
/// `crate::graph::extract_entities`; only the normalised names take part in matching.
pub fn extract_relations(
    title: Option<&str>,
    text: &str,
    entities: &[(String, f32)],
) -> Vec<ExtractedRelation> {
    let patterns = entity_patterns(entities);
    if patterns.is_empty() {
        return Vec::new();
    }
    let mut aggregate: BTreeMap<(String, String, String), Aggregate> = BTreeMap::new();
    if let Some(title) = title {
        process_sentence(title, &patterns, &mut aggregate);
    }
    for sentence in sentence_slices(text) {
        process_sentence(sentence, &patterns, &mut aggregate);
    }
    aggregate
        .into_iter()
        .map(|((source, target, relation), agg)| {
            let bonus = OCCURRENCE_BONUS * (agg.occurrences.saturating_sub(1) as f32);
            ExtractedRelation {
                source,
                target,
                relation,
                strength: (agg.base + bonus).min(MAX_RELATION_STRENGTH),
            }
        })
        .collect()
}

/// Resolves extracted relations to entity ids, dropping relations whose endpoints are unknown,
/// self-edges and non-positive strengths. Deduplicates per `(source, target, relation)` keeping
/// the maximum strength, ordered deterministically by endpoint ids then relation.
pub fn resolve_relations(
    document_id: Uuid,
    relations: &[ExtractedRelation],
    entity_ids: &HashMap<String, Uuid>,
) -> Vec<ResolvedRelation> {
    let mut resolved: BTreeMap<(Uuid, Uuid, String), f32> = BTreeMap::new();
    for relation in relations {
        if !relation.strength.is_finite() || relation.strength <= 0.0 {
            continue;
        }
        let Some(&source_entity_id) = entity_ids.get(&relation.source) else {
            continue;
        };
        let Some(&target_entity_id) = entity_ids.get(&relation.target) else {
            continue;
        };
        if source_entity_id == target_entity_id {
            continue;
        }
        resolved
            .entry((
                source_entity_id,
                target_entity_id,
                relation.relation.clone(),
            ))
            .and_modify(|existing| *existing = existing.max(relation.strength))
            .or_insert(relation.strength);
    }
    resolved
        .into_iter()
        .map(
            |((source_entity_id, target_entity_id, relation), strength)| ResolvedRelation {
                document_id,
                source_entity_id,
                target_entity_id,
                relation,
                strength,
            },
        )
        .collect()
}

/// Upserts resolved relations for `tenant` in batched `unnest` inserts. A duplicate unique key
/// (same tenant, endpoints, relation and document) keeps the greater strength.
pub async fn upsert_relations(
    conn: &mut PgConnection,
    tenant: Tenant,
    relations: &[ResolvedRelation],
) -> Result<()> {
    const BATCH: usize = 1000;
    for chunk in relations.chunks(BATCH) {
        let source_ids: Vec<Uuid> = chunk.iter().map(|r| r.source_entity_id).collect();
        let target_ids: Vec<Uuid> = chunk.iter().map(|r| r.target_entity_id).collect();
        let relation_names: Vec<String> = chunk.iter().map(|r| r.relation.clone()).collect();
        let strengths: Vec<f32> = chunk.iter().map(|r| r.strength).collect();
        let document_ids: Vec<Uuid> = chunk.iter().map(|r| r.document_id).collect();
        sqlx::query(
            "INSERT INTO entity_relations \
                 (tenant, source_entity_id, target_entity_id, relation, strength, document_id) \
             SELECT $1, u.source_entity_id, u.target_entity_id, u.relation, u.strength, \
                    u.document_id \
             FROM unnest($2::uuid[], $3::uuid[], $4::text[], $5::real[], $6::uuid[]) \
               AS u(source_entity_id, target_entity_id, relation, strength, document_id) \
             ON CONFLICT (tenant, source_entity_id, target_entity_id, relation, document_id) \
             DO UPDATE SET strength = GREATEST(entity_relations.strength, EXCLUDED.strength)",
        )
        .bind(tenant.id())
        .bind(&source_ids)
        .bind(&target_ids)
        .bind(&relation_names)
        .bind(&strengths)
        .bind(&document_ids)
        .execute(&mut *conn)
        .await?;
    }
    Ok(())
}

/// Replaces one document's relations for `tenant`: deletes its existing rows and upserts the
/// freshly extracted ones resolved through `entity_ids` (unresolved norms and self-edges skipped).
pub async fn replace_document_relations(
    conn: &mut PgConnection,
    tenant: Tenant,
    document_id: Uuid,
    relations: &[ExtractedRelation],
    entity_ids: &HashMap<String, Uuid>,
) -> Result<()> {
    sqlx::query("DELETE FROM entity_relations WHERE tenant = $1 AND document_id = $2")
        .bind(tenant.id())
        .bind(document_id)
        .execute(&mut *conn)
        .await?;
    let resolved = resolve_relations(document_id, relations, entity_ids);
    upsert_relations(conn, tenant, &resolved).await
}

struct Token {
    word: String,
    start: usize,
    end: usize,
}

struct EntityPattern {
    tokens: Vec<String>,
    norm: String,
}

struct Mention<'a> {
    norm: &'a str,
    start: usize,
    end: usize,
}

struct VerbMatch {
    relation: String,
    strength: f32,
    passive: bool,
}

struct Aggregate {
    base: f32,
    occurrences: u32,
}

fn sentence_slices(text: &str) -> Vec<&str> {
    let mut sentences = Vec::new();
    let mut start = 0_usize;
    for (index, ch) in text.char_indices() {
        if matches!(ch, '.' | '!' | '?' | ';' | '\n') {
            let piece = &text[start..index];
            if !piece.trim().is_empty() {
                sentences.push(piece);
            }
            start = index + ch.len_utf8();
        }
    }
    if start < text.len() {
        let piece = &text[start..];
        if !piece.trim().is_empty() {
            sentences.push(piece);
        }
    }
    sentences
}

fn tokenize(sentence: &str) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut start = 0_usize;
    for (index, ch) in sentence.char_indices() {
        if ch.is_alphanumeric() {
            if current.is_empty() {
                start = index;
            }
            for lower in ch.to_lowercase() {
                current.push(lower);
            }
        } else if !current.is_empty() {
            let end = index;
            tokens.push(Token {
                word: std::mem::take(&mut current),
                start,
                end,
            });
        }
    }
    if !current.is_empty() {
        let end = sentence.len();
        tokens.push(Token {
            word: current,
            start,
            end,
        });
    }
    for token in &tokens {
        debug_assert!(token.start < token.end, "token spans are non-empty");
    }
    tokens
}

fn entity_patterns(entities: &[(String, f32)]) -> Vec<EntityPattern> {
    let mut unique: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (norm, _weight) in entities {
        let tokens: Vec<String> = tokenize(norm).into_iter().map(|token| token.word).collect();
        if !tokens.is_empty() {
            unique.entry(norm.clone()).or_insert(tokens);
        }
    }
    let mut patterns: Vec<EntityPattern> = unique
        .into_iter()
        .map(|(norm, tokens)| EntityPattern { tokens, norm })
        .collect();
    // Longest token sequence first, ties by norm for determinism (greedy longest match).
    patterns.sort_by(|a, b| {
        b.tokens
            .len()
            .cmp(&a.tokens.len())
            .then_with(|| a.norm.cmp(&b.norm))
    });
    patterns
}

fn find_mentions<'a>(tokens: &[Token], patterns: &'a [EntityPattern]) -> Vec<Mention<'a>> {
    let mut mentions = Vec::new();
    let mut index = 0_usize;
    while index < tokens.len() {
        let matched = patterns.iter().find(|pattern| {
            let len = pattern.tokens.len();
            index + len <= tokens.len()
                && tokens[index..index + len]
                    .iter()
                    .zip(&pattern.tokens)
                    .all(|(token, word)| token.word == *word)
        });
        if let Some(pattern) = matched {
            let end = index + pattern.tokens.len();
            mentions.push(Mention {
                norm: pattern.norm.as_str(),
                start: index,
                end,
            });
            index = end;
        } else {
            index += 1;
        }
    }
    mentions
}

fn process_sentence(
    sentence: &str,
    patterns: &[EntityPattern],
    aggregate: &mut BTreeMap<(String, String, String), Aggregate>,
) {
    let tokens = tokenize(sentence);
    if tokens.len() < 3 {
        return;
    }
    let mentions = find_mentions(&tokens, patterns);
    for pair in mentions.windows(2) {
        let left = &pair[0];
        let right = &pair[1];
        if left.norm == right.norm {
            continue;
        }
        if right.start <= left.end {
            continue;
        }
        let gap_len = right.start - left.end;
        if gap_len == 0 || gap_len > MAX_GAP_TOKENS {
            continue;
        }
        let gap: Vec<&str> = tokens[left.end..right.start]
            .iter()
            .map(|token| token.word.as_str())
            .collect();
        let Some(verb) = detect_verb(&gap) else {
            continue;
        };
        let (source, target) = if verb.passive {
            (right.norm, left.norm)
        } else {
            (left.norm, right.norm)
        };
        if source == target {
            continue;
        }
        let entry = aggregate
            .entry((source.to_string(), target.to_string(), verb.relation))
            .or_insert(Aggregate {
                base: 0.0,
                occurrences: 0,
            });
        entry.base = entry.base.max(verb.strength);
        entry.occurrences = entry.occurrences.saturating_add(1);
    }
}

fn detect_verb(gap: &[&str]) -> Option<VerbMatch> {
    if let Some(passive) = detect_passive(gap) {
        return Some(passive);
    }
    for (start, &word) in gap.iter().enumerate() {
        if let Some((relation, strength)) = match_phrase(&gap[start..]) {
            return Some(VerbMatch {
                relation: relation.to_string(),
                strength,
                passive: false,
            });
        }
        if let Some((relation, strength)) = single_verb(word) {
            return Some(VerbMatch {
                relation,
                strength,
                passive: false,
            });
        }
    }
    None
}

/// Passive pattern `X ... <verb> by Y`: the gap ends with `by` and a verb precedes it.
fn detect_passive(gap: &[&str]) -> Option<VerbMatch> {
    let (last, before) = gap.split_last()?;
    if *last != "by" {
        return None;
    }
    for &word in before.iter().rev() {
        if PASSIVE_AUXILIARIES.contains(&word) {
            continue;
        }
        if let Some((relation, strength)) = single_verb(word) {
            return Some(VerbMatch {
                relation,
                strength,
                passive: true,
            });
        }
    }
    None
}

fn match_phrase(gap: &[&str]) -> Option<(&'static str, f32)> {
    let mut best: Option<(&'static str, f32, usize)> = None;
    for &(words, relation, strength) in QUALIFIER_PHRASES {
        let matches = words.len() <= gap.len()
            && gap[..words.len()]
                .iter()
                .zip(words.iter())
                .all(|(a, b)| a == b);
        if !matches {
            continue;
        }
        let longer = match best {
            Some((_, _, best_len)) => words.len() > best_len,
            None => true,
        };
        if longer {
            best = Some((relation, strength, words.len()));
        }
    }
    best.map(|(relation, strength, _)| (relation, strength))
}

fn single_verb(word: &str) -> Option<(String, f32)> {
    if GENERIC_CONNECTORS.contains(&word) {
        return Some((word.to_string(), GENERIC_CONNECTOR_STRENGTH));
    }
    if STRONG_VERBS.contains(&word) {
        return Some((word.to_string(), STRONG_VERB_STRENGTH));
    }
    suffix_verb_strength(word).map(|strength| (word.to_string(), strength))
}

fn suffix_verb_strength(word: &str) -> Option<f32> {
    let len = word.chars().count();
    if len < 4 || !word.chars().all(|c| c.is_ascii_lowercase()) || STOPWORDS.contains(&word) {
        return None;
    }
    let mut bases: Vec<String> = Vec::new();
    if let Some(stem) = word.strip_suffix("ed")
        && stem.len() >= 2
    {
        bases.push(stem.to_string());
        bases.push(format!("{stem}e"));
        bases.push(format!("{stem}d"));
    } else if let Some(stem) = word.strip_suffix("ing")
        && stem.len() >= 2
    {
        bases.push(stem.to_string());
        bases.push(format!("{stem}e"));
        let bytes = stem.as_bytes();
        if bytes.len() >= 2 && bytes[bytes.len() - 1] == bytes[bytes.len() - 2] {
            bases.push(stem[..stem.len() - 1].to_string());
        }
    } else if let Some(stem) = word.strip_suffix('s')
        && stem.len() >= 2
    {
        bases.push(stem.to_string());
    } else {
        return None;
    }
    if bases
        .iter()
        .any(|base| STRONG_VERBS.contains(&base.as_str()))
    {
        Some(STRONG_VERB_STRENGTH)
    } else {
        Some(WEAK_VERB_STRENGTH)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entities(pairs: &[&str]) -> Vec<(String, f32)> {
        pairs
            .iter()
            .map(|name| ((*name).to_string(), 1.0))
            .collect()
    }

    #[test]
    fn directed_relation_between_entities() {
        let found = extract_relations(
            None,
            "Acme leads Project X.",
            &entities(&["acme", "project x"]),
        );
        assert_eq!(found.len(), 1, "{found:?}");
        let edge = &found[0];
        assert_eq!(edge.source, "acme");
        assert_eq!(edge.target, "project x");
        assert_eq!(edge.relation, "leads");
        assert!(edge.strength > 0.0 && edge.strength <= MAX_RELATION_STRENGTH);
    }

    #[test]
    fn passive_relation_reverses_direction() {
        let found = extract_relations(
            None,
            "Project X is managed by Acme.",
            &entities(&["acme", "project x"]),
        );
        assert_eq!(found.len(), 1, "{found:?}");
        let edge = &found[0];
        assert_eq!(edge.source, "acme");
        assert_eq!(edge.target, "project x");
        assert_eq!(edge.relation, "managed");
        assert!(edge.strength > 0.0);
    }

    #[test]
    fn multi_word_qualifiers_use_snake_case() {
        let found = extract_relations(
            None,
            "Acme works with Globex. Globex depends on Initech.",
            &entities(&["acme", "globex", "initech"]),
        );
        let tuple = |source: &str, target: &str, relation: &str| {
            found
                .iter()
                .any(|e| e.source == source && e.target == target && e.relation == relation)
        };
        assert!(tuple("acme", "globex", "works_with"), "{found:?}");
        assert!(tuple("globex", "initech", "depends_on"), "{found:?}");
        assert_eq!(found.len(), 2, "{found:?}");
    }

    #[test]
    fn dedup_strengthens_and_order_is_deterministic() {
        let ents = entities(&["acme", "project x", "globex"]);
        let text = "Acme leads Project X. Acme leads Project X.";
        let first = extract_relations(None, text, &ents);
        let second = extract_relations(None, text, &ents);
        assert_eq!(first, second, "deterministic");
        assert_eq!(first.len(), 1, "{first:?}");
        let edge = &first[0];
        assert_eq!(edge.relation, "leads");
        assert!(
            (edge.strength - 1.25).abs() < 1e-6,
            "two occurrences: {}",
            edge.strength
        );

        let ordered = extract_relations(None, "Acme uses Globex. Acme leads Project X.", &ents);
        let keys: Vec<(&str, &str)> = ordered
            .iter()
            .map(|e| (e.source.as_str(), e.target.as_str()))
            .collect();
        assert_eq!(keys, vec![("acme", "globex"), ("acme", "project x")]);
    }

    #[test]
    fn no_relation_without_intervening_verb() {
        let ents = entities(&["acme", "project x"]);
        assert!(extract_relations(None, "Acme Project X.", &ents).is_empty());
        assert!(extract_relations(None, "Acme and Project X are here.", &ents).is_empty());
        assert!(extract_relations(None, "Acme. Project X leads here.", &ents).is_empty());
    }

    #[test]
    fn no_self_edge() {
        let found = extract_relations(None, "Acme leads Acme.", &entities(&["acme"]));
        assert!(found.is_empty(), "{found:?}");
    }

    #[test]
    fn resolves_only_known_distinct_endpoints() {
        let source_id = Uuid::now_v7();
        let target_id = Uuid::now_v7();
        let map: HashMap<String, Uuid> = [
            ("acme".to_string(), source_id),
            ("project x".to_string(), target_id),
        ]
        .into_iter()
        .collect();
        let relations = vec![
            ExtractedRelation {
                source: "acme".to_string(),
                target: "project x".to_string(),
                relation: "leads".to_string(),
                strength: 1.0,
            },
            ExtractedRelation {
                source: "acme".to_string(),
                target: "unknown".to_string(),
                relation: "uses".to_string(),
                strength: 1.0,
            },
            ExtractedRelation {
                source: "acme".to_string(),
                target: "acme".to_string(),
                relation: "is".to_string(),
                strength: 1.0,
            },
        ];
        let document_id = Uuid::now_v7();
        let resolved = resolve_relations(document_id, &relations, &map);
        assert_eq!(resolved.len(), 1, "{resolved:?}");
        assert_eq!(resolved[0].document_id, document_id);
        assert_eq!(resolved[0].source_entity_id, source_id);
        assert_eq!(resolved[0].target_entity_id, target_id);
        assert_eq!(resolved[0].relation, "leads");
    }
}
