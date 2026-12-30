//! Deterministic evidence-checklist / quote coverage (`STRATA_ASK_CHECKLIST`).
//!
//! Pure functions used by the answer stage after a synthesis answer: split the question into
//! subparts, split source passages into sentences, pick the sentences that cover the subparts'
//! terms, keep the ones the draft does not already cover, and render them as cited bullets
//! (`quotes`) or send only those sentences to one bounded repair call (`repair`). Everything
//! here is deterministic and mirrored byte-for-byte by `eval/enterpriserag/replay_answer.py`
//! (the eval replay compares the two implementations).

use std::collections::HashSet;

/// One numbered prompt source for the checklist: the document number the answer cites (`[n]`)
/// and the text of its included passages (joined by newlines).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChecklistSource {
    pub number: usize,
    pub title: Option<String>,
    pub text: String,
}

/// One uncovered source sentence and the number of the source it came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Evidence {
    pub number: usize,
    pub sentence: String,
}

/// The header under which the checklist bullets are appended (the same header
/// `merge_supplement` writes).
pub const CHECKLIST_HEADER: &str = "Additional details from the sources:";

/// Most sentences kept per source (across all its subparts).
const EVIDENCE_PER_SOURCE: usize = 2;
/// Most evidence sentences kept for one answer.
const EVIDENCE_MAX: usize = 6;

/// Sentence length bounds (characters, after trimming) for evidence candidates.
const SENTENCE_MIN_CHARS: usize = 40;
const SENTENCE_MAX_CHARS: usize = 400;

fn is_stopword(word: &str) -> bool {
    matches!(
        word,
        "a" | "about"
            | "above"
            | "after"
            | "again"
            | "against"
            | "al"
            | "all"
            | "almost"
            | "along"
            | "already"
            | "also"
            | "although"
            | "always"
            | "am"
            | "among"
            | "an"
            | "and"
            | "another"
            | "any"
            | "anyone"
            | "anything"
            | "are"
            | "around"
            | "as"
            | "at"
            | "be"
            | "because"
            | "been"
            | "before"
            | "being"
            | "below"
            | "between"
            | "both"
            | "but"
            | "by"
            | "can"
            | "cannot"
            | "could"
            | "did"
            | "do"
            | "does"
            | "doing"
            | "done"
            | "down"
            | "during"
            | "each"
            | "either"
            | "else"
            | "enough"
            | "etc"
            | "even"
            | "ever"
            | "every"
            | "everything"
            | "few"
            | "for"
            | "from"
            | "further"
            | "had"
            | "has"
            | "have"
            | "having"
            | "he"
            | "her"
            | "here"
            | "hers"
            | "herself"
            | "him"
            | "himself"
            | "his"
            | "how"
            | "however"
            | "i"
            | "if"
            | "in"
            | "into"
            | "is"
            | "it"
            | "its"
            | "itself"
            | "just"
            | "least"
            | "less"
            | "many"
            | "may"
            | "me"
            | "might"
            | "more"
            | "most"
            | "much"
            | "must"
            | "my"
            | "myself"
            | "near"
            | "neither"
            | "no"
            | "nor"
            | "not"
            | "now"
            | "of"
            | "off"
            | "on"
            | "once"
            | "only"
            | "or"
            | "other"
            | "others"
            | "our"
            | "ours"
            | "ourselves"
            | "out"
            | "over"
            | "own"
            | "per"
            | "perhaps"
            | "quite"
            | "rather"
            | "really"
            | "same"
            | "she"
            | "should"
            | "since"
            | "so"
            | "some"
            | "someone"
            | "something"
            | "sometimes"
            | "such"
            | "than"
            | "that"
            | "the"
            | "their"
            | "theirs"
            | "them"
            | "themselves"
            | "then"
            | "there"
            | "therefore"
            | "these"
            | "they"
            | "this"
            | "those"
            | "though"
            | "through"
            | "thus"
            | "to"
            | "too"
            | "under"
            | "unless"
            | "until"
            | "up"
            | "upon"
            | "us"
            | "very"
            | "via"
            | "vs"
            | "was"
            | "we"
            | "were"
            | "what"
            | "whatever"
            | "when"
            | "where"
            | "whether"
            | "which"
            | "while"
            | "who"
            | "whom"
            | "whose"
            | "why"
            | "will"
            | "with"
            | "within"
            | "without"
            | "would"
            | "yet"
            | "you"
            | "your"
            | "yours"
            | "yourself"
            | "yourselves"
    )
}

fn is_token_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '.' | '-' | '$' | '%')
}

fn normalize_dashes(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '\u{2013}' | '\u{2014}' | '\u{2212}' => '-',
            other => other,
        })
        .collect()
}

/// Drop a possessive `'s` / `’s` after a word so `Redwood's` tokenizes as `redwood`, not
/// `redwood` + a stray `s`.
fn strip_possessives(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if (c == '\'' || c == '\u{2019}')
            && i + 1 < chars.len()
            && (chars[i + 1] == 's' || chars[i + 1] == 'S')
            && i > 0
            && chars[i - 1].is_alphanumeric()
            && (i + 2 >= chars.len() || !chars[i + 2].is_alphanumeric())
        {
            i += 2;
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

/// Remove commas between digits (`1,200,000` -> `1200000`).
fn strip_thousands(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    for (i, &c) in chars.iter().enumerate() {
        if c == ','
            && i > 0
            && i + 1 < chars.len()
            && chars[i - 1].is_ascii_digit()
            && chars[i + 1].is_ascii_digit()
        {
            continue;
        }
        out.push(c);
    }
    out
}

/// Byte spans and raw slices of the tokens in `text`: runs of token characters with leading and
/// trailing `.` and `-` trimmed.
fn raw_token_spans(text: &str) -> Vec<(usize, usize, &str)> {
    fn push_trimmed<'a>(
        text: &'a str,
        start: usize,
        end: usize,
        out: &mut Vec<(usize, usize, &'a str)>,
    ) {
        let raw = &text[start..end];
        let mut s = 0usize;
        let mut e = raw.len();
        while s < e {
            let ch = raw[s..].chars().next().expect("char boundary");
            if matches!(ch, '.' | '-') {
                s += ch.len_utf8();
            } else {
                break;
            }
        }
        while e > s {
            let ch = raw[..e].chars().next_back().expect("char boundary");
            if matches!(ch, '.' | '-') {
                e -= ch.len_utf8();
            } else {
                break;
            }
        }
        if s < e {
            out.push((start + s, start + e, &raw[s..e]));
        }
    }

    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (i, c) in text.char_indices() {
        if is_token_char(c) {
            if start.is_none() {
                start = Some(i);
            }
        } else if let Some(s) = start.take() {
            push_trimmed(text, s, i, &mut out);
        }
    }
    if let Some(s) = start {
        push_trimmed(text, s, text.len(), &mut out);
    }
    out
}

const UNIT_SUFFIXES: &[&str] = &[
    "milliseconds",
    "millisecond",
    "msecs",
    "msec",
    "seconds",
    "second",
    "secs",
    "sec",
    "ms",
    "s",
];

fn normalize_decimal(token: &str) -> String {
    if token.matches('.').count() == 1
        && token.chars().all(|c| c.is_ascii_digit() || c == '.')
        && let Some((int_part, frac)) = token.split_once('.')
        && !int_part.is_empty()
        && !frac.is_empty()
    {
        let frac = frac.trim_end_matches('0');
        if frac.is_empty() {
            return int_part.to_string();
        }
        return format!("{int_part}.{frac}");
    }
    token.to_string()
}

fn unit_word(token: &str) -> Option<&'static str> {
    match token {
        "s" | "sec" | "secs" | "second" | "seconds" => Some("s"),
        "ms" | "msec" | "msecs" | "millisecond" | "milliseconds" => Some("ms"),
        _ => None,
    }
}

fn split_number_unit(token: &str) -> Option<(&str, &'static str)> {
    for suffix in UNIT_SUFFIXES {
        if let Some(prefix) = token.strip_suffix(suffix) {
            if prefix.is_empty()
                || !prefix.chars().any(|c| c.is_ascii_digit())
                || !prefix.chars().all(|c| c.is_ascii_digit() || c == '.')
                || prefix.matches('.').count() > 1
                || prefix.starts_with('.')
                || prefix.ends_with('.')
            {
                continue;
            }
            let unit = if suffix.starts_with('m') { "ms" } else { "s" };
            return Some((prefix, unit));
        }
    }
    None
}

/// Canonical pieces of one raw token: lowercased, thousands separators already removed, currency
/// (`$` -> `usd`), percent (`%` -> `percent`), time units (`s`/`sec`/`seconds` -> `s`,
/// `ms`/`milliseconds` -> `ms`) and trailing decimal zeros (`2.80` -> `2.8`) normalised.
fn canonicalize_token(raw: &str) -> Vec<String> {
    let mut core = raw.to_lowercase();
    let mut percent = false;
    while core.ends_with('%') {
        percent = true;
        core.pop();
    }
    let mut dollar = false;
    while core.starts_with('$') {
        dollar = true;
        core.remove(0);
    }
    if core.is_empty() {
        return Vec::new();
    }
    if let Some((num, unit)) = split_number_unit(&core) {
        let mut out = Vec::new();
        if dollar {
            out.push("usd".to_string());
        }
        out.push(normalize_decimal(num));
        if percent {
            out.push("percent".to_string());
        } else {
            out.push(unit.to_string());
        }
        return out;
    }
    let mut out = Vec::new();
    if dollar {
        out.push("usd".to_string());
    }
    match unit_word(&core) {
        Some(unit) => out.push(unit.to_string()),
        None => out.push(normalize_decimal(&core)),
    }
    if percent {
        out.push("percent".to_string());
    }
    out
}

/// The canonical token sequence of `text` (lowercase, dashes unified, thousands separators and
/// possessives stripped, units normalised). Used for term matching and draft coverage.
pub fn canonical_tokens(text: &str) -> Vec<String> {
    let dashed = normalize_dashes(text);
    let owned = strip_possessives(&dashed);
    let lower = owned.to_lowercase();
    let clean = strip_thousands(&lower);
    let mut out = Vec::new();
    for (_, _, raw) in raw_token_spans(&clean) {
        out.extend(canonicalize_token(raw));
    }
    out
}

/// Byte ranges of quoted spans (backticks, double quotes, paired single quotes) in `text`.
fn quoted_ranges(text: &str) -> Vec<(usize, usize)> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let (pos, c) = chars[i];
        if matches!(c, '`' | '"' | '\'') {
            let prev_alnum = i > 0 && chars[i - 1].1.is_alphanumeric();
            if c == '\'' && prev_alnum {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            let mut found = None;
            while j < chars.len() {
                if chars[j].1 == c {
                    let next_alnum = j + 1 < chars.len() && chars[j + 1].1.is_alphanumeric();
                    if c == '\'' && next_alnum {
                        j += 1;
                        continue;
                    }
                    found = Some(j);
                    break;
                }
                j += 1;
            }
            if let Some(close_idx) = found {
                let content_start = pos + c.len_utf8();
                let content_end = chars[close_idx].0;
                if content_end > content_start {
                    out.push((content_start, content_end));
                }
                i = close_idx + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// The salient (rare, exact) canonical tokens of `text`, deduplicated in order of appearance:
/// tokens with a digit (numbers, dates, identifiers such as `h200-80`), identifiers with `_`,
/// tokens inside quotes or backticks, and capitalised tokens that are not sentence-initial and
/// not stopwords. A unit token (`s`, `ms`, `percent`, `usd`) is salient when adjacent to a
/// numeric token. Used to decide whether a draft already covers a source sentence.
pub fn salient_tokens(text: &str) -> Vec<String> {
    struct Entry {
        pieces: Vec<String>,
        has_digit: bool,
        unit_only: bool,
        mark: bool,
    }
    let dashed = normalize_dashes(text);
    let cleaned = strip_possessives(&strip_thousands(&dashed));
    let quotes = quoted_ranges(&cleaned);
    let spans = raw_token_spans(&cleaned);
    let mut entries: Vec<Entry> = Vec::new();
    for (start, end, raw) in spans {
        let pieces = canonicalize_token(raw);
        if pieces.is_empty() {
            continue;
        }
        let has_digit = raw.chars().any(|c| c.is_ascii_digit());
        let quoted = quotes.iter().any(|&(s, e)| start < e && end > s);
        let starts_upper = raw
            .chars()
            .find(|c| c.is_alphabetic())
            .is_some_and(|c| c.is_uppercase());
        let is_first = entries.is_empty();
        let primary = pieces[0].as_str();
        let proper = starts_upper && !is_first && raw.chars().count() > 1 && !is_stopword(primary);
        let unit_only = pieces
            .iter()
            .all(|p| matches!(p.as_str(), "s" | "ms" | "percent" | "usd"));
        let mark = has_digit || raw.contains('_') || quoted || proper;
        entries.push(Entry {
            pieces,
            has_digit,
            unit_only,
            mark,
        });
    }
    let mut flags: Vec<bool> = entries.iter().map(|e| e.mark).collect();
    for i in 0..entries.len() {
        if entries[i].unit_only
            && ((i > 0 && entries[i - 1].has_digit)
                || (i + 1 < entries.len() && entries[i + 1].has_digit))
        {
            flags[i] = true;
        }
    }
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for (entry, rare) in entries.iter().zip(flags) {
        if !rare {
            continue;
        }
        for piece in &entry.pieces {
            if seen.insert(piece.clone()) {
                out.push(piece.clone());
            }
        }
    }
    out
}

fn has_content_term(text: &str) -> bool {
    canonical_tokens(text).iter().any(|t| {
        !is_stopword(t) && !(t.chars().count() == 1 && !t.chars().all(|c| c.is_ascii_digit()))
    })
}

/// Split `question` into the subparts it asks about: clauses separated by `?`, `;`, `. `,
/// `, and `, ` and `, `, `, `! ` (which also splits comma-separated "what A, B and C"
/// fragments). Fragments with no content terms are dropped and duplicates are removed; when
/// nothing splits the trimmed question is returned as one subpart.
pub fn question_subparts(question: &str) -> Vec<String> {
    const SEPARATORS: &[&str] = &[", and ", " and ", ". ", ", ", "?", ";", "! "];
    fn push_subpart(parts: &mut Vec<String>, raw: &str) {
        let cleaned = raw
            .trim()
            .trim_matches(|c: char| {
                c.is_whitespace() || matches!(c, ',' | ';' | '?' | '!' | '.' | ':')
            })
            .trim();
        if cleaned.is_empty() || !has_content_term(cleaned) {
            return;
        }
        if parts.iter().any(|p| p.eq_ignore_ascii_case(cleaned)) {
            return;
        }
        parts.push(cleaned.to_string());
    }
    let trimmed = question.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut parts: Vec<String> = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < trimmed.len() {
        let rest = &trimmed[i..];
        let matched = SEPARATORS.iter().find_map(|sep| {
            rest.get(..sep.len())
                .filter(|cand| cand.eq_ignore_ascii_case(sep))
                .map(|_| *sep)
        });
        if let Some(sep) = matched {
            push_subpart(&mut parts, &trimmed[start..i]);
            i += sep.len();
            start = i;
        } else {
            let ch = rest.chars().next().expect("char boundary");
            i += ch.len_utf8();
        }
    }
    push_subpart(&mut parts, &trimmed[start..]);
    if parts.is_empty() {
        vec![trimmed.to_string()]
    } else {
        parts
    }
}

const ABBREVIATIONS: &[&str] = &[
    "e.g", "i.e", "etc", "vs", "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "inc", "ltd",
    "co", "corp", "no", "fig", "approx", "dept", "est", "al", "u.s", "u.k", "u.n", "a.m", "p.m",
];

/// True when the `.` at `dot_pos` ends an abbreviation or an initial (`e.g.`, `Dr.`, `U.S.`,
/// `J.`) rather than a sentence.
fn is_abbreviation_dot(text: &str, dot_pos: usize) -> bool {
    let mut start = dot_pos;
    while start > 0 {
        let prev = text[..start].chars().next_back().expect("char boundary");
        if prev.is_alphanumeric() || prev == '.' {
            start -= prev.len_utf8();
        } else {
            break;
        }
    }
    let word = &text[start..dot_pos];
    if word.contains('.') {
        return true;
    }
    let lower = word.to_lowercase();
    if ABBREVIATIONS.contains(&lower.as_str()) {
        return true;
    }
    word.chars().count() == 1 && word.chars().next().is_some_and(|c| c.is_uppercase())
}

fn is_slack_emoji_only(s: &str) -> bool {
    let tokens: Vec<&str> = s.split_whitespace().collect();
    !tokens.is_empty()
        && tokens.iter().all(|t| {
            t.len() >= 3
                && t.starts_with(':')
                && t.ends_with(':')
                && t[1..t.len() - 1]
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '+' | '-'))
        })
}

/// True when `s` is a pipe-delimited table row: two or more non-empty cells separated by `|`,
/// with no backticks (a shell pipeline such as ``Run `psql | grep x | sort` `` is prose) and
/// short cell widths.
fn is_table_row(s: &str) -> bool {
    if s.contains('`') {
        return false;
    }
    let cells: Vec<&str> = s
        .split('|')
        .map(str::trim)
        .filter(|c| !c.is_empty())
        .collect();
    cells.len() >= 2 && cells.iter().all(|c| c.chars().count() <= 40)
}

/// True when `s` starts with a chat timestamp: a bracketed clock (`[09:00]`, `(09:00)`) or a
/// dash-led clock (`09:00 -`). A fact sentence beginning with a bare clock (`09:00 UTC is the
/// backup window`) is prose, not a timestamp artifact.
fn starts_with_timestamp(s: &str) -> bool {
    fn is_clock(candidate: &str) -> bool {
        let chars: Vec<char> = candidate.chars().take(5).collect();
        chars.len() == 5
            && chars[0].is_ascii_digit()
            && chars[1].is_ascii_digit()
            && chars[2] == ':'
            && chars[3].is_ascii_digit()
            && chars[4].is_ascii_digit()
    }
    let t = s.trim_start();
    for (open, close) in [('[', ']'), ('(', ')')] {
        if let Some(rest) = t.strip_prefix(open)
            && is_clock(rest)
            && rest.chars().nth(5) == Some(close)
        {
            return true;
        }
    }
    if is_clock(t) {
        let after: String = t.chars().skip(5).collect();
        let after = after.trim_start();
        if after.starts_with('-') || after.starts_with('–') || after.starts_with('—') {
            return true;
        }
    }
    false
}

/// True when the text after a chat speaker is a non-word reaction payload: empty, `+1`/`-1`,
/// or emoji-only (no alphanumeric characters).
fn is_reaction_payload(rest: &str) -> bool {
    let r = rest.trim();
    if r.is_empty() || is_slack_emoji_only(r) || !r.chars().any(|c| c.is_alphanumeric()) {
        return true;
    }
    let first = r
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_end_matches(|c: char| matches!(c, '.' | ',' | '!' | '?'));
    first == "+1" || first == "-1"
}

/// Chat/system noise rather than source prose: horizontal rules (`---`), table rows,
/// emoji-only or Slack-emoji-code lines, bracketed/dash-led chat timestamps, and chat speaker
/// reactions (`mike: +1 ...`, `mike: 👍`). A backticked shell pipeline, a sentence beginning
/// with a clock (`09:00 UTC is ...`), a year-led sentence (`(2024) ...`) and a lowercase
/// speaker with a word payload (`total: +12% ...`) are prose and kept.
fn is_chat_noise(sentence: &str) -> bool {
    let s = sentence.trim();
    if s.is_empty() {
        return true;
    }
    let rule_chars = s
        .chars()
        .filter(|c| matches!(c, '-' | '*' | '_' | '='))
        .count();
    if rule_chars >= 3
        && s.chars()
            .all(|c| matches!(c, '-' | '*' | '_' | '=') || c.is_whitespace())
    {
        return true;
    }
    if is_table_row(s) {
        return true;
    }
    if !s.chars().any(|c| c.is_alphanumeric()) || is_slack_emoji_only(s) {
        return true;
    }
    if starts_with_timestamp(s) {
        return true;
    }
    if let Some((speaker, rest)) = s.split_once(':') {
        let speaker = speaker.trim();
        let handle_like = !speaker.is_empty()
            && speaker.len() <= 32
            && speaker.chars().all(|c| {
                c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '_' | '.' | '-')
            });
        if handle_like && is_reaction_payload(rest) {
            return true;
        }
    }
    false
}

fn is_checklist_noise(sentence: &str) -> bool {
    let s = sentence.trim();
    if s.ends_with('✓') || s.ends_with('✔') {
        return true;
    }
    if is_chat_noise(s) {
        return true;
    }
    let s = s.trim_start_matches(['-', '*', '•', ' ']);
    s.starts_with("[ ]")
        || s.starts_with("[x]")
        || s.starts_with("[X]")
        || s.starts_with('☐')
        || s.starts_with('☑')
}

fn push_sentence<'a>(text: &'a str, start: usize, end: usize, out: &mut Vec<&'a str>) {
    let raw = &text[start..end];
    let trimmed = raw
        .trim()
        .trim_start_matches(|c: char| matches!(c, '-' | '*' | '•' | '#' | '>') || c.is_whitespace())
        .trim();
    let count = trimmed.chars().count();
    if (SENTENCE_MIN_CHARS..=SENTENCE_MAX_CHARS).contains(&count) {
        out.push(trimmed);
    }
}

/// Split `text` into sentence candidates: newlines, `;`, `. ` / `! ` / `? ` (abbreviations and
/// initials do not end a sentence). Leading bullet/heading marks are trimmed and only
/// 40–400-character candidates are kept, in order.
pub fn split_sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let (pos, ch) = chars[i];
        let next_char = chars.get(i + 1).map(|&(_, c)| c);
        let boundary = match ch {
            '\n' | '\r' | ';' => Some((pos, pos + ch.len_utf8())),
            '!' | '?' if next_char.is_none_or(|c| c.is_whitespace()) => {
                Some((pos + ch.len_utf8(), pos + ch.len_utf8()))
            }
            '.' if next_char.is_none_or(|c| c.is_whitespace())
                && !is_abbreviation_dot(text, pos) =>
            {
                Some((pos + ch.len_utf8(), pos + ch.len_utf8()))
            }
            _ => None,
        };
        if let Some((end, next)) = boundary {
            push_sentence(text, start, end, &mut out);
            start = next;
        }
        i += 1;
    }
    push_sentence(text, start, text.len(), &mut out);
    out
}

#[derive(Debug, Clone)]
struct Term {
    token: String,
    weight: i32,
    rare: bool,
}

fn content_terms(text: &str) -> Vec<Term> {
    let rare: HashSet<String> = salient_tokens(text).into_iter().collect();
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for token in canonical_tokens(text) {
        if is_stopword(&token)
            || (token.chars().count() == 1 && !token.chars().all(|c| c.is_ascii_digit()))
        {
            continue;
        }
        if !seen.insert(token.clone()) {
            continue;
        }
        let is_rare = rare.contains(&token);
        out.push(Term {
            token,
            weight: if is_rare { 3 } else { 1 },
            rare: is_rare,
        });
    }
    out
}

/// Pick the source sentences that answer the question's subparts. For every `(source, subpart)`
/// each candidate sentence is scored by the distinct content terms of the subpart it shares:
/// rare terms ×3, other content terms ×1, and terms also in the source title ×2. A sentence is
/// eligible only with ≥1 rare/numeric term or with at least 2 of the subpart's content terms;
/// chat or markdown noise is excluded. At most [`EVIDENCE_PER_SOURCE`] sentences per source and
/// [`EVIDENCE_MAX`] in total are kept, deduplicated by `(source number, sentence)` and ordered
/// deterministically by source, subpart and score.
pub fn evidence_sentences(sources: &[ChecklistSource], subparts: &[String]) -> Vec<Evidence> {
    let mut out: Vec<Evidence> = Vec::new();
    let mut seen: HashSet<(usize, String)> = HashSet::new();
    let subpart_terms: Vec<Vec<Term>> = subparts.iter().map(|s| content_terms(s)).collect();
    for source in sources {
        if out.len() >= EVIDENCE_MAX {
            break;
        }
        let title_tokens: HashSet<String> = source
            .title
            .as_deref()
            .map(|t| canonical_tokens(t).into_iter().collect())
            .unwrap_or_default();
        let sentences = split_sentences(&source.text);
        let sentence_tokens: Vec<HashSet<String>> = sentences
            .iter()
            .map(|s| canonical_tokens(s).into_iter().collect())
            .collect();
        let mut chosen_in_source: HashSet<usize> = HashSet::new();
        let mut taken_in_source = 0usize;
        for terms in &subpart_terms {
            if out.len() >= EVIDENCE_MAX || taken_in_source >= EVIDENCE_PER_SOURCE {
                break;
            }
            if terms.is_empty() {
                continue;
            }
            let mut scored: Vec<(i32, usize)> = Vec::new();
            for (idx, tokens) in sentence_tokens.iter().enumerate() {
                if is_checklist_noise(sentences[idx]) {
                    continue;
                }
                let mut matched_content = 0usize;
                let mut matched_rare = 0usize;
                let mut score = 0i32;
                for term in terms {
                    if tokens.contains(&term.token) {
                        matched_content += 1;
                        if term.rare {
                            matched_rare += 1;
                        }
                        let weight = if title_tokens.contains(&term.token) {
                            term.weight * 2
                        } else {
                            term.weight
                        };
                        score += weight;
                    }
                }
                if !(matched_rare >= 1 || matched_content >= 2) {
                    continue;
                }
                scored.push((score, idx));
            }
            scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            for &(_, idx) in &scored {
                if taken_in_source >= EVIDENCE_PER_SOURCE || out.len() >= EVIDENCE_MAX {
                    break;
                }
                if chosen_in_source.contains(&idx) {
                    continue;
                }
                let sentence = sentences[idx].trim().to_string();
                if !seen.insert((source.number, sentence.clone())) {
                    continue;
                }
                chosen_in_source.insert(idx);
                out.push(Evidence {
                    number: source.number,
                    sentence,
                });
                taken_in_source += 1;
            }
        }
    }
    out
}

/// Keep the evidence sentences the draft does not already cover. A sentence is covered when
/// every salient token of the sentence appears among the draft's canonical tokens or when the
/// draft contains the sentence verbatim; ticked/checkbox and chat-noise lines and sentences
/// with no salient token (nothing exact to check) are dropped.
pub fn uncovered_evidence(draft: &str, evidence: &[Evidence]) -> Vec<Evidence> {
    let draft_tokens: HashSet<String> = canonical_tokens(draft).into_iter().collect();
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for ev in evidence {
        let sentence = ev.sentence.trim();
        if sentence.is_empty() || is_checklist_noise(sentence) {
            continue;
        }
        if draft.contains(sentence) {
            continue;
        }
        let salient = salient_tokens(sentence);
        if salient.is_empty() {
            continue;
        }
        if salient.iter().all(|t| draft_tokens.contains(t)) {
            continue;
        }
        if !seen.insert(sentence.to_string()) {
            continue;
        }
        out.push(Evidence {
            number: ev.number,
            sentence: sentence.to_string(),
        });
    }
    out
}

/// Render uncovered evidence as the checklist section (`Additional details from the sources:`
/// then one `- <sentence> [n]` bullet per unique sentence, skipping ticked/checkbox lines).
/// Returns an empty string when nothing remains.
pub fn render_checklist(evidence: &[Evidence]) -> String {
    let mut lines: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for ev in evidence {
        let sentence = ev.sentence.trim();
        if sentence.is_empty() || is_checklist_noise(sentence) {
            continue;
        }
        let key = sentence.to_lowercase();
        if !seen.insert(key) {
            continue;
        }
        lines.push(format!("- {sentence} [{}]", ev.number));
    }
    if lines.is_empty() {
        return String::new();
    }
    format!("{CHECKLIST_HEADER}\n{}", lines.join("\n"))
}

/// The `[n]` / `[n, m]` citation numbers in `text` (same marker syntax as `citation_numbers`
/// in `src/ask.rs`).
fn cited_numbers(text: &str) -> HashSet<usize> {
    let mut out = HashSet::new();
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        let after = &rest[open + 1..];
        let Some(close) = after.find(']') else { break };
        let inner = &after[..close];
        let numbers: Option<Vec<usize>> = inner
            .split(',')
            .map(|s| s.trim().parse::<usize>().ok())
            .collect();
        match numbers {
            Some(numbers) => {
                out.extend(numbers);
                rest = &after[close + 1..];
            }
            None => rest = after,
        }
    }
    out
}

/// The uncovered evidence for `draft_body`: evidence from `sources` for `question`'s subparts,
/// restricted to the source numbers the draft already cites for single-fact questions (so a
/// near-duplicate source's conflicting value is never appended); aggregation questions
/// (`is_aggregation_question`) use every source.
pub fn checklist_uncovered(
    question: &str,
    draft_body: &str,
    sources: &[ChecklistSource],
) -> Vec<Evidence> {
    let filtered: Vec<ChecklistSource> = if crate::ask::is_aggregation_question(question) {
        sources.to_vec()
    } else {
        let allowed = cited_numbers(draft_body);
        sources
            .iter()
            .filter(|s| allowed.contains(&s.number))
            .cloned()
            .collect()
    };
    if filtered.is_empty() {
        return Vec::new();
    }
    let subparts = question_subparts(question);
    let evidence = evidence_sentences(&filtered, &subparts);
    uncovered_evidence(draft_body, &evidence)
}

/// `quotes` mode (`STRATA_ASK_CHECKLIST=quotes`): append the uncovered evidence sentences
/// verbatim under `Additional details from the sources:` with their `[n]` citations, re-attaching
/// the draft's trailing `Short answer:` span. Returns `(answer, fired)`; unchanged and `false`
/// when nothing is uncovered or the draft is blank.
pub fn apply_checklist_quotes(
    question: &str,
    raw_answer: &str,
    sources: &[ChecklistSource],
) -> (String, bool) {
    let (body, span) = crate::ask::split_short_answer(raw_answer);
    if body.trim().is_empty() {
        return (raw_answer.to_string(), false);
    }
    let uncovered = checklist_uncovered(question, &body, sources);
    if uncovered.is_empty() {
        return (raw_answer.to_string(), false);
    }
    let rendered = render_checklist(&uncovered);
    if rendered.is_empty() {
        return (raw_answer.to_string(), false);
    }
    let merged = format!("{}\n\n{rendered}", body.trim_end());
    let out = match span {
        Some(span) => format!("{merged}\nShort answer: {span}"),
        None => merged,
    };
    (out, true)
}

/// The user message of the `repair` mode call: the question, the draft body, then only the
/// uncovered sentences as `- <sentence> [n]` lines.
pub fn checklist_user_message(question: &str, draft_body: &str, uncovered: &[Evidence]) -> String {
    let mut out = format!(
        "Question: {question}\n\nDraft answer:\n{draft_body}\n\nUncovered source sentences (numbered by source):\n"
    );
    for ev in uncovered {
        out.push_str(&format!("- {} [{}]\n", ev.sentence.trim(), ev.number));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(number: usize, title: Option<&str>, text: &str) -> ChecklistSource {
        ChecklistSource {
            number,
            title: title.map(str::to_string),
            text: text.to_string(),
        }
    }

    #[test]
    fn question_subparts_splits_clauses_and_comma_list_fragments() {
        let parts =
            question_subparts("What are the timeout, the retry limit and the backoff policy?");
        assert_eq!(parts.len(), 3, "{parts:?}");
        assert_eq!(parts[0], "What are the timeout");
        assert_eq!(parts[1], "the retry limit");
        assert_eq!(parts[2], "the backoff policy");

        // `, and ` and an interrogative multi-clause question.
        let parts = question_subparts(
            "For the Proxima Bank 429 spike, what caused the throttling and what temporary policy exception did we apply, and how do we verify it?",
        );
        assert_eq!(parts.len(), 4, "{parts:?}");
        assert!(parts[1].contains("throttling"));
        assert!(parts[2].contains("policy exception"));
        assert!(parts[3].contains("verify"));

        // Comma-separated "what A, B and C" fragments.
        let parts = question_subparts("What are the latency, throughput and cost?");
        assert_eq!(parts, vec!["What are the latency", "throughput", "cost"]);

        // Semicolon and sentence boundaries.
        let parts = question_subparts("What is the limit; what is the timeout. What is the rate?");
        assert_eq!(parts.len(), 3, "{parts:?}");

        // A single-fact question falls back to one subpart (without the `?`).
        assert_eq!(
            question_subparts("What is the capital of France?"),
            vec!["What is the capital of France"]
        );
        // Empty / no content terms falls back to the trimmed question.
        assert!(question_subparts("   ").is_empty());
        assert_eq!(question_subparts("the and of"), vec!["the and of"]);
    }

    #[test]
    fn split_sentences_handles_abbreviations_newlines_and_length_bounds() {
        let e_g = "Configure the timeout in the client, e.g. 30 seconds for the default profile. \
The service also retries twice before returning an error to the caller.";
        let sentences = split_sentences(e_g);
        assert_eq!(sentences.len(), 2, "{sentences:?}");
        assert!(sentences[0].contains("e.g. 30 seconds"), "{sentences:?}");
        assert!(!sentences[0].contains("The service"));

        // Initials and titles do not split.
        let initial = "The document was signed by Dr. Jane Smith on behalf of the Platform \
team after review. It takes effect on the first day of the next quarter.";
        let sentences = split_sentences(initial);
        assert_eq!(sentences.len(), 2, "{sentences:?}");
        assert!(sentences[0].contains("Dr. Jane Smith"));

        // Newlines, semicolons, `! ` and `? ` split; leading marks are trimmed.
        let text = "- The storage limit is 50 MiB per document for every tenant workspace;\n\
- The upload timeout is 30 seconds for large documents in the pipeline.\n\
This sentence is far too short. \
This sentence is discarded because it is far too short to be evidence for any answer.\n\
* Is the default stream idle timeout 120 seconds for the production cluster?";
        let sentences = split_sentences(text);
        assert!(
            sentences
                .iter()
                .any(|s| s.starts_with("The storage limit is 50 MiB")),
            "{sentences:?}"
        );
        assert!(
            sentences
                .iter()
                .any(|s| s.starts_with("The upload timeout is 30 seconds")),
            "{sentences:?}"
        );
        assert!(
            sentences
                .iter()
                .any(|s| s.starts_with("Is the default stream idle timeout")),
            "{sentences:?}"
        );
        assert!(
            !sentences
                .iter()
                .any(|s| s.starts_with("This sentence is far too short")),
            "{sentences:?}"
        );

        // Over 400 characters is dropped.
        let long = format!("{} {}.", "word".repeat(100), "tail".repeat(10));
        assert!(split_sentences(&long).is_empty());
    }

    #[test]
    fn salient_tokens_normalise_decimals_ranges_units_identifiers_and_currency() {
        // Decimal trailing zeros.
        assert_eq!(salient_tokens("The latency is 2.80s."), vec!["2.8", "s"]);
        assert_eq!(
            salient_tokens("The latency is 2.8 seconds."),
            vec!["2.8", "s"]
        );
        // Ranges and identifier dashes (en/em dash unified).
        assert_eq!(salient_tokens("The window is 4–6 weeks."), vec!["4-6"]);
        assert_eq!(salient_tokens("It runs on h200–80."), vec!["h200-80"]);
        assert_eq!(salient_tokens("It runs on h200-80."), vec!["h200-80"]);
        // Percent.
        assert_eq!(
            salient_tokens("The error rate is 0.5%."),
            vec!["0.5", "percent"]
        );
        assert_eq!(
            salient_tokens("The error rate is 0.5 percent."),
            vec!["0.5", "percent"]
        );
        // Byte units.
        assert_eq!(salient_tokens("The limit is 10 MiB."), vec!["10", "mib"]);
        // Milliseconds.
        assert_eq!(salient_tokens("The timeout is 500ms."), vec!["500", "ms"]);
        assert_eq!(
            salient_tokens("The timeout is 500 milliseconds."),
            vec!["500", "ms"]
        );
        // Thousands separators and currency.
        assert_eq!(
            salient_tokens("The budget is $1,200 per month."),
            vec!["usd", "1200"]
        );
        assert_eq!(
            salient_tokens("The budget is 1200 USD per month."),
            vec!["1200", "usd"]
        );
        // Proper nouns are salient unless sentence-initial or stopwords.
        let tokens = salient_tokens("The Redwood team uses Postgres.");
        assert!(tokens.contains(&"redwood".to_string()), "{tokens:?}");
        assert!(!tokens.contains(&"the".to_string()), "{tokens:?}");
        // Backticked identifiers and quoted values.
        let tokens = salient_tokens("Set the secret in `stream_idle_timeout_ms` to \"strict\".");
        assert!(
            tokens.contains(&"stream_idle_timeout_ms".to_string()),
            "{tokens:?}"
        );
        assert!(tokens.contains(&"strict".to_string()), "{tokens:?}");
        // Possessives do not leave a stray `s` token.
        assert!(!salient_tokens("Redwood's team is on call.").contains(&"s".to_string()));
    }

    #[test]
    fn uncovered_evidence_matches_normalised_draft_coverage() {
        let evidence = vec![
            Evidence {
                number: 1,
                sentence: "The request timeout is 2.80s for every production workspace."
                    .to_string(),
            },
            Evidence {
                number: 2,
                sentence: "The error budget is 0.5% of all requests in each month.".to_string(),
            },
            Evidence {
                number: 1,
                sentence: "It runs on h200–80 hardware in the compute cluster.".to_string(),
            },
            Evidence {
                number: 2,
                sentence: "The per-upload limit is 10 MiB in the shared workspace.".to_string(),
            },
        ];
        let draft = "The request timeout is 2.8 seconds [1], the error budget is 0.5 percent [2], \
it runs on h200-80 [1], and the per-upload limit is 10 mib [2].";
        assert!(
            uncovered_evidence(draft, &evidence).is_empty(),
            "normalised draft covers every sentence"
        );

        // A missing salient value leaves just that sentence uncovered.
        let partial = "The request timeout is 2.8 seconds [1], the error budget is 0.5 percent [2], \
it runs on h200-80 [1].";
        let uncovered = uncovered_evidence(partial, &evidence);
        assert_eq!(uncovered.len(), 1, "{uncovered:?}");
        assert_eq!(uncovered[0].number, 2);
        assert!(uncovered[0].sentence.contains("10 MiB"));

        // A sentence with no salient token is covered (nothing exact to check).
        let vague = vec![Evidence {
            number: 1,
            sentence: "The team reviewed the proposal and agreed to continue the pilot."
                .to_string(),
        }];
        assert!(uncovered_evidence("something else entirely", &vague).is_empty());
        // Ticked checklist lines are skipped.
        let ticked = vec![Evidence {
            number: 1,
            sentence: "The timeout is 45 seconds for the staging cluster ✓".to_string(),
        }];
        assert!(uncovered_evidence("nothing", &ticked).is_empty());
    }

    #[test]
    fn render_checklist_appends_idempotently_and_skips_ticked_and_duplicates() {
        let evidence = vec![
            Evidence {
                number: 1,
                sentence: "The request timeout is 45 seconds for every production workspace."
                    .to_string(),
            },
            Evidence {
                number: 1,
                sentence: "The request timeout is 45 seconds for every production workspace."
                    .to_string(),
            },
            Evidence {
                number: 2,
                sentence: "The retry limit is 3 attempts per failed request in production ✓"
                    .to_string(),
            },
            Evidence {
                number: 2,
                sentence: "The backoff starts at 250 ms and doubles after each failure."
                    .to_string(),
            },
        ];
        let rendered = render_checklist(&evidence);
        assert!(
            rendered.starts_with("Additional details from the sources:\n"),
            "{rendered}"
        );
        assert_eq!(rendered.matches("- ").count(), 2, "{rendered}");
        assert!(
            rendered.contains(
                "- The request timeout is 45 seconds for every production workspace. [1]"
            )
        );
        assert!(
            rendered.contains("- The backoff starts at 250 ms and doubles after each failure. [2]")
        );
        assert!(!rendered.contains('✓'));

        let sources = vec![source(
            1,
            Some("Workspace Guide"),
            "The request timeout is 45 seconds for every production workspace. \
The backoff policy starts at 250 ms and doubles after each failure in the retry loop.",
        )];
        let draft = "The request timeout is 45 seconds [1].";
        let (out, fired) = apply_checklist_quotes(
            "What is the request timeout and the backoff policy?",
            draft,
            &sources,
        );
        assert!(fired, "{out}");
        assert!(out.starts_with(draft));
        assert!(out.contains("Additional details from the sources:"));
        assert!(
            out.contains(
                "- The backoff policy starts at 250 ms and doubles after each failure in the retry loop. [1]"
            ),
            "{out}"
        );

        // Idempotent: the appended draft now covers every salient token.
        let (again, fired_again) = apply_checklist_quotes(
            "What is the request timeout and the backoff policy?",
            &out,
            &sources,
        );
        assert!(!fired_again);
        assert_eq!(again, out);
    }

    #[test]
    fn evidence_sentences_requires_overlap_dedupes_and_caps() {
        // One source, two subparts: each source yields at most 2 sentences; eligibility requires
        // >= 1 rare/numeric term or >= 60% of the subpart's content terms.
        let text = "The scheduler timeout is 45 seconds for the queue. \
The scheduler retry limit is 3 attempts per job. \
The scheduler timeout also applies to the 30-second background sweep. \
The scheduler timeout for the batch path is 90 seconds by default. \
The scheduler timeout for the interactive path is 15 seconds by default. \
The scheduler timeout for the streaming path is 120 seconds by default. \
The scheduler exposes a metrics endpoint. \
Nothing here matches the subpart at all and it is just filler text.";
        let sources = vec![source(1, Some("Scheduler Guide"), text)];
        let subparts = vec![
            "What is the scheduler timeout?".to_string(),
            "What is the scheduler retry limit?".to_string(),
        ];
        let ev = evidence_sentences(&sources, &subparts);
        assert!(!ev.is_empty(), "{ev:?}");
        assert!(ev.len() <= EVIDENCE_PER_SOURCE, "{ev:?}");
        assert!(ev.iter().any(|e| e.sentence.contains("45 seconds")));
        assert!(ev.iter().any(|e| e.sentence.contains("30-second")));
        assert!(!ev.iter().any(|e| e.sentence.contains("metrics endpoint")));
        assert!(!ev.iter().any(|e| e.sentence.contains("Nothing here")));
        // Every sentence appears once.
        let mut seen = HashSet::new();
        for e in &ev {
            assert!(seen.insert(e.sentence.clone()), "duplicate {}", e.sentence);
        }
        // At most 2 sentences per source even with two subparts.
        let one_subpart = evidence_sentences(&sources, &subparts[..1]);
        assert_eq!(one_subpart.len(), 2, "{one_subpart:?}");
        assert!(
            one_subpart[0].sentence.contains("45 seconds"),
            "{one_subpart:?}"
        );
        assert!(
            one_subpart[1].sentence.contains("30-second"),
            "{one_subpart:?}"
        );

        // Cap at 6 across 30 distinct sources.
        let many: Vec<ChecklistSource> = (1..=30)
            .map(|n| {
                source(
                    n,
                    Some("Guide"),
                    &format!(
                        "The service quota is {n}0 requests per minute for the production cluster."
                    ),
                )
            })
            .collect();
        let ev = evidence_sentences(&many, &["What is the service quota?".to_string()]);
        assert_eq!(ev.len(), EVIDENCE_MAX, "{ev:?}");
        assert_eq!(ev[0].number, 1);
        assert_eq!(ev[EVIDENCE_MAX - 1].number, EVIDENCE_MAX);
    }

    #[test]
    fn evidence_sentences_requires_a_rare_term_or_two_content_terms() {
        // Subpart terms: alpha, beta, gamma, delta, 42 (rare). A sentence matching only one
        // plain content term is ineligible; one matching two plain terms is eligible; a sentence
        // matching only the rare numeric term is eligible.
        let text = "The alpha process runs every morning before the team review. \
The alpha and beta stages happen before the gamma check. \
The alpha limit is 42 requests for every tenant.";
        let sources = vec![source(1, None, text)];
        let subparts = vec!["alpha beta gamma delta 42".to_string()];
        let ev = evidence_sentences(&sources, &subparts);
        assert!(
            !ev.iter().any(|e| e.sentence.contains("runs every morning")),
            "one plain term with no rare term is ineligible: {ev:?}"
        );
        assert!(
            ev.iter().any(|e| e.sentence.contains("42 requests")),
            "numeric term qualifies: {ev:?}"
        );
        assert!(ev.len() <= EVIDENCE_PER_SOURCE, "per-source cap: {ev:?}");
        // An ordinary four-term subpart with no rare term accepts a sentence matching two of
        // its content terms ("deleted", "workspaces").
        let retention = vec![source(
            1,
            Some("Workspace Guide"),
            "Deleted workspaces are retained for 30 days.",
        )];
        let ev = evidence_sentences(
            &retention,
            &["What is the retention policy for deleted workspaces?".to_string()],
        );
        assert_eq!(ev.len(), 1, "{ev:?}");
        assert!(ev[0].sentence.contains("30 days"), "{ev:?}");
    }

    #[test]
    fn is_chat_noise_keeps_valid_facts_and_rejects_chat_junk() {
        for valid in [
            "Run `psql | grep x | sort` to inspect the queue.",
            "09:00 UTC is the backup window.",
            "(2024) The retention review runs in March.",
            "2024. The retention review runs in March.",
            "total: +12% increase in traffic this quarter.",
        ] {
            assert!(!is_chat_noise(valid), "valid prose rejected: {valid}");
        }
        for junk in [
            "---",
            "| key | value |",
            "| quota | 45 GiB | workspace |",
            "[09:00] The backup window starts.",
            "(09:00) The backup window starts.",
            "09:00 - The backup window starts.",
            ":hourglass_flowing_sand:",
            "mike: +1 to pushing full SSO to v1.",
            "mike: 👍",
        ] {
            assert!(is_chat_noise(junk), "junk accepted: {junk}");
        }
    }

    #[test]
    fn evidence_sentences_skips_chat_and_markdown_noise() {
        let text = "---\n\
mike: +1 to pushing full SSO to v1 for the storage quota rollout.\n\
:hourglass_flowing_sand:\n\
[09:30] The storage quota is 45 GiB per workspace for every production tenant.\n\
| quota | 45 GiB | workspace |\n\
The storage quota is 45 GiB per workspace for every production tenant.\n";
        let sources = vec![source(1, None, text)];
        let ev = evidence_sentences(&sources, &["storage quota".to_string()]);
        assert_eq!(ev.len(), 1, "{ev:?}");
        assert!(ev[0].sentence.contains("45 GiB"), "{ev:?}");
        assert!(!ev[0].sentence.contains("mike"), "{ev:?}");
        assert!(!ev[0].sentence.contains("hourglass"), "{ev:?}");
    }

    #[test]
    fn uncovered_evidence_keeps_a_sentence_missing_a_salient_value() {
        let evidence = vec![Evidence {
            number: 1,
            sentence: "The export timeout is 45 seconds for the shared staging workspace and the \
shared staging workspace logs are kept for 30 days in the export bucket."
                .to_string(),
        }];
        // The 30-day value is the only salient gap: the sentence is still uncovered, never
        // skipped by a content-term share heuristic.
        let draft = "The export timeout is 45 seconds for the shared staging workspace and the \
logs are kept in the export bucket.";
        let out = uncovered_evidence(draft, &evidence);
        assert_eq!(out.len(), 1, "{out:?}");
        assert!(out[0].sentence.contains("30 days"));
        // Once the draft states the salient value, the sentence is covered.
        let draft_with_value = "The export timeout is 45 seconds and the logs are kept for 30 \
days in the export bucket.";
        assert!(uncovered_evidence(draft_with_value, &evidence).is_empty());
    }

    #[test]
    fn single_fact_questions_restrict_evidence_to_cited_sources() {
        let sources = vec![
            source(
                1,
                Some("Plan A"),
                "The retention window is 30 days for all workspace backups and the archive \
is purged after 45 days in the primary region.",
            ),
            source(
                2,
                Some("Plan B"),
                "The retention window is 90 days for all workspace backups and the archive \
is purged after 180 days in the primary region.",
            ),
        ];
        let question = "What is the retention window?";
        // Single-fact draft cites [1]: only source 1's evidence is considered (45 days is
        // uncovered; source 2's conflicting 90/180 days are never appended).
        let draft = "The retention window is 30 days [1].";
        let (out, fired) = apply_checklist_quotes(question, draft, &sources);
        assert!(fired, "{out}");
        assert!(out.contains("45 days"), "{out}");
        assert!(!out.contains("90 days"), "{out}");
        assert!(!out.contains("180 days"), "{out}");
        assert!(out.contains("[1]"));
        assert!(!out.contains("[2]"));
        // Without any citation nothing is appended.
        let uncited = "The retention window is 30 days.";
        let (out, fired) = apply_checklist_quotes(question, uncited, &sources);
        assert!(!fired);
        assert_eq!(out, uncited);
        // Aggregation questions use every source (both sources' uncovered days appear).
        let agg = "How many days is the retention window?";
        let draft_agg = "The retention window is 30 days [1].";
        let (out, fired) = apply_checklist_quotes(agg, draft_agg, &sources);
        assert!(fired, "{out}");
        assert!(out.contains("90 days"), "{out}");
        assert!(out.contains("[2]"), "{out}");
    }

    #[test]
    fn checklist_user_message_lists_only_the_uncovered_sentences() {
        let uncovered = vec![
            Evidence {
                number: 2,
                sentence: "The backoff starts at 250 ms.".to_string(),
            },
            Evidence {
                number: 1,
                sentence: "The retry limit is 3 attempts.".to_string(),
            },
        ];
        let msg = checklist_user_message("What is the backoff?", "Draft [1].", &uncovered);
        assert_eq!(
            msg,
            "Question: What is the backoff?\n\nDraft answer:\nDraft [1].\n\nUncovered source sentences (numbered by source):\n- The backoff starts at 250 ms. [2]\n- The retry limit is 3 attempts. [1]\n"
        );
    }
}
