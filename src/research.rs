//! Opt-in corpus-vocabulary research (`research: true`): one bounded chat call reads the question
//! and the titles/excerpts of the first-pass candidates and writes extra short search queries in
//! the corpus's own vocabulary, which the main search embeds and fuses with the question's lists.
//! Lexical, title and dense lists then have a chance to land a document whose wording differs from
//! the caller's paraphrase. A failed or slow call degrades to the single-pass search.

use crate::clients::chat::ChatMessage;
use crate::error::{Result, StrataError};
use crate::inference::InferenceHandle;

/// How many candidate excerpts the prompt shows: enough to carry the corpus's naming style,
/// bounded so the call stays a short classification-sized prompt.
pub const MAX_CANDIDATES: usize = 8;

/// Longest excerpt per candidate, in chars.
pub const CANDIDATE_CHARS: usize = 240;

/// Most queries accepted from one reply.
pub const MAX_QUERIES: usize = 5;

/// Longest accepted query, in chars.
pub const MAX_QUERY_CHARS: usize = 240;

/// Output budget: five short queries plus JSON punctuation.
pub const RESEARCH_MAX_TOKENS: u32 = 260;

/// Wall-clock bound on the call; past it the query runs without the research lists. Sized for a
/// shared chat provider that is busy with concurrent screening batches (the bench provider
/// timeout is 300 s and a queued research call measured 100-200 s under six concurrent
/// questions): 60 s silently dropped the research lists on the hard rows, which are the rows
/// whose gold document only the research vocabulary reaches.
pub const RESEARCH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(240);

const RESEARCH_PROMPT: &str = "You help search an internal engineering document corpus (channels, \
pull requests, design notes, tickets). A first search used the caller's question. Here are \
candidate documents it found (title and excerpt):
{candidates}

Question:
{question}

The document that actually answers the question may use different wording from the question \
(internal feature names, configuration keys, mechanism names, acronyms, slug-like titles, \
component names). Study the candidate excerpts and write 4 short, diverse search queries (3-12 \
words each) likely to appear verbatim in the answering document. Include concrete terms, \
identifiers or phrases suggested by the candidates rather than repeating the question. Do not \
invent company or product names. Reply with ONLY strict JSON: {\"queries\":[\"...\"]}.";

/// One candidate document shown to the model: title (possibly blank) and excerpt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResearchCandidate {
    pub title: String,
    pub excerpt: String,
}

impl ResearchCandidate {
    /// Build from a raw title and text, collapsing whitespace and bounding the excerpt.
    pub fn from_raw(title: Option<&str>, text: &str) -> Self {
        let title = title
            .unwrap_or("")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let excerpt = if flat.chars().count() > CANDIDATE_CHARS {
            let cut: String = flat.chars().take(CANDIDATE_CHARS).collect();
            format!("{cut}…")
        } else {
            flat
        };
        Self { title, excerpt }
    }

    fn render(&self) -> String {
        if self.title.is_empty() {
            format!("- {}", self.excerpt)
        } else {
            format!("- {}: {}", self.title, self.excerpt)
        }
    }
}

pub fn build_messages(question: &str, candidates: &[ResearchCandidate]) -> Vec<ChatMessage> {
    let shown: Vec<String> = candidates
        .iter()
        .take(MAX_CANDIDATES)
        .map(ResearchCandidate::render)
        .collect();
    let block = if shown.is_empty() {
        "(none)".to_string()
    } else {
        shown.join("\n")
    };
    let content = RESEARCH_PROMPT
        .replace("{candidates}", &block)
        .replace("{question}", question.trim());
    vec![ChatMessage {
        role: "user".to_string(),
        content,
    }]
}

/// Parse the model's reply: the `queries` array of a JSON object (a ```json fence and stray prose
/// tolerated) or a bare JSON array of strings. Blank queries are dropped, duplicates removed, the
/// list capped at `MAX_QUERIES`, and an over-long query rejected. Empty is an error.
pub fn parse(reply: &str) -> Result<Vec<String>> {
    let bad = |m: &str| StrataError::GenerationUnavailable(format!("research: {m}"));
    let raw: Vec<String> = if let Some(arr) = extract_json_array(reply) {
        serde_json::from_str(&arr).map_err(|e| bad(&format!("decode array: {e}")))?
    } else if let Some(start) = reply.find('{')
        && let Some(end) = reply.rfind('}')
        && end > start
    {
        #[derive(serde::Deserialize)]
        struct Raw {
            #[serde(default)]
            queries: Vec<String>,
        }
        let parsed: Raw = serde_json::from_str(&reply[start..=end])
            .map_err(|e| bad(&format!("decode object: {e}")))?;
        parsed.queries
    } else {
        return Err(bad("no JSON selection in reply"));
    };
    let mut out: Vec<String> = Vec::new();
    for q in raw {
        let q = q.split_whitespace().collect::<Vec<_>>().join(" ");
        if q.is_empty() {
            continue;
        }
        if q.chars().count() > MAX_QUERY_CHARS {
            return Err(bad(&format!(
                "query of {} chars exceeds {MAX_QUERY_CHARS}",
                q.chars().count()
            )));
        }
        if out.iter().any(|existing| existing.eq_ignore_ascii_case(&q)) {
            continue;
        }
        out.push(q);
        if out.len() >= MAX_QUERIES {
            break;
        }
    }
    if out.is_empty() {
        return Err(bad("empty queries"));
    }
    Ok(out)
}

/// The first top-level JSON array of strings in the reply (`["a","b"]`), ignoring array fragments
/// inside an object; returns the substring to parse.
fn extract_json_array(reply: &str) -> Option<String> {
    // Only a reply whose non-space prefix starts the array counts: an object reply is parsed by the
    // object branch (its nested "queries" array must not be mistaken for a bare selection).
    let trimmed = reply.trim_start();
    let start_rel = trimmed.find('[')?;
    let before = &trimmed[..start_rel];
    if !before
        .chars()
        .all(|c| c.is_whitespace() || c == '`' || c == 'j' || c == 's' || c == 'o' || c == 'n')
    {
        return None;
    }
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escaped = false;
    for (i, ch) in trimmed[start_rel..].char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(trimmed[start_rel..start_rel + i + 1].to_string());
                }
            }
            _ => {}
        }
    }
    None
}

pub async fn propose(
    inf: &InferenceHandle,
    question: &str,
    candidates: &[ResearchCandidate],
) -> Result<Vec<String>> {
    let messages = build_messages(question, candidates);
    let reply = tokio::time::timeout(RESEARCH_TIMEOUT, inf.chat(&messages, RESEARCH_MAX_TOKENS))
        .await
        .map_err(|_| {
            StrataError::GenerationUnavailable(format!(
                "research timed out after {} s",
                RESEARCH_TIMEOUT.as_secs()
            ))
        })??;
    parse(&reply)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_lists_candidates_and_question() {
        let m = build_messages(
            "who wrote it?",
            &[
                ResearchCandidate::from_raw(Some("Title One"), "first excerpt"),
                ResearchCandidate::from_raw(None, "second excerpt"),
            ],
        );
        assert_eq!(m.len(), 1);
        assert!(m[0].content.contains("- Title One: first excerpt"));
        assert!(m[0].content.contains("- second excerpt"));
        assert!(m[0].content.contains("Question:\nwho wrote it?"));
        assert!(m[0].content.contains("\"queries\""));
        assert!(!m[0].content.contains("{{"));
    }

    #[test]
    fn request_research_flag_defaults_off_and_parses() {
        let plain: crate::query::QueryRequest = serde_json::from_str(r#"{"query":"x"}"#).unwrap();
        assert!(!plain.research);
        let on: crate::query::QueryRequest =
            serde_json::from_str(r#"{"query":"x","research":true}"#).unwrap();
        assert!(on.research);
    }

    #[test]
    fn prompt_caps_candidate_count() {
        let many: Vec<ResearchCandidate> = (0..20)
            .map(|i| ResearchCandidate::from_raw(Some(&format!("t{i}")), "e"))
            .collect();
        let m = build_messages("q", &many);
        assert!(m[0].content.contains("- t7: e"));
        assert!(!m[0].content.contains("- t8: e"));
    }

    #[test]
    fn candidates_are_bounded_and_collapsed() {
        let long = format!("  a\n\n{}", "word ".repeat(100));
        let c = ResearchCandidate::from_raw(Some("  t  t "), &long);
        assert_eq!(c.title, "t t");
        assert!(c.excerpt.chars().count() <= CANDIDATE_CHARS + 1);
        assert!(!c.excerpt.contains('\n'));
    }

    #[test]
    fn parse_object_fenced_and_bare_array() {
        assert_eq!(
            parse(r#"{"queries":["alpha beta","gamma"]}"#).unwrap(),
            ["alpha beta", "gamma"]
        );
        assert_eq!(
            parse("```json\n{\"queries\":[\"x y\"]}\n```").unwrap(),
            ["x y"]
        );
        assert_eq!(
            parse(r#"["one two","three"]"#).unwrap(),
            ["one two", "three"]
        );
    }

    #[test]
    fn parse_dedupes_caps_and_rejects_bad() {
        assert_eq!(
            parse(r#"{"queries":["a","A"," b ","","c","d","e","f"]}"#).unwrap(),
            ["a", "b", "c", "d", "e"]
        );
        assert!(parse(r#"{"queries":[]}"#).is_err());
        assert!(parse("no json here").is_err());
        assert!(parse(&format!(r#"{{"queries":["{}"]}}"#, "x".repeat(300))).is_err());
        assert!(parse(r#"{"queries":["ok"],"extra":1}"#).unwrap() == ["ok"]);
    }
}
