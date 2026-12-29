//! Query expansion (opt-in `expand: true`): one chat-provider call returns a HyDE passage plus three
//! rewrites; each variant gets its own dense list, RRF-fused with the original query's list
//! weighted `ORIGINAL_QUERY_WEIGHT`. Ported from KAG's FULL-mode expansion (kag
//! `src/services/ask_pipeline.py` `EXPAND_PROMPT_TEMPLATE`, `KAG_ASK_DENSE_ORIGINAL_QUERY_WEIGHT`)
//! so the HotpotQA comparison measures the same technique. Lexical search and rerank keep the
//! user's own question.

use crate::clients::chat::ChatMessage;
use crate::error::{Result, StrataError};
use crate::inference::InferenceHandle;

/// Longest a query waits for its expansion (the chat call, slot wait included): past it the query
/// runs with the question alone, as when the chat provider fails. Sized for the worst case of the
/// slow local model: `EXPAND_MAX_TOKENS` (1,400) bounds the reply; the budget leaves room for a
/// slow model and for the one unparseable-reply retry. Wait time is not a concern; cutting a
/// generation short is.
pub const EXPAND_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(240);

/// RRF weight of the original query's dense list among the variants. KAG measured that at 1.0 the
/// four generated variants hold 4 of 5 votes, so a drifted HyDE passage can outvote the user's
/// words. The per-list rerank quota is proportional to this weight: at 2.0 the original dense list
/// received only ~1/10 of a 400-row rerank window (36 rows on ERB), so a gold chunk at exact dense
/// rank 144-600 never reached the cross-encoder even though it was in the 4000-chunk candidate
/// pool. At 5.0 the original list's share rises to ~25% and every rewrite/lexical list still gets a
/// wider absolute quota than before once `STRATA_RERANK_CANDIDATES` is 800.
pub const ORIGINAL_QUERY_WEIGHT: f32 = 25.0;

/// RRF weight of the first dense variant (the HyDE passage) among the variants.
pub const HYDE_QUERY_WEIGHT: f32 = 2.0;

/// RRF weight of every generated variant (HyDE passages and keyword rewrites) other than the
/// original query. Measured on the 94 zero-recall EnterpriseRAG-Bench rows: with 14 variants at
/// weight 1 the original dense list received only 12 % of a 4,000-chunk candidate pool and the
/// pool held the gold document for 55 of the 94 rows; at weight 0.5 the original list receives
/// ~60 % of the pool and the gold document is in the pool for 65 of the 94 (its exact dense rank
/// under the original question alone is within 4,000 for 68 of the 94).
pub const VARIANT_QUERY_WEIGHT: f32 = 0.5;

/// Most HyDE passages one expansion call returns. The measured 2026-12-23 audit of the 94
/// zero-recall rows: four extra hypothetical document excerpts per question moved the exact dense
/// rank of the gold document to the top-100 for 45 of the 94 (40 with one passage), top-800 for
/// 71 (67), top-1,600 for 78 (73) and top-2,400 for 85 (81).
pub const MAX_HYDE_PASSAGES: usize = 2;

pub const MAX_REWRITES: usize = 4;

/// HyDE paragraph + 8 short rewrites, as JSON; generous so the object is never cut mid-string.
/// The measured 2026-12 EnterpriseRAG semantic misses turned on whether one rewrite happened to
/// name the document's own vocabulary (e.g. a snake_case config key); more diverse rewrites give
/// each concept several chances to land inside a dense/title list's head.
pub const EXPAND_MAX_TOKENS: u32 = 1400;

/// Longest accepted variant, in chars: a runaway generation must not become a 10k-token embed.
pub const MAX_VARIANT_CHARS: usize = 2000;

const EXPAND_PROMPT: &str = "Given a user search query, output a JSON object with:
  \"hyde_passages\": an array of two strings, each a DIFFERENT hypothetical document excerpt that would directly answer the query. Each excerpt must read like a passage from a company's internal corpus (a Slack thread, a meeting transcript, a Jira/Linear ticket, an email, a wiki page, or a PR description) and contain the likely exact names, numbers, dates, configuration keys and phrases the real document would use; vary the document type and angle across the two; each 60-120 words.
  \"rewrites\": four diverse short keyword search queries (5-14 words each) that a document answering the query would contain. Cover different angles, one per rewrite:
    - the exact terms of the query restated with likely internal jargon, with acronyms abbreviated or spelled out;
    - likely configuration keys, feature-flag names, metric names or field names the document may define, written in the code style the query implies (e.g. retry_backoff_ms, stream_timeout, feature_flag);
    - a plausible document title as a GitHub pull request, Jira ticket, incident report or design document would be titled;
    - technical synonyms for each key concept in the query;
    - a natural-language sentence the answering document might contain, in the present tense;
    - the question rephrased from the opposite direction (answer first, then the question it resolves);
    - the concrete entities named in the query plus the action or state the query asks about;
    - a shorter, more general query that would still find the topic when the specific wording is wrong.
  Do not invent product or company names that are not in the query; when unsure of a name, describe the concept instead.

Output strict JSON. No prose outside the JSON object.

Query: ";

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Expansion {
    /// The first hypothetical answering excerpt (the pre-existing single-passage field).
    pub hyde_passage: String,
    /// Further hypothetical answering excerpts from the same call (empty for a one-passage reply).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hyde_passages: Vec<String>,
    pub rewrites: Vec<String>,
}

impl Expansion {
    /// Every hypothetical answering excerpt, the first one included, in order.
    pub fn hyde_passages(&self) -> Vec<String> {
        std::iter::once(self.hyde_passage.clone())
            .chain(self.hyde_passages.iter().cloned())
            .collect()
    }

    /// The texts to embed after the original query: HyDE passages first, then the rewrites.
    pub fn variants(&self) -> Vec<String> {
        self.hyde_passages()
            .into_iter()
            .chain(self.rewrites.iter().cloned())
            .collect()
    }
}

/// What `/api/query` reports about expansion when it was requested.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ExpansionInfo {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hyde_passage: Option<String>,
    /// Every HyDE passage returned by the expansion call (the first is `hyde_passage`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hyde_passages: Vec<String>,
    pub rewrites: Vec<String>,
    /// Set when expansion was requested but did not run; the query then used the question alone.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fallback: Option<String>,
    /// Wall time of the chat call (included in `timings_ms.total`).
    pub ms: u64,
}

pub fn build_messages(query: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".to_string(),
        content: format!("{EXPAND_PROMPT}{query}\n"),
    }]
}

/// Parse the model's reply: the outermost `{…}` (tolerates a ```json fence or stray prose),
/// trimmed fields, blank rewrites dropped, at most `MAX_REWRITES`. A missing or blank
/// `hyde_passage` or an over-long variant is an error — the caller falls back to the question.
pub fn parse(reply: &str) -> Result<Expansion> {
    let bad = |m: &str| StrataError::GenerationUnavailable(format!("expansion: {m}"));
    let (Some(start), Some(end)) = (reply.find('{'), reply.rfind('}')) else {
        return Err(bad("no JSON object in reply"));
    };
    if end < start {
        return Err(bad("no JSON object in reply"));
    }
    #[derive(serde::Deserialize)]
    struct Raw {
        #[serde(default)]
        hyde_passage: Option<String>,
        #[serde(default)]
        hyde_passages: Vec<serde_json::Value>,
        #[serde(default)]
        rewrites: Vec<String>,
    }
    let raw: Raw =
        serde_json::from_str(&reply[start..=end]).map_err(|e| bad(&format!("decode: {e}")))?;
    // Accept both shapes: `hyde_passages` (the current prompt, up to MAX_HYDE_PASSAGES) and the
    // single `hyde_passage` string of an older/other provider. A passage entry may be a string or
    // an object carrying the text (`{"doc_type": ..., "text": ...}` — the model sometimes
    // structures it that way despite the prompt asking for strings).
    let passage_text = |v: &serde_json::Value| -> Option<String> {
        if let Some(s) = v.as_str() {
            let s = s.trim();
            return (!s.is_empty()).then(|| s.to_string());
        }
        let obj = v.as_object()?;
        for key in ["text", "content", "passage", "excerpt"] {
            if let Some(s) = obj.get(key).and_then(|x| x.as_str()) {
                let s = s.trim();
                if !s.is_empty() {
                    return Some(s.to_string());
                }
            }
        }
        None
    };
    let mut passages: Vec<String> = raw.hyde_passages.iter().filter_map(&passage_text).collect();
    if let Some(one) = raw.hyde_passage.as_deref() {
        let one = one.trim().to_string();
        if !one.is_empty() && !passages.contains(&one) {
            passages.insert(0, one);
        }
    }
    passages.truncate(MAX_HYDE_PASSAGES);
    let Some(hyde_passage) = passages.first().cloned() else {
        return Err(bad("empty hyde_passage"));
    };
    let rewrites: Vec<String> = raw
        .rewrites
        .iter()
        .map(|r| r.trim().to_string())
        .filter(|r| !r.is_empty())
        .take(MAX_REWRITES)
        .collect();
    let longest = passages
        .iter()
        .chain(&rewrites)
        .map(|s| s.chars().count())
        .max()
        .unwrap_or(0);
    if longest > MAX_VARIANT_CHARS {
        return Err(bad(&format!(
            "variant of {longest} chars exceeds {MAX_VARIANT_CHARS}"
        )));
    }
    Ok(Expansion {
        hyde_passage,
        hyde_passages: passages.into_iter().skip(1).collect(),
        rewrites,
    })
}

/// Retries after an unparseable expansion reply (one retry on the same prompt; plan §3.3). A
/// truncated or malformed JSON reply used to drop the whole expansion and search with the
/// question alone.
pub const EXPAND_PARSE_RETRIES: usize = 1;

/// True when the expansion reply looks like a JSON object attempt (so it was probably cut off
/// mid-JSON and a retry has a chance to complete it). A plain-prose refusal is not retried: the
/// same prompt will produce the same refusal and the call would be wasted.
fn looks_like_json_attempt(reply: &str) -> bool {
    reply.contains('{') || reply.contains("```")
}

pub async fn expand(inf: &InferenceHandle, query: &str) -> Result<Expansion> {
    let messages = build_messages(query);
    let mut last_err: Option<StrataError> = None;
    for attempt in 0..=EXPAND_PARSE_RETRIES {
        let reply = inf.chat(&messages, EXPAND_MAX_TOKENS).await?;
        match parse(&reply) {
            Ok(expansion) => return Ok(expansion),
            Err(err) => {
                if attempt < EXPAND_PARSE_RETRIES && looks_like_json_attempt(&reply) {
                    tracing::warn!(
                        error = %err,
                        "expansion reply could not be parsed; retrying once"
                    );
                } else {
                    last_err = Some(err);
                    break;
                }
                last_err = Some(err);
            }
        }
    }
    Err(last_err.unwrap_or_else(|| {
        StrataError::GenerationUnavailable("expansion: no attempt ran".to_string())
    }))
}

/// Per-list RRF weights for `n_dense` dense lists (list 0 = original query): the original gets
/// `ORIGINAL_QUERY_WEIGHT` only when variants exist, so a non-expanded query is byte-identical.
/// The first variant (the HyDE passage, when expansion ran and at least one further variant
/// exists, `n_dense > 2`) gets `HYDE_QUERY_WEIGHT`: measured on the 94 zero-recall ERB rows it
/// was the best variant on 88 of 94 (its exact gold similarity beat the original question's
/// top-163 threshold on 35 of 45 rows), and at weight 1 its dense list's candidate quota was too
/// shallow to carry its head into the pool.
pub fn dense_weights(n_dense: usize) -> Vec<f32> {
    let mut w = vec![1.0; n_dense];
    if n_dense > 1 {
        w[0] = ORIGINAL_QUERY_WEIGHT;
        for weight in w.iter_mut().skip(1) {
            *weight = VARIANT_QUERY_WEIGHT;
        }
        if n_dense > 2 {
            w[1] = HYDE_QUERY_WEIGHT;
        }
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_is_kags_expansion_prompt_with_the_query_last() {
        let m = build_messages("who wrote Dune?");
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].role, "user");
        assert!(
            m[0].content
                .contains("\"hyde_passages\": an array of two strings")
        );
        assert!(
            m[0].content
                .contains("four diverse short keyword search queries")
        );
        assert!(m[0].content.ends_with("Query: who wrote Dune?\n"));
    }

    #[test]
    fn parse_plain_json() {
        let e = parse(r#"{"hyde_passage":" Frank Herbert wrote Dune. ","rewrites":["a","b","c"]}"#)
            .unwrap();
        assert_eq!(e.hyde_passage, "Frank Herbert wrote Dune.");
        assert!(e.hyde_passages.is_empty());
        assert_eq!(e.rewrites, ["a", "b", "c"]);
        assert_eq!(e.variants(), ["Frank Herbert wrote Dune.", "a", "b", "c"]);
    }

    #[test]
    fn parse_accepts_object_shaped_hyde_passages() {
        let e = parse(
            r#"{"hyde_passages":[{"doc_type":"Slack thread","text":" first passage "},{"text":"second"},"third"],"rewrites":["r"]}"#,
        )
        .unwrap();
        assert_eq!(e.hyde_passage, "first passage");
        assert_eq!(e.hyde_passages, ["second"]);
        assert_eq!(e.variants(), ["first passage", "second", "r"]);
    }

    #[test]
    fn parse_tolerates_fences_and_prose() {
        let reply = "Sure:\n```json\n{\"hyde_passage\": \"p {x}\", \"rewrites\": [\"r\"]}\n```\n";
        let e = parse(reply).unwrap();
        assert_eq!(e.hyde_passage, "p {x}");
        assert_eq!(e.rewrites, ["r"]);
    }

    #[test]
    fn parse_drops_blank_rewrites_and_caps_at_max() {
        let e = parse(
            r#"{"hyde_passage":"p","rewrites":["", " a ","b","  ","c","d","e","f","g","h","i","j"]}"#,
        )
        .unwrap();
        assert_eq!(e.rewrites, ["a", "b", "c", "d"]);
        let none = parse(r#"{"hyde_passage":"p"}"#).unwrap();
        assert!(none.rewrites.is_empty());
    }

    #[test]
    fn parse_rejects_what_cannot_be_used() {
        for reply in [
            "no json here",
            "} backwards {",
            r#"{"rewrites":["a"]}"#,
            r#"{"hyde_passage":"   ","rewrites":["a"]}"#,
            r#"{"hyde_passage":"cut off"#,
            r#"{"hyde_passage": 3}"#,
        ] {
            assert!(
                matches!(parse(reply), Err(StrataError::GenerationUnavailable(_))),
                "{reply}"
            );
        }
        let long = format!(
            r#"{{"hyde_passage":"{}","rewrites":[]}}"#,
            "x".repeat(MAX_VARIANT_CHARS + 1)
        );
        assert!(parse(&long).is_err());
        let at_cap = format!(
            r#"{{"hyde_passage":"{}","rewrites":[]}}"#,
            "é".repeat(MAX_VARIANT_CHARS)
        );
        assert!(parse(&at_cap).is_ok(), "the cap counts chars, not bytes");
    }

    #[test]
    fn dense_weights_boost_the_original_and_the_hyde_variant_only() {
        assert_eq!(dense_weights(1), [1.0]);
        assert_eq!(
            dense_weights(5),
            [
                ORIGINAL_QUERY_WEIGHT,
                HYDE_QUERY_WEIGHT,
                VARIANT_QUERY_WEIGHT,
                VARIANT_QUERY_WEIGHT,
                VARIANT_QUERY_WEIGHT
            ]
        );
        assert_eq!(
            dense_weights(2),
            [ORIGINAL_QUERY_WEIGHT, VARIANT_QUERY_WEIGHT]
        );
        assert_eq!(
            dense_weights(3),
            [
                ORIGINAL_QUERY_WEIGHT,
                HYDE_QUERY_WEIGHT,
                VARIANT_QUERY_WEIGHT
            ]
        );
        assert!(dense_weights(0).is_empty());
    }

    struct ScriptedChat {
        replies: std::sync::Mutex<Vec<String>>,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl crate::inference::Chat for ScriptedChat {
        fn complete<'a>(
            &'a self,
            _messages: &'a [ChatMessage],
            _max_tokens: u32,
            _routed: Option<&'a crate::clients::chat::RouterIdentity>,
        ) -> crate::routing::BoxFut<'a, Result<String>> {
            let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let reply = {
                let replies = self.replies.lock().unwrap();
                replies
                    .get(n)
                    .or_else(|| replies.last())
                    .cloned()
                    .unwrap_or_default()
            };
            Box::pin(async move { Ok(reply) })
        }

        fn complete_stream<'a>(
            &'a self,
            messages: &'a [ChatMessage],
            max_tokens: u32,
            routed: Option<&'a crate::clients::chat::RouterIdentity>,
            _on_delta: &'a mut (dyn FnMut(&str) -> Result<()> + Send),
        ) -> crate::routing::BoxFut<'a, Result<String>> {
            self.complete(messages, max_tokens, routed)
        }

        fn health(&self) -> crate::routing::BoxFut<'_, Result<()>> {
            Box::pin(async { Ok(()) })
        }
    }

    #[tokio::test]
    async fn expand_retries_once_on_an_unparseable_reply() {
        let chat = std::sync::Arc::new(ScriptedChat {
            replies: std::sync::Mutex::new(vec![
                r#"{"hyde_passage":"cut off"#.to_string(),
                r#"{"hyde_passages":["first passage"],"rewrites":["rewrite one"]}"#.to_string(),
            ]),
            calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let inf = InferenceHandle::fake().with_chat(chat.clone());
        let e = expand(&inf, "why?").await.unwrap();
        assert_eq!(e.hyde_passage, "first passage");
        assert_eq!(e.rewrites, ["rewrite one"]);
        assert_eq!(chat.calls.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn expand_returns_the_parse_error_after_the_retry() {
        // A reply that looks like a truncated JSON object is retried once; when the retry also
        // fails to parse, the error is returned.
        let chat = std::sync::Arc::new(ScriptedChat {
            replies: std::sync::Mutex::new(vec![r#"{"hyde_passage":"cut off"#.to_string()]),
            calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let inf = InferenceHandle::fake().with_chat(chat.clone());
        let err = expand(&inf, "why?").await.unwrap_err();
        assert!(matches!(err, StrataError::GenerationUnavailable(_)));
        assert_eq!(chat.calls.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn plain_prose_refusal_is_not_retried() {
        // A non-JSON refusal (e.g. "I cannot help with that.") is not retried: the same prompt
        // would return the same refusal.
        let chat = std::sync::Arc::new(ScriptedChat {
            replies: std::sync::Mutex::new(vec!["I cannot help with that.".to_string()]),
            calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let inf = InferenceHandle::fake().with_chat(chat.clone());
        let err = expand(&inf, "why?").await.unwrap_err();
        assert!(matches!(err, StrataError::GenerationUnavailable(_)));
        assert_eq!(chat.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }
}
