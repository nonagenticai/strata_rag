//! Scaffold ask strategy (opt-in `strategy: "scaffold"`): a planning chat call breaks the question
//! into at most `MAX_STEPS` ordered sub-questions and answers each from the numbered sources, naming
//! the source number; an unanswerable step carries `null`. The caller feeds [`notes`] to the answer
//! pass as reasoning scaffolding — the notes are not sources and must not be cited. Where the plan
//! cannot be produced the caller falls back to the single-pass ask.

use std::time::Duration;

use crate::clients::chat::ChatMessage;
use crate::error::{Result, StrataError};
use crate::inference::InferenceHandle;

/// Most ordered steps a plan may carry; more from the model are dropped.
pub const MAX_STEPS: usize = 3;

/// Longest accepted step answer, in chars: one runaway answer must not crowd out the others.
pub const MAX_STEP_ANSWER_CHARS: usize = 400;

/// The plan is short JSON; generous so the object is never cut mid-string.
pub const PLAN_MAX_TOKENS: u32 = 500;

/// Longest a query waits for its plan (the chat call, slot wait included). Past it the query runs
/// the single-pass ask, exactly as when the chat provider fails.
pub const PLAN_TIMEOUT: Duration = Duration::from_secs(120);

const PLAN_PROMPT: &str = "You are a careful research assistant. Given numbered sources and a \
question, plan the reasoning steps needed to answer it. Break the question into the minimal \
ordered steps (at most 3) that together cover every part of it. For a bridge question — one that \
first identifies an intermediate entity (a person, work, team, place, award or event) and then \
asks something about what is linked to it — make finding that intermediate entity its own step, \
and phrase the next step's question using its answer. For a comparison question (A or B), make \
one step per compared item that asks for the fact to compare, then compare them. For each step, \
answer it strictly from the sources, naming the source number and citing every source it relies \
on; if a step cannot be answered from the sources, still state the exact sub-question needed as a \
specific search query (it will be looked up) and set its answer to null. Do not answer the \
question itself as a final answer. Output strict JSON with this shape and no prose outside it: \
{\"steps\":[{\"question\":\"...\",\"answer\":\"...\" or null}]}";

/// Which ask strategy a request selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Strategy {
    #[default]
    Single,
    Scaffold,
    MultiHop,
}

impl Strategy {
    /// `None`, an empty string and `"single"` name the single-pass ask; `"scaffold"` the plan;
    /// `"multi_hop"` the plan plus a focused retrieval per step.
    pub fn parse(raw: Option<&str>) -> Result<Strategy> {
        match raw {
            None | Some("") | Some("single") => Ok(Strategy::Single),
            Some("scaffold") => Ok(Strategy::Scaffold),
            Some("multi_hop") => Ok(Strategy::MultiHop),
            Some(_) => Err(StrataError::InvalidInput(
                "strategy must be \"single\", \"scaffold\" or \"multi_hop\"".to_string(),
            )),
        }
    }

    pub fn is_scaffold(self) -> bool {
        matches!(self, Strategy::Scaffold)
    }

    pub fn is_multi_hop(self) -> bool {
        matches!(self, Strategy::MultiHop)
    }

    /// The wire name this strategy was requested by (`"single"`, `"scaffold"`, `"multi_hop"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Strategy::Single => "single",
            Strategy::Scaffold => "scaffold",
            Strategy::MultiHop => "multi_hop",
        }
    }
}

/// One planned step: its sub-question and the answer drawn from the sources, if any.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ScaffoldStep {
    pub question: String,
    pub answer: Option<String>,
}

/// What `/api/query` reports about the scaffold strategy when it was requested.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ScaffoldInfo {
    pub steps: Vec<ScaffoldStep>,
    /// Wall time of the planning chat call; 0 when the call was skipped (no sources retrieved).
    pub ms: u64,
    /// Set when the scaffold was requested but did not run; the query then used the single-pass ask.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fallback: Option<String>,
    /// Documents the multi-hop step queries added to the answer's sources (0 for the scaffold
    /// strategy, and omitted when 0). A document already among the sources is not counted again.
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub retrieved: usize,
}

/// `true` for 0, so a count that did not change is omitted from the response.
fn is_zero_usize(n: &usize) -> bool {
    *n == 0
}

/// The parsed plan: the usable steps after trimming, capping and truncation.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub steps: Vec<ScaffoldStep>,
}

pub fn build_messages(user_body: &str) -> Vec<ChatMessage> {
    vec![
        ChatMessage::new("system", PLAN_PROMPT),
        ChatMessage::new("user", user_body),
    ]
}

/// Parse the model's reply: the outermost `{…}` (tolerates a ```json fence or stray prose),
/// trimmed questions and answers, blank questions dropped, at most `MAX_STEPS`, each answer
/// truncated to `MAX_STEP_ANSWER_CHARS` chars. A missing, null or blank answer stays `None`.
/// Zero usable steps is an error — the caller falls back to the single-pass ask.
pub fn parse(reply: &str) -> Result<Plan> {
    let bad = |m: &str| StrataError::GenerationUnavailable(format!("scaffold: {m}"));
    let (Some(start), Some(end)) = (reply.find('{'), reply.rfind('}')) else {
        return Err(bad("no JSON object in reply"));
    };
    if end < start {
        return Err(bad("no JSON object in reply"));
    }
    #[derive(serde::Deserialize)]
    struct Raw {
        steps: Vec<RawStep>,
    }
    #[derive(serde::Deserialize)]
    struct RawStep {
        question: String,
        #[serde(default)]
        answer: Option<String>,
    }
    let raw: Raw =
        serde_json::from_str(&reply[start..=end]).map_err(|e| bad(&format!("decode: {e}")))?;
    let steps: Vec<ScaffoldStep> = raw
        .steps
        .iter()
        .filter_map(|step| {
            let question = step.question.trim();
            if question.is_empty() {
                return None;
            }
            let answer = step
                .answer
                .as_deref()
                .map(str::trim)
                .filter(|a| !a.is_empty())
                .map(|a| a.chars().take(MAX_STEP_ANSWER_CHARS).collect());
            Some(ScaffoldStep {
                question: question.to_string(),
                answer,
            })
        })
        .take(MAX_STEPS)
        .collect();
    if steps.is_empty() {
        return Err(bad("no usable steps"));
    }
    Ok(Plan { steps })
}

/// One planning completion, bounded by `timeout`, parsed into a [`Plan`]. Metering is the chat
/// call's job (`InferenceHandle::chat`), not this one's.
pub async fn run(
    inf: &InferenceHandle,
    messages: &[ChatMessage],
    timeout: Duration,
) -> Result<Plan> {
    let reply = tokio::time::timeout(timeout, inf.chat(messages, PLAN_MAX_TOKENS))
        .await
        .map_err(|_| {
            StrataError::GenerationUnavailable("scaffold: plan timed out".to_string())
        })??;
    parse(&reply)
}

/// The plan as reasoning notes for the answer pass: one numbered line per step, an unknown step
/// marked "unknown", and a blank line before whatever follows.
pub fn notes(plan: &Plan) -> String {
    let mut out = String::from("Reasoning notes (not sources; do not cite):\n");
    for (i, step) in plan.steps.iter().enumerate() {
        out.push_str(&format!("{}. {} — ", i + 1, step.question));
        match &step.answer {
            Some(answer) => out.push_str(answer),
            None => out.push_str("unknown"),
        }
        out.push('\n');
    }
    out.push('\n');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strategy_parses_the_names_and_rejects_anything_else() {
        for raw in [None, Some(""), Some("single")] {
            assert_eq!(Strategy::parse(raw).unwrap(), Strategy::Single);
        }
        assert_eq!(
            Strategy::parse(Some("scaffold")).unwrap(),
            Strategy::Scaffold
        );
        assert_eq!(
            Strategy::parse(Some("multi_hop")).unwrap(),
            Strategy::MultiHop
        );
        assert!(Strategy::Scaffold.is_scaffold());
        assert!(!Strategy::Scaffold.is_multi_hop());
        assert!(Strategy::MultiHop.is_multi_hop());
        assert!(!Strategy::MultiHop.is_scaffold());
        assert!(!Strategy::Single.is_scaffold());
        assert!(!Strategy::Single.is_multi_hop());
        assert_eq!(Strategy::default(), Strategy::Single);
        for (strategy, name) in [
            (Strategy::Single, "single"),
            (Strategy::Scaffold, "scaffold"),
            (Strategy::MultiHop, "multi_hop"),
        ] {
            assert_eq!(strategy.as_str(), name);
            assert_eq!(Strategy::parse(Some(strategy.as_str())).unwrap(), strategy);
        }
        for raw in [
            Some("Scaffold"),
            Some("scaffold "),
            Some("two-pass"),
            Some("multihop"),
            Some("multi"),
        ] {
            assert!(
                matches!(
                    Strategy::parse(raw),
                    Err(StrataError::InvalidInput(ref m))
                        if m == "strategy must be \"single\", \"scaffold\" or \"multi_hop\""
                ),
                "{raw:?}"
            );
        }
    }

    #[test]
    fn parse_plain_json() {
        let plan = parse(
            r#"{"steps":[{"question":" Who wrote Dune? ","answer":" Frank Herbert [1]. "}]}"#,
        )
        .unwrap();
        assert_eq!(
            plan.steps,
            [ScaffoldStep {
                question: "Who wrote Dune?".to_string(),
                answer: Some("Frank Herbert [1].".to_string()),
            }]
        );
    }

    #[test]
    fn parse_tolerates_fences_and_prose() {
        let reply =
            "Sure:\n```json\n{\"steps\": [{\"question\": \"q {x}\", \"answer\": \"a\"}]}\n```\n";
        let plan = parse(reply).unwrap();
        assert_eq!(plan.steps[0].question, "q {x}");
        assert_eq!(plan.steps[0].answer.as_deref(), Some("a"));
    }

    #[test]
    fn parse_keeps_a_missing_or_null_answer_as_none() {
        let plan = parse(r#"{"steps":[{"question":"a","answer":null},{"question":"b"}]}"#).unwrap();
        assert_eq!(plan.steps[0].answer, None);
        assert_eq!(plan.steps[1].answer, None);
    }

    #[test]
    fn parse_drops_blank_questions() {
        let plan =
            parse(r#"{"steps":[{"question":"  ","answer":"x"},{"question":"kept"}]}"#).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].question, "kept");
    }

    #[test]
    fn parse_caps_at_max_steps() {
        let plan = parse(
            r#"{"steps":[{"question":"a"},{"question":"b"},{"question":"c"},{"question":"d"}]}"#,
        )
        .unwrap();
        assert_eq!(
            plan.steps
                .iter()
                .map(|s| s.question.as_str())
                .collect::<Vec<_>>(),
            ["a", "b", "c"]
        );
    }

    #[test]
    fn parse_truncates_long_answers_at_the_char_cap() {
        let long = "é".repeat(MAX_STEP_ANSWER_CHARS + 50);
        let reply = format!(r#"{{"steps":[{{"question":"q","answer":"{long}"}}]}}"#);
        let plan = parse(&reply).unwrap();
        let answer = plan.steps[0].answer.as_deref().unwrap();
        assert_eq!(answer.chars().count(), MAX_STEP_ANSWER_CHARS);
        assert!(answer.chars().all(|c| c == 'é'), "cut on a char boundary");
        let at_cap = format!(
            r#"{{"steps":[{{"question":"q","answer":"{}"}}]}}"#,
            "x".repeat(MAX_STEP_ANSWER_CHARS)
        );
        assert_eq!(
            parse(&at_cap).unwrap().steps[0].answer.as_deref().unwrap(),
            "x".repeat(MAX_STEP_ANSWER_CHARS)
        );
    }

    #[test]
    fn parse_rejects_what_cannot_be_used() {
        for reply in [
            "",
            "no json here",
            "} backwards {",
            r#"{"steps":[]}"#,
            r#"{"steps":[{"question":"","answer":"a"}]}"#,
            r#"{"steps":[{"answer":"a"}]}"#,
            r#"{"steps":[{"question":"cut off"#,
            r#"{"steps":"not a list"}"#,
        ] {
            assert!(
                matches!(parse(reply), Err(StrataError::GenerationUnavailable(_))),
                "{reply}"
            );
        }
    }

    #[test]
    fn build_messages_pins_the_json_shape_and_keeps_the_body_verbatim() {
        let body = "Sources:\n[1] x\n\nQuestion: who wrote Dune?\n";
        let m = build_messages(body);
        assert_eq!(m.len(), 2);
        assert_eq!(m[0].role, "system");
        assert!(
            m[0].content
                .contains(r#"{"steps":[{"question":"...","answer":"..." or null}]}"#)
        );
        assert!(m[0].content.contains("minimal ordered steps (at most 3)"));
        assert!(m[0].content.contains("together cover every part of it"));
        assert!(m[0].content.contains("naming the source number"));
        assert!(m[0].content.contains("citing every source it relies on"));
        assert!(m[0].content.contains("state the exact sub-question needed"));
        assert_eq!(m[1].role, "user");
        assert_eq!(m[1].content, body);
    }

    #[test]
    fn notes_renders_known_and_unknown_steps() {
        let plan = Plan {
            steps: vec![
                ScaffoldStep {
                    question: "Who wrote Dune?".to_string(),
                    answer: Some("Frank Herbert [1].".to_string()),
                },
                ScaffoldStep {
                    question: "When was it published?".to_string(),
                    answer: None,
                },
            ],
        };
        assert_eq!(
            notes(&plan),
            "Reasoning notes (not sources; do not cite):\n\
             1. Who wrote Dune? — Frank Herbert [1].\n\
             2. When was it published? — unknown\n\n"
        );
    }
}
