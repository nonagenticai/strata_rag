//! Chat provider client, OpenAI dialect: `POST {base_url}/chat/completions` (`base_url` includes
//! `/v1`, as for embed) with `{model, messages, max_tokens}` plus, only when the provider sets
//! them, `temperature` and vLLM's `chat_template_kwargs.enable_thinking` (so the body stays
//! portable to any OpenAI-dialect server). Answered by `{choices: [{message: {content}}]}`, where
//! `content` is a string or an array of `{type: "text", text}` parts (joined). Auth, timeout,
//! error classes, the SSRF guard and the response cap: see `super::provider`. Chat is NOT retried:
//! a generation is slow and costly, and a retry after a timeout or 5xx can double it.
//!
//! Thinking (`[default.chat] thinking`) has TWO spellings and the wrong one is not inert: it is a
//! 400. A routed lane speaks the inference-router's `enable_reasoning`, which the router forwards
//! to its provider as `chat_template_kwargs.reasoning_effort` (the cluster's pgx-local maps false
//! to `"none"` and true to `"high"`). A direct OpenAI-dialect server gets vLLM's own
//! `chat_template_kwargs.enable_thinking`. Sending the vLLM spelling to the router does not get
//! ignored: the router keeps the caller's key AND inserts its forced dialect, so vLLM receives
//! both and rejects the request — measured 2026-12-14: `400 conflict thinking settings:
//! enable_thinking=True reasoning_effort='off'`. The spelling is therefore chosen by the lane's
//! configured `routed` flag ([`ChatClient::with_routed`]), never by whether this particular call
//! has identity headers to send: with metering off there are no headers, and the old rule
//! silently picked the vLLM spelling for a router lane.
//!
//! Thinking models (our vLLM `local-llm`) can put leading whitespace in `message.content` and a
//! separate `message.reasoning`: the content is trimmed, `reasoning` ignored, and empty content
//! (the whole budget spent thinking) is an `invalid_response` ("empty completion"). On the routed
//! path the provider entry raises every caller's cap to `min_completion_tokens: 4096`, so
//! reasoning can no longer starve the answer the way the 800-token acceptance run once did.
//!
//! A routed lane (`[default.chat] routed = true`: the inference-router) is given a [`RouterIdentity`]:
//! the tenant the call is billed to ([`EFFECTIVE_TENANT_HEADER`]) and the caller's attribution
//! ([`PROJECT_ID_HEADER`], [`APP_ID_HEADER`], [`ACTOR_ID_HEADER`]: the router's caller-identity
//! contract, required before it arms `enforce`). Any other call sends none of these headers: a
//! tenant's own provider is a third party.

use std::fmt;

use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

use super::provider::{ErrorClass, ProviderHttp};
use crate::config::Secret;
use crate::error::Result;
use crate::inference::Chat;
use crate::providers::ssrf::HostGuard;
use crate::routing::BoxFut;

/// Largest accepted chat response.
pub const MAX_RESPONSE_BYTES: usize = 1024 * 1024;

/// The tenant the inference-router bills a routed call to (a hyphenated, non-nil uuid).
pub const EFFECTIVE_TENANT_HEADER: &str = "x-effective-tenant-id";
/// The project the call is billed to (the caller's, else the tenant-level project).
pub const PROJECT_ID_HEADER: &str = "x-project-id";
/// The calling app's licences-registry key, relayed from the caller; never strata's own.
pub const APP_ID_HEADER: &str = "x-app-id";
/// The Keycloak `sub` that acted, relayed from the caller; never defaulted.
pub const ACTOR_ID_HEADER: &str = "x-actor-id";
/// The licence the call is billed to: introspected from the caller's licence token, else relayed
/// from the caller's header; never invented.
pub const LICENSE_ID_HEADER: &str = "x-license-id";

/// What a routed call tells the inference-router about who it is for. `app` / `actor` /
/// `license_id` are `None` when the caller presented none: the header is then omitted (the
/// router counts the gap) rather than filled in with strata's own identity, which would hide
/// the caller's gap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouterIdentity {
    pub tenant: Uuid,
    pub project: Uuid,
    pub app: Option<String>,
    pub actor: Option<Uuid>,
    pub license_id: Option<Uuid>,
}

impl RouterIdentity {
    fn headers(&self) -> std::result::Result<HeaderMap, &'static str> {
        let mut h = HeaderMap::new();
        let mut put = |name: &'static str, value: &str| {
            HeaderValue::from_str(value)
                .map(|v| {
                    h.insert(HeaderName::from_static(name), v);
                })
                .map_err(|_| name)
        };
        put(
            EFFECTIVE_TENANT_HEADER,
            &self.tenant.hyphenated().to_string(),
        )?;
        put(PROJECT_ID_HEADER, &self.project.hyphenated().to_string())?;
        if let Some(app) = &self.app {
            put(APP_ID_HEADER, app)?;
        }
        if let Some(actor) = self.actor {
            put(ACTOR_ID_HEADER, &actor.hyphenated().to_string())?;
        }
        if let Some(license_id) = self.license_id {
            put(LICENSE_ID_HEADER, &license_id.hyphenated().to_string())?;
        }
        Ok(h)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: &str, content: impl Into<String>) -> Self {
        ChatMessage {
            role: role.to_string(),
            content: content.into(),
        }
    }
}

/// Per-provider request options. `None` = the field is not sent (the server's default).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ChatOptions {
    /// Whether the model should reason before answering, in whichever spelling the lane speaks:
    /// the router's `enable_reasoning` when routed, else vLLM's
    /// `chat_template_kwargs.enable_thinking`. See the module docs — the two are not
    /// interchangeable and sending the wrong one is silent.
    pub thinking: Option<bool>,
    pub temperature: Option<f64>,
}

pub struct ChatClient {
    http: ProviderHttp,
    model: String,
    options: ChatOptions,
    /// The lane's configured `[default.chat] routed` flag: the thinking switch's SPELLING comes
    /// from here, while [`RouterIdentity`] (the headers) is a per-call value that is absent only
    /// when no tenant is known. Conflating the two sent the vLLM spelling to the router
    /// (2026-12-14 400).
    routed: bool,
}

impl fmt::Debug for ChatClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatClient")
            .field("http", &self.http)
            .field("model", &self.model)
            .field("options", &self.options)
            .field("routed", &self.routed)
            .finish()
    }
}

/// One completion: the trimmed answer text and the provider's `finish_reason` (`"stop"`,
/// `"length"`, …; `None` when the provider sends none). A `"length"` reply is truncated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatReply {
    pub text: String,
    pub finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChoiceMessage,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct ChoiceMessage {
    #[serde(default)]
    content: Option<Content>,
}

/// `message.content`: a string, or (newer OpenAI-dialect servers) an array of typed parts.
#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Deserialize)]
struct ContentPart {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    text: Option<String>,
}

impl Content {
    /// The text: the string, or the `text` parts concatenated in order (other part types skipped).
    fn into_text(self) -> String {
        match self {
            Content::Text(s) => s,
            Content::Parts(parts) => parts
                .into_iter()
                .filter(|p| p.kind == "text")
                .filter_map(|p| p.text)
                .collect(),
        }
    }
}

/// One `choices[].delta` frame of an OpenAI-dialect chat stream. `reasoning_content` is
/// deliberately not read: the visitor never sees the model's thinking.
#[derive(Deserialize)]
struct StreamChunk {
    #[serde(default)]
    choices: Vec<StreamChoice>,
}

#[derive(Deserialize)]
struct StreamChoice {
    #[serde(default)]
    delta: Option<StreamDelta>,
    /// Sent on the final chunk (`"stop"`, `"length"`, …); absent on content deltas.
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct StreamDelta {
    #[serde(default)]
    content: Option<String>,
}

/// Incremental SSE framing over a byte stream: complete `data:` payloads as they arrive.
/// Lines are framed on `\n`; a UTF-8 continuation byte is never `0x0a`, so no line splits a
/// character. Other fields (`event:`, `id:`, comments) are ignored; blank lines dispatch.
#[derive(Default)]
struct SseParser {
    buf: Vec<u8>,
    data: String,
}

impl SseParser {
    fn push(&mut self, bytes: &[u8]) -> Vec<String> {
        self.buf.extend_from_slice(bytes);
        let mut out = Vec::new();
        while let Some(i) = self.buf.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = self.buf.drain(..=i).collect();
            let line = String::from_utf8_lossy(&line);
            let line = line.trim_end_matches(['\r', '\n']);
            if line.is_empty() {
                if !self.data.is_empty() {
                    out.push(std::mem::take(&mut self.data));
                }
                continue;
            }
            if let Some(rest) = line.strip_prefix("data:") {
                let rest = rest.strip_prefix(' ').unwrap_or(rest);
                if !self.data.is_empty() {
                    self.data.push('\n');
                }
                self.data.push_str(rest);
            }
        }
        out
    }
}

impl ChatClient {
    pub fn new(
        base_url: &str,
        api_key: Option<Secret>,
        model: &str,
        timeout_ms: u64,
        options: ChatOptions,
    ) -> Result<Self> {
        Self::with_guard(
            base_url,
            api_key,
            model,
            timeout_ms,
            options,
            &HostGuard::Off,
        )
    }

    /// `guard`: see `ProviderHttp::build` (tenant-registered providers).
    pub fn with_guard(
        base_url: &str,
        api_key: Option<Secret>,
        model: &str,
        timeout_ms: u64,
        options: ChatOptions,
        guard: &HostGuard,
    ) -> Result<Self> {
        Ok(Self {
            http: ProviderHttp::build(
                "chat",
                base_url,
                api_key,
                "the chat api_key",
                timeout_ms,
                guard,
            )?
            .without_retries(),
            model: model.to_string(),
            options,
            routed: false,
        })
    }

    /// The thinking switch's spelling follows the lane's configured `routed` flag. This is NOT
    /// derivable from the per-call [`RouterIdentity`]: with metering off the identity is `None`
    /// even on a router lane, and picking the vLLM spelling from that sent `enable_thinking` to
    /// the router, which forwarded it alongside its own forced `reasoning_effort` and was
    /// rejected by vLLM (400, measured 2026-12-14).
    pub fn with_routed(mut self, routed: bool) -> Self {
        self.routed = routed;
        self
    }

    /// The request body: `model`, `messages`, `max_tokens`, and the options that are set.
    ///
    /// The thinking spelling comes from `self.routed` (the lane's config), never from the
    /// per-call identity: the router speaks `enable_reasoning`, a direct OpenAI-dialect server
    /// speaks vLLM's `chat_template_kwargs.enable_thinking`.
    fn body(&self, messages: &[ChatMessage], max_tokens: u32, options: ChatOptions) -> Value {
        let mut body = json!({
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
        });
        if let Some(t) = options.temperature {
            body["temperature"] = json!(t);
        }
        if let Some(thinking) = options.thinking {
            if self.routed {
                body["enable_reasoning"] = json!(thinking);
            } else {
                body["chat_template_kwargs"] = json!({ "enable_thinking": thinking });
            }
        }
        body
    }

    /// The trimmed content of the first choice.
    pub async fn complete(&self, messages: &[ChatMessage], max_tokens: u32) -> Result<String> {
        self.complete_for(messages, max_tokens, None).await
    }

    /// [`Self::complete`], with `routed` (when given) sent as the router's identity headers.
    pub async fn complete_for(
        &self,
        messages: &[ChatMessage],
        max_tokens: u32,
        routed: Option<&RouterIdentity>,
    ) -> Result<String> {
        Ok(self
            .complete_outcome_for(messages, max_tokens, routed)
            .await?
            .text)
    }

    /// [`Self::complete`], returning the first choice's `finish_reason` too.
    pub async fn complete_outcome(
        &self,
        messages: &[ChatMessage],
        max_tokens: u32,
    ) -> Result<ChatReply> {
        self.complete_outcome_for(messages, max_tokens, None).await
    }

    /// [`Self::complete_outcome`], with `routed` (when given) sent as the router's identity headers.
    pub async fn complete_outcome_for(
        &self,
        messages: &[ChatMessage],
        max_tokens: u32,
        routed: Option<&RouterIdentity>,
    ) -> Result<ChatReply> {
        let body = self.body(messages, max_tokens, self.options);
        let headers = match routed {
            Some(id) => id.headers().map_err(|name| {
                self.http
                    .error(ErrorClass::InvalidRequest, format!("{name} header"))
            })?,
            None => HeaderMap::new(),
        };
        let resp: ChatResponse = self
            .http
            .post_json_with("/chat/completions", &body, MAX_RESPONSE_BYTES, &headers)
            .await?;
        let Some(choice) = resp.choices.into_iter().next() else {
            return Err(self
                .http
                .error(ErrorClass::InvalidResponse, "empty completion"));
        };
        let finish_reason = choice.finish_reason;
        let text = choice
            .message
            .content
            .map(|c| c.into_text().trim().to_string())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                self.http
                    .error(ErrorClass::InvalidResponse, "empty completion")
            })?;
        Ok(ChatReply {
            text,
            finish_reason,
        })
    }

    /// [`Self::complete`], streamed: `stream: true` on the same body; every content delta is
    /// handed to `on_delta` as it arrives, the model's reasoning is never forwarded, and the
    /// assembled text is trimmed exactly like [`Self::complete`]. A callback error aborts the
    /// generation (the response is dropped, closing the connection). Never retried.
    pub async fn complete_stream_for(
        &self,
        messages: &[ChatMessage],
        max_tokens: u32,
        routed: Option<&RouterIdentity>,
        on_delta: &mut (dyn FnMut(&str) -> Result<()> + Send),
    ) -> Result<String> {
        Ok(self
            .complete_stream_outcome_for(messages, max_tokens, routed, on_delta)
            .await?
            .text)
    }

    /// [`Self::complete_stream_for`], returning the stream's final `finish_reason` too (the last
    /// non-null `choices[].finish_reason` frame, `None` when the provider sent none).
    pub async fn complete_stream_outcome_for(
        &self,
        messages: &[ChatMessage],
        max_tokens: u32,
        routed: Option<&RouterIdentity>,
        on_delta: &mut (dyn FnMut(&str) -> Result<()> + Send),
    ) -> Result<ChatReply> {
        let mut body = self.body(messages, max_tokens, self.options);
        body["stream"] = json!(true);
        let headers = match routed {
            Some(id) => id.headers().map_err(|name| {
                self.http
                    .error(ErrorClass::InvalidRequest, format!("{name} header"))
            })?,
            None => HeaderMap::new(),
        };
        let mut resp = self
            .http
            .post_stream_with("/chat/completions", &body, &headers)
            .await?;
        let mut parser = SseParser::default();
        let mut answer = String::new();
        let mut finish_reason: Option<String> = None;
        let mut total = 0usize;
        'stream: while let Some(chunk) = resp.chunk().await.map_err(|e| {
            self.http.error(
                ErrorClass::Retryable,
                format!("stream: {}", e.without_url()),
            )
        })? {
            total += chunk.len();
            if total > MAX_RESPONSE_BYTES {
                return Err(self.http.error(
                    ErrorClass::InvalidResponse,
                    format!("response body exceeds {MAX_RESPONSE_BYTES} bytes (streamed)"),
                ));
            }
            for data in parser.push(&chunk) {
                if data.trim() == "[DONE]" {
                    break 'stream;
                }
                let decoded: StreamChunk = serde_json::from_str(&data).map_err(|e| {
                    self.http
                        .error(ErrorClass::InvalidResponse, format!("stream decode: {e}"))
                })?;
                for choice in decoded.choices {
                    if let Some(reason) = choice.finish_reason {
                        finish_reason = Some(reason);
                    }
                    let Some(delta) = choice.delta.and_then(|d| d.content) else {
                        continue;
                    };
                    if delta.is_empty() {
                        continue;
                    }
                    on_delta(&delta)?;
                    answer.push_str(&delta);
                }
            }
        }
        let answer = answer.trim().to_string();
        if answer.is_empty() {
            return Err(self
                .http
                .error(ErrorClass::InvalidResponse, "empty completion"));
        }
        Ok(ChatReply {
            text: answer,
            finish_reason,
        })
    }

    /// Registration probe: one tiny completion (`max_tokens = 1`, never thinking: a provider that
    /// knows the switch gets it off, one that does not never sees it) that must decode as a chat
    /// response; its content may be empty.
    pub async fn probe(&self) -> Result<()> {
        let options = ChatOptions {
            thinking: self.options.thinking.map(|_| false),
            temperature: self.options.temperature,
        };
        let body = self.body(&[ChatMessage::new("user", "Reply with OK.")], 1, options);
        let resp: ChatResponse = self
            .http
            .post_json("/chat/completions", &body, MAX_RESPONSE_BYTES)
            .await?;
        if resp.choices.is_empty() {
            return Err(self.http.error(ErrorClass::InvalidResponse, "no choices"));
        }
        Ok(())
    }

    /// `/health`: `GET {base_url}/models`, no generation (a completion per health period would
    /// spend GPU time on probes).
    pub async fn health(&self) -> Result<()> {
        self.http.get_ok("/models").await
    }
}

impl Chat for ChatClient {
    fn complete<'a>(
        &'a self,
        messages: &'a [ChatMessage],
        max_tokens: u32,
        routed: Option<&'a RouterIdentity>,
    ) -> BoxFut<'a, Result<String>> {
        Box::pin(ChatClient::complete_for(self, messages, max_tokens, routed))
    }

    fn complete_stream<'a>(
        &'a self,
        messages: &'a [ChatMessage],
        max_tokens: u32,
        routed: Option<&'a RouterIdentity>,
        on_delta: &'a mut (dyn FnMut(&str) -> Result<()> + Send),
    ) -> BoxFut<'a, Result<String>> {
        Box::pin(ChatClient::complete_stream_for(
            self, messages, max_tokens, routed, on_delta,
        ))
    }

    fn complete_outcome<'a>(
        &'a self,
        messages: &'a [ChatMessage],
        max_tokens: u32,
        routed: Option<&'a RouterIdentity>,
    ) -> BoxFut<'a, Result<ChatReply>> {
        Box::pin(ChatClient::complete_outcome_for(
            self, messages, max_tokens, routed,
        ))
    }

    fn complete_stream_outcome<'a>(
        &'a self,
        messages: &'a [ChatMessage],
        max_tokens: u32,
        routed: Option<&'a RouterIdentity>,
        on_delta: &'a mut (dyn FnMut(&str) -> Result<()> + Send),
    ) -> BoxFut<'a, Result<ChatReply>> {
        Box::pin(ChatClient::complete_stream_outcome_for(
            self, messages, max_tokens, routed, on_delta,
        ))
    }

    fn health(&self) -> BoxFut<'_, Result<()>> {
        Box::pin(ChatClient::health(self))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use axum::Router;
    use axum::http::{HeaderMap, StatusCode, header};
    use axum::response::{IntoResponse, Response};
    use axum::routing::{get, post};
    use serde_json::{Value, json};

    use super::*;
    use crate::clients::provider::error_class;
    use crate::clients::testutil::spawn;

    type Seen = Arc<Mutex<Vec<(Option<String>, Value)>>>;

    async fn mock(reply: impl Fn() -> Response + Send + Sync + 'static) -> (String, Seen) {
        let seen: Seen = Arc::default();
        let s = seen.clone();
        let reply = Arc::new(reply);
        let app = Router::new()
            .route(
                "/v1/chat/completions",
                post(move |h: HeaderMap, axum::Json(b): axum::Json<Value>| {
                    let (s, reply) = (s.clone(), reply.clone());
                    async move {
                        let auth = h
                            .get(header::AUTHORIZATION)
                            .and_then(|v| v.to_str().ok())
                            .map(str::to_owned);
                        s.lock().unwrap().push((auth, b));
                        reply()
                    }
                }),
            )
            .route("/v1/models", get(|| async { "{}" }));
        (format!("{}/v1", spawn(app).await), seen)
    }

    fn content(c: Value) -> Response {
        axum::Json(
            json!({"choices": [{"index": 0, "message": {"role": "assistant", "content": c}}]}),
        )
        .into_response()
    }

    /// Today's vLLM settings: thinking off, temperature 0.2.
    const VLLM: ChatOptions = ChatOptions {
        thinking: Some(false),
        temperature: Some(0.2),
    };

    fn client_with(base: &str, options: ChatOptions) -> ChatClient {
        ChatClient::new(
            base,
            Some(Secret::new("sk-chat-1")),
            "local-llm",
            2000,
            options,
        )
        .unwrap()
    }

    fn client(base: &str) -> ChatClient {
        client_with(base, VLLM)
    }

    fn msgs() -> Vec<ChatMessage> {
        vec![
            ChatMessage::new("system", "be brief"),
            ChatMessage::new("user", "what is light?"),
        ]
    }

    #[tokio::test]
    async fn posts_the_openai_body_with_bearer_and_returns_trimmed_content() {
        let (base, seen) = mock(|| content(json!("\n\nLight is quantised [1]. "))).await;
        let out = client(&base).complete(&msgs(), 64).await.unwrap();
        assert_eq!(out, "Light is quantised [1].");
        let calls = seen.lock().unwrap().clone();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0.as_deref(), Some("Bearer sk-chat-1"));
        assert_eq!(
            calls[0].1,
            json!({"model": "local-llm", "messages": [
                    {"role": "system", "content": "be brief"},
                    {"role": "user", "content": "what is light?"}],
                   "max_tokens": 64, "temperature": 0.2,
                   "chat_template_kwargs": {"enable_thinking": false}})
        );
    }

    fn router_identity() -> RouterIdentity {
        RouterIdentity {
            tenant: Uuid::parse_str("00000000-0000-7000-8000-0000000000b1").unwrap(),
            project: Uuid::parse_str("00000000-0000-7000-8000-0000000000b2").unwrap(),
            app: None,
            actor: None,
            license_id: None,
        }
    }

    /// The routed lane must speak the router's own `enable_reasoning` — and must NOT also send
    /// the vLLM spelling: the router keeps the caller's key AND inserts its forced dialect
    /// (`reasoning_effort`), so vLLM sees both and rejects the request (400, 2026-12-14).
    #[tokio::test]
    async fn the_routed_lane_speaks_the_routers_thinking_field() {
        for (thinking, want) in [(Some(false), json!(false)), (Some(true), json!(true))] {
            let (base, seen) = mock(|| content(json!("ok"))).await;
            let id = router_identity();
            let c = client_with(
                &base,
                ChatOptions {
                    thinking,
                    temperature: Some(0.2),
                },
            )
            .with_routed(true);
            assert_eq!(c.complete_for(&msgs(), 64, Some(&id)).await.unwrap(), "ok");
            let body = seen.lock().unwrap()[0].1.clone();
            assert_eq!(body["enable_reasoning"], want, "{thinking:?}: {body}");
            assert!(
                body.get("chat_template_kwargs").is_none(),
                "the router drops this field, so sending it only hides the setting: {body}"
            );
            assert_eq!(body["model"], json!("local-llm"));
        }
    }

    /// The incident this fixes (2026-12-14): metering off means no [`RouterIdentity`], but the
    /// lane is still the router. The spelling must come from the lane's config, so a meterless
    /// routed lane still sends `enable_reasoning` — never the vLLM key that vLLM 400s on when the
    /// router adds its forced `reasoning_effort`.
    #[tokio::test]
    async fn a_routed_lane_without_identity_still_speaks_the_routers_field() {
        let (base, seen) = mock(|| content(json!("ok"))).await;
        let c = client_with(
            &base,
            ChatOptions {
                thinking: Some(true),
                temperature: None,
            },
        )
        .with_routed(true);
        c.complete(&msgs(), 8).await.unwrap();
        let body = seen.lock().unwrap()[0].1.clone();
        assert_eq!(body["enable_reasoning"], json!(true), "{body}");
        assert!(body.get("chat_template_kwargs").is_none(), "{body}");
    }

    /// The other direction: identity headers do not make a call routed. A direct server keeps
    /// vLLM's spelling even when the caller supplies a [`RouterIdentity`].
    #[tokio::test]
    async fn identity_headers_do_not_change_an_unrouted_lanes_spelling() {
        let (base, seen) = mock(|| content(json!("ok"))).await;
        let id = router_identity();
        let c = client_with(
            &base,
            ChatOptions {
                thinking: Some(true),
                temperature: None,
            },
        );
        c.complete_for(&msgs(), 8, Some(&id)).await.unwrap();
        let body = seen.lock().unwrap()[0].1.clone();
        assert_eq!(
            body["chat_template_kwargs"],
            json!({"enable_thinking": true}),
            "{body}"
        );
        assert!(body.get("enable_reasoning").is_none(), "{body}");
    }

    /// A direct OpenAI-dialect server keeps vLLM's own spelling and never sees the router's.
    #[tokio::test]
    async fn an_unrouted_lane_keeps_the_vllm_spelling() {
        let (base, seen) = mock(|| content(json!("ok"))).await;
        let c = client_with(
            &base,
            ChatOptions {
                thinking: Some(true),
                temperature: None,
            },
        );
        c.complete(&msgs(), 8).await.unwrap();
        let body = seen.lock().unwrap()[0].1.clone();
        assert_eq!(
            body["chat_template_kwargs"],
            json!({"enable_thinking": true})
        );
        assert!(body.get("enable_reasoning").is_none(), "{body}");
    }

    /// An unset option adds no field on either lane: the body stays plain OpenAI.
    #[tokio::test]
    async fn an_unset_thinking_option_adds_no_field_on_either_lane() {
        let (base, seen) = mock(|| content(json!("ok"))).await;
        let id = router_identity();
        client_with(&base, ChatOptions::default())
            .complete_for(&msgs(), 8, Some(&id))
            .await
            .unwrap();
        let body = seen.lock().unwrap()[0].1.clone();
        assert!(body.get("enable_reasoning").is_none(), "{body}");
        assert!(body.get("chat_template_kwargs").is_none(), "{body}");
    }

    /// The streamed path builds the same body, so it must carry the same spelling.
    #[tokio::test]
    async fn a_routed_stream_carries_the_router_thinking_field() {
        let frames = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n";
        let (base, seen) = mock(move || sse(frames)).await;
        let id = router_identity();
        let mut sink = |_: &str| -> Result<()> { Ok(()) };
        assert_eq!(
            client(&base)
                .with_routed(true)
                .complete_stream_for(&msgs(), 64, Some(&id), &mut sink)
                .await
                .unwrap(),
            "ok"
        );
        let body = seen.lock().unwrap()[0].1.clone();
        assert_eq!(body["enable_reasoning"], json!(false), "{body}");
        assert!(body.get("chat_template_kwargs").is_none(), "{body}");
        assert_eq!(body["stream"], json!(true));
    }

    /// The stream path takes the spelling from the lane too: a meterless routed stream (no
    /// identity) must send `enable_reasoning`, the same rule as the non-stream call.
    #[tokio::test]
    async fn a_routed_stream_without_identity_still_speaks_the_routers_field() {
        let frames = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n";
        let (base, seen) = mock(move || sse(frames)).await;
        let mut sink = |_: &str| -> Result<()> { Ok(()) };
        client(&base)
            .with_routed(true)
            .complete_stream_for(&msgs(), 64, None, &mut sink)
            .await
            .unwrap();
        let body = seen.lock().unwrap()[0].1.clone();
        assert_eq!(body["enable_reasoning"], json!(false), "{body}");
        assert!(body.get("chat_template_kwargs").is_none(), "{body}");
    }

    /// Options that are not set are not sent: the body stays plain OpenAI.
    #[tokio::test]
    async fn only_the_options_that_are_set_are_sent() {
        for (options, temperature, kwargs) in [
            (ChatOptions::default(), Value::Null, Value::Null),
            (
                ChatOptions {
                    thinking: Some(false),
                    temperature: None,
                },
                Value::Null,
                json!({"enable_thinking": false}),
            ),
            (
                ChatOptions {
                    thinking: Some(true),
                    temperature: Some(0.7),
                },
                json!(0.7),
                json!({"enable_thinking": true}),
            ),
            (
                ChatOptions {
                    thinking: None,
                    temperature: Some(0.0),
                },
                json!(0.0),
                Value::Null,
            ),
        ] {
            let (base, seen) = mock(|| content(json!("ok"))).await;
            client_with(&base, options)
                .complete(&msgs(), 8)
                .await
                .unwrap();
            let body = seen.lock().unwrap()[0].1.clone();
            assert_eq!(body["max_tokens"], 8, "{options:?}");
            assert_eq!(body["temperature"], temperature, "{options:?}: {body}");
            assert_eq!(body["chat_template_kwargs"], kwargs, "{options:?}: {body}");
            let keys: Vec<&String> = body.as_object().unwrap().keys().collect();
            assert!(
                keys.len()
                    == 3 + usize::from(!temperature.is_null()) + usize::from(!kwargs.is_null()),
                "{options:?}: {body}"
            );
        }
    }

    #[tokio::test]
    async fn content_may_be_a_string_or_text_parts() {
        let parts = json!([
            {"type": "text", "text": "Light is "},
            {"type": "image_url", "image_url": {"url": "x"}},
            {"type": "text", "text": "quantised [1]."}
        ]);
        for (reply, want) in [
            (json!(" plain [1] "), "plain [1]"),
            (parts, "Light is quantised [1]."),
        ] {
            let r = reply.clone();
            let (base, _) = mock(move || content(r.clone())).await;
            assert_eq!(client(&base).complete(&msgs(), 8).await.unwrap(), want);
        }
        let (base, _) = mock(|| content(json!([{"type": "image_url"}]))).await;
        let err = client(&base).complete(&msgs(), 8).await.unwrap_err();
        assert!(err.to_string().contains("empty completion"), "{err}");
    }

    #[tokio::test]
    async fn empty_or_missing_content_is_invalid_response() {
        for reply in [json!("  \n"), Value::Null] {
            let r = reply.clone();
            let (base, _) = mock(move || content(r.clone())).await;
            let err = client(&base).complete(&msgs(), 8).await.unwrap_err();
            assert_eq!(error_class(&err), "invalid_response", "{reply}: {err}");
            assert!(err.to_string().contains("empty completion"), "{err}");
        }
        let (base, _) = mock(|| axum::Json(json!({"choices": []})).into_response()).await;
        let err = client(&base).complete(&msgs(), 8).await.unwrap_err();
        assert_eq!(error_class(&err), "invalid_response");
    }

    #[tokio::test]
    async fn chat_response_parses_finish_reason() {
        // A present finish_reason is returned with the text; `complete` still yields the text.
        let (base, _) = mock(|| {
            axum::Json(json!({"choices": [{"index": 0, "finish_reason": "length",
                "message": {"role": "assistant", "content": "cut off mid"}}]}))
            .into_response()
        })
        .await;
        let out = client(&base).complete_outcome(&msgs(), 8).await.unwrap();
        assert_eq!(out.text, "cut off mid");
        assert_eq!(out.finish_reason.as_deref(), Some("length"));
        assert_eq!(
            client(&base).complete(&msgs(), 8).await.unwrap(),
            "cut off mid"
        );
        // A missing field is None (providers that omit it stay accepted).
        let (base, _) = mock(|| content(json!("ok"))).await;
        let out = client(&base).complete_outcome(&msgs(), 8).await.unwrap();
        assert_eq!(out.text, "ok");
        assert_eq!(out.finish_reason, None);
    }

    #[tokio::test]
    async fn stream_outcome_carries_the_final_finish_reason() {
        let frames = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n\
                      data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n\
                      data: [DONE]\n\n";
        let (base, _) = mock(move || sse(frames)).await;
        let mut sink = |_: &str| -> Result<()> { Ok(()) };
        let out = client(&base)
            .complete_stream_outcome(&msgs(), 8, None, &mut sink)
            .await
            .unwrap();
        assert_eq!(out.text, "hi");
        assert_eq!(out.finish_reason.as_deref(), Some("length"));
    }

    #[tokio::test]
    async fn statuses_map_to_their_classes_without_leaking_key_or_url() {
        for (status, class) in [
            (StatusCode::UNAUTHORIZED, "auth"),
            (StatusCode::BAD_REQUEST, "invalid_request"),
            (StatusCode::BAD_GATEWAY, "retryable"),
        ] {
            let (base, _) = mock(move || status.into_response()).await;
            let err = client(&base).complete(&msgs(), 8).await.unwrap_err();
            assert_eq!(error_class(&err), class, "{status}");
            let m = err.to_string();
            assert!(!m.contains("sk-chat-1") && !m.contains("127.0.0.1"), "{m}");
        }
        let (base, _) = mock(|| "not json".into_response()).await;
        let err = client(&base).complete(&msgs(), 8).await.unwrap_err();
        assert_eq!(error_class(&err), "invalid_response");
    }

    /// A generation is never retried: a 502 is exactly one request.
    #[tokio::test]
    async fn a_failed_chat_call_is_not_retried() {
        let (base, seen) = mock(|| StatusCode::BAD_GATEWAY.into_response()).await;
        let err = client(&base).complete(&msgs(), 8).await.unwrap_err();
        assert_eq!(error_class(&err), "retryable");
        assert_eq!(seen.lock().unwrap().len(), 1, "exactly one request");
    }

    #[tokio::test]
    async fn a_body_over_the_cap_is_refused() {
        let (base, _) = mock(|| content(json!("x".repeat(MAX_RESPONSE_BYTES + 1)))).await;
        let err = client(&base).complete(&msgs(), 8).await.unwrap_err();
        assert_eq!(error_class(&err), "invalid_response");
        assert!(err.to_string().contains("exceeds"), "{err}");
    }

    fn sse(body: &'static str) -> Response {
        ([(header::CONTENT_TYPE, "text/event-stream")], body).into_response()
    }

    #[tokio::test]
    async fn a_stream_forwards_content_deltas_and_skips_reasoning() {
        let frames = "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n\
                      data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"thinking...\"}}]}\n\n\
                      data: {\"choices\":[{\"delta\":{\"content\":\"\\n\\nLight \"}}]}\n\n\
                      data: {\"choices\":[{\"delta\":{\"content\":\"is quantised [1]. \"}}]}\n\n\
                      data: [DONE]\n\n";
        let (base, seen) = mock(move || sse(frames)).await;
        let mut deltas: Vec<String> = Vec::new();
        let mut sink = |d: &str| -> Result<()> {
            deltas.push(d.to_string());
            Ok(())
        };
        let out = client(&base)
            .complete_stream_for(&msgs(), 64, None, &mut sink)
            .await
            .unwrap();
        assert_eq!(out, "Light is quantised [1].");
        assert_eq!(deltas, vec!["\n\nLight ", "is quantised [1]. "]);
        let calls = seen.lock().unwrap().clone();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].1["stream"], json!(true));
        assert_eq!(calls[0].1["max_tokens"], 64);
    }

    /// A payload split across read chunks (including in the middle of a multi-byte character) is
    /// reassembled before it is decoded.
    #[tokio::test]
    async fn a_payload_split_across_chunks_is_reassembled() {
        let frames = "data: {\"choices\":[{\"delta\":{\"content\":\"héllo ✓\"}}]}\n\n";
        let bytes = frames.as_bytes().to_vec();
        // three reads: a short prefix, then a cut inside the two-byte "é", then the tail
        let split = frames.find("hé").unwrap() + 1;
        let (a, b, c) = (
            bytes[..3].to_vec(),
            bytes[3..split].to_vec(),
            bytes[split..].to_vec(),
        );
        let body = move || {
            let stream = futures_util::stream::iter(vec![
                Ok::<_, std::convert::Infallible>(axum::body::Bytes::from(a.clone())),
                Ok(axum::body::Bytes::from(b.clone())),
                Ok(axum::body::Bytes::from(c.clone())),
            ]);
            axum::body::Body::from_stream(stream).into_response()
        };
        let (base, _) = mock(body).await;
        let mut got = String::new();
        let mut sink = |d: &str| -> Result<()> {
            got.push_str(d);
            Ok(())
        };
        let out = client(&base)
            .complete_stream_for(&msgs(), 8, None, &mut sink)
            .await
            .unwrap();
        assert_eq!(out, "héllo ✓");
        assert_eq!(got, "héllo ✓");
    }

    #[tokio::test]
    async fn a_sink_error_aborts_the_stream() {
        let frames = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n\
                      data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n";
        let (base, _) = mock(move || sse(frames)).await;
        let mut sink =
            |_: &str| -> Result<()> { Err(crate::error::StrataError::Model("client gone".into())) };
        let err = client(&base)
            .complete_stream_for(&msgs(), 8, None, &mut sink)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("client gone"), "{err}");
    }

    #[tokio::test]
    async fn a_stream_without_content_is_an_empty_completion() {
        // reasoning only, then DONE: the model spent its budget thinking, as in the buffered path
        let frames =
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"hmm\"}}]}\n\ndata: [DONE]\n\n";
        let (base, _) = mock(move || sse(frames)).await;
        let mut sink = |_: &str| -> Result<()> { Ok(()) };
        let err = client(&base)
            .complete_stream_for(&msgs(), 8, None, &mut sink)
            .await
            .unwrap_err();
        assert_eq!(error_class(&err), "invalid_response", "{err}");
        assert!(err.to_string().contains("empty completion"), "{err}");
        // a non-SSE body (a buffered answer) is not a stream
        let (base, _) = mock(|| content(json!("whole"))).await;
        let err = client(&base)
            .complete_stream_for(&msgs(), 8, None, &mut sink)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("empty completion"), "{err}");
    }

    #[tokio::test]
    async fn probe_and_health() {
        let (base, seen) = mock(|| content(Value::Null)).await;
        let c = client_with(
            &base,
            ChatOptions {
                thinking: Some(true),
                temperature: None,
            },
        );
        c.probe()
            .await
            .expect("an empty 1-token completion still proves the shape");
        let body = seen.lock().unwrap()[0].1.clone();
        assert_eq!(body["max_tokens"], 1);
        assert_eq!(
            body["chat_template_kwargs"],
            json!({"enable_thinking": false})
        );
        c.health().await.expect("/models answers");
        // a provider without the thinking option never sees the vLLM extension, not even in the probe
        let (base, seen) = mock(|| content(json!("OK"))).await;
        client_with(&base, ChatOptions::default())
            .probe()
            .await
            .unwrap();
        assert!(
            seen.lock().unwrap()[0]
                .1
                .get("chat_template_kwargs")
                .is_none()
        );
        let (base, _) = mock(|| StatusCode::UNAUTHORIZED.into_response()).await;
        assert_eq!(
            error_class(&client(&base).probe().await.unwrap_err()),
            "auth"
        );
    }

    #[test]
    fn debug_never_prints_the_key() {
        let c = client("http://127.0.0.1:1/v1");
        assert!(!format!("{c:?}").contains("sk-chat-1"));
    }
}
