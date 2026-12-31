//! `StrataError` → HTTP response. Body: `{"error":{"code","message"}}`; a `conflict` also carries
//! `retryable`.
//! 500s log the full error and return a generic message (no internals leak to clients).

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;

use crate::error::StrataError;

pub(crate) const INTERNAL_MESSAGE: &str = "internal server error";

impl IntoResponse for StrataError {
    fn into_response(self) -> Response {
        let status =
            StatusCode::from_u16(self.status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let code = self.code();
        // a partial prune still reports what it did, next to the error
        let report = match &self {
            StrataError::EmptySyncRun { report, .. } => serde_json::to_value(report.as_ref()).ok(),
            _ => None,
        };
        // Every 5xx logs the real error and answers a generic message: upstream names, provider
        // text and internal paths never reach a client. The `code` still names the class, which is
        // what a caller can act on (and 502/503 say they are worth retrying).
        let message = if status == StatusCode::INTERNAL_SERVER_ERROR {
            tracing::error!(error = %self, detail = ?self, code, "request failed");
            INTERNAL_MESSAGE.to_string()
        } else if status.is_server_error() {
            tracing::warn!(error = %self, detail = ?self, code, "upstream failure");
            match status.as_u16() {
                502 => "upstream service unavailable; retry",
                503 => "service temporarily unavailable; retry",
                _ => INTERNAL_MESSAGE,
            }
            .to_string()
        } else {
            self.to_string()
        };
        let mut body = json!({ "error": { "code": code, "message": message } });
        // the one code that stands for both a lost race and a request that can never succeed
        if matches!(self, StrataError::Conflict { .. }) {
            body["error"]["retryable"] = self.is_retryable().into();
        }
        if let (Some(serde_json::Value::Object(fields)), Some(b)) = (report, body.as_object_mut()) {
            b.extend(fields);
        }
        let mut resp = (status, Json(body)).into_response();
        // A concurrency limit answers 429 with the retry hint the callers act on. One second is
        // the shortest honest hint: the next request is admitted as soon as any running one
        // finishes, and the queue is never held open for a caller that is over its cap.
        if status == StatusCode::TOO_MANY_REQUESTS {
            resp.headers_mut().insert(
                axum::http::header::RETRY_AFTER,
                axum::http::HeaderValue::from_static("1"),
            );
        }
        resp
    }
}

#[cfg(test)]
mod tests {
    use axum::body::to_bytes;
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    use serde_json::Value;
    use uuid::Uuid;

    use crate::error::StrataError;

    async fn parts(e: StrataError) -> (StatusCode, Value) {
        let resp = e.into_response();
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), usize::MAX).await.expect("body");
        (status, serde_json::from_slice(&bytes).expect("json body"))
    }

    fn assert_shape(v: &Value, code: &str) {
        let err = v["error"].as_object().expect("error object");
        let keys = if code == "conflict" { 3 } else { 2 };
        assert_eq!(err.len(), keys, "exactly code + message (+ retryable): {v}");
        assert_eq!(err["code"], code);
        assert!(err["message"].as_str().is_some_and(|m| !m.is_empty()));
    }

    #[tokio::test]
    async fn not_found_is_404_with_message() {
        let (s, v) = parts(StrataError::NotFound("store 42".into())).await;
        assert_eq!(s, StatusCode::NOT_FOUND);
        assert_shape(&v, "not_found");
        assert!(v["error"]["message"].as_str().unwrap().contains("store 42"));
    }

    /// Every 5xx body is generic: upstream names and provider text never reach a client, while
    /// the code and the retry hint stay actionable.
    #[tokio::test]
    async fn server_errors_do_not_leak_upstream_text() {
        let (s, v) = parts(StrataError::Upstream {
            service: "acme-embed",
            message: "token=secret rejected".into(),
        })
        .await;
        assert_eq!(s, StatusCode::BAD_GATEWAY);
        assert_shape(&v, "upstream_unavailable");
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(msg.contains("retry"), "{v}");
        assert!(
            !msg.contains("acme") && !msg.contains("secret"),
            "no internals: {v}"
        );

        let (s, v) = parts(StrataError::GenerationUnavailable(
            "chat: retryable: status 502".into(),
        ))
        .await;
        assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE);
        assert_shape(&v, "generation_unavailable");
        assert!(!v["error"]["message"].as_str().unwrap().contains("chat"));
    }

    #[tokio::test]
    async fn leaf_full_is_409() {
        let e = StrataError::LeafFull {
            store_id: Uuid::nil(),
            current: 10,
            adding: 5,
            max: 12,
        };
        let (s, v) = parts(e).await;
        assert_eq!(s, StatusCode::CONFLICT);
        assert_shape(&v, "leaf_full");
    }

    #[tokio::test]
    async fn a_conflict_says_whether_a_retry_can_help() {
        for retryable in [true, false] {
            let (s, v) = parts(StrataError::Conflict {
                message: "x".into(),
                retryable,
            })
            .await;
            assert_eq!(s, StatusCode::CONFLICT);
            assert_shape(&v, "conflict");
            assert_eq!(v["error"]["retryable"], retryable);
        }
    }

    #[tokio::test]
    async fn pack_published_is_409_and_forbidden_is_403() {
        let (s, v) = parts(StrataError::PackPublished {
            key: "industry/retail".into(),
            version: 3,
        })
        .await;
        assert_eq!(s, StatusCode::CONFLICT);
        assert_shape(&v, "pack_published");
        assert_eq!(v["error"]["message"], "pack industry/retail@3 is published");
        let (s, v) = parts(StrataError::Forbidden("owner only".into())).await;
        assert_eq!(s, StatusCode::FORBIDDEN);
        assert_shape(&v, "forbidden");
    }

    #[tokio::test]
    async fn invalid_input_is_422() {
        let (s, v) = parts(StrataError::InvalidInput("empty".into())).await;
        assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);
        assert_shape(&v, "invalid_input");
    }

    #[tokio::test]
    async fn a_concurrency_limit_is_429_with_retry_after_and_a_two_key_body() {
        let resp = StrataError::TooManyRequests("8 queries are running".into()).into_response();
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            resp.headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok()),
            Some("1")
        );
        let bytes = to_bytes(resp.into_body(), usize::MAX).await.expect("body");
        let v: Value = serde_json::from_slice(&bytes).expect("json body");
        assert_shape(&v, "too_many_requests");
    }

    #[tokio::test]
    async fn upstream_is_502_and_generation_is_503() {
        let (s, v) = parts(StrataError::Upstream {
            service: "laya",
            message: "timeout".into(),
        })
        .await;
        assert_eq!(s, StatusCode::BAD_GATEWAY);
        assert_shape(&v, "upstream_unavailable");
        let (s, v) = parts(StrataError::GenerationUnavailable("vllm down".into())).await;
        assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE);
        assert_shape(&v, "generation_unavailable");
    }

    #[tokio::test]
    async fn embed_model_mismatch_is_409() {
        let (s, v) = parts(StrataError::EmbedModelMismatch {
            store_id: Uuid::nil(),
            store_model: "old/model@1024".into(),
            configured: "BAAI/bge-m3@1024".into(),
        })
        .await;
        assert_eq!(s, StatusCode::CONFLICT);
        assert_shape(&v, "embed_model_mismatch");
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("old/model@1024")
        );
    }

    #[tokio::test]
    async fn internal_errors_hide_details() {
        let (s, v) = parts(StrataError::Model(
            "tokenizer load failed: SECRET-DETAIL".into(),
        ))
        .await;
        assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR);
        assert_shape(&v, "internal");
        assert_eq!(v["error"]["message"], "internal server error");
        assert!(!v.to_string().contains("SECRET-DETAIL"));
        let (s, v) = parts(StrataError::Db(sqlx::Error::PoolTimedOut)).await;
        assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(v["error"]["message"], "internal server error");
    }
}
