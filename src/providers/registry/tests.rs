use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use crate::config::Secret;
use crate::inference::InferenceHandle;
use crate::providers::ssrf::HostGuard;
use crate::providers::{Capability, DEFAULT_CONCURRENCY, Deployment, ProviderSpec};
use crate::tenant::Tenant;

use super::engine::{Lane, build, default_lanes};
use super::types::{UNCONFIGURED, parse_capability};
use super::*;

/// The slow-model budgets nest: expansion fits the slot wait, the slot wait outlasts the
/// deployment chat timeout (240 s in the deployment's `providers.toml`), and a tenant may register at
/// least that timeout.
#[test]
fn slow_llm_budgets_nest_outer_over_inner() {
    const DEPLOYMENT_CHAT_TIMEOUT: Duration = Duration::from_secs(240);
    assert_eq!(crate::expand::EXPAND_TIMEOUT, Duration::from_secs(240));
    assert_eq!(crate::inference::CHAT_SLOT_WAIT, Duration::from_secs(300));
    assert_eq!(MAX_TENANT_CHAT_TIMEOUT_MS, 300_000);
    assert!(crate::inference::CHAT_SLOT_WAIT >= DEPLOYMENT_CHAT_TIMEOUT);
    assert!(crate::inference::CHAT_SLOT_WAIT >= crate::expand::EXPAND_TIMEOUT);
    assert!(Duration::from_millis(MAX_TENANT_CHAT_TIMEOUT_MS) >= DEPLOYMENT_CHAT_TIMEOUT);
    // the shared validation (the only one a deployment default sees) admits 240 s
    const { assert!(crate::providers::MAX_TIMEOUT_MS >= 240_000) };
    // the registration probe stays a short 1-token call
    assert_eq!(CHAT_PROBE_TIMEOUT_MAX, Duration::from_secs(30));
}

#[test]
fn put_input_debug_redacts_the_key() {
    let body: PutProviders = serde_json::from_value(serde_json::json!({
        "embed": {
            "base_url": "https://e.test/v1/", "dialect": "openai", "model": "m", "dims": 1024,
            "regions": ["eu"], "zdr": true, "api_key": "sk-debug-777"
        }
    }))
    .unwrap();
    let dbg = format!("{body:?}");
    assert!(!dbg.contains("sk-debug-777"), "{dbg}");
    let spec = body.embed.unwrap().into_spec(Capability::Embed);
    assert_eq!(spec.base_url, "https://e.test/v1");
    assert_eq!(
        (spec.timeout_ms, spec.concurrency),
        (30_000, DEFAULT_CONCURRENCY)
    );
}

#[test]
fn unknown_fields_are_refused() {
    // `chat` is a capability since §8.2; a capability strata does not serve is still refused.
    assert!(
        serde_json::from_value::<PutProviders>(serde_json::json!({"transcribe": null})).is_err()
    );
    assert!(
        serde_json::from_value::<PutProviders>(serde_json::json!({
            "rerank": {"base_url": "x", "dialect": "cohere", "model": "m", "regions": [],
                       "zdr": true, "secret": "y"}
        }))
        .is_err()
    );
    let empty: PutProviders = serde_json::from_value(serde_json::json!({})).unwrap();
    assert!(empty.embed.is_none() && empty.rerank.is_none() && empty.chat.is_none());
}

#[test]
fn a_store_put_takes_chat_and_refuses_unknown_capabilities() {
    // chat is a store capability since D92
    let body: PutStoreProviders =
        serde_json::from_value(serde_json::json!({"chat": null})).expect("chat is accepted");
    assert!(body.chat.is_none());
    assert!(
        serde_json::from_value::<PutStoreProviders>(serde_json::json!({"summarize": null}))
            .is_err()
    );
    let empty: PutStoreProviders = serde_json::from_value(serde_json::json!({})).unwrap();
    assert!(empty.embed.is_none() && empty.rerank.is_none() && empty.chat.is_none());
    assert_eq!(
        STORE_CAPABILITIES,
        [Capability::Embed, Capability::Rerank, Capability::Chat]
    );
}

#[test]
fn a_test_body_redacts_the_key_and_refuses_unknown_fields() {
    let body: TestProvider = serde_json::from_value(serde_json::json!({
        "capability": "rerank", "base_url": "https://r.test/v1", "dialect": "cohere",
        "model": "m", "api_key": "sk-test-body-555"
    }))
    .unwrap();
    assert!(!format!("{body:?}").contains("sk-test-body-555"));
    assert_eq!(
        parse_capability(&body.capability).unwrap(),
        Capability::Rerank
    );
    assert_eq!(
        parse_capability("transcribe").unwrap_err().code(),
        "unknown_capability"
    );
    assert!(
        serde_json::from_value::<TestProvider>(serde_json::json!({
            "capability": "embed", "base_url": "x", "dialect": "openai", "model": "m",
            "secret": "y"
        }))
        .is_err()
    );
}

/// `routed` is deployment-only: no tenant or store registration body (nor a test body) takes it.
#[test]
fn a_registration_cannot_set_routed() {
    let chat = serde_json::json!({
        "base_url": "https://llm.test/v1", "dialect": "openai", "model": "m",
        "regions": ["eu"], "zdr": true, "routed": true
    });
    let err = serde_json::from_value::<PutProviders>(serde_json::json!({"chat": chat}))
        .unwrap_err()
        .to_string();
    assert!(err.contains("routed"), "{err}");
    assert!(
        serde_json::from_value::<PutStoreProviders>(serde_json::json!({"chat": chat})).is_err()
    );
    let mut test = chat.clone();
    test["capability"] = serde_json::json!("chat");
    assert!(serde_json::from_value::<TestProvider>(test).is_err());
    // the same body without it is accepted: the refusal is about `routed`
    let mut ok = chat.clone();
    ok.as_object_mut().unwrap().remove("routed");
    serde_json::from_value::<PutProviders>(serde_json::json!({"chat": ok})).unwrap();
}

fn dev_with_chat(base: &str, routed: &str) -> Deployment {
    Deployment::parse(
        &format!(
            "region = \"eu\"\nmode = \"dev\"\n[policy]\nallowed_dialects = [\"openai\"]\n\
             [default.chat]\nbase_url = \"{base}\"\ndialect = \"openai\"\n\
             model = \"local-llm\"\nregions = [\"eu\"]\nzdr = true\n{routed}"
        ),
        &HashMap::new(),
    )
    .unwrap()
}

/// Only the deployment default chat lane carries `routed`; a tenant registration of the very
/// same spec is a plain lane that never sends the router's identity headers
/// (`X-Effective-Tenant-Id`, project, app, actor), even metered for a fully attributed caller.
#[tokio::test]
async fn only_the_default_chat_lane_is_routed_and_a_tenant_lane_never_names_the_tenant() {
    let (base, seen) = crate::inference::tests::tenant_header_mock().await;
    let routed = dev_with_chat(&base, "routed = true\n");
    let (_, _, chat) = default_lanes(&routed, LaneLimits::default()).unwrap();
    assert!(chat.unwrap().is_routed(), "routed = true reaches the lane");
    let direct = dev_with_chat(&base, "");
    let (_, _, chat) = default_lanes(&direct, LaneLimits::default()).unwrap();
    assert!(!chat.unwrap().is_routed(), "routed defaults to false");

    let spec = routed.default_chat.as_ref().unwrap();
    let Lane::Chat(tenant_lane) = build(
        Capability::Chat,
        spec,
        LaneLimits::default(),
        &HostGuard::Off,
    )
    .unwrap() else {
        panic!("a chat registration builds a chat lane");
    };
    assert!(!tenant_lane.is_routed());
    // the platform's inference-router behind its gateway bills the call itself: still a plain
    // lane, marked so that strata records no second cost event
    let router = ProviderSpec {
        base_url: "https://api.nonagentic.ai/inference-router/v1".to_string(),
        ..spec.clone()
    };
    let guard = HostGuard::On(Default::default());
    let Lane::Chat(router_lane) =
        build(Capability::Chat, &router, LaneLimits::default(), &guard).unwrap()
    else {
        panic!("a chat registration builds a chat lane");
    };
    assert!(!router_lane.is_routed() && router_lane.meta().metered_upstream);
    assert!(!tenant_lane.meta().metered_upstream);
    let tenant = Tenant::parse("0195f48b-d000-7000-8000-000000000188").unwrap();
    let (m, _rx) = crate::metering::Metering::capture(Arc::new(crate::text::WhitespaceCounter));
    let h = InferenceHandle::from_lanes(None, None, Some(tenant_lane)).metered(
        m,
        crate::metering::Attribution {
            tenant,
            caller: crate::metering::Caller {
                project_id: Some(uuid::Uuid::now_v7()),
                app_id: Some("agent".to_string()),
                actor_id: Some(uuid::Uuid::now_v7()),
                license_id: None,
            },
        },
    );
    h.chat(&[crate::clients::chat::ChatMessage::new("user", "hi")], 8)
        .await
        .unwrap();
    assert_eq!(
        seen.lock().unwrap().clone(),
        vec![crate::inference::tests::SeenIdentity::default()]
    );
}

#[test]
fn a_view_serialises_without_a_key_field() {
    let spec = ProviderSpec {
        base_url: "https://e.test/v1".into(),
        dialect: "openai".into(),
        model: "m".into(),
        model_id: None,
        dims: Some(1024),
        regions: vec!["eu".into()],
        zdr: true,
        timeout_ms: 1,
        concurrency: 1,
        api_key: Some(Secret::new("sk-view-888")),
        thinking: None,
        temperature: None,
    };
    let v = ProvidersView {
        embed: CapabilityView {
            source: "tenant",
            provider: Some(ProviderView::of(Capability::Embed, &spec, true, None)),
            default: None,
        },
        rerank: UNCONFIGURED,
        chat: UNCONFIGURED,
    };
    let j = serde_json::to_value(&v).unwrap();
    assert!(!j.to_string().contains("sk-view-888"), "{j}");
    assert_eq!(j["embed"]["source"], "tenant");
    assert_eq!(j["embed"]["has_api_key"], true);
    assert!(j["embed"].get("api_key").is_none());
    assert_eq!(j["rerank"], serde_json::json!({"source": "unconfigured"}));
}

/// Two endpoints under one model name record the same `embed_model`; vectors kept for later must
/// still not be shared between them. The key is no part of it: rotating one changes no vector.
#[test]
fn an_embed_lane_names_its_endpoint_and_model() {
    let lane = |spec: &ProviderSpec| {
        let lane = build(
            Capability::Embed,
            spec,
            LaneLimits::default(),
            &HostGuard::Off,
        );
        let Ok(Lane::Embed(lane)) = lane else {
            panic!("an embed lane");
        };
        let inf = InferenceHandle::from_lanes(Some(lane), None, None);
        (
            inf.embed_model_id().unwrap().to_string(),
            inf.embed_source().unwrap().to_string(),
        )
    };
    let spec = crate::providers::tests::embed_spec();
    let one = lane(&spec);
    let (model, source) = lane(&ProviderSpec {
        base_url: "https://other.example.test/v1".into(),
        ..spec.clone()
    });
    assert_eq!(model, one.0);
    assert_ne!(source, one.1);
    let rotated = lane(&ProviderSpec {
        api_key: Some(Secret::new("sk-unit-other")),
        ..spec
    });
    assert_eq!(rotated, one);
}
