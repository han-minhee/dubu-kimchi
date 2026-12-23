use std::path::Path;

use super::*;
use crate::types::RiskTier;

#[test]
fn classify_http_retry_distinguishes_transient_429_from_daily_quota() {
    let upstream_429 = r#"{"error":{"code":429,"metadata":{"limit_source":"upstream_provider_shared_pool","retry_after_seconds":60}}}"#;
    assert_eq!(
        classify_http_retry(StatusCode::TOO_MANY_REQUESTS, None, upstream_429, 0, 15),
        Some(Duration::from_secs(15))
    );
    assert_eq!(
        classify_http_retry(StatusCode::TOO_MANY_REQUESTS, Some("4"), "{}", 0, 15),
        Some(Duration::from_secs(4))
    );
    assert_eq!(
        classify_http_retry(StatusCode::TOO_MANY_REQUESTS, None, "{}", 1, 15),
        Some(Duration::from_secs(4))
    );

    let daily_429 = r#"{"error":{"message":"Rate limit exceeded: free-models-per-day.","code":429,"metadata":{"limit_source":"openrouter_free_tier_daily"}}}"#;
    assert_eq!(
        classify_http_retry(StatusCode::TOO_MANY_REQUESTS, None, daily_429, 0, 15),
        None
    );

    assert_eq!(
        classify_http_retry(StatusCode::BAD_GATEWAY, None, "bad gateway", 0, 15),
        Some(Duration::from_secs(2))
    );
    assert_eq!(
        classify_http_retry(StatusCode::BAD_REQUEST, None, "bad request", 0, 15),
        None
    );
}

#[test]
fn openai_compat_payload_includes_tools_only_when_native_tools_enabled() {
    let spec_b = ToolSpec {
        name: "z_tool".to_owned(),
        description: "Second".to_owned(),
        parameters: json!({"type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "number"}}}),
        risk_tier: RiskTier::Tier1ReadOnly,
        allowed_phases: vec![crate::types::Phase::Exec],
    };
    let spec_a = ToolSpec {
        name: "a_tool".to_owned(),
        description: "First".to_owned(),
        parameters: json!({"type": "object", "properties": {}}),
        risk_tier: RiskTier::Tier1ReadOnly,
        allowed_phases: vec![crate::types::Phase::Exec],
    };
    let allowed = vec![&spec_b, &spec_a];
    let budget = ContextBudget::default();
    let msgs = vec![ChatMessage::user("hi")];

    let mut endpoint = EndpointSpec {
        backend: BackendKind::OpenAiCompat,
        native_tools: false,
        ..EndpointSpec::default()
    };
    let payload_off = build_chat_payload(
        &ChatRequest {
            endpoint: &endpoint,
            messages: &msgs,
            allowed_tools: &allowed,
            budget: &budget,
            estimated_prompt_tokens: 100,
            stream: false,
            thinking_override: None,
            session_id: None,
        },
        1024,
    );
    assert!(payload_off.get("tools").is_none());

    endpoint.native_tools = true;
    let payload_on = build_chat_payload(
        &ChatRequest {
            endpoint: &endpoint,
            messages: &msgs,
            allowed_tools: &allowed,
            budget: &budget,
            estimated_prompt_tokens: 100,
            stream: false,
            thinking_override: None,
            session_id: None,
        },
        1024,
    );
    let tools = payload_on["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 2);
    assert_eq!(tools[0]["function"]["name"], "a_tool");
    assert_eq!(tools[1]["function"]["name"], "z_tool");
    assert!(payload_off.get("reasoning_effort").is_none());
    assert!(payload_off.get("stream_options").is_none());
}

#[test]
fn endpoint_v1_url_avoids_duplicate_v1() {
    assert_eq!(
        endpoint_v1_url(
            "https://opencode.ai/inference/go/openai/v1",
            "chat/completions"
        ),
        "https://opencode.ai/inference/go/openai/v1/chat/completions"
    );
    assert_eq!(
        endpoint_v1_url("https://opencode.ai/inference/go/v1/", "/models"),
        "https://opencode.ai/inference/go/v1/models"
    );
    assert_eq!(
        endpoint_v1_url("http://127.0.0.1:8000", "chat/completions"),
        "http://127.0.0.1:8000/v1/chat/completions"
    );
}

#[test]
fn curl_config_escapes_quotes_and_rejects_newlines() {
    let headers = vec![("authorization".to_owned(), "Bearer tok\"en".to_owned())];
    let cfg = format_curl_config(
        &Method::POST,
        "https://opencode.ai/inference/go/openai/v1/chat/completions",
        &headers,
        Some(Path::new(r"C:\tmp\body.json")),
    )
    .unwrap();
    assert!(cfg.contains(r#"header = "authorization: Bearer tok\"en""#));
    assert!(cfg.contains(r#"data-binary = "@C:/tmp/body.json""#));

    let bad = vec![("x-bad".to_owned(), "val\ninjected".to_owned())];
    assert!(
        format_curl_config(
            &Method::GET,
            "https://opencode.ai/inference/go/v1/models",
            &bad,
            None
        )
        .is_err()
    );
}

#[test]
fn opencode_go_429_quota_and_reset_headers_classified() {
    let free_limit = r#"{"type":"error","error":{"type":"FreeUsageLimitError","message":"Rate limit exceeded"}}"#;
    assert_eq!(
        classify_http_retry(StatusCode::TOO_MANY_REQUESTS, None, free_limit, 0, 30),
        None
    );

    let weekly_limit = r#"{"error":{"message":"Weekly limit reached for your Go plan"}}"#;
    assert_eq!(
        classify_http_retry(StatusCode::TOO_MANY_REQUESTS, None, weekly_limit, 0, 30),
        None
    );

    let mut hdrs = BTreeMap::new();
    hdrs.insert("x-ratelimit-reset-requests".to_owned(), "7s".to_owned());
    assert_eq!(
        classify_http_retry_headers(
            StatusCode::TOO_MANY_REQUESTS,
            &hdrs,
            r#"{"error":{"message":"rate limited"}}"#,
            0,
            30
        ),
        Some(Duration::from_secs(7))
    );
}

#[test]
fn multimodal_payload_respects_vision_enable_and_image_cap() {
    let mk_img = |name: &str| ImageAttachment {
        path: name.to_owned(),
        mime_type: "image/png".to_owned(),
        width: Some(64),
        height: Some(64),
        bytes: 128,
        sha256: "abc".to_owned(),
        detail: crate::types::ImageDetail::High,
        data_base64: Some("AQID".to_owned()),
    };
    let msgs = vec![
        ChatMessage::user_with_images("first", vec![mk_img("a.png")]),
        ChatMessage::user_with_images("second", vec![mk_img("b.png")]),
    ];
    let budget = ContextBudget::default();

    let mut ep_off = EndpointSpec {
        backend: BackendKind::OpenAiCompat,
        model: "glm-text".to_owned(),
        ..EndpointSpec::default()
    };
    ep_off.vision.enabled = false;
    let (p_off, sent_off) = build_chat_payload_with_images(
        &ChatRequest {
            endpoint: &ep_off,
            messages: &msgs,
            allowed_tools: &[],
            budget: &budget,
            estimated_prompt_tokens: 100,
            stream: false,
            thinking_override: None,
            session_id: None,
        },
        512,
    );
    assert_eq!(sent_off, 0);
    assert!(p_off.get("temperature").is_some());
    assert!(
        p_off["messages"][0]["content"]
            .as_str()
            .unwrap()
            .contains("vision disabled on glm-text")
    );

    let mut ep_on = EndpointSpec {
        backend: BackendKind::OpenAiCompat,
        model: "kimi-k3.1-pro".to_owned(),
        send_temperature: false,
        send_reasoning_effort: true,
        include_stream_usage: true,
        supported_thinking_efforts: vec![
            ThinkingEffort::Low,
            ThinkingEffort::High,
            ThinkingEffort::XHigh,
        ],
        ..EndpointSpec::default()
    };
    ep_on.vision.enabled = true;
    ep_on.vision.max_images_per_request = 1;
    let (p_on, sent_on) = build_chat_payload_with_images(
        &ChatRequest {
            endpoint: &ep_on,
            messages: &msgs,
            allowed_tools: &[],
            budget: &budget,
            estimated_prompt_tokens: 100,
            stream: true,
            thinking_override: Some(ThinkingEffort::Medium),
            session_id: Some("sess_abc"),
        },
        512,
    );
    assert_eq!(sent_on, 1);
    assert!(p_on.get("temperature").is_none());
    // Medium snaps down to Low in [Low, High, XHigh]
    assert_eq!(p_on["reasoning_effort"], "low");
    assert_eq!(p_on["stream_options"]["include_usage"], true);
    // First image omitted due to max_images_per_request=1; second sent as image_url
    assert!(
        p_on["messages"][0]["content"]
            .as_str()
            .unwrap()
            .contains("max_images_per_request")
    );
    assert_eq!(
        p_on["messages"][1]["content"][1]["image_url"]["url"],
        "data:image/png;base64,AQID"
    );
}

#[test]
fn request_headers_inject_default_user_agent_and_session_header() {
    let extra = BTreeMap::new();
    let hdrs = build_request_headers(
        Some("secret_tok"),
        &extra,
        true,
        Some(("x-opencode-session", "sess_123")),
    )
    .unwrap();
    assert!(
        hdrs.iter()
            .any(|(k, v)| k == "user-agent" && v.starts_with("dubu-kimchi/"))
    );
    assert!(
        hdrs.iter()
            .any(|(k, v)| k == "x-opencode-session" && v == "sess_123")
    );
    assert!(
        hdrs.iter()
            .any(|(k, v)| k == "authorization" && v == "Bearer secret_tok")
    );

    let mut custom = BTreeMap::new();
    custom.insert("User-Agent".to_owned(), "custom-agent/2.0".to_owned());
    custom.insert("x-opencode-session".to_owned(), "override".to_owned());
    let hdrs2 = build_request_headers(
        None,
        &custom,
        false,
        Some(("x-opencode-session", "sess_123")),
    )
    .unwrap();
    assert_eq!(
        hdrs2
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case("user-agent"))
            .count(),
        1
    );
    assert_eq!(
        hdrs2
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case("x-opencode-session"))
            .count(),
        1
    );
}

#[test]
fn endpoint_root_url_normalizes_v1_and_slashes() {
    assert_eq!(
        endpoint_root_url("http://127.0.0.1:8080", "healthz"),
        "http://127.0.0.1:8080/healthz"
    );
    assert_eq!(
        endpoint_root_url("http://127.0.0.1:8080/", "/healthz"),
        "http://127.0.0.1:8080/healthz"
    );
    assert_eq!(
        endpoint_root_url("http://127.0.0.1:8080/v1", "admin/v1/kv/compact"),
        "http://127.0.0.1:8080/admin/v1/kv/compact"
    );
    assert_eq!(
        endpoint_root_url("http://127.0.0.1:8080/proxy/v1/", "/admin/v1/models/m/load"),
        "http://127.0.0.1:8080/proxy/admin/v1/models/m/load"
    );
}
