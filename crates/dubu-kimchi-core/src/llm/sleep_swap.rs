use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use http::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::config::{EndpointSpec, ServingTopology, SleepModeConfig};
use crate::llm::client::{LlmClient, endpoint_root_url};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwapTelemetry {
    pub from_model: String,
    pub to_model: String,
    pub latency_ms: u64,
    pub mechanism: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveRole {
    Planner,
    Executor,
}

/// Manages model residency transitions across `SingleModelAdaptive` and `SleepSwappedDual`
/// topologies (vLLM Sleep Mode Level 1/2 and `dubu-server` `/admin/v1/models/{id}/unload` +
/// `/admin/v1/models/{id}/load`).
pub struct ResidencyManager {
    topology: ServingTopology,
    sleep_mode: SleepModeConfig,
    planner: EndpointSpec,
    executor: EndpointSpec,
    active_role: Option<ActiveRole>,
    client: LlmClient,
}

impl ResidencyManager {
    #[must_use]
    pub fn new(
        topology: ServingTopology,
        sleep_mode: SleepModeConfig,
        planner: EndpointSpec,
        executor: EndpointSpec,
        client: LlmClient,
    ) -> Self {
        Self {
            topology,
            sleep_mode,
            planner,
            executor,
            active_role: None,
            client,
        }
    }

    pub async fn ensure_active(&mut self, target: ActiveRole) -> Result<Option<SwapTelemetry>> {
        if self.topology == ServingTopology::SingleModelAdaptive {
            self.active_role = Some(target);
            return Ok(None);
        }

        if self.active_role == Some(target) {
            return Ok(None);
        }

        let prev_role = self.active_role;
        let (outgoing, incoming) = match target {
            ActiveRole::Planner => (&self.executor, &self.planner),
            ActiveRole::Executor => (&self.planner, &self.executor),
        };

        let started = Instant::now();
        let timeout = Duration::from_secs(30);
        let mechanism = match &self.sleep_mode {
            SleepModeConfig::None => {
                self.active_role = Some(target);
                return Ok(None);
            }
            SleepModeConfig::VllmSleep { level } => {
                if prev_role.is_some() {
                    let sleep_url = format!(
                        "{}/sleep?level={}",
                        outgoing.base_url.trim_end_matches('/'),
                        level
                    );
                    let (status, _) = self
                        .client
                        .post_json(&sleep_url, &json!({}), outgoing.api_key.as_deref(), timeout)
                        .await?;
                    if !status.is_success() {
                        bail!(
                            "vLLM /sleep failed on {} with HTTP {status}",
                            outgoing.base_url
                        );
                    }
                }
                let in_base = incoming.base_url.trim_end_matches('/');
                let (is_sleep_status, is_sleep_body) = self
                    .client
                    .get_json(
                        &format!("{in_base}/is_sleeping"),
                        incoming.api_key.as_deref(),
                        timeout,
                    )
                    .await?;
                let sleeping = is_sleep_status.is_success()
                    && is_sleep_body
                        .get("is_sleeping")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false);
                if sleeping || prev_role.is_some() {
                    let (wake_status, _) = self
                        .client
                        .post_json(
                            &format!("{in_base}/wake_up"),
                            &json!({}),
                            incoming.api_key.as_deref(),
                            timeout,
                        )
                        .await?;
                    if !wake_status.is_success() {
                        bail!("vLLM /wake_up failed on {in_base} with HTTP {wake_status}");
                    }
                }
                format!("vllm_sleep_level_{level}")
            }
            SleepModeConfig::DubuResidency => {
                if prev_role.is_some() && outgoing.model != incoming.model {
                    let unload_url = endpoint_root_url(
                        &outgoing.base_url,
                        &format!("admin/v1/models/{}/unload", outgoing.model),
                    );
                    let (mut status, _) = self
                        .client
                        .post_json(
                            &unload_url,
                            &json!({}),
                            outgoing.api_key.as_deref(),
                            timeout,
                        )
                        .await?;
                    let mut probed = "/admin/v1/models/{id}/unload";
                    if matches!(
                        status,
                        StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED
                    ) {
                        let legacy_url = endpoint_root_url(&outgoing.base_url, "models/unload");
                        let (fb_status, _) = self
                            .client
                            .post_json(
                                &legacy_url,
                                &json!({"model": outgoing.model}),
                                outgoing.api_key.as_deref(),
                                timeout,
                            )
                            .await?;
                        status = fb_status;
                        probed = "/models/unload";
                    }
                    if !status.is_success() {
                        bail!(
                            "dubu {probed} failed for {} with HTTP {status}",
                            outgoing.model
                        );
                    }
                }
                let load_url = endpoint_root_url(
                    &incoming.base_url,
                    &format!("admin/v1/models/{}/load", incoming.model),
                );
                let (mut load_status, _) = self
                    .client
                    .post_json(&load_url, &json!({}), incoming.api_key.as_deref(), timeout)
                    .await?;
                let mut probed = "/admin/v1/models/{id}/load";
                if matches!(
                    load_status,
                    StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED
                ) {
                    let legacy_url = endpoint_root_url(&incoming.base_url, "models/load");
                    let (fb_status, _) = self
                        .client
                        .post_json(
                            &legacy_url,
                            &json!({"model": incoming.model}),
                            incoming.api_key.as_deref(),
                            timeout,
                        )
                        .await?;
                    load_status = fb_status;
                    probed = "/models/load";
                }
                if !load_status.is_success() {
                    bail!(
                        "dubu {probed} failed for {} with HTTP {load_status}",
                        incoming.model
                    );
                }
                "dubu_residency".to_owned()
            }
        };

        self.active_role = Some(target);
        let from_model = match prev_role {
            Some(_) => outgoing.model.clone(),
            None => "(cold)".to_owned(),
        };
        Ok(Some(SwapTelemetry {
            from_model,
            to_model: incoming.model.clone(),
            latency_ms: started.elapsed().as_millis() as u64,
            mechanism,
        }))
    }
}
