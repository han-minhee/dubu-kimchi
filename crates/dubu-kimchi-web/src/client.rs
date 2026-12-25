use std::fmt::Write as _;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use bytes::Bytes;
use dubu_kimchi_core::runtime::interaction::{InteractionResponse, PendingInteractionInfo};
use dubu_kimchi_core::runtime::subagents::SubagentInfo;
use dubu_kimchi_core::runtime::tasks::BackgroundTaskInfo;
use futures_util::StreamExt;
use http::{Method, Request};
use http_body_util::{BodyExt, Full};
use hyper_util::client::legacy::{Client, connect::HttpConnector};
use hyper_util::rt::TokioExecutor;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::protocol::{
    ArtifactEntry, CancelSessionResp, CommandsListResp, CompactSessionReq, CompactSessionResp,
    DeleteSessionResp, ForkSessionReq, ForkSessionResp, PromptReq, RemoteEvent, RewindResp,
    ServerStatus, SessionDetail, SessionDiffResp, SessionExportResp, SessionsListResp, SettingsReq,
    StartSessionReq, UndoSessionReq, WorkspaceFilesResp,
};

type HttpClient = Client<HttpConnector, Full<Bytes>>;

/// Pure-Rust HTTP + SSE client enabling `dubu-kimchi tui --remote <url>` to attach to any
/// remote `dubu-kimchi web` / `dubu-kimchi serve` daemon.
#[derive(Clone)]
pub struct RemoteClient {
    base_url: String,
    token: Option<String>,
    http: HttpClient,
}

impl RemoteClient {
    #[must_use]
    pub fn new(base_url: impl Into<String>, token: Option<String>) -> Self {
        let http = Client::builder(TokioExecutor::new()).build(HttpConnector::new());
        Self {
            base_url: base_url.into().trim_end_matches('/').to_owned(),
            token,
            http,
        }
    }

    pub async fn status(&self) -> Result<ServerStatus> {
        self.get_json("/api/status").await
    }

    pub async fn list_commands(&self) -> Result<CommandsListResp> {
        self.get_json("/api/commands").await
    }

    pub async fn workspace_files(
        &self,
        query: Option<&str>,
        limit: Option<usize>,
    ) -> Result<WorkspaceFilesResp> {
        let mut params = Vec::new();
        if let Some(q) = query.filter(|s| !s.is_empty()) {
            params.push(format!("q={}", percent_encode(q)));
        }
        if let Some(lim) = limit {
            params.push(format!("limit={lim}"));
        }
        let path = if params.is_empty() {
            "/api/workspace/files".to_owned()
        } else {
            format!("/api/workspace/files?{}", params.join("&"))
        };
        self.get_json(&path).await
    }

    pub async fn list_sessions(&self) -> Result<SessionsListResp> {
        self.list_sessions_filtered(None).await
    }

    pub async fn list_sessions_filtered(&self, query: Option<&str>) -> Result<SessionsListResp> {
        let path = match query.map(str::trim).filter(|q| !q.is_empty()) {
            Some(q) => format!("/api/sessions?q={}", percent_encode(q)),
            None => "/api/sessions".to_owned(),
        };
        self.get_json(&path).await
    }

    pub async fn get_session(&self, session_id: &str) -> Result<SessionDetail> {
        self.get_json(&format!("/api/sessions/{}", percent_encode(session_id)))
            .await
    }

    pub async fn delete_session(&self, session_id: &str) -> Result<DeleteSessionResp> {
        self.delete_json(&format!("/api/sessions/{}", percent_encode(session_id)))
            .await
    }

    pub async fn start_session(&self, req: &StartSessionReq) -> Result<String> {
        let val: Value = self.post_json("/api/sessions", req).await?;
        val["session_id"]
            .as_str()
            .map(str::to_owned)
            .context("missing session_id in response")
    }

    pub async fn send_prompt(&self, session_id: &str, prompt: &str) -> Result<String> {
        let val: Value = self
            .post_json(
                &format!("/api/sessions/{}/prompt", percent_encode(session_id)),
                &PromptReq {
                    prompt: prompt.to_owned(),
                    images: Vec::new(),
                },
            )
            .await?;
        Ok(val["session_id"].as_str().unwrap_or(session_id).to_owned())
    }

    pub async fn cancel_session(&self, session_id: &str) -> Result<CancelSessionResp> {
        self.post_json(
            &format!("/api/sessions/{}/cancel", percent_encode(session_id)),
            &json!({}),
        )
        .await
    }

    pub async fn undo_session(&self, session_id: &str, req: &UndoSessionReq) -> Result<RewindResp> {
        self.post_json(
            &format!("/api/sessions/{}/undo", percent_encode(session_id)),
            req,
        )
        .await
    }

    pub async fn redo_session(&self, session_id: &str) -> Result<RewindResp> {
        self.post_json(
            &format!("/api/sessions/{}/redo", percent_encode(session_id)),
            &json!({}),
        )
        .await
    }

    pub async fn fork_session(
        &self,
        session_id: &str,
        req: &ForkSessionReq,
    ) -> Result<ForkSessionResp> {
        self.post_json(
            &format!("/api/sessions/{}/fork", percent_encode(session_id)),
            req,
        )
        .await
    }

    pub async fn session_diff(
        &self,
        session_id: &str,
        path: Option<&str>,
        staged: bool,
    ) -> Result<SessionDiffResp> {
        let mut params = Vec::new();
        if let Some(p) = path.map(str::trim).filter(|s| !s.is_empty()) {
            params.push(format!("path={}", percent_encode(p)));
        }
        if staged {
            params.push("staged=true".to_owned());
        }
        let sid = percent_encode(session_id);
        let url_path = if params.is_empty() {
            format!("/api/sessions/{sid}/diff")
        } else {
            format!("/api/sessions/{sid}/diff?{}", params.join("&"))
        };
        self.get_json(&url_path).await
    }

    pub async fn export_session(
        &self,
        session_id: &str,
        format: &str,
    ) -> Result<SessionExportResp> {
        let sid = percent_encode(session_id);
        let url_path = format!(
            "/api/sessions/{sid}/export?format={}",
            percent_encode(format)
        );
        self.get_json(&url_path).await
    }

    pub async fn compact_session(
        &self,
        session_id: &str,
        req: &CompactSessionReq,
    ) -> Result<CompactSessionResp> {
        self.post_json(
            &format!("/api/sessions/{}/compact", percent_encode(session_id)),
            req,
        )
        .await
    }

    pub async fn update_settings(&self, req: &SettingsReq) -> Result<Value> {
        self.post_json("/api/settings", req).await
    }

    pub async fn list_artifacts(&self, session_id: &str) -> Result<Vec<ArtifactEntry>> {
        let val: Value = self
            .get_json(&format!(
                "/api/sessions/{}/artifacts",
                percent_encode(session_id)
            ))
            .await?;
        Ok(serde_json::from_value(val["artifacts"].clone()).unwrap_or_default())
    }

    pub async fn read_artifact(&self, session_id: &str, name: &str) -> Result<String> {
        let val: Value = self
            .get_json(&format!(
                "/api/sessions/{}/artifacts/{}",
                percent_encode(session_id),
                percent_encode(name)
            ))
            .await?;
        Ok(val["content"].as_str().unwrap_or_default().to_owned())
    }

    pub async fn list_tasks(&self, session_id: &str) -> Result<Vec<BackgroundTaskInfo>> {
        let val: Value = self
            .get_json(&format!(
                "/api/sessions/{}/tasks",
                percent_encode(session_id)
            ))
            .await?;
        Ok(serde_json::from_value(val["tasks"].clone()).unwrap_or_default())
    }

    pub async fn kill_task(&self, session_id: &str, task_id: &str) -> Result<()> {
        let _: Value = self
            .post_json(
                &format!(
                    "/api/sessions/{}/tasks/{}/kill",
                    percent_encode(session_id),
                    percent_encode(task_id)
                ),
                &json!({}),
            )
            .await?;
        Ok(())
    }

    pub async fn list_subagents(&self, session_id: &str) -> Result<Vec<SubagentInfo>> {
        let val: Value = self
            .get_json(&format!(
                "/api/sessions/{}/subagents",
                percent_encode(session_id)
            ))
            .await?;
        Ok(serde_json::from_value(val["subagents"].clone()).unwrap_or_default())
    }

    pub async fn list_interactions(&self) -> Result<Vec<PendingInteractionInfo>> {
        let val: Value = self.get_json("/api/interactions").await?;
        Ok(serde_json::from_value(val["pending"].clone()).unwrap_or_default())
    }

    pub async fn resolve_interaction(
        &self,
        prompt_id: &str,
        resp: &InteractionResponse,
    ) -> Result<()> {
        let _: Value = self
            .post_json(
                &format!("/api/interactions/{}", percent_encode(prompt_id)),
                resp,
            )
            .await?;
        Ok(())
    }

    pub async fn subscribe_events(&self) -> Result<mpsc::UnboundedReceiver<RemoteEvent>> {
        let url = format!("{}/api/events", self.base_url);
        let mut builder = Request::builder()
            .method(Method::GET)
            .uri(&url)
            .header("accept", "text/event-stream");
        if let Some(ref tok) = self.token {
            builder = builder.header("authorization", format!("Bearer {tok}"));
        }
        let req = builder.body(Full::new(Bytes::new()))?;
        let resp = tokio::time::timeout(Duration::from_secs(10), self.http.request(req)).await??;
        if !resp.status().is_success() {
            bail!("remote /api/events returned HTTP {}", resp.status());
        }

        let (tx, rx) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            let mut stream = resp.into_body().into_data_stream();
            let mut buf = String::new();
            while let Some(Ok(chunk)) = stream.next().await {
                buf.push_str(&String::from_utf8_lossy(&chunk));
                while let Some(pos) = buf.find('\n') {
                    let line = buf[..pos].trim_end_matches('\r').to_owned();
                    buf.drain(..=pos);
                    if let Some(data) = line.strip_prefix("data:") {
                        let data = data.trim();
                        if !data.is_empty()
                            && let Ok(ev) = serde_json::from_str::<RemoteEvent>(data)
                            && tx.send(ev).is_err()
                        {
                            return;
                        }
                    }
                }
            }
        });

        Ok(rx)
    }

    async fn get_json<T: DeserializeOwned>(&self, path: &str) -> Result<T> {
        self.request_json(Method::GET, path, None::<&Value>).await
    }

    async fn delete_json<T: DeserializeOwned>(&self, path: &str) -> Result<T> {
        self.request_json(Method::DELETE, path, None::<&Value>)
            .await
    }

    async fn post_json<B: serde::Serialize, T: DeserializeOwned>(
        &self,
        path: &str,
        body: &B,
    ) -> Result<T> {
        self.request_json(Method::POST, path, Some(body)).await
    }

    async fn request_json<B: serde::Serialize, T: DeserializeOwned>(
        &self,
        method: Method,
        path: &str,
        body: Option<&B>,
    ) -> Result<T> {
        let url = format!("{}{}", self.base_url, path);
        let mut builder = Request::builder()
            .method(method)
            .uri(&url)
            .header("content-type", "application/json")
            .header("accept", "application/json");
        if let Some(ref tok) = self.token {
            builder = builder.header("authorization", format!("Bearer {tok}"));
        }
        let bytes = match body {
            Some(b) => Bytes::from(serde_json::to_vec(b)?),
            None => Bytes::new(),
        };
        let req = builder.body(Full::new(bytes))?;
        let resp = tokio::time::timeout(Duration::from_secs(30), self.http.request(req)).await??;
        let status = resp.status();
        let data = resp.into_body().collect().await?.to_bytes();
        if !status.is_success() {
            bail!(
                "remote API {} returned HTTP {}: {}",
                url,
                status,
                String::from_utf8_lossy(&data)
            );
        }
        Ok(serde_json::from_slice(&data)?)
    }
}

fn percent_encode(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for &b in raw.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}
