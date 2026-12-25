use std::collections::{BTreeMap, VecDeque};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex, RwLock};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};
use uuid::Uuid;

use crate::config::PermissionMode;
use crate::runtime::messaging::now_ms;
use crate::sandbox::policy::{
    ApprovalDecision, ApprovalHandler, ApprovalRequest, ApprovalScope, PermissionStore,
    PermissionVerdict,
};
use crate::types::{ArtifactMetadata, QuestionAnswer, QuestionSpec, RiskTier};

const MAX_ARTIFACT_PREVIEW_BYTES: usize = 16 * 1024;

fn read_artifact_preview(path: &Path) -> String {
    use std::io::Read;
    let Ok(file) = std::fs::File::open(path) else {
        return String::new();
    };
    let mut buf = Vec::new();
    if file
        .take(MAX_ARTIFACT_PREVIEW_BYTES as u64)
        .read_to_end(&mut buf)
        .is_err()
    {
        return String::new();
    }
    match String::from_utf8(buf) {
        Ok(s) => s,
        Err(e) => {
            let valid_up_to = e.utf8_error().valid_up_to();
            let mut bytes = e.into_bytes();
            if bytes.len() == MAX_ARTIFACT_PREVIEW_BYTES && bytes.len() - valid_up_to <= 3 {
                bytes.truncate(valid_up_to);
                String::from_utf8(bytes).unwrap_or_default()
            } else {
                String::from_utf8_lossy(&bytes).into_owned()
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArtifactFeedbackDecision {
    Proceed,
    Feedback(String),
}

pub trait QuestionHandler: Send + Sync {
    fn ask(
        &self,
        questions: Vec<QuestionSpec>,
    ) -> Pin<Box<dyn Future<Output = Vec<QuestionAnswer>> + Send + '_>>;
}

pub trait ArtifactFeedbackHandler: Send + Sync {
    fn review(
        &self,
        path: &Path,
        meta: &ArtifactMetadata,
    ) -> Pin<Box<dyn Future<Output = ArtifactFeedbackDecision> + Send + '_>>;
}

pub trait InteractionHandler: QuestionHandler + ArtifactFeedbackHandler {}
impl<T: QuestionHandler + ArtifactFeedbackHandler> InteractionHandler for T {}

pub type SharedInteraction = Arc<dyn InteractionHandler>;

/// Interactive terminal prompt handler for `ask_question` and `artifact_write(request_feedback=true)`.
pub struct InteractiveCliInteraction;

impl QuestionHandler for InteractiveCliInteraction {
    fn ask(
        &self,
        questions: Vec<QuestionSpec>,
    ) -> Pin<Box<dyn Future<Output = Vec<QuestionAnswer>> + Send + '_>> {
        Box::pin(async move {
            use std::io::{BufRead, Write};
            let stdin = std::io::stdin();
            let mut answers = Vec::with_capacity(questions.len());
            for q in questions {
                eprintln!("\n[QUESTION] {}", q.question);
                for (i, opt) in q.options.iter().enumerate() {
                    eprintln!("  {}. {}", i + 1, opt);
                }
                eprintln!("  {}. Other (custom text)", q.options.len() + 1);
                if q.is_multi_select {
                    eprint!("Select numbers (comma-separated) or text: ");
                } else {
                    eprint!("Select option number or text [1]: ");
                }
                let _ = std::io::stderr().flush();
                let mut line = String::new();
                let _ = stdin.lock().read_line(&mut line);
                let trimmed = line.trim();
                let selected = if trimmed.is_empty() {
                    q.options.first().cloned().into_iter().collect()
                } else if q.is_multi_select {
                    trimmed
                        .split(',')
                        .filter_map(|tok| {
                            let t = tok.trim();
                            if let Ok(idx) = t.parse::<usize>()
                                && idx >= 1
                                && idx <= q.options.len()
                            {
                                return Some(q.options[idx - 1].clone());
                            }
                            if t.is_empty() {
                                None
                            } else {
                                Some(t.to_owned())
                            }
                        })
                        .collect()
                } else if let Ok(idx) = trimmed.parse::<usize>()
                    && idx >= 1
                    && idx <= q.options.len()
                {
                    vec![q.options[idx - 1].clone()]
                } else {
                    vec![trimmed.to_owned()]
                };
                answers.push(QuestionAnswer {
                    question: q.question,
                    selected,
                });
            }
            answers
        })
    }
}

impl ArtifactFeedbackHandler for InteractiveCliInteraction {
    fn review(
        &self,
        path: &Path,
        meta: &ArtifactMetadata,
    ) -> Pin<Box<dyn Future<Output = ArtifactFeedbackDecision> + Send + '_>> {
        let path_disp = path.display().to_string();
        let summary = meta.summary.clone();
        Box::pin(async move {
            use std::io::{BufRead, Write};
            eprintln!("\n[ARTIFACT REVIEW] {path_disp}");
            eprintln!("  Summary: {summary}");
            eprint!("  Press Enter / 'y' to proceed, or type feedback: ");
            let _ = std::io::stderr().flush();
            let mut line = String::new();
            let _ = std::io::stdin().lock().read_line(&mut line);
            let trimmed = line.trim();
            if trimmed.is_empty()
                || trimmed.eq_ignore_ascii_case("y")
                || trimmed.eq_ignore_ascii_case("proceed")
            {
                ArtifactFeedbackDecision::Proceed
            } else {
                ArtifactFeedbackDecision::Feedback(trimmed.to_owned())
            }
        })
    }
}

/// Non-interactive default handler choosing the first/recommended option and auto-proceeding.
pub struct HeadlessInteraction;

impl QuestionHandler for HeadlessInteraction {
    fn ask(
        &self,
        questions: Vec<QuestionSpec>,
    ) -> Pin<Box<dyn Future<Output = Vec<QuestionAnswer>> + Send + '_>> {
        Box::pin(async move {
            questions
                .into_iter()
                .map(|q| QuestionAnswer {
                    question: q.question,
                    selected: q.options.first().cloned().into_iter().collect(),
                })
                .collect()
        })
    }
}

impl ArtifactFeedbackHandler for HeadlessInteraction {
    fn review(
        &self,
        _path: &Path,
        _meta: &ArtifactMetadata,
    ) -> Pin<Box<dyn Future<Output = ArtifactFeedbackDecision> + Send + '_>> {
        Box::pin(async { ArtifactFeedbackDecision::Proceed })
    }
}

/// Scripted handler for deterministic integration tests.
pub struct ScriptedTestInteraction {
    pub answers: Mutex<VecDeque<Vec<QuestionAnswer>>>,
    pub reviews: Mutex<VecDeque<ArtifactFeedbackDecision>>,
}

impl ScriptedTestInteraction {
    #[must_use]
    pub fn new(answers: Vec<Vec<QuestionAnswer>>, reviews: Vec<ArtifactFeedbackDecision>) -> Self {
        Self {
            answers: Mutex::new(answers.into()),
            reviews: Mutex::new(reviews.into()),
        }
    }
}

impl QuestionHandler for ScriptedTestInteraction {
    fn ask(
        &self,
        questions: Vec<QuestionSpec>,
    ) -> Pin<Box<dyn Future<Output = Vec<QuestionAnswer>> + Send + '_>> {
        let scripted = self
            .answers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front();
        Box::pin(async move {
            scripted.unwrap_or_else(|| {
                questions
                    .into_iter()
                    .map(|q| QuestionAnswer {
                        question: q.question,
                        selected: q.options.first().cloned().into_iter().collect(),
                    })
                    .collect()
            })
        })
    }
}

impl ArtifactFeedbackHandler for ScriptedTestInteraction {
    fn review(
        &self,
        _path: &Path,
        _meta: &ArtifactMetadata,
    ) -> Pin<Box<dyn Future<Output = ArtifactFeedbackDecision> + Send + '_>> {
        let decision = self
            .reviews
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front()
            .unwrap_or(ArtifactFeedbackDecision::Proceed);
        Box::pin(async move { decision })
    }
}

#[derive(Deserialize)]
struct ArtifactMetadataWire {
    name: String,
    summary: String,
    #[serde(default)]
    user_facing: bool,
    #[serde(default)]
    request_feedback: bool,
    created_ms: u64,
    updated_ms: u64,
}

// Internally-tagged `InteractionKind` buffers fields through serde's `Content`, which
// rejects `deserialize_u128`; decode timestamps via `u64` (millisecond epochs fit easily).
fn deserialize_artifact_metadata<'de, D>(
    deserializer: D,
) -> std::result::Result<ArtifactMetadata, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let wire = ArtifactMetadataWire::deserialize(deserializer)?;
    Ok(ArtifactMetadata {
        name: wire.name,
        summary: wire.summary,
        user_facing: wire.user_facing,
        request_feedback: wire.request_feedback,
        created_ms: u128::from(wire.created_ms),
        updated_ms: u128::from(wire.updated_ms),
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InteractionKind {
    Approval(ApprovalRequest),
    Questions {
        questions: Vec<QuestionSpec>,
    },
    ArtifactReview {
        path: PathBuf,
        #[serde(deserialize_with = "deserialize_artifact_metadata")]
        metadata: ArtifactMetadata,
        #[serde(default)]
        content_preview: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InteractionResponse {
    Approval {
        allow: bool,
        #[serde(default)]
        scope: ApprovalScope,
    },
    Questions {
        answers: Vec<QuestionAnswer>,
    },
    ArtifactReview {
        proceed: bool,
        feedback: Option<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingInteractionInfo {
    pub prompt_id: String,
    pub session_id: String,
    pub request: InteractionKind,
    pub created_ms: u64,
}

type PendingEntry = (PendingInteractionInfo, oneshot::Sender<InteractionResponse>);

/// Async channel-based broker connecting orchestrator approvals, `ask_question`, and
/// `artifact_write(request_feedback=true)` to TUI modals or remote Web UI clients.
pub struct InteractionBroker {
    pending: Mutex<BTreeMap<String, PendingEntry>>,
    notify_tx: Option<mpsc::UnboundedSender<PendingInteractionInfo>>,
    resolved_tx: Option<mpsc::UnboundedSender<String>>,
}

impl InteractionBroker {
    #[must_use]
    pub fn new(
        notify_tx: Option<mpsc::UnboundedSender<PendingInteractionInfo>>,
        resolved_tx: Option<mpsc::UnboundedSender<String>>,
    ) -> Self {
        Self {
            pending: Mutex::new(BTreeMap::new()),
            notify_tx,
            resolved_tx,
        }
    }

    pub async fn request(
        &self,
        session_id: &str,
        request: InteractionKind,
    ) -> Option<InteractionResponse> {
        let prompt_id = format!("prm-{}", &Uuid::new_v4().to_string()[..8]);
        let info = PendingInteractionInfo {
            prompt_id: prompt_id.clone(),
            session_id: session_id.to_owned(),
            request,
            created_ms: now_ms() as u64,
        };
        let (tx, rx) = oneshot::channel();
        {
            self.pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(prompt_id.clone(), (info.clone(), tx));
        }
        if let Some(ref notify) = self.notify_tx {
            let _ = notify.send(info);
        }
        let res = rx.await.ok();
        if let Some(ref resolved) = self.resolved_tx {
            let _ = resolved.send(prompt_id);
        }
        res
    }

    #[must_use]
    pub fn list_pending(&self) -> Vec<PendingInteractionInfo> {
        self.pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .map(|(info, _)| info.clone())
            .collect()
    }

    pub fn resolve(&self, prompt_id: &str, response: InteractionResponse) -> Result<()> {
        let entry = self
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(prompt_id)
            .with_context(|| format!("unknown or already resolved prompt_id `{prompt_id}`"))?;
        let _ = entry.1.send(response);
        Ok(())
    }
}

pub struct BrokerApprover {
    pub session_id: String,
    pub mode: Arc<RwLock<PermissionMode>>,
    pub broker: Arc<InteractionBroker>,
    pub permission_store: Option<Arc<RwLock<PermissionStore>>>,
}

impl BrokerApprover {
    #[must_use]
    pub fn with_permission_store(mut self, store: Arc<RwLock<PermissionStore>>) -> Self {
        self.permission_store = Some(store);
        self
    }
}

impl ApprovalHandler for BrokerApprover {
    fn decide(
        &self,
        req: ApprovalRequest,
    ) -> Pin<Box<dyn Future<Output = ApprovalDecision> + Send + '_>> {
        Box::pin(async move {
            let store_verdict = self.permission_store.as_ref().and_then(|store| {
                store
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .evaluate(&req.tool_name, &req.summary)
            });
            let force_ask = match store_verdict {
                Some(PermissionVerdict::Deny) => return ApprovalDecision::Deny,
                Some(PermissionVerdict::Allow) => return ApprovalDecision::Allow,
                Some(PermissionVerdict::Ask) => true,
                None => false,
            };

            let mode = *self
                .mode
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let needs_prompt = if force_ask {
                if req.tier == RiskTier::Tier3Privileged
                    && mode == PermissionMode::HeadlessDenyTier3
                {
                    return ApprovalDecision::Deny;
                }
                true
            } else {
                match req.tier {
                    RiskTier::Tier1ReadOnly => false,
                    RiskTier::Tier2ScopedWrite => mode == PermissionMode::Safe,
                    RiskTier::Tier3Privileged => {
                        if mode == PermissionMode::HeadlessDenyTier3 {
                            return ApprovalDecision::Deny;
                        }
                        true
                    }
                }
            };
            if !needs_prompt {
                return ApprovalDecision::Allow;
            }
            let tool_name = req.tool_name.clone();
            let summary = req.summary.clone();
            match self
                .broker
                .request(&self.session_id, InteractionKind::Approval(req))
                .await
            {
                Some(InteractionResponse::Approval { allow: true, scope }) => {
                    if let Some(ref store) = self.permission_store {
                        match scope {
                            ApprovalScope::Once => {}
                            ApprovalScope::Session => {
                                store
                                    .write()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                                    .allow_session(&tool_name, &summary);
                            }
                            ApprovalScope::PersistPattern(pat) => {
                                let pattern = if pat.trim().is_empty() {
                                    summary.as_str()
                                } else {
                                    pat.as_str()
                                };
                                let _ = store
                                    .write()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                                    .persist_allow(&tool_name, pattern);
                            }
                        }
                    }
                    ApprovalDecision::Allow
                }
                _ => ApprovalDecision::Deny,
            }
        })
    }
}

pub struct BrokerInteraction {
    pub session_id: String,
    pub broker: Arc<InteractionBroker>,
}

impl QuestionHandler for BrokerInteraction {
    fn ask(
        &self,
        questions: Vec<QuestionSpec>,
    ) -> Pin<Box<dyn Future<Output = Vec<QuestionAnswer>> + Send + '_>> {
        Box::pin(async move {
            let fallback: Vec<QuestionAnswer> = questions
                .iter()
                .map(|q| QuestionAnswer {
                    question: q.question.clone(),
                    selected: q.options.first().cloned().into_iter().collect(),
                })
                .collect();
            match self
                .broker
                .request(&self.session_id, InteractionKind::Questions { questions })
                .await
            {
                Some(InteractionResponse::Questions { answers }) => answers,
                _ => fallback,
            }
        })
    }
}

impl ArtifactFeedbackHandler for BrokerInteraction {
    fn review(
        &self,
        path: &Path,
        meta: &ArtifactMetadata,
    ) -> Pin<Box<dyn Future<Output = ArtifactFeedbackDecision> + Send + '_>> {
        let path_owned = path.to_path_buf();
        let meta_owned = meta.clone();
        Box::pin(async move {
            let content_preview = read_artifact_preview(&path_owned);
            match self
                .broker
                .request(
                    &self.session_id,
                    InteractionKind::ArtifactReview {
                        path: path_owned,
                        metadata: meta_owned,
                        content_preview,
                    },
                )
                .await
            {
                Some(InteractionResponse::ArtifactReview {
                    proceed: false,
                    feedback: Some(fb),
                }) if !fb.trim().is_empty() => ArtifactFeedbackDecision::Feedback(fb),
                _ => ArtifactFeedbackDecision::Proceed,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sandbox::policy::PermissionRulesConfig;
    use tempfile::tempdir;

    #[test]
    fn interaction_serde_defaults_backward_compatible() {
        let resp: InteractionResponse = serde_json::from_str(r#"{"kind":"approval","allow":true}"#)
            .expect("de legacy approval");
        assert!(matches!(
            resp,
            InteractionResponse::Approval {
                allow: true,
                scope: ApprovalScope::Once
            }
        ));

        let review: InteractionKind = serde_json::from_str(
            r#"{"kind":"artifact_review","path":"plan.md","metadata":{"name":"plan.md","summary":"s","user_facing":true,"request_feedback":true,"created_ms":1,"updated_ms":2}}"#,
        )
        .expect("de legacy review");
        assert!(matches!(
            &review,
            InteractionKind::ArtifactReview {
                metadata,
                content_preview,
                ..
            } if metadata.created_ms == 1 && metadata.updated_ms == 2 && content_preview.is_empty()
        ));
        let re_encoded = serde_json::to_string(&review).expect("ser review");
        assert!(serde_json::from_str::<InteractionKind>(&re_encoded).is_ok());
    }

    #[tokio::test]
    async fn broker_approver_enforces_store_and_records_session_and_persist_grants() {
        let dir = tempdir().expect("tempdir");
        let base = PermissionRulesConfig {
            deny: vec!["shell_exec(sudo)".to_owned()],
            ask: vec!["fs_read(secret.txt)".to_owned()],
            allow: vec!["shell_exec(echo ok)".to_owned()],
        };
        let store = Arc::new(RwLock::new(PermissionStore::load(dir.path(), &base)));
        let (notify_tx, mut notify_rx) = mpsc::unbounded_channel();
        let broker = Arc::new(InteractionBroker::new(Some(notify_tx), None));
        let approver = Arc::new(
            BrokerApprover {
                session_id: "s1".to_owned(),
                mode: Arc::new(RwLock::new(PermissionMode::Workspace)),
                broker: Arc::clone(&broker),
                permission_store: None,
            }
            .with_permission_store(Arc::clone(&store)),
        );

        // Deny short-circuits immediately without prompting.
        assert_eq!(
            approver
                .decide(ApprovalRequest {
                    tool_name: "shell_exec".to_owned(),
                    tier: RiskTier::Tier1ReadOnly,
                    summary: "sudo ls".to_owned(),
                    reasons: vec![],
                })
                .await,
            ApprovalDecision::Deny
        );
        // Allow short-circuits immediately without prompting.
        assert_eq!(
            approver
                .decide(ApprovalRequest {
                    tool_name: "shell_exec".to_owned(),
                    tier: RiskTier::Tier3Privileged,
                    summary: "echo ok".to_owned(),
                    reasons: vec![],
                })
                .await,
            ApprovalDecision::Allow
        );
        assert!(notify_rx.try_recv().is_err());

        // Ask forces prompt even for Tier1ReadOnly; approve for session.
        let approver_c = Arc::clone(&approver);
        let task = tokio::spawn(async move {
            approver_c
                .decide(ApprovalRequest {
                    tool_name: "fs_read".to_owned(),
                    tier: RiskTier::Tier1ReadOnly,
                    summary: "secret.txt".to_owned(),
                    reasons: vec![],
                })
                .await
        });
        let pending = notify_rx.recv().await.expect("pending ask");
        broker
            .resolve(
                &pending.prompt_id,
                InteractionResponse::Approval {
                    allow: true,
                    scope: ApprovalScope::Session,
                },
            )
            .expect("resolve");
        assert_eq!(task.await.expect("join"), ApprovalDecision::Allow);
        // `ask` rule still outranks session allow.
        assert_eq!(
            store
                .read()
                .expect("read")
                .evaluate("fs_read", "secret.txt"),
            Some(PermissionVerdict::Ask)
        );

        // PersistPattern stores rule on disk and short-circuits next call.
        let approver_c2 = Arc::clone(&approver);
        let task2 = tokio::spawn(async move {
            approver_c2
                .decide(ApprovalRequest {
                    tool_name: "shell_exec".to_owned(),
                    tier: RiskTier::Tier3Privileged,
                    summary: "cargo test --lib".to_owned(),
                    reasons: vec![],
                })
                .await
        });
        let pending2 = notify_rx.recv().await.expect("pending persist");
        broker
            .resolve(
                &pending2.prompt_id,
                InteractionResponse::Approval {
                    allow: true,
                    scope: ApprovalScope::PersistPattern("cargo test".to_owned()),
                },
            )
            .expect("resolve2");
        assert_eq!(task2.await.expect("join2"), ApprovalDecision::Allow);
        assert_eq!(
            approver
                .decide(ApprovalRequest {
                    tool_name: "shell_exec".to_owned(),
                    tier: RiskTier::Tier3Privileged,
                    summary: "cargo test --bins".to_owned(),
                    reasons: vec![],
                })
                .await,
            ApprovalDecision::Allow
        );
        assert!(notify_rx.try_recv().is_err());
        let reloaded = PermissionStore::load(dir.path(), &base);
        assert_eq!(
            reloaded.evaluate("shell_exec", "cargo test --workspace"),
            Some(PermissionVerdict::Allow)
        );
    }

    #[tokio::test]
    async fn broker_interaction_populates_bounded_artifact_preview() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("artifact.md");
        std::fs::write(&path, "a".repeat(MAX_ARTIFACT_PREVIEW_BYTES + 1024)).expect("write");
        let (notify_tx, mut notify_rx) = mpsc::unbounded_channel();
        let broker = Arc::new(InteractionBroker::new(Some(notify_tx), None));
        let interaction = BrokerInteraction {
            session_id: "s1".to_owned(),
            broker: Arc::clone(&broker),
        };
        let meta = ArtifactMetadata {
            name: "artifact.md".to_owned(),
            summary: "test".to_owned(),
            user_facing: true,
            request_feedback: true,
            created_ms: 1,
            updated_ms: 2,
        };
        let handle = tokio::spawn(async move { interaction.review(&path, &meta).await });
        let info = notify_rx.recv().await.expect("notify");
        match info.request {
            InteractionKind::ArtifactReview {
                content_preview, ..
            } => {
                assert_eq!(content_preview.len(), MAX_ARTIFACT_PREVIEW_BYTES);
            }
            other => panic!("unexpected interaction: {other:?}"),
        }
        broker
            .resolve(
                &info.prompt_id,
                InteractionResponse::ArtifactReview {
                    proceed: true,
                    feedback: None,
                },
            )
            .expect("resolve");
        assert_eq!(
            handle.await.expect("join"),
            ArtifactFeedbackDecision::Proceed
        );
    }
}
