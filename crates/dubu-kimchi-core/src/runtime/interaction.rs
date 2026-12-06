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
use crate::sandbox::policy::{ApprovalDecision, ApprovalHandler, ApprovalRequest};
use crate::types::{ArtifactMetadata, QuestionAnswer, QuestionSpec, RiskTier};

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

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InteractionKind {
    Approval(ApprovalRequest),
    Questions {
        questions: Vec<QuestionSpec>,
    },
    ArtifactReview {
        path: PathBuf,
        metadata: ArtifactMetadata,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InteractionResponse {
    Approval {
        allow: bool,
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
}

impl ApprovalHandler for BrokerApprover {
    fn decide(
        &self,
        req: ApprovalRequest,
    ) -> Pin<Box<dyn Future<Output = ApprovalDecision> + Send + '_>> {
        Box::pin(async move {
            let mode = *self
                .mode
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let needs_prompt = match req.tier {
                RiskTier::Tier1ReadOnly => false,
                RiskTier::Tier2ScopedWrite => mode == PermissionMode::Safe,
                RiskTier::Tier3Privileged => {
                    if mode == PermissionMode::HeadlessDenyTier3 {
                        return ApprovalDecision::Deny;
                    }
                    true
                }
            };
            if !needs_prompt {
                return ApprovalDecision::Allow;
            }
            match self
                .broker
                .request(&self.session_id, InteractionKind::Approval(req))
                .await
            {
                Some(InteractionResponse::Approval { allow: true }) => ApprovalDecision::Allow,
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
            match self
                .broker
                .request(
                    &self.session_id,
                    InteractionKind::ArtifactReview {
                        path: path_owned,
                        metadata: meta_owned,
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
