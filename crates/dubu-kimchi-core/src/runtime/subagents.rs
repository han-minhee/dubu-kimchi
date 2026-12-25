use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;
use uuid::Uuid;

use crate::config::{Config, ServingTopology};
use crate::llm::limits::ApiLimitTracker;
use crate::orchestrator::state::{Orchestrator, OrchestratorOptions};
use crate::runtime::interaction::SharedInteraction;
use crate::runtime::messaging::{AgentMessage, MessageHub, MessagePriority, now_ms};
use crate::sandbox::policy::SharedApprover;
use crate::tools::git::{create_worktree, git_output, git_status_lines, remove_clean_worktree};
use crate::types::Phase;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubagentTypeDef {
    pub name: String,
    pub description: String,
    pub system_prompt: String,
    pub enable_write_tools: bool,
    #[serde(default)]
    pub enable_subagent_tools: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubagentState {
    Working,
    Waiting,
    Killed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubagentInfo {
    pub conversation_id: String,
    pub type_name: String,
    pub role: String,
    pub state: SubagentState,
    pub workspace_mode: String,
    pub worktree_path: PathBuf,
}

#[derive(Debug, Clone)]
pub struct InvokeSubagentRequest {
    pub parent_id: String,
    pub type_name: String,
    pub role: String,
    pub prompt: String,
    pub workspace: String,
}

struct SubagentEntry {
    info: SubagentInfo,
    base_commit: Option<String>,
    failed: bool,
    kill_tx: Option<oneshot::Sender<()>>,
    join_handle: Option<tokio::task::JoinHandle<()>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmBoardEntry {
    pub timestamp_ms: u128,
    pub sender: String,
    pub text: String,
    pub mentions: Vec<String>,
}

/// Shared append-only `/swarm` message board persisting coordinator and worker updates.
#[derive(Clone)]
pub struct SwarmBoard {
    board_path: PathBuf,
    entries: Arc<Mutex<Vec<SwarmBoardEntry>>>,
}

impl SwarmBoard {
    #[must_use]
    pub fn new(board_path: PathBuf) -> Self {
        if let Some(p) = board_path.parent() {
            let _ = std::fs::create_dir_all(p);
        }
        let entries = if board_path.is_file() {
            std::fs::read_to_string(&board_path)
                .ok()
                .map(|raw| {
                    raw.lines()
                        .filter(|line| !line.trim().is_empty())
                        .filter_map(|line| serde_json::from_str::<SwarmBoardEntry>(line).ok())
                        .collect()
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        Self {
            board_path,
            entries: Arc::new(Mutex::new(entries)),
        }
    }

    pub fn post(&self, sender: &str, text: &str) -> SwarmBoardEntry {
        let mentions = text
            .split_whitespace()
            .filter_map(|tok| tok.strip_prefix('@'))
            .map(|m| m.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_'))
            .filter(|m| !m.is_empty())
            .map(str::to_owned)
            .collect();
        let entry = SwarmBoardEntry {
            timestamp_ms: now_ms(),
            sender: sender.to_owned(),
            text: text.to_owned(),
            mentions,
        };
        if let Ok(line) = serde_json::to_string(&entry)
            && let Ok(mut file) = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.board_path)
        {
            let _ = writeln!(file, "{line}");
        }
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(entry.clone());
        entry
    }

    #[must_use]
    pub fn history(&self, limit: usize) -> Vec<SwarmBoardEntry> {
        let guard = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let start = guard.len().saturating_sub(limit);
        guard[start..].to_vec()
    }
}

/// Manages persistent Antigravity-style subagents (`research`, `worker`, or custom types)
/// communicating asynchronously via `MessageHub` without polling.
pub struct SubagentManager {
    config: Config,
    worktree: PathBuf,
    repo_root: PathBuf,
    hub: MessageHub,
    approver: SharedApprover,
    interaction: SharedInteraction,
    limit_tracker: Arc<ApiLimitTracker>,
    types: Mutex<BTreeMap<String, SubagentTypeDef>>,
    agents: Arc<Mutex<BTreeMap<String, SubagentEntry>>>,
    pub board: SwarmBoard,
}

impl SubagentManager {
    #[must_use]
    pub fn new(
        config: Config,
        worktree: PathBuf,
        repo_root: PathBuf,
        session_dir: PathBuf,
        hub: MessageHub,
        approver: SharedApprover,
        interaction: SharedInteraction,
    ) -> Self {
        let mut types = BTreeMap::new();
        types.insert(
            "research".to_owned(),
            SubagentTypeDef {
                name: "research".to_owned(),
                description: "Read-only codebase researcher and verification analyzer".to_owned(),
                system_prompt: "You are a read-only research subagent. Inspect files and respond directly with a concise, verified plain-text summary of your findings. Do not call write tools or `task_complete`.".to_owned(),
                enable_write_tools: false,
                enable_subagent_tools: false,
            },
        );
        types.insert(
            "worker".to_owned(),
            SubagentTypeDef {
                name: "worker".to_owned(),
                description: "Read-write implementation worker for isolated subtasks".to_owned(),
                system_prompt: "You are an implementation worker subagent. Make scoped edits, run verification, and finish with `task_complete`.".to_owned(),
                enable_write_tools: true,
                enable_subagent_tools: false,
            },
        );

        let limit_tracker = ApiLimitTracker::new(config.api_limits.clone(), &worktree);
        Self {
            config,
            worktree,
            repo_root,
            hub,
            approver,
            interaction,
            limit_tracker,
            types: Mutex::new(types),
            agents: Arc::new(Mutex::new(BTreeMap::new())),
            board: SwarmBoard::new(session_dir.join("swarm_board.jsonl")),
        }
    }

    #[must_use]
    pub fn with_limit_tracker(mut self, limit_tracker: Arc<ApiLimitTracker>) -> Self {
        self.limit_tracker = limit_tracker;
        self
    }

    pub fn define_type(&self, def: SubagentTypeDef) {
        self.types
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(def.name.clone(), def);
    }

    pub fn get_type(&self, name: &str) -> Option<SubagentTypeDef> {
        self.types
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(name)
            .cloned()
    }

    pub async fn invoke(&self, req: InvokeSubagentRequest) -> Result<SubagentInfo> {
        let type_def = self
            .get_type(&req.type_name)
            .with_context(|| format!("unknown subagent type `{}`", req.type_name))?;

        let short = Uuid::new_v4().to_string()[..8].to_owned();
        let conversation_id = format!("sub-{short}");
        let workspace_mode = if req.workspace == "worktree" || req.workspace == "branch" {
            "worktree".to_owned()
        } else {
            "inherit".to_owned()
        };

        let (sub_wt, base_commit) = if workspace_mode == "worktree" {
            let wt = self
                .repo_root
                .join(".dubu-kimchi")
                .join("worktrees")
                .join(&conversation_id);
            let branch = format!("subagent/{conversation_id}");
            create_worktree(&self.repo_root, &wt, &branch, "HEAD").await?;
            let head = git_output(&wt, &["rev-parse", "HEAD"])
                .await
                .ok()
                .map(|s| s.trim().to_owned());
            (wt, head)
        } else {
            (self.worktree.clone(), None)
        };

        self.hub.register_inbox(&conversation_id);
        let (kill_tx, mut kill_rx) = oneshot::channel::<()>();

        let info = SubagentInfo {
            conversation_id: conversation_id.clone(),
            type_name: type_def.name.clone(),
            role: req.role.clone(),
            state: SubagentState::Working,
            workspace_mode: workspace_mode.clone(),
            worktree_path: sub_wt.clone(),
        };

        {
            let mut guard = self
                .agents
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.insert(
                conversation_id.clone(),
                SubagentEntry {
                    info: info.clone(),
                    base_commit,
                    failed: false,
                    kill_tx: Some(kill_tx),
                    join_handle: None,
                },
            );
        }

        self.board.post(
            &req.parent_id,
            &format!("@{} [{}]: {}", conversation_id, req.role, req.prompt),
        );

        let mut cfg = self.config.clone();
        if !type_def.enable_write_tools && cfg.orchestrator.research_subagents_use_executor {
            cfg.planner = cfg.executor.clone();
            cfg.topology = ServingTopology::SingleModelAdaptive;
        }
        let approver = Arc::clone(&self.approver);
        let interaction = Arc::clone(&self.interaction);
        let hub = self.hub.clone();
        let limit_tracker = Arc::clone(&self.limit_tracker);
        let agents = Arc::clone(&self.agents);
        let board = self.board.clone();
        let cid = conversation_id.clone();
        let role = req.role.clone();
        let parent_id = req.parent_id.clone();
        let initial_phase = if type_def.enable_write_tools {
            Phase::Exec
        } else {
            Phase::Plan
        };
        let initial_prompt = format!(
            "[Subagent Role: {} ({})]\n{}\n\nTask:\n{}",
            req.role, type_def.name, type_def.system_prompt, req.prompt
        );

        let join_handle = tokio::spawn(async move {
            let orch_res = Orchestrator::create_with_runtime_and_limits(
                cfg,
                &sub_wt,
                approver,
                interaction,
                OrchestratorOptions {
                    plan_only: false,
                    stream: false,
                    thinking_override: None,
                    start_phase: initial_phase,
                    is_swarm_worker: false,
                    read_only_only: !type_def.enable_write_tools,
                    worker_output_schema: None,
                    session_id: Some(cid.clone()),
                    cancel_rx: None,
                },
                Some(hub.clone()),
                Some(limit_tracker),
            )
            .await;

            let mut orch = match orch_res {
                Ok(o) => o,
                Err(e) => {
                    hub.post(AgentMessage::new(
                        cid.clone(),
                        parent_id.clone(),
                        MessagePriority::High,
                        format!("Subagent `{role}` failed to start"),
                        format!("Error: {e}"),
                        false,
                    ));
                    if let Some(entry) = agents
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .get_mut(&cid)
                    {
                        entry.failed = true;
                        entry.info.state = SubagentState::Killed;
                        entry.kill_tx = None;
                    }
                    return;
                }
            };

            let mut next_prompt = Some(initial_prompt);
            let mut reply_target = parent_id.clone();

            loop {
                if let Some(prompt_str) = next_prompt.take() {
                    if let Some(entry) = agents
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .get_mut(&cid)
                    {
                        entry.info.state = SubagentState::Working;
                    }

                    let res = tokio::select! {
                        _ = &mut kill_rx => {
                            break;
                        }
                        r = orch.run_task_boxed(&prompt_str, None) => r,
                    };

                    let content = match res {
                        Ok(outcome) => outcome.summary,
                        Err(e) => {
                            if let Some(entry) = agents
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .get_mut(&cid)
                            {
                                entry.failed = true;
                            }
                            format!("Subagent error: {e}")
                        }
                    };

                    board.post(&cid, &format!("@{reply_target} {content}"));
                    hub.post(AgentMessage::new(
                        cid.clone(),
                        reply_target.clone(),
                        MessagePriority::High,
                        format!("Subagent `{role}` ({cid}) finished"),
                        content,
                        false,
                    ));

                    if let Some(entry) = agents
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .get_mut(&cid)
                    {
                        entry.info.state = SubagentState::Waiting;
                    }
                }

                // Sleep reactively at zero CPU until parent sends a follow-up or kills us.
                tokio::select! {
                    _ = &mut kill_rx => break,
                    msg_opt = hub.recv_next(&cid) => {
                        let Some(msg) = msg_opt else { break };
                        reply_target = msg.sender;
                        next_prompt = Some(msg.content);
                    }
                }
            }

            if let Some(entry) = agents
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get_mut(&cid)
            {
                entry.info.state = SubagentState::Killed;
                entry.kill_tx = None;
            }
        });

        if let Some(entry) = self
            .agents
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_mut(&conversation_id)
        {
            entry.join_handle = Some(join_handle);
        }

        Ok(info)
    }

    pub fn send_message(&self, sender_id: &str, recipient_id: &str, message: &str) -> Result<()> {
        {
            let guard = self
                .agents
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = guard
                .get(recipient_id)
                .with_context(|| format!("unknown subagent `{recipient_id}`"))?;
            if entry.info.state == SubagentState::Killed {
                bail!("subagent `{recipient_id}` has been killed");
            }
        }
        self.board
            .post(sender_id, &format!("@{recipient_id} {message}"));
        self.hub.post(AgentMessage::new(
            sender_id.to_owned(),
            recipient_id.to_owned(),
            MessagePriority::Normal,
            format!("Message from `{sender_id}`"),
            message.to_owned(),
            false,
        ));
        Ok(())
    }

    #[must_use]
    pub fn list(&self) -> Vec<SubagentInfo> {
        self.agents
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .map(|e| e.info.clone())
            .collect()
    }

    #[must_use]
    pub fn active_working_count(&self) -> usize {
        self.agents
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .filter(|e| e.info.state == SubagentState::Working)
            .count()
    }

    pub async fn kill(&self, ids: &[String]) -> Vec<String> {
        struct CleanupItem {
            worktree: PathBuf,
            is_worktree: bool,
            base_commit: Option<String>,
            failed: bool,
            kill_tx: Option<oneshot::Sender<()>>,
            join_handle: Option<tokio::task::JoinHandle<()>>,
        }
        let mut killed = Vec::new();
        let mut to_cleanup: Vec<CleanupItem> = Vec::new();
        {
            let mut guard = self
                .agents
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for id in ids {
                if let Some(entry) = guard.get_mut(id) {
                    entry.info.state = SubagentState::Killed;
                    to_cleanup.push(CleanupItem {
                        worktree: entry.info.worktree_path.clone(),
                        is_worktree: entry.info.workspace_mode == "worktree",
                        base_commit: entry.base_commit.clone(),
                        failed: entry.failed,
                        kill_tx: entry.kill_tx.take(),
                        join_handle: entry.join_handle.take(),
                    });
                    killed.push(id.clone());
                }
            }
        }
        for item in to_cleanup {
            if let Some(sender) = item.kill_tx {
                let _ = sender.send(());
            }
            if let Some(handle) = item.join_handle {
                let _ = handle.await;
            }
            if item.is_worktree && !item.failed {
                let is_clean = git_status_lines(&item.worktree)
                    .await
                    .is_ok_and(|lines| lines.is_empty());
                let head_unchanged = match item.base_commit {
                    Some(ref base) => git_output(&item.worktree, &["rev-parse", "HEAD"])
                        .await
                        .is_ok_and(|head| head.trim() == base),
                    None => false,
                };
                if is_clean && head_unchanged {
                    let _ = remove_clean_worktree(&self.repo_root, &item.worktree).await;
                }
            }
        }
        killed
    }

    pub async fn kill_all(&self) -> Vec<String> {
        let ids: Vec<String> = self
            .agents
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .keys()
            .cloned()
            .collect();
        self.kill(&ids).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn swarm_board_reloads_existing_jsonl_entries() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("swarm_board.jsonl");
        let board = SwarmBoard::new(path.clone());
        board.post("coordinator", "@worker start task");
        board.post("worker", "@coordinator done");

        // Append a malformed line to ensure reload skips corrupt rows safely.
        let mut f = OpenOptions::new().append(true).open(&path).expect("open");
        let _ = writeln!(f, "{{not-valid-json");

        let reloaded = SwarmBoard::new(path);
        let hist = reloaded.history(10);
        assert_eq!(hist.len(), 2);
        assert_eq!(hist[0].sender, "coordinator");
        assert_eq!(hist[0].mentions, vec!["worker"]);
        assert_eq!(hist[1].sender, "worker");
        assert_eq!(hist[1].text, "@coordinator done");
    }
}
