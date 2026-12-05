use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex as AsyncMutex, broadcast, mpsc};
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum MessagePriority {
    High,
    Normal,
    Low,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentMessage {
    pub id: String,
    pub sender: String,
    pub recipient: String,
    pub priority: MessagePriority,
    pub timestamp_ms: u128,
    pub title: String,
    pub content: String,
    #[serde(default)]
    pub hide_from_user: bool,
}

impl AgentMessage {
    #[must_use]
    pub fn new(
        sender: impl Into<String>,
        recipient: impl Into<String>,
        priority: MessagePriority,
        title: impl Into<String>,
        content: impl Into<String>,
        hide_from_user: bool,
    ) -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            sender: sender.into(),
            recipient: recipient.into(),
            priority,
            timestamp_ms: now_ms(),
            title: title.into(),
            content: content.into(),
            hide_from_user,
        }
    }

    #[must_use]
    pub fn format_system_block(&self) -> String {
        format!(
            "<SYSTEM_MESSAGE>\n[Message] timestamp_ms={} sender={} priority={:?} title={}\n{}\n</SYSTEM_MESSAGE>",
            self.timestamp_ms, self.sender, self.priority, self.title, self.content
        )
    }
}

struct InboxEntry {
    tx: mpsc::UnboundedSender<AgentMessage>,
    rx: Arc<AsyncMutex<mpsc::UnboundedReceiver<AgentMessage>>>,
}

/// Persisted reactive message hub backing subagents, background tasks, timers, and cron jobs.
/// Delivers notifications into per-agent inboxes and broadcasts events for early timer wakeup.
#[derive(Clone)]
pub struct MessageHub {
    messages_dir: PathBuf,
    inboxes: Arc<Mutex<HashMap<String, InboxEntry>>>,
    events_tx: broadcast::Sender<AgentMessage>,
}

impl MessageHub {
    #[must_use]
    pub fn new(messages_dir: PathBuf) -> Self {
        let _ = std::fs::create_dir_all(&messages_dir);
        let (events_tx, _) = broadcast::channel(256);
        Self {
            messages_dir,
            inboxes: Arc::new(Mutex::new(HashMap::new())),
            events_tx,
        }
    }

    pub fn register_inbox(&self, agent_id: &str) {
        let mut guard = self
            .inboxes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.entry(agent_id.to_owned()).or_insert_with(|| {
            let (tx, rx) = mpsc::unbounded_channel();
            InboxEntry {
                tx,
                rx: Arc::new(AsyncMutex::new(rx)),
            }
        });
    }

    pub fn post(&self, msg: AgentMessage) {
        let _ = std::fs::create_dir_all(&self.messages_dir);
        let file_path = self.messages_dir.join(format!("{}.json", msg.id));
        if let Ok(json) = serde_json::to_string_pretty(&msg) {
            let _ = std::fs::write(file_path, json);
        }

        let _ = self.events_tx.send(msg.clone());

        let tx_opt = {
            let mut guard = self
                .inboxes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = guard.entry(msg.recipient.clone()).or_insert_with(|| {
                let (tx, rx) = mpsc::unbounded_channel();
                InboxEntry {
                    tx,
                    rx: Arc::new(AsyncMutex::new(rx)),
                }
            });
            Some(entry.tx.clone())
        };
        if let Some(tx) = tx_opt {
            let _ = tx.send(msg);
        }
    }

    pub async fn drain_pending(&self, agent_id: &str) -> Vec<AgentMessage> {
        let rx_arc = self.get_or_create_rx(agent_id);
        let mut rx = rx_arc.lock().await;
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            out.push(msg);
        }
        out
    }

    pub async fn wait_next(&self, agent_id: &str, timeout: Duration) -> Option<AgentMessage> {
        let rx_arc = self.get_or_create_rx(agent_id);
        let mut rx = rx_arc.lock().await;
        tokio::time::timeout(timeout, rx.recv())
            .await
            .ok()
            .flatten()
    }

    pub async fn recv_next(&self, agent_id: &str) -> Option<AgentMessage> {
        let rx_arc = self.get_or_create_rx(agent_id);
        let mut rx = rx_arc.lock().await;
        rx.recv().await
    }

    #[must_use]
    pub fn subscribe_events(&self) -> broadcast::Receiver<AgentMessage> {
        self.events_tx.subscribe()
    }

    #[must_use]
    pub fn messages_dir(&self) -> &PathBuf {
        &self.messages_dir
    }

    fn get_or_create_rx(
        &self,
        agent_id: &str,
    ) -> Arc<AsyncMutex<mpsc::UnboundedReceiver<AgentMessage>>> {
        let mut guard = self
            .inboxes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard.entry(agent_id.to_owned()).or_insert_with(|| {
            let (tx, rx) = mpsc::unbounded_channel();
            InboxEntry {
                tx,
                rx: Arc::new(AsyncMutex::new(rx)),
            }
        });
        Arc::clone(&entry.rx)
    }
}

pub(crate) fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}
