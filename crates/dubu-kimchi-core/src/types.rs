use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Phase {
    Plan,
    Exec,
    Recover,
    Done,
    Failed,
}

impl Phase {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Plan => "PLAN",
            Self::Exec => "EXEC",
            Self::Recover => "RECOVER",
            Self::Done => "DONE",
            Self::Failed => "FAILED",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RiskTier {
    Tier1ReadOnly,
    Tier2ScopedWrite,
    Tier3Privileged,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
    pub risk_tier: RiskTier,
    pub allowed_phases: Vec<Phase>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolInvocation {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageDetail {
    #[default]
    Auto,
    Low,
    High,
}

impl ImageDetail {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Low => "low",
            Self::High => "high",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "low" => Some(Self::Low),
            "high" => Some(Self::High),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageAttachment {
    pub path: String,
    pub mime_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    pub bytes: usize,
    pub sha256: String,
    #[serde(default)]
    pub detail: ImageDetail,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_base64: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Parameters of the executed invocation, stored with its observation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_arguments: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<ImageAttachment>,
}

impl ChatMessage {
    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_owned(),
            content: content.into(),
            name: None,
            tool_call_id: None,
            tool_arguments: None,
            attachments: Vec::new(),
        }
    }

    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_owned(),
            content: content.into(),
            name: None,
            tool_call_id: None,
            tool_arguments: None,
            attachments: Vec::new(),
        }
    }

    #[must_use]
    pub fn user_with_images(content: impl Into<String>, attachments: Vec<ImageAttachment>) -> Self {
        Self {
            role: "user".to_owned(),
            content: content.into(),
            name: None,
            tool_call_id: None,
            tool_arguments: None,
            attachments,
        }
    }

    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_owned(),
            content: content.into(),
            name: None,
            tool_call_id: None,
            tool_arguments: None,
            attachments: Vec::new(),
        }
    }

    #[must_use]
    pub fn tool(
        tool_call_id: impl Into<String>,
        name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            role: "tool".to_owned(),
            content: content.into(),
            name: Some(name.into()),
            tool_call_id: Some(tool_call_id.into()),
            tool_arguments: None,
            attachments: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PlanStep {
    pub title: String,
    pub status: String,
    #[serde(default)]
    pub target_files: Vec<String>,
}

impl PlanStep {
    #[must_use]
    pub fn normalized_status(&self) -> &'static str {
        match self.status.trim().to_ascii_lowercase().as_str() {
            "done" => "done",
            "in_progress" => "in_progress",
            "skipped" => "skipped",
            "failed" => "failed",
            _ => "pending",
        }
    }

    #[must_use]
    pub fn checkbox(&self) -> &'static str {
        match self.normalized_status() {
            "done" => "x",
            "in_progress" => "~",
            "skipped" => "-",
            "failed" => "!",
            _ => " ",
        }
    }
}

#[must_use]
pub fn render_steps_markdown(steps: &[PlanStep]) -> String {
    let mut out = String::new();
    for (idx, step) in steps.iter().enumerate() {
        out.push_str(&format!(
            "- [{}] {}. {} ({})\n",
            step.checkbox(),
            idx + 1,
            step.title,
            step.normalized_status()
        ));
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanArtifact {
    pub goal: String,
    pub summary: String,
    pub steps: Vec<PlanStep>,
    #[serde(default)]
    pub replan_conditions: Vec<String>,
}

impl PlanArtifact {
    #[must_use]
    pub fn to_todo_markdown(&self) -> String {
        let mut out = String::new();
        out.push_str("# Goal\n");
        out.push_str(&self.goal);
        out.push_str("\n\n# Plan\n");
        out.push_str(&render_steps_markdown(&self.steps));
        if !self.replan_conditions.is_empty() {
            out.push_str("\n# Re-plan Conditions\n");
            for cond in &self.replan_conditions {
                out.push_str(&format!("- {cond}\n"));
            }
        }
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuestionSpec {
    pub question: String,
    #[serde(default)]
    pub options: Vec<String>,
    #[serde(default)]
    pub is_multi_select: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuestionAnswer {
    pub question: String,
    pub selected: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactMetadata {
    pub name: String,
    pub summary: String,
    #[serde(default)]
    pub user_facing: bool,
    #[serde(default)]
    pub request_feedback: bool,
    pub created_ms: u128,
    pub updated_ms: u128,
}
