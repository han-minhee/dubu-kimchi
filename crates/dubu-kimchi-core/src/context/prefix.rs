use anyhow::{Result, bail};
use serde_json::{Value, json};

use crate::llm::canonical::{sha256_hex, to_canonical_json};
use crate::types::ToolSpec;

#[derive(Debug, Clone)]
pub struct SkillIndexEntry {
    pub name: String,
    pub description: String,
}

/// Token-0 invariant system prompt prefix frozen once at session creation.
/// Contains zero timestamps, zero dynamic paths, sorted skill index, and canonical-JSON tool schemas.
#[derive(Debug, Clone)]
pub struct FrozenPrefix {
    pub system_prompt: String,
    pub sha256: String,
}

impl FrozenPrefix {
    #[must_use]
    pub fn build(skills: &[SkillIndexEntry], tools: &[ToolSpec]) -> Self {
        Self::build_with_instructions(
            skills,
            tools,
            "You are Dubu Kimchi, a disciplined local-first coding agent.\n\
             Operate strictly within the active phase and tool permissions specified in the trailing <runtime_state> block.\n\
             - In PLAN or RECOVER: inspect with read-only tools (`fs_*`, `code_*`, `git_*`, `skill_load`, `subagent_invoke` with read-only type `research`), track progress via `update_focus`/`update_steps`, clarify ambiguities via `ask_question`, optionally persist design docs via `artifact_write`, and hand off to EXEC with `exit_plan_mode` (or `plan_submit`). Pure questions in PLAN may be answered directly.\n\
             - In EXEC: prefer `fs_edit` with Hashline `line:hash4` anchors (or `block_edit`/`full_rewrite`), keep `update_focus`/`update_steps` current, use `enter_plan_mode` when a design decision or `[plan review due]` arises, manage async processes with `shell_exec` (`wait_ms`/`is_daemon`) + `manage_task` + `schedule`, delegate isolated work via `subagent_*`/`swarm_dispatch`, and finish with `task_complete`.\n\
             - Emit tool invocations inside `<tool_call>\\n{\"name\": \"...\", \"arguments\": {...}}\\n</tool_call>`.\n\
             - Never fabricate file contents, line hashes, or test results.\n\n",
        )
    }

    pub(crate) fn build_for_swarm(skills: &[SkillIndexEntry], tools: &[ToolSpec]) -> Self {
        Self::build_with_instructions(
            skills,
            tools,
            "You are a Dubu Kimchi worker in an isolated Git worktree.\n\
             Use the tools listed in <runtime_state> for the current phase.\n\
             To call a tool, emit <tool_call>\n{\"name\":\"...\",\"arguments\":{...}}\n</tool_call>.\n\
             Complete the assigned task and call `submit_results` with the requested schema.\n\
             Never fabricate file contents, line hashes, or test results.\n\n",
        )
    }

    fn build_with_instructions(
        skills: &[SkillIndexEntry],
        tools: &[ToolSpec],
        instructions: &str,
    ) -> Self {
        let mut sorted_skills = skills.to_vec();
        sorted_skills.sort_by(|a, b| a.name.cmp(&b.name));

        let mut sorted_tools = tools.to_vec();
        sorted_tools.sort_by(|a, b| a.name.cmp(&b.name));

        let skill_json = Value::Array(
            sorted_skills
                .iter()
                .map(|s| {
                    json!({
                        "description": s.description,
                        "name": s.name,
                    })
                })
                .collect(),
        );

        let tool_json = Value::Array(
            sorted_tools
                .iter()
                .map(|t| {
                    json!({
                        "allowed_phases": t.allowed_phases.iter().map(|p| p.as_str()).collect::<Vec<_>>(),
                        "description": t.description,
                        "name": t.name,
                        "parameters": t.parameters,
                    })
                })
                .collect(),
        );

        let mut prompt = String::from(instructions);
        prompt.push_str("## Available Skills (load full instructions with `skill_load`)\n");
        prompt.push_str(&to_canonical_json(&skill_json));
        prompt.push_str("\n\n## Static Tool Catalog\n");
        prompt.push_str(&to_canonical_json(&tool_json));
        prompt.push('\n');

        let sha256 = sha256_hex(&prompt);
        Self {
            system_prompt: prompt,
            sha256,
        }
    }

    pub fn verify_invariant(&self) -> Result<()> {
        let current = sha256_hex(&self.system_prompt);
        if current != self.sha256 {
            bail!(
                "FrozenPrefix invariance violation: expected sha256 {}, got {}",
                self.sha256,
                current
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::types::{Phase, RiskTier};

    #[test]
    fn frozen_prefix_is_deterministic_regardless_of_input_order() {
        let skills_a = vec![
            SkillIndexEntry {
                name: "z-skill".to_owned(),
                description: "Z".to_owned(),
            },
            SkillIndexEntry {
                name: "a-skill".to_owned(),
                description: "A".to_owned(),
            },
        ];
        let mut skills_b = skills_a.clone();
        skills_b.reverse();

        let tools_a = vec![
            ToolSpec {
                name: "git_status".to_owned(),
                description: "Git status".to_owned(),
                parameters: json!({"type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "integer"}}}),
                risk_tier: RiskTier::Tier1ReadOnly,
                allowed_phases: vec![Phase::Plan, Phase::Exec],
            },
            ToolSpec {
                name: "fs_read".to_owned(),
                description: "Read file".to_owned(),
                parameters: json!({"type": "object", "properties": {"path": {"type": "string"}}}),
                risk_tier: RiskTier::Tier1ReadOnly,
                allowed_phases: vec![Phase::Plan, Phase::Exec],
            },
        ];
        let mut tools_b = tools_a.clone();
        tools_b.reverse();

        let pa = FrozenPrefix::build(&skills_a, &tools_a);
        let pb = FrozenPrefix::build(&skills_b, &tools_b);
        assert_eq!(pa.sha256, pb.sha256);
        assert_eq!(pa.system_prompt, pb.system_prompt);
        pa.verify_invariant().expect("valid");
    }

    #[test]
    fn swarm_prefix_matches_xgrammar_structural_tag_newlines() {
        let p = FrozenPrefix::build_for_swarm(&[], &[]);
        assert!(
            p.system_prompt
                .contains("<tool_call>\n{\"name\":\"...\",\"arguments\":{...}}\n</tool_call>")
        );
        p.verify_invariant().expect("valid");
    }
}
