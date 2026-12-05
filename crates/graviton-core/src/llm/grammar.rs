use serde_json::{Value, json};

use crate::llm::canonical::canonicalize_value;
use crate::types::ToolSpec;

/// Build an XGrammar 2 `structural_tag` descriptor for vLLM `--structured-outputs-config.backend xgrammar`.
/// Keeps `<think>...</think>` and natural language prose completely unconstrained while enforcing
/// strict JSON schema compliance inside `<tool_call>...</tool_call>` blocks restricted to `allowed_tools`.
#[must_use]
pub fn build_vllm_structural_tags(allowed_tools: &[&ToolSpec]) -> Value {
    let variants: Vec<Value> = allowed_tools
        .iter()
        .map(|tool| {
            canonicalize_value(&json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["name", "arguments"],
                "properties": {
                    "name": {
                        "type": "string",
                        "const": tool.name
                    },
                    "arguments": tool.parameters
                }
            }))
        })
        .collect();

    let combined_schema = if variants.len() == 1 {
        variants[0].clone()
    } else {
        json!({
            "oneOf": variants
        })
    };

    canonicalize_value(&json!({
        "type": "structural_tag",
        "format": {
            "type": "triggered_tags",
            "triggers": ["<tool_call>"],
            "tags": [
                {
                    "begin": "<tool_call>\n",
                    "end": "\n</tool_call>",
                    "content": {
                        "type": "json_schema",
                        "json_schema": combined_schema
                    }
                }
            ],
            "at_least_one": false,
            "stop_after_first": false
        }
    }))
}

/// Build a llama.cpp GBNF grammar allowing unconstrained prose / `<think>` blocks and
/// constraining any `<tool_call>...</tool_call>` invocation to the phase-permitted tool names
/// and valid JSON object payloads.
#[must_use]
pub fn build_llamacpp_gbnf(allowed_tools: &[&ToolSpec]) -> String {
    let tool_names = if allowed_tools.is_empty() {
        r#""__none__""#.to_owned()
    } else {
        allowed_tools
            .iter()
            .map(|t| format!(r#""\"{name}\"""#, name = escape_gbnf_literal(&t.name)))
            .collect::<Vec<_>>()
            .join(" | ")
    };

    format!(
        r#"root ::= segment*
segment ::= tool-call | text-char
text-char ::= [^<] | "<" [^t] | "<t" [^o] | "<to" [^o] | "<too" [^l] | "<tool" [^_]
tool-call ::= "<tool_call>" ws "{{" ws "\"name\"" ws ":" ws tool-name ws "," ws "\"arguments\"" ws ":" ws json-object ws "}}" ws "</tool_call>"
tool-name ::= {tool_names}
json-object ::= "{{" ws ( json-pair ( "," ws json-pair )* )? "}}" ws
json-pair ::= json-string ws ":" ws json-value
json-value ::= json-object | json-array | json-string | json-number | "true" | "false" | "null"
json-array ::= "[" ws ( json-value ( "," ws json-value )* )? "]" ws
json-string ::= "\"" ( [^"\\] | "\\" ["\\/bfnrt] | "\\u" [0-9a-fA-F]{{4}} )* "\""
json-number ::= "-"? ( "0" | [1-9] [0-9]* ) ( "." [0-9]+ )? ( [eE] [+-]? [0-9]+ )?
ws ::= [ \t\n\r]*
"#
    )
}

fn escape_gbnf_literal(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::types::{Phase, RiskTier};

    fn sample_tools() -> Vec<ToolSpec> {
        vec![
            ToolSpec {
                name: "fs_read".to_owned(),
                description: "Read file".to_owned(),
                parameters: json!({"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}),
                risk_tier: RiskTier::Tier1ReadOnly,
                allowed_phases: vec![Phase::Plan, Phase::Exec],
            },
            ToolSpec {
                name: "plan_submit".to_owned(),
                description: "Submit plan".to_owned(),
                parameters: json!({"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}),
                risk_tier: RiskTier::Tier1ReadOnly,
                allowed_phases: vec![Phase::Plan],
            },
        ]
    }

    #[test]
    fn vllm_structural_tags_restrict_allowed_tools() {
        let tools = sample_tools();
        let refs: Vec<&ToolSpec> = tools.iter().take(1).collect();
        let tags = build_vllm_structural_tags(&refs);
        let serialized = serde_json::to_string(&tags).expect("serialize");
        assert!(serialized.contains("structural_tag"));
        assert!(serialized.contains("fs_read"));
        assert!(!serialized.contains("plan_submit"));
    }

    #[test]
    fn llamacpp_gbnf_includes_only_allowed_tool_names() {
        let tools = sample_tools();
        let refs: Vec<&ToolSpec> = tools.iter().take(1).collect();
        let gbnf = build_llamacpp_gbnf(&refs);
        assert!(gbnf.contains("root ::= segment*"));
        assert!(gbnf.contains("fs_read"));
        assert!(!gbnf.contains("plan_submit"));
    }
}
