use serde_json::Value;

use crate::types::ToolInvocation;

#[derive(Debug, Clone)]
pub struct ParsedTurn {
    pub thinking: Option<String>,
    pub content: String,
    pub tool_calls: Vec<ToolInvocation>,
    pub truncated_tool_call: bool,
    pub is_empty: bool,
}

#[derive(Debug, Clone)]
pub struct RawNativeToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: String,
}

/// Parse assistant output combining native OpenAI `tool_calls`, `<think>...</think>` blocks,
/// and `<tool_call>{...}</tool_call>` structural tags, while detecting severed tool calls
/// and empty-reasoning stall turns.
#[must_use]
pub fn parse_assistant_turn(
    raw_content: &str,
    raw_reasoning: Option<&str>,
    native_tool_calls: &[RawNativeToolCall],
    finish_reason: Option<&str>,
) -> ParsedTurn {
    let mut thinking_parts: Vec<String> = Vec::new();
    if let Some(r) = raw_reasoning
        && !r.trim().is_empty()
    {
        thinking_parts.push(r.trim().to_owned());
    }

    let (clean_content, extracted_think, tool_blocks, unclosed_tool_tag) =
        scan_think_and_tool_blocks(raw_content);
    for t in extracted_think {
        if !t.trim().is_empty() {
            thinking_parts.push(t.trim().to_owned());
        }
    }

    let mut tool_calls = Vec::new();
    let mut truncated_tool_call = unclosed_tool_tag;

    for (idx, tc) in native_tool_calls.iter().enumerate() {
        match serde_json::from_str::<Value>(&tc.arguments) {
            Ok(args) => {
                tool_calls.push(ToolInvocation {
                    id: tc
                        .id
                        .clone()
                        .unwrap_or_else(|| format!("call_native_{idx}")),
                    name: tc.name.clone(),
                    arguments: args,
                });
            }
            Err(_) => {
                truncated_tool_call = true;
            }
        }
    }

    for (idx, block) in tool_blocks.into_iter().enumerate() {
        match serde_json::from_str::<Value>(block.trim()) {
            Ok(val) => {
                let name = val.get("name").and_then(Value::as_str).map(str::to_owned);
                let args = val.get("arguments").cloned().unwrap_or_else(|| {
                    if let Some(obj) = val.as_object() {
                        let mut cloned = obj.clone();
                        cloned.remove("name");
                        Value::Object(cloned)
                    } else {
                        Value::Object(Default::default())
                    }
                });
                if let Some(name) = name {
                    tool_calls.push(ToolInvocation {
                        id: format!("call_tag_{idx}"),
                        name,
                        arguments: args,
                    });
                } else {
                    truncated_tool_call = true;
                }
            }
            Err(_) => {
                truncated_tool_call = true;
            }
        }
    }

    if finish_reason == Some("length")
        && tool_calls.is_empty()
        && raw_content.contains("<tool_call>")
    {
        truncated_tool_call = true;
    }

    let thinking = if thinking_parts.is_empty() {
        None
    } else {
        Some(thinking_parts.join("\n"))
    };

    let trimmed_content = clean_content.trim().to_owned();
    let is_empty = trimmed_content.is_empty() && tool_calls.is_empty() && !truncated_tool_call;

    ParsedTurn {
        thinking,
        content: trimmed_content,
        tool_calls,
        truncated_tool_call,
        is_empty,
    }
}

/// Single-pass left-to-right scanner separating `<think>...</think>` blocks from
/// `<tool_call>...</tool_call>` blocks so nested tags inside either block are never
/// misinterpreted across passes.
fn scan_think_and_tool_blocks(input: &str) -> (String, Vec<String>, Vec<String>, bool) {
    const THINK_OPEN: &str = "<think>";
    const THINK_CLOSE: &str = "</think>";
    const TOOL_OPEN: &str = "<tool_call>";
    const TOOL_CLOSE: &str = "</tool_call>";

    let mut clean = String::with_capacity(input.len());
    let mut thinking = Vec::new();
    let mut tool_blocks = Vec::new();
    let mut unclosed_tool = false;
    let mut cursor = 0usize;

    while cursor < input.len() {
        let rest = &input[cursor..];
        let next_think = rest.find(THINK_OPEN);
        let next_tool = rest.find(TOOL_OPEN);

        let (kind, rel_start) = match (next_think, next_tool) {
            (Some(a), Some(b)) if a <= b => (0u8, a),
            (Some(_), Some(b)) => (1u8, b),
            (Some(a), None) => (0u8, a),
            (None, Some(b)) => (1u8, b),
            (None, None) => {
                clean.push_str(rest);
                break;
            }
        };

        let start = cursor + rel_start;
        clean.push_str(&input[cursor..start]);

        if kind == 0 {
            let inner_start = start + THINK_OPEN.len();
            if let Some(rel_end) = input[inner_start..].find(THINK_CLOSE) {
                let end = inner_start + rel_end;
                thinking.push(input[inner_start..end].to_owned());
                cursor = end + THINK_CLOSE.len();
            } else {
                thinking.push(input[inner_start..].to_owned());
                break;
            }
        } else {
            let inner_start = start + TOOL_OPEN.len();
            if let Some(rel_end) = input[inner_start..].find(TOOL_CLOSE) {
                let end = inner_start + rel_end;
                tool_blocks.push(input[inner_start..end].to_owned());
                cursor = end + TOOL_CLOSE.len();
            } else {
                unclosed_tool = true;
                break;
            }
        }
    }

    (clean, thinking, tool_blocks, unclosed_tool)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_think_and_tool_call_tags() {
        let raw = "<think>Checking files first.</think>\nLet me read the file.\n<tool_call>\n{\"name\":\"fs_read\",\"arguments\":{\"path\":\"src/lib.rs\"}}\n</tool_call>";
        let parsed = parse_assistant_turn(raw, None, &[], Some("stop"));
        assert_eq!(parsed.thinking.as_deref(), Some("Checking files first."));
        assert_eq!(parsed.content, "Let me read the file.");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "fs_read");
        assert!(!parsed.truncated_tool_call);
        assert!(!parsed.is_empty);
    }

    #[test]
    fn detects_severed_tool_call_on_length() {
        let raw = "<think>writing edit</think><tool_call>\n{\"name\":\"fs_edit\",\"arguments\":{\"path\":";
        let parsed = parse_assistant_turn(raw, None, &[], Some("length"));
        assert!(parsed.truncated_tool_call);
        assert!(parsed.tool_calls.is_empty());
    }

    #[test]
    fn detects_empty_reasoning_turn() {
        let raw = "<think>just pondering with no output</think>   ";
        let parsed = parse_assistant_turn(raw, None, &[], Some("stop"));
        assert!(parsed.is_empty);
        assert!(!parsed.truncated_tool_call);
        assert!(parsed.tool_calls.is_empty());
    }
}
