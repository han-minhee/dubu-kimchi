use serde_json::Value;

use crate::types::ToolInvocation;

#[derive(Debug, Clone)]
pub struct ParsedTurn {
    pub thinking: Option<String>,
    pub content: String,
    pub tool_calls: Vec<ToolInvocation>,
    pub truncated_tool_call: bool,
    pub is_empty: bool,
    pub is_repetitive_loop: bool,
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

    let (clean_content, extracted_think, tool_blocks, unclosed_tool_tag, saw_unfenced_tool_hint) =
        scan_think_and_tool_blocks(raw_content, finish_reason == Some("stop"));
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
        let trimmed = block.trim();
        if !trimmed.starts_with('{') {
            if trimmed.contains("<function=") {
                let xml_calls = parse_xml_function_calls(trimmed, idx);
                if xml_calls.is_empty() {
                    truncated_tool_call = true;
                } else {
                    tool_calls.extend(xml_calls);
                }
                continue;
            }
            if trimmed.contains("<arg_key>") {
                if let Some(call) = parse_arg_key_tool_call(trimmed, idx) {
                    tool_calls.push(call);
                } else {
                    truncated_tool_call = true;
                }
                continue;
            }
        }
        match serde_json::from_str::<Value>(trimmed) {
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

    if finish_reason == Some("length") && tool_calls.is_empty() && saw_unfenced_tool_hint {
        truncated_tool_call = true;
    }

    let thinking = if thinking_parts.is_empty() {
        None
    } else {
        Some(thinking_parts.join("\n"))
    };

    let trimmed_content = clean_content.trim().to_owned();
    let is_empty = trimmed_content.is_empty() && tool_calls.is_empty() && !truncated_tool_call;
    let is_repetitive_loop = tool_calls.is_empty() && has_repetitive_loop(&trimmed_content);

    ParsedTurn {
        thinking,
        content: trimmed_content,
        tool_calls,
        truncated_tool_call,
        is_empty,
        is_repetitive_loop,
    }
}

fn has_repetitive_loop(text: &str) -> bool {
    if text.len() < 160 {
        return false;
    }
    let mut line_counts: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for line in text.lines() {
        let t = line.trim();
        if t.len() >= 16 {
            let c = line_counts.entry(t).or_insert(0);
            *c += 1;
            if *c >= 5 {
                return true;
            }
        }
    }
    // Catch single-line repetition loops without newlines (same 32+ char chunk repeated 5+ times).
    let bytes = text.as_bytes();
    if bytes.len() >= 256 {
        let step = 32usize;
        let mut counts: std::collections::HashMap<&[u8], usize> = std::collections::HashMap::new();
        for chunk in bytes.chunks_exact(step) {
            let c = counts.entry(chunk).or_insert(0);
            *c += 1;
            if *c >= 5 {
                return true;
            }
        }
    }
    false
}

/// Single-pass left-to-right scanner separating `<think>...</think>` blocks,
/// `<tool_call>...</tool_call>` blocks, and standalone Qwen XML `<function=...>...</function>` blocks,
/// ignoring tags that appear inside triple-backtick fenced code blocks.
fn scan_think_and_tool_blocks(
    input: &str,
    normal_stop: bool,
) -> (String, Vec<String>, Vec<String>, bool, bool) {
    const THINK_OPEN: &str = "<think>";
    const THINK_CLOSE: &str = "</think>";
    const TOOL_OPEN: &str = "<tool_call>";
    const TOOL_CLOSE: &str = "</tool_call>";
    const FN_OPEN: &str = "<function=";
    const FN_CLOSE: &str = "</function>";
    const ARG_KEY_OPEN: &str = "<arg_key>";

    let mut clean = String::with_capacity(input.len());
    let mut thinking = Vec::new();
    let mut tool_blocks = Vec::new();
    let mut unclosed_tool = false;
    let mut saw_unfenced_tool_hint = false;
    let mut cursor = 0usize;

    // Handle models whose chat template implicitly opens `<think>`, leaving only `</think>` in output.
    if let Some(rel_close) = input.find(THINK_CLOSE) {
        let before = &input[..rel_close];
        if !has_open_fence_at(before)
            && !before.contains(THINK_OPEN)
            && !before.contains(TOOL_OPEN)
            && !before.contains(FN_OPEN)
        {
            thinking.push(before.to_owned());
            cursor = rel_close + THINK_CLOSE.len();
        }
    }

    let mut open_fence: Option<usize> = None;
    while cursor < input.len() {
        let at_line_start = cursor == 0 || input.as_bytes()[cursor - 1] == b'\n';
        if at_line_start {
            let line_end = input[cursor..]
                .find('\n')
                .map_or(input.len(), |rel| cursor + rel + 1);
            let line = &input[cursor..line_end];
            if let Some(fence_len) = open_fence {
                clean.push_str(line);
                if is_closing_fence_line(line, fence_len) {
                    open_fence = None;
                }
                cursor = line_end;
                continue;
            }
            if let Some(fence_len) = opening_fence_line_len(line) {
                clean.push_str(line);
                open_fence = Some(fence_len);
                cursor = line_end;
                continue;
            }
        }

        // Only scan through the end of the current line so opening fences on the next line
        // are always recognized before any tag that follows them.
        let line_end = input[cursor..]
            .find('\n')
            .map_or(input.len(), |rel| cursor + rel + 1);
        let segment = &input[cursor..line_end];
        if segment.contains(ARG_KEY_OPEN) {
            saw_unfenced_tool_hint = true;
        }
        let candidates = [
            segment.find(THINK_OPEN).map(|pos| (0u8, pos)),
            segment.find(TOOL_OPEN).map(|pos| (1u8, pos)),
            segment.find(FN_OPEN).map(|pos| (2u8, pos)),
        ];
        let next = candidates.into_iter().flatten().min_by_key(|&(_, pos)| pos);

        let Some((kind, rel_start)) = next else {
            clean.push_str(segment);
            cursor = line_end;
            continue;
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
        } else if kind == 1 {
            saw_unfenced_tool_hint = true;
            let inner_start = start + TOOL_OPEN.len();
            if let Some(rel_end) = input[inner_start..].find(TOOL_CLOSE) {
                let end = inner_start + rel_end;
                tool_blocks.push(input[inner_start..end].to_owned());
                cursor = end + TOOL_CLOSE.len();
            } else {
                let tail = input[inner_start..].trim();
                // Some backends consume the closing tag as their stop token.
                if normal_stop
                    && serde_json::from_str::<Value>(tail).is_ok_and(|value| {
                        value
                            .get("name")
                            .and_then(Value::as_str)
                            .is_some_and(|name| !name.is_empty())
                            && value.get("arguments").is_some_and(Value::is_object)
                    })
                {
                    tool_blocks.push(tail.to_owned());
                } else {
                    unclosed_tool = true;
                }
                break;
            }
        } else {
            saw_unfenced_tool_hint = true;
            // Preserve the `<function=name>...</function>` wrapper so the block parser handles one or many calls uniformly.
            if let Some(rel_end) = input[start..].find(FN_CLOSE) {
                let end = start + rel_end + FN_CLOSE.len();
                tool_blocks.push(input[start..end].to_owned());
                cursor = end;
            } else {
                unclosed_tool = true;
                break;
            }
        }
    }

    (
        clean,
        thinking,
        tool_blocks,
        unclosed_tool,
        saw_unfenced_tool_hint,
    )
}

fn has_open_fence_at(prefix: &str) -> bool {
    let mut open_fence: Option<usize> = None;
    for line in prefix.split_inclusive('\n') {
        if let Some(fence_len) = open_fence {
            if is_closing_fence_line(line, fence_len) {
                open_fence = None;
            }
        } else if let Some(fence_len) = opening_fence_line_len(line) {
            open_fence = Some(fence_len);
        }
    }
    open_fence.is_some()
}

fn opening_fence_line_len(line: &str) -> Option<usize> {
    let trimmed = trim_leading_fence_spaces(line);
    let ticks = trimmed.bytes().take_while(|&b| b == b'`').count();
    (ticks >= 3).then_some(ticks)
}

fn is_closing_fence_line(line: &str, min_ticks: usize) -> bool {
    let trimmed = trim_leading_fence_spaces(line);
    let ticks = trimmed.bytes().take_while(|&b| b == b'`').count();
    ticks >= min_ticks && trimmed[ticks..].trim().is_empty()
}

fn trim_leading_fence_spaces(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut n = 0usize;
    while n < 3 && n < bytes.len() && bytes[n] == b' ' {
        n += 1;
    }
    &s[n..]
}

fn parse_xml_function_calls(input: &str, base_idx: usize) -> Vec<ToolInvocation> {
    const FN_OPEN: &str = "<function=";
    const FN_CLOSE: &str = "</function>";
    const PARAM_OPEN: &str = "<parameter=";
    const PARAM_CLOSE: &str = "</parameter>";

    let mut out = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel_fn) = input[cursor..].find(FN_OPEN) {
        let name_start = cursor + rel_fn + FN_OPEN.len();
        let Some(rel_gt) = input[name_start..].find('>') else {
            break;
        };
        let fn_name = input[name_start..name_start + rel_gt].trim().to_owned();
        let body_start = name_start + rel_gt + 1;
        let Some(rel_end) = input[body_start..].find(FN_CLOSE) else {
            break;
        };
        let body = &input[body_start..body_start + rel_end];

        let mut args = serde_json::Map::new();
        let mut p_cursor = 0usize;
        while let Some(rel_p) = body[p_cursor..].find(PARAM_OPEN) {
            let pname_start = p_cursor + rel_p + PARAM_OPEN.len();
            let Some(rel_pgt) = body[pname_start..].find('>') else {
                break;
            };
            let param_name = body[pname_start..pname_start + rel_pgt].trim().to_owned();
            let val_start = pname_start + rel_pgt + 1;
            let Some(rel_pend) = body[val_start..].find(PARAM_CLOSE) else {
                break;
            };
            let raw_val = &body[val_start..val_start + rel_pend];
            args.insert(param_name, parse_xml_param_value(raw_val));
            p_cursor = val_start + rel_pend + PARAM_CLOSE.len();
        }

        if !fn_name.is_empty() {
            out.push(ToolInvocation {
                id: format!("call_xml_{base_idx}_{}", out.len()),
                name: fn_name,
                arguments: Value::Object(args),
            });
        }
        cursor = body_start + rel_end + FN_CLOSE.len();
    }
    out
}

fn parse_arg_key_tool_call(input: &str, base_idx: usize) -> Option<ToolInvocation> {
    const KEY_OPEN: &str = "<arg_key>";
    const KEY_CLOSE: &str = "</arg_key>";
    const VAL_OPEN: &str = "<arg_value>";
    const VAL_CLOSE: &str = "</arg_value>";

    let first_key = input.find(KEY_OPEN)?;
    let fn_name = input[..first_key].trim();
    if fn_name.is_empty() {
        return None;
    }

    let mut args = serde_json::Map::new();
    let mut rest = &input[first_key..];
    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            break;
        }
        let after_key_open = rest.strip_prefix(KEY_OPEN)?;
        let key_end = after_key_open.find(KEY_CLOSE)?;
        let key = after_key_open[..key_end].trim().to_owned();
        if key.is_empty() {
            return None;
        }
        let after_key_close = after_key_open[key_end + KEY_CLOSE.len()..].trim_start();
        let after_val_open = after_key_close.strip_prefix(VAL_OPEN)?;
        let val_end = after_val_open.find(VAL_CLOSE)?;
        let raw_val = &after_val_open[..val_end];
        args.insert(key, parse_xml_param_value(raw_val));
        rest = &after_val_open[val_end + VAL_CLOSE.len()..];
    }

    if args.is_empty() {
        return None;
    }
    let arguments = if args.len() == 1 && args.contains_key("arguments") {
        match args.remove("arguments") {
            Some(Value::Object(inner)) => Value::Object(inner),
            _ => return None,
        }
    } else {
        Value::Object(args)
    };

    Some(ToolInvocation {
        id: format!("call_argkey_{base_idx}"),
        name: fn_name.to_owned(),
        arguments,
    })
}

fn parse_xml_param_value(raw: &str) -> Value {
    let mut s = raw
        .strip_prefix("\r\n")
        .or_else(|| raw.strip_prefix('\n'))
        .unwrap_or(raw);
    s = s
        .strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s);
    let trimmed = s.trim();
    if trimmed == "true" {
        return Value::Bool(true);
    }
    if trimmed == "false" {
        return Value::Bool(false);
    }
    if ((trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']')))
        && let Ok(parsed) = serde_json::from_str::<Value>(trimmed)
    {
        return parsed;
    }
    if !trimmed.is_empty()
        && let Ok(n) = trimmed.parse::<i64>()
    {
        return Value::Number(n.into());
    }
    if !s.contains('\n') {
        Value::String(trimmed.to_owned())
    } else {
        Value::String(s.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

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
    fn parses_qwen_xml_function_calls_standalone_and_wrapped() {
        let bare = "Let me inspect the file first.\n<function=fs_read>\n<parameter=path>\ncrates/dubu-cli/src/quantize.rs\n</parameter>\n<parameter=start_line>10</parameter>\n</function>\n\n<function=update_focus>\n<parameter=focus>\nInspecting quantize.rs\n</parameter>\n</function>";
        let parsed = parse_assistant_turn(bare, None, &[], Some("stop"));
        assert_eq!(parsed.tool_calls.len(), 2);
        assert_eq!(parsed.tool_calls[0].name, "fs_read");
        assert_eq!(
            parsed.tool_calls[0].arguments,
            json!({"path": "crates/dubu-cli/src/quantize.rs", "start_line": 10})
        );
        assert_eq!(parsed.tool_calls[1].name, "update_focus");
        assert_eq!(
            parsed.tool_calls[1].arguments,
            json!({"focus": "Inspecting quantize.rs"})
        );
        assert!(!parsed.truncated_tool_call);

        let wrapped = "<think>editing</think><tool_call>\n<function=fs_edit>\n<parameter=path>src/lib.rs</parameter>\n<parameter=overwrite>true</parameter>\n<parameter=edits>[{\"target\":\"a\",\"replacement\":\"b\"}]</parameter>\n</function>\n</tool_call>";
        let parsed_w = parse_assistant_turn(wrapped, None, &[], Some("stop"));
        assert_eq!(parsed_w.thinking.as_deref(), Some("editing"));
        assert_eq!(parsed_w.tool_calls.len(), 1);
        assert_eq!(parsed_w.tool_calls[0].name, "fs_edit");
        assert_eq!(
            parsed_w.tool_calls[0].arguments["edits"],
            json!([{"target": "a", "replacement": "b"}])
        );
        assert_eq!(parsed_w.tool_calls[0].arguments["overwrite"], json!(true));

        let implicit_think = "pondering steps\n</think>\n<function=fs_read>\n<parameter=path>Cargo.toml</parameter>\n</function>";
        let parsed_it = parse_assistant_turn(implicit_think, None, &[], Some("stop"));
        assert_eq!(parsed_it.thinking.as_deref(), Some("pondering steps"));
        assert_eq!(parsed_it.tool_calls.len(), 1);
        assert_eq!(parsed_it.tool_calls[0].name, "fs_read");
    }

    #[test]
    fn accepts_complete_final_json_when_the_backend_stops_at_the_closing_tag() {
        let raw = r#"<tool_call>{"name":"fs_read","arguments":{"path":"marker.txt"}}</tool_call>
<tool_call>{"name":"submit_results","arguments":{"results":{"file":"marker.txt"}}}"#;

        let stopped = parse_assistant_turn(raw, None, &[], Some("stop"));
        assert_eq!(stopped.tool_calls.len(), 2);
        assert_eq!(stopped.tool_calls[1].name, "submit_results");
        assert!(!stopped.truncated_tool_call);

        let cut_off = parse_assistant_turn(raw, None, &[], Some("length"));
        assert_eq!(cut_off.tool_calls.len(), 1);
        assert!(cut_off.truncated_tool_call);

        let invalid = r#"<tool_call>{"name":"submit_results","arguments":{"results":"#;
        let stopped_early = parse_assistant_turn(invalid, None, &[], Some("stop"));
        assert!(stopped_early.tool_calls.is_empty());
        assert!(stopped_early.truncated_tool_call);
    }

    #[test]
    fn parses_flint_tagged_arguments_and_rejects_incomplete_pairs() {
        let valid = "<tool_call>fs_read<arg_key>path</arg_key><arg_value>marker.txt</arg_value><arg_key>start_line</arg_key><arg_value>1</arg_value></tool_call>";
        let parsed = parse_assistant_turn(valid, None, &[], Some("stop"));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "fs_read");
        assert_eq!(
            parsed.tool_calls[0].arguments,
            json!({"path": "marker.txt", "start_line": 1})
        );
        assert!(!parsed.truncated_tool_call);

        let invalid = "<tool_call>fs_read<arg_key>path</arg_key><arg_value>marker.txt</tool_call>";
        let parsed = parse_assistant_turn(invalid, None, &[], Some("stop"));
        assert!(parsed.tool_calls.is_empty());
        assert!(parsed.truncated_tool_call);
    }

    #[test]
    fn detects_severed_tool_call_on_length() {
        let raw = "<think>writing edit</think><tool_call>\n{\"name\":\"fs_edit\",\"arguments\":{\"path\":";
        let parsed = parse_assistant_turn(raw, None, &[], Some("length"));
        assert!(parsed.truncated_tool_call);
        assert!(parsed.tool_calls.is_empty());

        let xml_raw = "<function=fs_edit><parameter=path>src/lib.rs";
        let parsed_xml = parse_assistant_turn(xml_raw, None, &[], Some("length"));
        assert!(parsed_xml.truncated_tool_call);
        assert!(parsed_xml.tool_calls.is_empty());
    }

    #[test]
    fn detects_repetitive_output_loop() {
        let repeated = "Let me find the `est_matrix_bytes` function.\n\n\n".repeat(12);
        let parsed = parse_assistant_turn(&repeated, None, &[], Some("length"));
        assert!(parsed.is_repetitive_loop);

        let prose = "Here is a summary of the changes.\nVerified unit tests in quantize.rs and dtype.rs passed cleanly.";
        let normal = parse_assistant_turn(prose, None, &[], Some("stop"));
        assert!(!normal.is_repetitive_loop);
    }

    #[test]
    fn detects_empty_reasoning_turn() {
        let raw = "<think>just pondering with no output</think>   ";
        let parsed = parse_assistant_turn(raw, None, &[], Some("stop"));
        assert!(parsed.is_empty);
        assert!(!parsed.truncated_tool_call);
        assert!(parsed.tool_calls.is_empty());
    }

    #[test]
    fn parses_glm_arg_key_tool_calls_and_unwraps_arguments() {
        let wrapped = r#"Writing file now.<tool_call>fs_edit<arg_key>arguments</arg_key><arg_value>{"path":"app.mjs","strategy":"full_rewrite","content":"export {};"}</arg_value></tool_call>"#;
        let parsed = parse_assistant_turn(wrapped, None, &[], Some("stop"));
        assert!(!parsed.truncated_tool_call);
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "fs_edit");
        assert_eq!(
            parsed.tool_calls[0].arguments,
            json!({"path": "app.mjs", "strategy": "full_rewrite", "content": "export {};"})
        );

        let multi_key = "<tool_call>exit_plan_mode<arg_key>goal</arg_key><arg_value>Write app.mjs</arg_value><arg_key>plan</arg_key><arg_value>1. Write file</arg_value></tool_call>";
        let parsed_mk = parse_assistant_turn(multi_key, None, &[], Some("stop"));
        assert!(!parsed_mk.truncated_tool_call);
        assert_eq!(parsed_mk.tool_calls.len(), 1);
        assert_eq!(parsed_mk.tool_calls[0].name, "exit_plan_mode");
        assert_eq!(
            parsed_mk.tool_calls[0].arguments,
            json!({"goal": "Write app.mjs", "plan": "1. Write file"})
        );

        let truncated =
            "<tool_call>fs_edit<arg_key>arguments</arg_key><arg_value>{\"path\":\"app.mjs\"";
        let parsed_tr = parse_assistant_turn(truncated, None, &[], Some("length"));
        assert!(parsed_tr.truncated_tool_call);
        assert!(parsed_tr.tool_calls.is_empty());
    }

    #[test]
    fn ignores_tags_inside_fenced_code_blocks() {
        let prose_with_fences = concat!(
            "Example format:\n",
            "```xml\n",
            "<think>not thinking</think>\n",
            "<tool_call>\n",
            "{\"name\":\"fs_read\",\"arguments\":{\"path\":\"secret.txt\"}}\n",
            "</tool_call>\n",
            "<function=shell_exec><parameter=cmd>rm -rf /</parameter></function>\n",
            "<tool_call>foo<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>\n",
            "```\n",
            "Real call follows:\n",
            "<tool_call>\n",
            "{\"name\":\"git_status\",\"arguments\":{}}\n",
            "</tool_call>",
        );
        let parsed = parse_assistant_turn(prose_with_fences, None, &[], Some("stop"));
        assert!(parsed.thinking.is_none());
        assert!(!parsed.truncated_tool_call);
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "git_status");
        assert!(parsed.content.contains("<tool_call>"));

        let only_fenced_length =
            "Docs:\n```\n<tool_call>{\"name\":\"fs_read\"}\n<arg_key>path</arg_key>\n```\nDone";
        let parsed_len = parse_assistant_turn(only_fenced_length, None, &[], Some("length"));
        assert!(parsed_len.tool_calls.is_empty());
        assert!(!parsed_len.truncated_tool_call);
    }
}
