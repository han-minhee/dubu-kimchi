use std::path::Path;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::llm::canonical::sha256_hex;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CodeSymbol {
    pub kind: String,
    pub name: String,
    pub signature: String,
    pub start_line: usize,
    pub end_line: usize,
    pub block_hash: String,
}

#[must_use]
pub fn extract_outline(path: &Path, content: &str) -> Vec<CodeSymbol> {
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    match ext.as_str() {
        "rs" => extract_brace_lang(&lines, LangKind::Rust),
        "ts" | "tsx" | "js" | "jsx" | "mjs" | "cjs" => extract_brace_lang(&lines, LangKind::TsJs),
        "go" => extract_brace_lang(&lines, LangKind::Go),
        "c" | "h" | "cc" | "cpp" | "hpp" => extract_brace_lang(&lines, LangKind::CStyle),
        "py" => extract_python(&lines),
        "md" | "markdown" => extract_markdown(&lines),
        "toml" => extract_toml(&lines),
        _ => Vec::new(),
    }
}

#[derive(Clone, Copy)]
enum LangKind {
    Rust,
    TsJs,
    Go,
    CStyle,
}

fn extract_brace_lang(lines: &[&str], lang: LangKind) -> Vec<CodeSymbol> {
    let re_rust = Regex::new(
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(fn|struct|enum|trait|impl|mod)\s+([A-Za-z_][A-Za-z0-9_:<>]*)",
    )
    .expect("valid regex");
    let re_ts = Regex::new(
        r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?(function\*?|class|interface|type|enum)\s+([A-Za-z_$][A-Za-z0-9_$]*)",
    )
    .expect("valid regex");
    let re_go = Regex::new(r"^\s*(func|type)\s+(?:\([^)]*\)\s+)?([A-Za-z_][A-Za-z0-9_]*)")
        .expect("valid regex");
    let re_c = Regex::new(
        r"^\s*(?:typedef\s+)?(struct|enum|class|namespace)\s+([A-Za-z_][A-Za-z0-9_]*)|^[A-Za-z_][A-Za-z0-9_:*&\s]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^;]*$",
    )
    .expect("valid regex");

    let mut symbols = Vec::new();
    let mut idx = 0usize;
    while idx < lines.len() {
        let line = lines[idx];
        let matched = match lang {
            LangKind::Rust => re_rust
                .captures(line)
                .map(|c| (c[1].to_owned(), c[2].to_owned())),
            LangKind::TsJs => re_ts
                .captures(line)
                .map(|c| (c[1].trim_end_matches('*').to_owned(), c[2].to_owned())),
            LangKind::Go => re_go
                .captures(line)
                .map(|c| (c[1].to_owned(), c[2].to_owned())),
            LangKind::CStyle => re_c.captures(line).map(|c| {
                if let (Some(k), Some(n)) = (c.get(1), c.get(2)) {
                    (k.as_str().to_owned(), n.as_str().to_owned())
                } else {
                    (
                        "fn".to_owned(),
                        c.get(3).map_or("unknown", |m| m.as_str()).to_owned(),
                    )
                }
            }),
        };

        if let Some((kind, name)) = matched {
            let start_line = idx + 1;
            let end_line = find_brace_block_end(lines, idx) + 1;
            let block = lines[idx..end_line].join("\n");
            let block_hash = sha256_hex(&block)[..8].to_owned();
            symbols.push(CodeSymbol {
                kind,
                name,
                signature: line.trim().to_owned(),
                start_line,
                end_line,
                block_hash,
            });
            // Skip into body only if it's a single function; for `impl`/`mod`/`class`, allow nested symbols too
            if matches!(
                symbols.last().map(|s| s.kind.as_str()),
                Some("fn" | "function" | "func")
            ) {
                idx = end_line;
                continue;
            }
        }
        idx += 1;
    }
    symbols
}

fn find_brace_block_end(lines: &[&str], start_idx: usize) -> usize {
    let mut depth: i32 = 0;
    let mut saw_open = false;
    let mut in_block_comment = false;

    for (offset, line) in lines[start_idx..].iter().enumerate() {
        let chars: Vec<char> = line.chars().collect();
        let mut i = 0usize;
        let mut in_string: Option<char> = None;
        let mut escaped = false;

        while i < chars.len() {
            let ch = chars[i];
            if in_block_comment {
                if ch == '*' && i + 1 < chars.len() && chars[i + 1] == '/' {
                    in_block_comment = false;
                    i += 2;
                    continue;
                }
                i += 1;
                continue;
            }
            if let Some(q) = in_string {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == q {
                    in_string = None;
                }
                i += 1;
                continue;
            }
            if ch == '/' && i + 1 < chars.len() {
                if chars[i + 1] == '/' {
                    break;
                }
                if chars[i + 1] == '*' {
                    in_block_comment = true;
                    i += 2;
                    continue;
                }
            }
            if ch == '"' || ch == '\'' {
                in_string = Some(ch);
                i += 1;
                continue;
            }
            if ch == '{' {
                depth += 1;
                saw_open = true;
            } else if ch == '}' {
                depth -= 1;
                if saw_open && depth <= 0 {
                    return start_idx + offset;
                }
            }
            i += 1;
        }
        if !saw_open && line.trim_end().ends_with(';') {
            return start_idx + offset;
        }
    }
    start_idx
}

fn extract_python(lines: &[&str]) -> Vec<CodeSymbol> {
    let re = Regex::new(r"^(\s*)(?:async\s+)?(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
        .expect("valid regex");
    let mut symbols = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        if let Some(caps) = re.captures(line) {
            let base_indent = caps[1].len();
            let kind = caps[2].to_owned();
            let name = caps[3].to_owned();
            let mut end_idx = idx;
            for (j, next_line) in lines.iter().enumerate().skip(idx + 1) {
                let trimmed = next_line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                let indent = next_line.len() - next_line.trim_start().len();
                if indent <= base_indent {
                    break;
                }
                end_idx = j;
            }
            let block = lines[idx..=end_idx].join("\n");
            let block_hash = sha256_hex(&block)[..8].to_owned();
            symbols.push(CodeSymbol {
                kind,
                name,
                signature: line.trim().to_owned(),
                start_line: idx + 1,
                end_line: end_idx + 1,
                block_hash,
            });
        }
    }
    symbols
}

fn extract_markdown(lines: &[&str]) -> Vec<CodeSymbol> {
    let mut headings: Vec<(usize, usize, String)> = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.starts_with('#') {
            let level = trimmed.chars().take_while(|&c| c == '#').count();
            let title = trimmed[level..].trim().to_owned();
            if !title.is_empty() {
                headings.push((idx, level, title));
            }
        }
    }
    let mut symbols = Vec::new();
    for (i, (start_idx, level, title)) in headings.iter().enumerate() {
        let end_idx = headings
            .iter()
            .skip(i + 1)
            .find(|(_, next_lvl, _)| *next_lvl <= *level)
            .map_or(lines.len().saturating_sub(1), |(next_idx, _, _)| {
                next_idx.saturating_sub(1)
            });
        let block = lines[*start_idx..=end_idx].join("\n");
        symbols.push(CodeSymbol {
            kind: format!("h{level}"),
            name: title.clone(),
            signature: lines[*start_idx].trim().to_owned(),
            start_line: start_idx + 1,
            end_line: end_idx + 1,
            block_hash: sha256_hex(&block)[..8].to_owned(),
        });
    }
    symbols
}

fn extract_toml(lines: &[&str]) -> Vec<CodeSymbol> {
    let mut sections: Vec<(usize, String)> = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            sections.push((idx, trimmed.to_owned()));
        }
    }
    let mut symbols = Vec::new();
    for (i, (start_idx, name)) in sections.iter().enumerate() {
        let end_idx = sections
            .get(i + 1)
            .map_or(lines.len().saturating_sub(1), |(next_idx, _)| {
                next_idx.saturating_sub(1)
            });
        let block = lines[*start_idx..=end_idx].join("\n");
        symbols.push(CodeSymbol {
            kind: "section".to_owned(),
            name: name.clone(),
            signature: name.clone(),
            start_line: start_idx + 1,
            end_line: end_idx + 1,
            block_hash: sha256_hex(&block)[..8].to_owned(),
        });
    }
    symbols
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_rust_and_python_symbols() {
        let rs = "pub fn add(a: i32, b: i32) -> i32 {\n    let s = \"}\";\n    a + b\n}\n\nstruct Foo {\n    x: i32,\n}\n";
        let syms = extract_outline(Path::new("lib.rs"), rs);
        assert_eq!(syms.len(), 2);
        assert_eq!(syms[0].name, "add");
        assert_eq!(syms[0].start_line, 1);
        assert_eq!(syms[0].end_line, 4);
        assert_eq!(syms[1].name, "Foo");

        let py = "class Worker:\n    def run(self):\n        return 1\n\ndef helper():\n    pass\n";
        let py_syms = extract_outline(Path::new("mod.py"), py);
        assert_eq!(py_syms.len(), 3);
        assert_eq!(py_syms[0].name, "Worker");
        assert_eq!(py_syms[0].end_line, 3);
        assert_eq!(py_syms[2].name, "helper");
    }
}
