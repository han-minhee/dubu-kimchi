use std::path::Path;
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

static RE_RUST: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(fn|struct|enum|trait|impl|mod)\s+([A-Za-z_][A-Za-z0-9_:<>]*)",
    )
    .expect("valid regex")
});
static RE_TS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?(function\*?|class|interface|type|enum)\s+([A-Za-z_$][A-Za-z0-9_$]*)",
    )
    .expect("valid regex")
});
static RE_GO: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*(func|type)\s+(?:\([^)]*\)\s+)?([A-Za-z_][A-Za-z0-9_]*)").expect("valid regex")
});
static RE_C: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^\s*(?:typedef\s+)?(struct|enum|class|namespace)\s+([A-Za-z_][A-Za-z0-9_]*)|^[A-Za-z_][A-Za-z0-9_:*&\s]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^;]*$",
    )
    .expect("valid regex")
});
static RE_PYTHON: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(\s*)(?:async\s+)?(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)").expect("valid regex")
});

fn sha256_lines_prefix8(slice: &[&str]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut hasher = Sha256::new();
    for (i, line) in slice.iter().enumerate() {
        if i > 0 {
            hasher.update(b"\n");
        }
        hasher.update(line.as_bytes());
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(8);
    for &b in &digest[..4] {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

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
    let mut symbols = Vec::new();
    let mut idx = 0usize;
    while idx < lines.len() {
        let line = lines[idx];
        let matched = match lang {
            LangKind::Rust => RE_RUST.captures(line).map(|c| {
                let raw_name = &c[2];
                let name = if raw_name.ends_with('<') && !raw_name.contains('>') {
                    raw_name.trim_end_matches('<')
                } else {
                    raw_name
                };
                (c[1].to_owned(), name.to_owned())
            }),
            LangKind::TsJs => RE_TS
                .captures(line)
                .map(|c| (c[1].trim_end_matches('*').to_owned(), c[2].to_owned())),
            LangKind::Go => RE_GO
                .captures(line)
                .map(|c| (c[1].to_owned(), c[2].to_owned())),
            LangKind::CStyle => RE_C.captures(line).map(|c| {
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
            let end_line = find_brace_block_end(lines, idx, matches!(lang, LangKind::Rust)) + 1;
            let block_hash = sha256_lines_prefix8(&lines[idx..end_line]);
            let is_fn = matches!(kind.as_str(), "fn" | "function" | "func");
            symbols.push(CodeSymbol {
                kind,
                name,
                signature: line.trim().to_owned(),
                start_line,
                end_line,
                block_hash,
            });
            // Skip into body only if it's a single function; for `impl`/`mod`/`class`, allow nested symbols too
            if is_fn {
                idx = end_line;
                continue;
            }
        }
        idx += 1;
    }
    symbols
}

fn find_brace_block_end(lines: &[&str], start_idx: usize, is_rust: bool) -> usize {
    let mut depth: i32 = 0;
    let mut saw_open = false;
    let mut in_block_comment = false;
    let mut in_raw_string: Option<usize> = None;

    for (offset, line) in lines[start_idx..].iter().enumerate() {
        let bytes = line.as_bytes();
        let mut i = 0usize;
        let mut in_string: Option<u8> = None;
        let mut escaped = false;

        while i < bytes.len() {
            let ch = bytes[i];
            if let Some(hashes) = in_raw_string {
                if ch == b'"'
                    && i + hashes < bytes.len()
                    && bytes[i + 1..=i + hashes].iter().all(|&b| b == b'#')
                {
                    in_raw_string = None;
                    i += 1 + hashes;
                    continue;
                }
                i += 1;
                continue;
            }
            if in_block_comment {
                if ch == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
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
                } else if ch == b'\\' {
                    escaped = true;
                } else if ch == q {
                    in_string = None;
                }
                i += 1;
                continue;
            }
            if ch == b'/' && i + 1 < bytes.len() {
                if bytes[i + 1] == b'/' {
                    break;
                }
                if bytes[i + 1] == b'*' {
                    in_block_comment = true;
                    i += 2;
                    continue;
                }
            }
            if is_rust && let Some((hashes, end_pos)) = match_rust_raw_string_start(bytes, i) {
                in_raw_string = Some(hashes);
                i = end_pos;
                continue;
            }
            if is_rust && ch == b'\'' {
                if let Some(char_end) = match_rust_char_literal_end(line, i) {
                    i = char_end;
                } else {
                    // Rust lifetime (`'a`, `'static`) or loop label: do not open a quote state.
                    i += 1;
                }
                continue;
            }
            if ch == b'"' || ch == b'\'' {
                in_string = Some(ch);
                i += 1;
                continue;
            }
            if ch == b'{' {
                depth += 1;
                saw_open = true;
            } else if ch == b'}' {
                depth -= 1;
                if saw_open && depth <= 0 {
                    return start_idx + offset;
                }
            }
            i += 1;
        }
        if !saw_open && in_raw_string.is_none() && line.trim_end().ends_with(';') {
            return start_idx + offset;
        }
    }
    start_idx
}

fn match_rust_raw_string_start(bytes: &[u8], i: usize) -> Option<(usize, usize)> {
    let prev_is_ident = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
    if prev_is_ident {
        return None;
    }
    let mut j = if bytes[i] == b'r' {
        i + 1
    } else if (bytes[i] == b'b' || bytes[i] == b'c') && i + 1 < bytes.len() && bytes[i + 1] == b'r'
    {
        i + 2
    } else {
        return None;
    };
    let mut hashes = 0usize;
    while j < bytes.len() && bytes[j] == b'#' {
        hashes += 1;
        j += 1;
    }
    if j < bytes.len() && bytes[j] == b'"' {
        Some((hashes, j + 1))
    } else {
        None
    }
}

fn match_rust_char_literal_end(line: &str, quote_idx: usize) -> Option<usize> {
    let rest = &line[quote_idx + 1..];
    let mut chars = rest.char_indices();
    let (_, first) = chars.next()?;
    if first == '\\' {
        let (_, esc) = chars.next()?;
        match esc {
            'x' => {
                chars.next()?;
                chars.next()?;
            }
            'u' => {
                let (_, open) = chars.next()?;
                if open != '{' {
                    return None;
                }
                loop {
                    let (_, ch) = chars.next()?;
                    if ch == '}' {
                        break;
                    }
                    if !ch.is_ascii_hexdigit() && ch != '_' {
                        return None;
                    }
                }
            }
            _ => {}
        }
        let (close_off, close) = chars.next()?;
        (close == '\'').then_some(quote_idx + 1 + close_off + 1)
    } else if first != '\'' {
        let (close_off, close) = chars.next()?;
        (close == '\'').then_some(quote_idx + 1 + close_off + 1)
    } else {
        None
    }
}

fn extract_python(lines: &[&str]) -> Vec<CodeSymbol> {
    let mut symbols = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        if let Some(caps) = RE_PYTHON.captures(line) {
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
            let block_hash = sha256_lines_prefix8(&lines[idx..=end_idx]);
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
            let level = trimmed.bytes().take_while(|&b| b == b'#').count();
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
        symbols.push(CodeSymbol {
            kind: format!("h{level}"),
            name: title.clone(),
            signature: lines[*start_idx].trim().to_owned(),
            start_line: start_idx + 1,
            end_line: end_idx + 1,
            block_hash: sha256_lines_prefix8(&lines[*start_idx..=end_idx]),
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
        symbols.push(CodeSymbol {
            kind: "section".to_owned(),
            name: name.clone(),
            signature: name.clone(),
            start_line: start_idx + 1,
            end_line: end_idx + 1,
            block_hash: sha256_lines_prefix8(&lines[*start_idx..=end_idx]),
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

    #[test]
    fn rust_outline_handles_lifetimes_char_literals_and_raw_strings() {
        let rs = concat!(
            "pub fn parse<'a>(input: &'a str, tag: &'static str) -> char {\n",
            "    let brace = '}';\n",
            "    let escaped = '\\'';\n",
            "    let raw1 = r#\"} not end \"#;\n",
            "    let raw2 = r##\"outer \"# } \"##;\n",
            "    let multi = r#\"\n",
            "}\n",
            "\"#;\n",
            "    let _ = (input, tag, brace, escaped, raw1, raw2, multi);\n",
            "    '\\n'\n",
            "}\n",
            "\n",
            "pub fn after() {}\n",
        );
        let syms = extract_outline(Path::new("lib.rs"), rs);
        assert_eq!(syms.len(), 2);
        assert_eq!(syms[0].name, "parse");
        assert_eq!(syms[0].start_line, 1);
        assert_eq!(syms[0].end_line, 11);
        assert_eq!(syms[1].name, "after");
        assert_eq!(syms[1].start_line, 13);
        assert_eq!(syms[1].end_line, 13);
    }
}
