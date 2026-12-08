use std::fmt::Write as _;
use std::io::Write;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;
use thiserror::Error;

use crate::llm::canonical::sha256_hex;
use crate::tools::outline::extract_outline;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum HashlineEdit {
    ReplaceRange {
        start_anchor: String,
        end_anchor: String,
        new_lines: Vec<String>,
    },
    InsertAfter {
        anchor: String,
        new_lines: Vec<String>,
    },
    DeleteRange {
        start_anchor: String,
        end_anchor: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EditOutcome {
    pub path: String,
    pub strategy: String,
    pub lines_before: usize,
    pub lines_after: usize,
    pub file_sha256: String,
    pub whitespace_recovered: bool,
    pub updated_slice: String,
}

#[derive(Debug, Error)]
pub enum EditError {
    #[error("stale or invalid anchor `{anchor}`: {reason}\nCurrent context:\n{context}")]
    StaleHash {
        anchor: String,
        reason: String,
        context: String,
    },
    #[error("overlapping or out-of-order edit ranges: {0}")]
    InvalidEditOrder(String),
    #[error("symbol `{symbol}` block hash mismatch: expected {expected}, actual {actual}")]
    StaleBlockHash {
        symbol: String,
        expected: String,
        actual: String,
    },
    #[error("symbol `{0}` not found in outline")]
    SymbolNotFound(String),
    #[error("file sha256 mismatch: expected {expected}, actual {actual}")]
    StaleFileHash { expected: String, actual: String },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Deterministic 4-hex-char ASCII bytes of a line without intermediate hex-string allocation.
#[inline]
#[must_use]
pub fn line_hash4_bytes(line: &str) -> [u8; 4] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let trimmed = line.strip_suffix('\r').unwrap_or(line);
    let mut hasher = Sha256::new();
    hasher.update(trimmed.as_bytes());
    let digest = hasher.finalize();
    [
        HEX[(digest[0] >> 4) as usize],
        HEX[(digest[0] & 0x0f) as usize],
        HEX[(digest[1] >> 4) as usize],
        HEX[(digest[1] & 0x0f) as usize],
    ]
}

/// Deterministic 4-hex-char line content hash (ignoring trailing `\r`).
#[must_use]
pub fn line_hash4(line: &str) -> String {
    let bytes = line_hash4_bytes(line);
    String::from_utf8(bytes.to_vec()).expect("valid ASCII hex")
}

/// Deterministic 4-hex-char hash ignoring leading whitespace for indentation recovery.
#[must_use]
pub fn normalized_line_hash4(line: &str) -> String {
    let trimmed = line.strip_suffix('\r').unwrap_or(line).trim_start();
    line_hash4(trimmed)
}

/// Format a 1-based inclusive line range with Hashline `line:hash4| text` prefixes.
#[must_use]
pub fn format_hashline_slice(content: &str, start_line: usize, end_line: usize) -> String {
    let lines: Vec<&str> = split_lines_preserving(content);
    if lines.is_empty() {
        return String::new();
    }
    let start = start_line.max(1).min(lines.len());
    let end = end_line.max(start).min(lines.len());
    let approx_chars = lines[start - 1..end]
        .iter()
        .map(|l| l.len() + 12)
        .sum::<usize>();
    let mut out = String::with_capacity(approx_chars);
    for line_no in start..=end {
        let line = lines[line_no - 1];
        let hash_bytes = line_hash4_bytes(line);
        let hash_str = std::str::from_utf8(&hash_bytes).expect("valid ASCII hex");
        let _ = writeln!(out, "{line_no}:{hash_str}| {line}");
    }
    out
}

pub fn parse_anchor(anchor: &str) -> Result<(usize, String), String> {
    let trimmed = anchor.trim();
    let (line_part, hash_part) = trimmed
        .split_once(':')
        .ok_or_else(|| "anchor must have `<line>:<hash4>` format".to_owned())?;
    let line_no = line_part
        .trim()
        .parse::<usize>()
        .map_err(|_| format!("invalid line number `{line_part}`"))?;
    // An anchor may be copied directly from the line shown by fs_read.
    let hash = hash_part
        .split_once('|')
        .map_or(hash_part, |(hash, _)| hash);
    let hash = hash.trim().to_ascii_lowercase();
    if hash.len() != 4 || !hash.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(format!("hash `{hash}` must be 4 hex chars"));
    }
    Ok((line_no, hash))
}

/// Apply one or more Hashline edits atomically. All anchors are validated against the file
/// state before any mutation occurs, with deterministic ±3-line / leading-whitespace recovery
/// when unique, and contextual `line:hash4|` error reporting on mismatch.
pub fn apply_hashline_patch(path: &Path, edits: &[HashlineEdit]) -> Result<EditOutcome, EditError> {
    if edits.is_empty() {
        return Err(EditError::InvalidEditOrder("no edits provided".to_owned()));
    }
    let raw = std::fs::read_to_string(path)?;
    let line_ending = detect_line_ending(&raw);
    let had_trailing_nl = raw.ends_with('\n');
    let mut lines: Vec<String> = split_lines_preserving(&raw)
        .into_iter()
        .map(str::to_owned)
        .collect();
    let lines_before = lines.len();

    enum ResolvedOp {
        Replace {
            start_idx: usize,
            end_idx: usize,
            new_lines: Vec<String>,
        },
        InsertAfter {
            idx: usize,
            new_lines: Vec<String>,
        },
    }

    let mut resolved = Vec::with_capacity(edits.len());
    let mut any_recovered = false;

    for edit in edits {
        match edit {
            HashlineEdit::ReplaceRange {
                start_anchor,
                end_anchor,
                new_lines,
            } => {
                let (s_idx, rec1) = resolve_anchor(&lines, start_anchor)?;
                let (e_idx, rec2) = resolve_anchor(&lines, end_anchor)?;
                if s_idx > e_idx {
                    return Err(EditError::InvalidEditOrder(format!(
                        "start anchor {} resolved after end anchor {}",
                        s_idx + 1,
                        e_idx + 1
                    )));
                }
                any_recovered |= rec1 || rec2;
                resolved.push((
                    s_idx,
                    e_idx,
                    ResolvedOp::Replace {
                        start_idx: s_idx,
                        end_idx: e_idx,
                        new_lines: new_lines.clone(),
                    },
                ));
            }
            HashlineEdit::DeleteRange {
                start_anchor,
                end_anchor,
            } => {
                let (s_idx, rec1) = resolve_anchor(&lines, start_anchor)?;
                let (e_idx, rec2) = resolve_anchor(&lines, end_anchor)?;
                if s_idx > e_idx {
                    return Err(EditError::InvalidEditOrder(format!(
                        "start anchor {} resolved after end anchor {}",
                        s_idx + 1,
                        e_idx + 1
                    )));
                }
                any_recovered |= rec1 || rec2;
                resolved.push((
                    s_idx,
                    e_idx,
                    ResolvedOp::Replace {
                        start_idx: s_idx,
                        end_idx: e_idx,
                        new_lines: Vec::new(),
                    },
                ));
            }
            HashlineEdit::InsertAfter { anchor, new_lines } => {
                let (idx, rec) = resolve_anchor(&lines, anchor)?;
                any_recovered |= rec;
                resolved.push((
                    idx,
                    idx,
                    ResolvedOp::InsertAfter {
                        idx,
                        new_lines: new_lines.clone(),
                    },
                ));
            }
        }
    }

    // Sort bottom-up so earlier line indices remain valid while splicing, checking overlaps.
    resolved.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    for pair in resolved.windows(2) {
        let (_, prev_end, _) = &pair[1];
        let (next_start, _, _) = &pair[0];
        if prev_end >= next_start {
            return Err(EditError::InvalidEditOrder(format!(
                "edit ranges overlap around line {}",
                next_start + 1
            )));
        }
    }

    let mut focus_line = 1usize;
    for (_, _, op) in resolved {
        match op {
            ResolvedOp::Replace {
                start_idx,
                end_idx,
                new_lines,
            } => {
                lines.splice(start_idx..=end_idx, new_lines);
                focus_line = start_idx + 1;
            }
            ResolvedOp::InsertAfter { idx, new_lines } => {
                let insert_at = idx + 1;
                lines.splice(insert_at..insert_at, new_lines);
                focus_line = insert_at + 1;
            }
        }
    }

    let final_text = join_lines(&lines, line_ending, had_trailing_nl);
    atomic_write(path, final_text.as_bytes())?;

    let slice_start = focus_line.saturating_sub(3).max(1);
    let slice_end = (focus_line + 8).min(lines.len().max(1));

    Ok(EditOutcome {
        path: path.display().to_string(),
        strategy: "hashline".to_owned(),
        lines_before,
        lines_after: lines.len(),
        file_sha256: sha256_hex(&final_text),
        whitespace_recovered: any_recovered,
        updated_slice: format_hashline_slice(&final_text, slice_start, slice_end),
    })
}

/// AdaEdit structure-aware `block_edit` targeting a symbol from `code_outline`.
pub fn apply_block_edit(
    path: &Path,
    symbol_name: &str,
    expected_block_hash: &str,
    new_block: &str,
) -> Result<EditOutcome, EditError> {
    let raw = std::fs::read_to_string(path)?;
    let line_ending = detect_line_ending(&raw);
    let had_trailing_nl = raw.ends_with('\n');
    let symbols = extract_outline(path, &raw);
    let mut matched = symbols.into_iter().filter(|s| s.name == symbol_name);
    let first_match = matched
        .next()
        .ok_or_else(|| EditError::SymbolNotFound(symbol_name.to_owned()))?;
    let sym = if first_match.block_hash == expected_block_hash {
        first_match
    } else if let Some(exact) = matched.find(|s| s.block_hash == expected_block_hash) {
        exact
    } else {
        return Err(EditError::StaleBlockHash {
            symbol: symbol_name.to_owned(),
            expected: expected_block_hash.to_owned(),
            actual: first_match.block_hash,
        });
    };

    let mut lines: Vec<String> = split_lines_preserving(&raw)
        .into_iter()
        .map(str::to_owned)
        .collect();
    let lines_before = lines.len();
    let replacement: Vec<String> = split_lines_preserving(new_block)
        .into_iter()
        .map(str::to_owned)
        .collect();
    lines.splice((sym.start_line - 1)..sym.end_line, replacement);

    let final_text = join_lines(&lines, line_ending, had_trailing_nl);
    atomic_write(path, final_text.as_bytes())?;

    Ok(EditOutcome {
        path: path.display().to_string(),
        strategy: "block_edit".to_owned(),
        lines_before,
        lines_after: lines.len(),
        file_sha256: sha256_hex(&final_text),
        whitespace_recovered: false,
        updated_slice: format_hashline_slice(
            &final_text,
            sym.start_line,
            (sym.start_line + 12).min(lines.len().max(1)),
        ),
    })
}

/// Optimal for new files or small files (< 300 tokens), gated on `expected_file_sha256` when overwriting.
pub fn apply_full_rewrite(
    path: &Path,
    expected_file_sha256: Option<&str>,
    new_content: &str,
) -> Result<EditOutcome, EditError> {
    let lines_before = if path.exists() {
        let existing = std::fs::read_to_string(path)?;
        if let Some(expected) = expected_file_sha256 {
            let actual = sha256_hex(&existing);
            if actual != expected {
                return Err(EditError::StaleFileHash {
                    expected: expected.to_owned(),
                    actual,
                });
            }
        }
        split_lines_preserving(&existing).len()
    } else {
        0
    };

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    atomic_write(path, new_content.as_bytes())?;
    let lines_after = split_lines_preserving(new_content).len();

    Ok(EditOutcome {
        path: path.display().to_string(),
        strategy: "full_rewrite".to_owned(),
        lines_before,
        lines_after,
        file_sha256: sha256_hex(new_content),
        whitespace_recovered: false,
        updated_slice: format_hashline_slice(new_content, 1, lines_after.min(40)),
    })
}

fn resolve_anchor(lines: &[String], anchor: &str) -> Result<(usize, bool), EditError> {
    let (line_no, expected_hash) = parse_anchor(anchor).map_err(|reason| EditError::StaleHash {
        anchor: anchor.to_owned(),
        reason,
        context: context_snippet(lines, 1),
    })?;
    if line_no == 0 || line_no > lines.len() {
        return Err(EditError::StaleHash {
            anchor: anchor.to_owned(),
            reason: format!("line {line_no} out of range (1..={})", lines.len()),
            context: context_snippet(lines, line_no.min(lines.len().max(1))),
        });
    }

    let idx = line_no - 1;
    if line_hash4(&lines[idx]) == expected_hash {
        return Ok((idx, false));
    }

    // Deterministic whitespace recovery on the exact line if leading indentation drifted
    // (0-indent, 2/4/6/8/10/12 spaces, or 1/2 tabs).
    let trimmed_content = lines[idx]
        .strip_suffix('\r')
        .unwrap_or(&lines[idx])
        .trim_start();
    const INDENTS: &[&str] = &[
        "",
        "  ",
        "    ",
        "      ",
        "        ",
        "          ",
        "            ",
        "\t",
        "\t\t",
    ];
    if INDENTS.iter().any(|indent| {
        let candidate = format!("{indent}{trimmed_content}");
        line_hash4(&candidate) == expected_hash
    }) {
        return Ok((idx, true));
    }

    // Deterministic ±3-line offset recovery if a unique exact hash match exists nearby.
    let min_i = idx.saturating_sub(3);
    let max_i = (idx + 3).min(lines.len().saturating_sub(1));
    let matches: Vec<usize> = (min_i..=max_i)
        .filter(|&i| line_hash4(&lines[i]) == expected_hash)
        .collect();
    if matches.len() == 1 {
        return Ok((matches[0], true));
    }

    Err(EditError::StaleHash {
        anchor: anchor.to_owned(),
        reason: format!(
            "line {line_no} hash mismatch (actual `{}`)",
            line_hash4(&lines[idx])
        ),
        context: context_snippet(lines, line_no),
    })
}

fn context_snippet(lines: &[String], center_line: usize) -> String {
    if lines.is_empty() {
        return "(empty file)".to_owned();
    }
    let center = center_line.max(1).min(lines.len());
    let start = center.saturating_sub(3).max(1);
    let end = (center + 3).min(lines.len());
    let mut out = String::with_capacity((end - start + 1) * 48);
    for line_no in start..=end {
        let l = &lines[line_no - 1];
        let h = line_hash4_bytes(l);
        let hs = std::str::from_utf8(&h).expect("valid ASCII hex");
        let _ = writeln!(out, "{line_no}:{hs}| {l}");
    }
    out
}

fn split_lines_preserving(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut lines: Vec<&str> = text.split('\n').collect();
    if text.ends_with('\n') {
        lines.pop();
    }
    lines
        .into_iter()
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect()
}

fn detect_line_ending(text: &str) -> &'static str {
    if text.contains("\r\n") { "\r\n" } else { "\n" }
}

fn join_lines(lines: &[String], line_ending: &str, trailing_nl: bool) -> String {
    if lines.is_empty() {
        return String::new();
    }
    let mut out = lines.join(line_ending);
    if trailing_nl {
        out.push_str(line_ending);
    }
    out
}

fn atomic_write(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let mut tmp = NamedTempFile::new_in(parent)?;
    tmp.write_all(bytes)?;
    tmp.flush()?;
    tmp.persist(path).map_err(|e| e.error)?;
    Ok(())
}
