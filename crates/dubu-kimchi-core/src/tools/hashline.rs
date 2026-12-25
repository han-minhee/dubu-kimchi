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
    #[serde(default)]
    pub diff: String,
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
    #[error("search/replace failed: {0}")]
    SearchReplaceFailed(String),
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

    let path_display = path.display().to_string();
    let diff = compute_unified_diff(&path_display, &raw, &final_text);

    Ok(EditOutcome {
        path: path_display,
        strategy: "hashline".to_owned(),
        lines_before,
        lines_after: lines.len(),
        file_sha256: sha256_hex(&final_text),
        whitespace_recovered: any_recovered,
        updated_slice: format_hashline_slice(&final_text, slice_start, slice_end),
        diff,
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

    let path_display = path.display().to_string();
    let diff = compute_unified_diff(&path_display, &raw, &final_text);

    Ok(EditOutcome {
        path: path_display,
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
        diff,
    })
}

/// Optimal for new files or small files (< 300 tokens), gated on `expected_file_sha256` when overwriting.
pub fn apply_full_rewrite(
    path: &Path,
    expected_file_sha256: Option<&str>,
    new_content: &str,
) -> Result<EditOutcome, EditError> {
    let existing_text = if path.exists() {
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
        existing
    } else {
        String::new()
    };
    let lines_before = split_lines_preserving(&existing_text).len();

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    atomic_write(path, new_content.as_bytes())?;
    let lines_after = split_lines_preserving(new_content).len();
    let path_display = path.display().to_string();
    let diff = compute_unified_diff(&path_display, &existing_text, new_content);

    Ok(EditOutcome {
        path: path_display,
        strategy: "full_rewrite".to_owned(),
        lines_before,
        lines_after,
        file_sha256: sha256_hex(new_content),
        whitespace_recovered: false,
        updated_slice: format_hashline_slice(new_content, 1, lines_after.min(40)),
        diff,
    })
}

/// Apply an exact unique-match search/replace edit with deterministic indentation-normalized
/// fallback when exact matching finds zero occurrences.
pub fn apply_search_replace(
    path: &Path,
    old_text: &str,
    new_text: &str,
) -> Result<EditOutcome, EditError> {
    if old_text.is_empty() {
        return Err(EditError::SearchReplaceFailed(
            "`old_text` must not be empty".to_owned(),
        ));
    }

    let raw = std::fs::read_to_string(path)?;
    let line_ending = detect_line_ending(&raw);
    let had_trailing_nl = raw.ends_with('\n');
    let lines_before = split_lines_preserving(&raw).len();

    let exact_matches: Vec<usize> = raw.match_indices(old_text).map(|(i, _)| i).collect();
    let (final_text, whitespace_recovered, focus_line) = if exact_matches.len() == 1 {
        let pos = exact_matches[0];
        let mut updated = String::with_capacity(raw.len() - old_text.len() + new_text.len());
        updated.push_str(&raw[..pos]);
        updated.push_str(new_text);
        updated.push_str(&raw[pos + old_text.len()..]);
        let focus = raw[..pos].bytes().filter(|&b| b == b'\n').count() + 1;
        (updated, false, focus)
    } else if exact_matches.len() > 1 {
        let lines_list: Vec<String> = exact_matches
            .iter()
            .take(5)
            .map(|&pos| (raw[..pos].bytes().filter(|&b| b == b'\n').count() + 1).to_string())
            .collect();
        return Err(EditError::SearchReplaceFailed(format!(
            "`old_text` matched {} exact locations (lines {}); provide more surrounding context",
            exact_matches.len(),
            lines_list.join(", ")
        )));
    } else {
        // Fallback: line-based matching ignoring leading indentation on each line.
        let mut raw_lines: Vec<String> = split_lines_preserving(&raw)
            .into_iter()
            .map(str::to_owned)
            .collect();
        let old_lines = split_lines_preserving(old_text);
        let new_lines = split_lines_preserving(new_text);
        if old_lines.is_empty() || old_lines.iter().all(|l| l.trim().is_empty()) {
            return Err(EditError::SearchReplaceFailed(
                "`old_text` not found (0 exact matches; indentation fallback skipped for blank pattern)"
                    .to_owned(),
            ));
        }
        if old_lines.len() > raw_lines.len() {
            return Err(EditError::SearchReplaceFailed(
                "`old_text` not found (pattern has more lines than file)".to_owned(),
            ));
        }

        let mut norm_matches = Vec::new();
        for start in 0..=(raw_lines.len() - old_lines.len()) {
            if old_lines
                .iter()
                .enumerate()
                .all(|(j, old_l)| raw_lines[start + j].trim_start() == old_l.trim_start())
            {
                norm_matches.push(start);
            }
        }
        if norm_matches.is_empty() {
            return Err(EditError::SearchReplaceFailed(
                "`old_text` not found (0 exact matches, 0 indentation-normalized matches)"
                    .to_owned(),
            ));
        }
        if norm_matches.len() > 1 {
            let lines_list: Vec<String> = norm_matches
                .iter()
                .take(5)
                .map(|&idx| (idx + 1).to_string())
                .collect();
            return Err(EditError::SearchReplaceFailed(format!(
                "`old_text` matched {} indentation-normalized locations (lines {}); provide more surrounding context",
                norm_matches.len(),
                lines_list.join(", ")
            )));
        }

        let match_idx = norm_matches[0];
        let reindented = reindent_replacement(
            &raw_lines[match_idx..match_idx + old_lines.len()],
            &old_lines,
            &new_lines,
        );
        raw_lines.splice(match_idx..match_idx + old_lines.len(), reindented);
        let updated = join_lines(&raw_lines, line_ending, had_trailing_nl);
        (updated, true, match_idx + 1)
    };

    atomic_write(path, final_text.as_bytes())?;
    let lines_after = split_lines_preserving(&final_text).len();
    let slice_start = focus_line.saturating_sub(3).max(1);
    let slice_end = (focus_line + 8).min(lines_after.max(1));
    let path_display = path.display().to_string();
    let diff = compute_unified_diff(&path_display, &raw, &final_text);

    Ok(EditOutcome {
        path: path_display,
        strategy: "search_replace".to_owned(),
        lines_before,
        lines_after,
        file_sha256: sha256_hex(&final_text),
        whitespace_recovered,
        updated_slice: format_hashline_slice(&final_text, slice_start, slice_end),
        diff,
    })
}

fn reindent_replacement(
    matched_raw_lines: &[String],
    old_lines: &[&str],
    new_lines: &[&str],
) -> Vec<String> {
    let old_prefix = old_lines
        .iter()
        .filter(|l| !l.trim().is_empty())
        .map(|l| leading_whitespace(l))
        .min_by_key(|ws| ws.len());
    let file_prefix = matched_raw_lines
        .iter()
        .zip(old_lines.iter())
        .filter(|(_, old_l)| !old_l.trim().is_empty())
        .map(|(raw_l, _)| leading_whitespace(raw_l))
        .min_by_key(|ws| ws.len());
    let (Some(old_prefix), Some(file_prefix)) = (old_prefix, file_prefix) else {
        return new_lines.iter().map(|s| (*s).to_owned()).collect();
    };
    new_lines
        .iter()
        .map(|line| {
            if line.trim().is_empty() {
                (*line).to_owned()
            } else if let Some(rest) = line.strip_prefix(old_prefix) {
                format!("{file_prefix}{rest}")
            } else {
                (*line).to_owned()
            }
        })
        .collect()
}

fn leading_whitespace(s: &str) -> &str {
    let trimmed = s.trim_start();
    &s[..s.len() - trimmed.len()]
}

const MAX_DIFF_BYTES: usize = 65_536;
const DIFF_CONTEXT_LINES: usize = 3;
const MYERS_MAX_D: usize = 512;

#[derive(Clone, Copy)]
enum DiffOp {
    Equal(usize, usize),
    Delete(usize),
    Insert(usize),
}

/// Pure-Rust unified diff generator (3 lines of context, bounded to 64 KiB).
#[must_use]
pub fn compute_unified_diff(path: &str, before: &str, after: &str) -> String {
    if before == after {
        return String::new();
    }
    let old_lines = split_lines_preserving(before);
    let new_lines = split_lines_preserving(after);
    if old_lines == new_lines {
        return String::new();
    }

    let mut prefix = 0usize;
    let min_len = old_lines.len().min(new_lines.len());
    while prefix < min_len && old_lines[prefix] == new_lines[prefix] {
        prefix += 1;
    }

    let mut old_end = old_lines.len();
    let mut new_end = new_lines.len();
    while old_end > prefix && new_end > prefix && old_lines[old_end - 1] == new_lines[new_end - 1] {
        old_end -= 1;
        new_end -= 1;
    }

    let mut ops = Vec::with_capacity(old_lines.len() + new_lines.len());
    for i in 0..prefix {
        ops.push(DiffOp::Equal(i, i));
    }
    diff_middle(
        &old_lines[prefix..old_end],
        &new_lines[prefix..new_end],
        prefix,
        prefix,
        &mut ops,
    );
    let suffix_len = old_lines.len() - old_end;
    for s in 0..suffix_len {
        ops.push(DiffOp::Equal(old_end + s, new_end + s));
    }

    // Group non-Equal ops into hunks expanded by DIFF_CONTEXT_LINES.
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for (idx, op) in ops.iter().enumerate() {
        if !matches!(op, DiffOp::Equal(..)) {
            let start = idx.saturating_sub(DIFF_CONTEXT_LINES);
            let end = (idx + DIFF_CONTEXT_LINES + 1).min(ops.len());
            if let Some(last) = ranges.last_mut()
                && start <= last.1
            {
                last.1 = last.1.max(end);
            } else {
                ranges.push((start, end));
            }
        }
    }

    let mut out = String::new();
    let _ = writeln!(out, "--- a/{path}");
    let _ = writeln!(out, "+++ b/{path}");
    let truncation_note = format!("\n... [diff truncated at {MAX_DIFF_BYTES} bytes]\n");
    let budget = MAX_DIFF_BYTES.saturating_sub(truncation_note.len());

    let mut truncated = false;
    for (h_start, h_end) in ranges {
        let hunk = &ops[h_start..h_end];
        let mut old_count = 0usize;
        let mut new_count = 0usize;
        let mut first_old: Option<usize> = None;
        let mut first_new: Option<usize> = None;
        for op in hunk {
            match *op {
                DiffOp::Equal(oi, ni) => {
                    first_old.get_or_insert(oi);
                    first_new.get_or_insert(ni);
                    old_count += 1;
                    new_count += 1;
                }
                DiffOp::Delete(oi) => {
                    first_old.get_or_insert(oi);
                    old_count += 1;
                }
                DiffOp::Insert(ni) => {
                    first_new.get_or_insert(ni);
                    new_count += 1;
                }
            }
        }

        // Compute 1-based hunk starts; empty side uses the preceding line number (0 at BOF).
        let (prev_old, prev_new) = ops_pos_before(&ops, h_start);
        let old_start = if old_count == 0 {
            prev_old
        } else {
            first_old.unwrap_or(prev_old) + 1
        };
        let new_start = if new_count == 0 {
            prev_new
        } else {
            first_new.unwrap_or(prev_new) + 1
        };

        let header = format!("@@ -{old_start},{old_count} +{new_start},{new_count} @@\n");
        if out.len() + header.len() > budget {
            truncated = true;
            break;
        }
        out.push_str(&header);

        for op in hunk {
            let line = match *op {
                DiffOp::Equal(oi, _) => format!(" {}\n", old_lines[oi]),
                DiffOp::Delete(oi) => format!("-{}\n", old_lines[oi]),
                DiffOp::Insert(ni) => format!("+{}\n", new_lines[ni]),
            };
            if out.len() + line.len() > budget {
                truncated = true;
                break;
            }
            out.push_str(&line);
        }
        if truncated {
            break;
        }
    }

    if truncated {
        out.push_str(&truncation_note);
    }
    out
}

fn ops_pos_before(ops: &[DiffOp], idx: usize) -> (usize, usize) {
    let mut o = 0usize;
    let mut n = 0usize;
    for op in &ops[..idx] {
        match op {
            DiffOp::Equal(..) => {
                o += 1;
                n += 1;
            }
            DiffOp::Delete(_) => o += 1,
            DiffOp::Insert(_) => n += 1,
        }
    }
    (o, n)
}

fn diff_middle(
    old_mid: &[&str],
    new_mid: &[&str],
    old_offset: usize,
    new_offset: usize,
    out: &mut Vec<DiffOp>,
) {
    let n = old_mid.len();
    let m = new_mid.len();
    if n == 0 {
        for j in 0..m {
            out.push(DiffOp::Insert(new_offset + j));
        }
        return;
    }
    if m == 0 {
        for i in 0..n {
            out.push(DiffOp::Delete(old_offset + i));
        }
        return;
    }

    let max_d = (n + m).min(MYERS_MAX_D);
    let offset = max_d as isize + 1;
    let mut v = vec![0usize; 2 * max_d + 3];
    let mut trace: Vec<Vec<usize>> = Vec::with_capacity(max_d.min(64) + 1);
    let mut found = false;

    for d in 0..=max_d {
        trace.push(v.clone());
        let di = d as isize;
        let mut k = -di;
        while k <= di {
            let idx = (k + offset) as usize;
            let mut x = if k == -di || (k != di && v[idx - 1] < v[idx + 1]) {
                v[idx + 1]
            } else {
                v[idx - 1] + 1
            };
            let y_signed = x as isize - k;
            if y_signed >= 0 {
                let mut y = y_signed as usize;
                while x < n && y < m && old_mid[x] == new_mid[y] {
                    x += 1;
                    y += 1;
                }
                v[idx] = x;
                if x == n && y == m {
                    found = true;
                    break;
                }
            }
            k += 2;
        }
        if found {
            break;
        }
    }

    if !found {
        for i in 0..n {
            out.push(DiffOp::Delete(old_offset + i));
        }
        for j in 0..m {
            out.push(DiffOp::Insert(new_offset + j));
        }
        return;
    }

    let mut x = n;
    let mut y = m;
    let mut rev_ops = Vec::with_capacity(n + m);
    for d in (0..trace.len()).rev() {
        let v_prev = &trace[d];
        let di = d as isize;
        let k = x as isize - y as isize;
        let prev_k = if d == 0 {
            0
        } else if k == -di
            || (k != di && v_prev[(k - 1 + offset) as usize] < v_prev[(k + 1 + offset) as usize])
        {
            k + 1
        } else {
            k - 1
        };
        let prev_x = if d == 0 {
            0
        } else {
            v_prev[(prev_k + offset) as usize]
        };
        let prev_y = if d == 0 {
            0
        } else {
            (prev_x as isize - prev_k) as usize
        };

        while x > prev_x && y > prev_y {
            x -= 1;
            y -= 1;
            rev_ops.push(DiffOp::Equal(old_offset + x, new_offset + y));
        }
        if d > 0 {
            if x == prev_x {
                y -= 1;
                rev_ops.push(DiffOp::Insert(new_offset + y));
            } else {
                x -= 1;
                rev_ops.push(DiffOp::Delete(old_offset + x));
            }
        }
    }
    rev_ops.reverse();
    out.extend(rev_ops);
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
    #[cfg(unix)]
    let existing_perms = match std::fs::metadata(path) {
        Ok(meta) => Some(meta.permissions()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => return Err(err),
    };
    let mut tmp = NamedTempFile::new_in(parent)?;
    tmp.write_all(bytes)?;
    tmp.flush()?;
    #[cfg(unix)]
    if let Some(perms) = existing_perms {
        tmp.as_file().set_permissions(perms)?;
    }
    tmp.persist(path).map_err(|e| e.error)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_unified_diff_formats_hunks_and_truncates() {
        assert_eq!(compute_unified_diff("a.rs", "x\ny\n", "x\ny\n"), "");

        let before = "1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n12\n";
        let after = "1\n2\n3\nFOUR\n5\n6\n7\n8\n9\n10\n11\nTWELVE\n";
        let diff = compute_unified_diff("num.txt", before, after);
        assert!(diff.starts_with("--- a/num.txt\n+++ b/num.txt\n"));
        assert!(diff.contains("@@ -1,7 +1,7 @@\n"));
        assert!(diff.contains("-4\n+FOUR\n"));
        assert!(diff.contains("-12\n+TWELVE\n"));

        let inserted = compute_unified_diff("new.txt", "", "alpha\nbeta\n");
        assert!(inserted.contains("@@ -0,0 +1,2 @@\n+alpha\n+beta\n"));

        let big_before = (0..3000)
            .map(|i| format!("old line {i:04} padding padding padding"))
            .collect::<Vec<_>>()
            .join("\n");
        let big_after = (0..3000)
            .map(|i| format!("new line {i:04} padding padding padding"))
            .collect::<Vec<_>>()
            .join("\n");
        let big_diff = compute_unified_diff("big.txt", &big_before, &big_after);
        assert!(big_diff.len() <= MAX_DIFF_BYTES);
        assert!(big_diff.contains("diff truncated"));
    }

    #[test]
    fn search_replace_handles_exact_indent_fallback_and_errors() {
        let dir = tempfile::tempdir().expect("tempdir");
        let file = dir.path().join("demo.rs");
        let original = "fn f() {\n    let a = 1;\n    let b = 2;\n}\n";
        std::fs::write(&file, original).expect("write");

        let exact = apply_search_replace(&file, "    let a = 1;", "    let a = 10;").unwrap();
        assert_eq!(exact.strategy, "search_replace");
        assert!(!exact.whitespace_recovered);
        assert!(exact.diff.contains("-    let a = 1;\n+    let a = 10;\n"));

        // Indentation-normalized fallback re-indents replacement relative to matched block.
        let fallback =
            apply_search_replace(&file, "      let b = 2;\n  }", "      let b = 20;\n  }").unwrap();
        assert!(fallback.whitespace_recovered);
        let updated = std::fs::read_to_string(&file).expect("read");
        assert_eq!(updated, "fn f() {\n    let a = 10;\n    let b = 20;\n}\n");

        // Empty pattern, missing match, and ambiguous match return SearchReplaceFailed.
        assert!(matches!(
            apply_search_replace(&file, "", "x"),
            Err(EditError::SearchReplaceFailed(_))
        ));
        assert!(matches!(
            apply_search_replace(&file, "nonexistent", "x"),
            Err(EditError::SearchReplaceFailed(_))
        ));

        let dup = dir.path().join("dup.txt");
        std::fs::write(&dup, "item\nother\nitem\n").expect("write");
        let err = apply_search_replace(&dup, "item", "changed").unwrap_err();
        assert!(err.to_string().contains("matched 2 exact locations"));
    }

    #[cfg(unix)]
    #[test]
    fn atomic_write_preserves_unix_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().expect("tempdir");
        let script = dir.path().join("run.sh");
        std::fs::write(&script, "#!/bin/sh\necho hi\n").expect("write");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod 755");

        let out = apply_full_rewrite(&script, None, "#!/bin/sh\necho updated\n").expect("rewrite");
        assert!(out.diff.contains("-echo hi\n+echo updated\n"));

        let mode = std::fs::metadata(&script)
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o755);
    }
}
