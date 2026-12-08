use std::path::Path;

use dubu_kimchi_core::llm::canonical::sha256_hex;
use dubu_kimchi_core::tools::hashline::{
    EditError, HashlineEdit, apply_block_edit, apply_full_rewrite, apply_hashline_patch,
    format_hashline_slice, line_hash4,
};
use dubu_kimchi_core::tools::outline::extract_outline;
use tempfile::tempdir;

#[test]
fn hashline_replace_insert_and_delete_preserve_code() {
    let dir = tempdir().expect("tempdir");
    let file = dir.path().join("sample.rs");
    let original = "fn alpha() {\n    let x = 1;\n    let y = 2;\n}\n";
    std::fs::write(&file, original).expect("write");

    let lines: Vec<&str> = original.lines().collect();
    let a2 = format_hashline_slice(original, 2, 2);
    let a3 = format!("3:{}", line_hash4(lines[2]));

    let out = apply_hashline_patch(
        &file,
        &[
            HashlineEdit::ReplaceRange {
                start_anchor: a2.clone(),
                end_anchor: a2,
                new_lines: vec!["    let x = 42;".to_owned()],
            },
            HashlineEdit::InsertAfter {
                anchor: a3,
                new_lines: vec!["    let z = x + y;".to_owned()],
            },
        ],
    )
    .expect("patch succeeds");

    assert_eq!(out.strategy, "hashline");
    assert!(!out.whitespace_recovered);
    let updated = std::fs::read_to_string(&file).expect("read");
    assert_eq!(
        updated,
        "fn alpha() {\n    let x = 42;\n    let y = 2;\n    let z = x + y;\n}\n"
    );

    // Delete line 3 using updated hash
    let updated_lines: Vec<&str> = updated.lines().collect();
    let d3 = format!("3:{}", line_hash4(updated_lines[2]));
    apply_hashline_patch(
        &file,
        &[HashlineEdit::DeleteRange {
            start_anchor: d3.clone(),
            end_anchor: d3,
        }],
    )
    .expect("delete succeeds");
    let after_del = std::fs::read_to_string(&file).expect("read");
    assert_eq!(
        after_del,
        "fn alpha() {\n    let x = 42;\n    let z = x + y;\n}\n"
    );
}

#[test]
fn hashline_rejects_stale_hash_with_contextual_lines() {
    let dir = tempdir().expect("tempdir");
    let file = dir.path().join("stale.rs");
    std::fs::write(&file, "fn main() {\n    println!(\"hi\");\n}\n").expect("write");

    let err = apply_hashline_patch(
        &file,
        &[HashlineEdit::ReplaceRange {
            start_anchor: "2:0000".to_owned(),
            end_anchor: "2:0000".to_owned(),
            new_lines: vec!["    println!(\"bye\");".to_owned()],
        }],
    )
    .expect_err("stale hash must fail");

    match err {
        EditError::StaleHash { context, .. } => {
            assert!(context.contains("2:"));
            assert!(context.contains("println!(\"hi\")"));
        }
        other => panic!("unexpected error variant: {other:?}"),
    }
}

#[test]
fn hashline_deterministic_whitespace_and_offset_recovery() {
    let dir = tempdir().expect("tempdir");
    let file = dir.path().join("ws.rs");
    std::fs::write(&file, "fn f() {\n    let value = 10;\n}\n").expect("write");

    // Hash computed with 8 spaces instead of 4 spaces -> normalized_line_hash4 matches line 2!
    let drifted_hash = line_hash4("        let value = 10;");
    let out = apply_hashline_patch(
        &file,
        &[HashlineEdit::ReplaceRange {
            start_anchor: format!("2:{drifted_hash}"),
            end_anchor: format!("2:{drifted_hash}"),
            new_lines: vec!["    let value = 99;".to_owned()],
        }],
    )
    .expect("whitespace recovery succeeds");
    assert!(out.whitespace_recovered);
    assert!(
        std::fs::read_to_string(&file)
            .unwrap()
            .contains("let value = 99;")
    );

    // ±3 line offset recovery when unique exact hash exists at line 2 while caller passed line 1
    let exact_l2_hash = line_hash4("    let value = 99;");
    let out2 = apply_hashline_patch(
        &file,
        &[HashlineEdit::ReplaceRange {
            start_anchor: format!("1:{exact_l2_hash}"),
            end_anchor: format!("1:{exact_l2_hash}"),
            new_lines: vec!["    let value = 100;".to_owned()],
        }],
    )
    .expect("offset recovery succeeds");
    assert!(out2.whitespace_recovered);
    assert!(
        std::fs::read_to_string(&file)
            .unwrap()
            .contains("let value = 100;")
    );
}

#[test]
fn outline_block_edit_and_full_rewrite_work() {
    let dir = tempdir().expect("tempdir");
    let file = dir.path().join("calc.rs");
    let src = "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n\npub fn mul(a: i32, b: i32) -> i32 {\n    a * b\n}\n";
    std::fs::write(&file, src).expect("write");

    let syms = extract_outline(Path::new("calc.rs"), src);
    assert_eq!(syms.len(), 2);
    assert_eq!(syms[0].name, "add");
    assert_eq!(syms[1].name, "mul");

    let out = apply_block_edit(
        &file,
        "add",
        &syms[0].block_hash,
        "pub fn add(a: i32, b: i32) -> i32 {\n    a.saturating_add(b)\n}",
    )
    .expect("block edit succeeds");
    assert_eq!(out.strategy, "block_edit");
    let after_block = std::fs::read_to_string(&file).expect("read");
    assert!(after_block.contains("saturating_add"));
    assert!(after_block.contains("a * b"));

    let expected_sha = sha256_hex(&after_block);
    // Wrong sha rejected
    assert!(apply_full_rewrite(&file, Some("badsha"), "x").is_err());
    // Correct sha succeeds
    let rw = apply_full_rewrite(&file, Some(&expected_sha), "pub fn zero() -> i32 { 0 }\n")
        .expect("full rewrite succeeds");
    assert_eq!(rw.strategy, "full_rewrite");
    assert!(!format_hashline_slice("a\nb\n", 1, 2).is_empty());
}
