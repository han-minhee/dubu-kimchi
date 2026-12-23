use super::*;
use crate::context::prefix::FrozenPrefix;

#[test]
fn frozen_prefix_builtin_tools_sha256_is_invariant() {
    let prefix = FrozenPrefix::build(&[], &builtin_tool_specs());
    assert_eq!(
        prefix.sha256,
        "d6985247ce272215778de01ad65d24a91ded5c449ee62f0d607f0bb069d65ec0"
    );
}

#[test]
fn full_rewrite_content_handles_json_object_and_rejects_non_json() {
    let dir = tempfile::tempdir().expect("tempdir");
    let pkg_path = dir.path().join("package.json");
    let obj = json!({"name": "linear-clone", "type": "module"});
    let resolved = resolve_full_rewrite_content(&pkg_path, Some(&obj))
        .expect("JSON object allowed for .json file");
    let out = apply_full_rewrite(&pkg_path, None, &resolved).expect("rewrite succeeds");
    assert!(out.lines_after >= 3);
    let written = std::fs::read_to_string(&pkg_path).expect("read written package.json");
    let parsed: Value = serde_json::from_str(&written).expect("valid JSON");
    assert_eq!(parsed["type"], "module");

    let js_path = dir.path().join("main.js");
    let err = resolve_full_rewrite_content(&js_path, Some(&obj))
        .expect_err("non-string content rejected for .js target");
    assert!(err.contains("requires string `content`"));
    assert!(!js_path.exists());
}
