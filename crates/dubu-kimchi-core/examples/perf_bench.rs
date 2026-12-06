use std::fmt::Write as _;
use std::hint::black_box;
use std::path::Path;
use std::time::{Duration, Instant};

use dubu_kimchi_core::context::sanitize::sanitize_untrusted_text;
use dubu_kimchi_core::llm::canonical::to_canonical_json;
use dubu_kimchi_core::runtime::messaging::MessageHub;
use dubu_kimchi_core::runtime::tasks::TaskManager;
use dubu_kimchi_core::sandbox::policy::classify_shell_command;
use dubu_kimchi_core::tools::hashline::format_hashline_slice;
use dubu_kimchi_core::tools::outline::extract_outline;
use dubu_kimchi_core::tools::registry::builtin_tool_specs;
use dubu_kimchi_core::tools::search::fs_glob;
use serde_json::json;
use tempfile::tempdir;

fn bench<F: FnMut()>(name: &str, iters: usize, mut f: F) {
    // Warmup
    f();
    let started = Instant::now();
    for _ in 0..iters {
        f();
    }
    let elapsed = started.elapsed();
    let per_iter_us = elapsed.as_secs_f64() * 1_000_000.0 / (iters as f64);
    println!(
        "{:<26} total={:>8.2} ms  per_iter={:>9.2} us  (iters={})",
        name,
        elapsed.as_secs_f64() * 1000.0,
        per_iter_us,
        iters
    );
}

fn main() {
    println!("=== dubu-kimchi release performance benchmark ===");

    // 1. policy_classify (2000 calls)
    let wt = Path::new("C:/work/repo");
    let cmds = [
        "cargo test --workspace",
        "git status --short",
        "rm -rf /tmp/old",
        "curl https://example.com/api",
        "cargo clippy --all-targets -- -D warnings",
    ];
    bench("policy_classify", 2_000, || {
        for c in &cmds {
            black_box(classify_shell_command(black_box(c), wt));
        }
    });

    // 2. outline_extract (200 calls on 500-line Rust file)
    let mut rs_src = String::new();
    for i in 0..50 {
        let _ = writeln!(
            rs_src,
            "pub struct Item{i} {{\n    pub val: i32,\n}}\nimpl Item{i} {{\n    pub fn compute(&self, x: i32) -> i32 {{\n        let s = \"}}\";\n        // comment }}\n        self.val + x\n    }}\n}}\n"
        );
    }
    let rs_path = Path::new("src/bench.rs");
    bench("outline_extract", 200, || {
        black_box(extract_outline(rs_path, black_box(&rs_src)));
    });

    // 3. sanitize_ascii_64k (500 calls)
    let ascii_64k = "pub fn fast_path_ascii_code() -> usize { 42 }\n".repeat(1450);
    bench("sanitize_ascii_64k", 500, || {
        black_box(sanitize_untrusted_text(black_box(&ascii_64k)));
    });

    // 4. sanitize_utf8_64k (500 calls with Hangul + rare BiDi/tag)
    let mut utf8_64k = "한국어 주석과 코드 테스트를 진행합니다.\n".repeat(1100);
    utf8_64k.push_str("\u{E0020}\u{202E}hidden\u{200B}");
    bench("sanitize_utf8_64k", 500, || {
        black_box(sanitize_untrusted_text(black_box(&utf8_64k)));
    });

    // 5. hashline_format_1k (200 calls)
    let mut lines_1k = String::new();
    for i in 1..=1000 {
        let _ = writeln!(lines_1k, "    let item_{i} = compute_value({i});");
    }
    bench("hashline_format_1k", 200, || {
        black_box(format_hashline_slice(black_box(&lines_1k), 1, 1000));
    });

    // 6. fs_glob_500files (50 calls)
    let glob_dir = tempdir().expect("tempdir");
    for d in 0..25 {
        let sub = glob_dir.path().join(format!("pkg_{d}/src"));
        std::fs::create_dir_all(&sub).unwrap();
        for f in 0..20 {
            let ext = if f % 5 == 0 { "rs" } else { "txt" };
            std::fs::write(sub.join(format!("file_{f}.{ext}")), "fn x() {}\n").unwrap();
        }
    }
    bench("fs_glob_500files", 50, || {
        let res = fs_glob(glob_dir.path(), black_box("**/*.rs"), 20).expect("glob");
        black_box(res);
    });

    // 7. canonical_json_tools (500 calls)
    let specs_val = json!(builtin_tool_specs());
    bench("canonical_json_tools", 500, || {
        black_box(to_canonical_json(black_box(&specs_val)));
    });

    // 8. task_stream_1k_lines (3 runs)
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt");
    let task_dir = tempdir().expect("task tempdir");
    let hub = MessageHub::new(task_dir.path().join("msgs"));
    let tasks = TaskManager::new(task_dir.path().join("tasks"), hub);
    let stream_cmd = if cfg!(windows) {
        "for /L %i in (1,1,1000) do @echo line_%i"
    } else {
        "i=0; while [ $i -lt 1000 ]; do echo line_$i; i=$((i+1)); done"
    };
    bench("task_stream_1k_lines", 3, || {
        rt.block_on(async {
            let res = tasks
                .spawn_or_run(
                    stream_cmd,
                    Some("stream 1k"),
                    task_dir.path(),
                    Duration::from_secs(30),
                    None,
                    None,
                    false,
                    None,
                    "coordinator",
                )
                .await
                .expect("spawn_or_run");
            black_box(res);
        });
    });
}
