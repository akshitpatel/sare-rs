//! Integration test that runs the real `benchmarks/parity/identities.json`
//! fixture against the Rust solver. Any divergence fails the build.

use sare_cli::parity::{load_suite, run_parity};
use std::path::PathBuf;

fn repo_root() -> PathBuf {
    // CARGO_MANIFEST_DIR is crates/sare-cli; parents[2] is sare-rs workspace root.
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("resolve workspace root from CARGO_MANIFEST_DIR")
        .to_path_buf()
}

#[test]
fn identities_parity_suite_all_pass() {
    let path = repo_root().join("benchmarks/parity/identities.json");
    assert!(path.exists(), "missing fixture: {}", path.display());
    let suite = load_suite(&path).expect("load fixture");
    let report = run_parity(&suite);

    if !report.all_passed() {
        let mut msg = format!(
            "parity suite '{}' had {} failures out of {}:\n",
            suite.name, report.failed, report.total
        );
        for fail in report.failures() {
            msg.push_str(&format!("  - {}: {:?}\n", fail.expression, fail.failures));
        }
        panic!("{msg}");
    }
    assert!(report.total >= 30, "fixture shrunk unexpectedly");
    assert_eq!(report.failed, 0);
}
