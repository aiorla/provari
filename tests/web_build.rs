//! Browser build checks that need no WebAssembly toolchain.
#![cfg(unix)]

use std::process::Command;

#[test]
fn missing_network_stops_before_compilation() {
    // Stop at the first compiler invocation even if validation regresses.
    let output = Command::new("sh")
        .args([
            "-c",
            "rustc() { exit 77; }; . ./web/build.sh",
            "web/build.sh",
            "--network",
            "antichess=/dev/null/missing.nnue",
        ])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let error = String::from_utf8(output.stderr).unwrap();
    assert_eq!(error.trim(), "no such file: /dev/null/missing.nnue");
}
