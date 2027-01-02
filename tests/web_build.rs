//! Browser build checks that need no WebAssembly toolchain.
#![cfg(unix)]

use std::process::{Command, Output};

/// Runs the build, which stops at its first call of the compiler.
fn build(args: &[&str]) -> Output {
    Command::new("sh")
        .args([
            "-c",
            "rustc() { exit 77; }; . ./web/build.sh",
            "web/build.sh",
        ])
        .args(args)
        .output()
        .unwrap()
}

/// Checks that the build refuses `args` before it compiles anything.
fn refused(args: &[&str], code: i32, why: &str) {
    let output = build(args);
    assert_eq!(output.status.code(), Some(code), "{output:?}");
    assert_eq!(String::from_utf8(output.stderr).unwrap().trim(), why);
}

#[test]
fn missing_files_stop_before_compilation() {
    let network = "antichess=/dev/null/missing.nnue";
    let why = "no such file: /dev/null/missing.nnue";
    refused(&["--network", network], 1, why);
    let model = "chess=/dev/null/missing.json";
    let why = "no such file: /dev/null/missing.json";
    refused(&["--model", model], 1, why);
}

#[test]
fn a_model_needs_its_own_network() {
    let dir = std::env::temp_dir().join(format!("provari-web-build-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = |name: &str, text: &str| {
        let path = dir.join(name);
        std::fs::write(&path, text).unwrap();
        path.to_str().unwrap().to_owned()
    };
    // The network's text is "network", and its SHA-256 the model's.
    let sha256 = "3009be769fb8f956e8413ee9f3e0836e34968bc40457d0a10c549d2edcf00cc1";
    let network = file("network.nnue", "network");
    let model = file(
        "model.json",
        &format!("{{\"network_sha256\":\"{sha256}\"}}"),
    );
    let other = file("other.nnue", "other");
    let unnamed = file("unnamed.json", "{}");
    for game in ["atomic", "chess", "chess960"] {
        let given = |file: &str| format!("{game}={file}");
        let why = format!("--model {game}=FILE needs its network too: --network {game}=FILE");
        refused(&["--model", &given(&model)], 1, &why);
        let pair = ["--network", &given(&other), "--model", &given(&model)];
        let why = format!("{model} belongs to another network than {other}");
        refused(&pair, 1, &why);
        let pair = ["--network", &given(&network), "--model", &given(&model)];
        assert_eq!(build(&pair).status.code(), Some(77));
    }
    // Without a game a model is Atomic's, and its older ones name no network.
    let atomic = format!("atomic={network}");
    let pair = ["--network", &atomic, "--model", &unnamed];
    assert_eq!(build(&pair).status.code(), Some(77));
    let chess = format!("chess={network}");
    let model = format!("chess={unnamed}");
    let why = format!("{unnamed} belongs to another network than {network}");
    refused(&["--network", &chess, "--model", &model], 1, &why);
    let why = "--model is for one of: atomic chess chess960";
    refused(&["--model", &format!("3check={unnamed}")], 2, why);
    std::fs::remove_dir_all(&dir).unwrap();
}
