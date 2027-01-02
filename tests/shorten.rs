//! What `provari prove --shorten` tells while it looks for a shorter win.

use std::fs;
use std::process::Command;

use serde_json::Value;

/// People are told each win that the search goes on from, with a longest line, before the
/// next status line: also the win that a checkpoint holds. Programs get their lines of
/// JSON alone.
#[test]
fn tells_people_each_win_it_goes_on_from() {
    let dir = std::env::temp_dir().join(format!("provari-shorten-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let prove = |more: &[&str]| {
        let fen = "r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1";
        // A status line whenever the search looks at the clock.
        let often = ["--shorten", "--progress", "0.000001"];
        let output = Command::new(env!("CARGO_BIN_EXE_provari"))
            .current_dir(&dir)
            .args(["prove", fen, "--guide", "hand", "--memory", "8"])
            .args(often)
            .args(more)
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        [output.stdout, output.stderr].map(|text| String::from_utf8(text).unwrap())
    };
    let told = |status: &str| -> Vec<String> {
        let lines: Vec<&str> = status.lines().collect();
        let wins = lines.windows(3).filter_map(|next| {
            let win = next[0].strip_suffix(" Looking for a shorter win.")?;
            assert!(next[1].starts_with("Longest line: 1. "), "{status}");
            assert!(next[2].contains(" nodes  "), "{status}");
            Some(win.to_owned())
        });
        wins.collect()
    };

    let [result, status] = prove(&["--nodes", "10000", "--checkpoint", "run.ckpt"]);
    let wins = told(&status);
    assert!(wins.len() > 1, "{status}");
    assert_eq!(wins.last().map(String::as_str), result.lines().next());
    let [_, status] = prove(&["--nodes", "20000", "--checkpoint", "run.ckpt"]);
    assert_eq!(told(&status).first(), wins.last());

    let [result, status] = prove(&["--nodes", "10000", "--json"]);
    for line in result.lines().chain(status.lines()) {
        let line: Value = serde_json::from_str(line).unwrap();
        assert!(line["nodes"].is_u64(), "{line}");
    }
    assert_eq!(result.lines().count(), 1, "{result}");
    fs::remove_dir_all(dir).unwrap();
}
