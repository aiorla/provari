//! UCI must work with just the files of the game the GUI wants to play.
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use provari::{defaults, model};
use serde_json::json;

fn session(program: &Path, args: &[&str], commands: &str) -> (String, String) {
    let mut child = Command::new(program)
        .current_dir(program.parent().unwrap())
        .args(["uci", "--memory", "16"])
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(commands.as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{args:?}: {stdout}\n{stderr}");
    (stdout, stderr)
}

#[test]
fn partial_installation() {
    // Isolate both places provari looks for defaults, even if the developer
    // keeps networks next to the original executable.
    let dir = std::env::temp_dir().join(format!("provari-uci-inputs-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let original = Path::new(env!("CARGO_BIN_EXE_provari"));
    let program = dir.join(original.file_name().unwrap());
    fs::copy(original, &program).unwrap();

    // A valid Atomic model that needs a network which isn't installed.
    let weights =
        json!({"bias": 0, "weights": vec![0; model::FEATURES], "layer": vec![0; model::LAYER]});
    let model = json!({"features": model::NAMES, "attacker": weights, "defender": weights});
    fs::write(
        dir.join(defaults::listed("atomic-model").unwrap().0),
        model.to_string(),
    )
    .unwrap();
    for game in [
        "chess",
        "chess960",
        "3check",
        "crazyhouse",
        "antichess",
        "atomic",
    ] {
        let (out, err) = session(&program, &["--variant", game], "uci\nisready\nquit\n");
        assert!(
            out.contains(&format!("UCI_Variant type combo default {game} ")),
            "{out}"
        );
        assert!(out.contains("uciok") && out.contains("readyok"), "{out}");
        assert!(err.is_empty(), "{game}: {err}");
    }

    // A GUI can choose its game after starting the engine. A bad guide
    // affects only the search that uses it, and the session stays usable.
    let (out, err) = session(
        &program,
        &[],
        "\
        setoption name UCI_Variant value chess
        position fen 6k1/5ppp/8/8/8/8/8/R3R1K1 w - - 0 1
        go nodes 100
        setoption name UCI_Variant value atomic
        position startpos
        go nodes 100
        isready
        setoption name UCI_Variant value chess
        position fen 6k1/5ppp/8/8/8/8/8/R3R1K1 w - - 0 1
        go nodes 100\n",
    );
    for what in ["chess", "chess-model"] {
        let (name, url) = defaults::listed(what).unwrap();
        assert!(err.contains(name) && err.contains(url), "{err}");
    }
    let moves: Vec<_> = out
        .lines()
        .filter(|line| line.starts_with("bestmove"))
        .collect();
    assert_eq!(
        moves,
        ["bestmove a1a8", "bestmove 0000", "bestmove a1a8"],
        "{out}"
    );
    assert!(
        out.contains("info string the model reads the network's first layer"),
        "{out}"
    );
    assert!(out.contains("readyok"), "{out}");

    // A chess override also applies to UCI_Chess960 but must stay out of
    // Crazyhouse. Its failure must leave the next search usable.
    let (out, _) = session(
        &program,
        &["--variant", "chess", "--network", "missing.nnue"],
        "\
        setoption name UCI_Chess960 value true
        position startpos
        go nodes 100
        setoption name UCI_Chess960 value false
        setoption name UCI_Variant value crazyhouse
        position fen 6k1/5ppp/8/8/8/8/8/6K1[R] w - - 0 1
        go nodes 100\n",
    );
    assert!(out.contains("missing.nnue"), "{out}");
    assert!(out.contains("bestmove 0000"), "{out}");
    assert_eq!(out.lines().last(), Some("bestmove R@a8"), "{out}");

    // Both chess games share a request for the model. A missing model
    // cannot satisfy it, even after switching games.
    let (out, _) = session(
        &program,
        &["--variant", "chess960", "--guide", "model"],
        "\
        position fen 6k1/5ppp/8/8/8/8/8/R3R1K1 w - - 0 1
        go nodes 100
        setoption name UCI_Variant value chess
        go nodes 100
        setoption name UCI_Variant value chess960
        go nodes 100\n",
    );
    assert_eq!(
        out.matches("info string --guide model needs --model")
            .count(),
        3,
        "{out}"
    );
    // A custom pair follows the GUI from Chess960 to standard chess.
    let (out, err) = session(
        &program,
        &[
            "--variant",
            "chess960",
            "--network",
            "mine.nnue",
            "--model",
            "mine.json",
        ],
        "setoption name UCI_Variant value chess\nposition startpos\ngo nodes 1\n",
    );
    assert!(out.contains("mine.nnue"), "{out}");
    assert!(err.is_empty(), "{err}");
    fs::remove_dir_all(dir).unwrap();
}
