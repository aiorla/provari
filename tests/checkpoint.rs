//! End-to-end CLI tests for `provari prove --checkpoint`, including JSON
//! output, exit codes, and real `SIGINT` pause/resume on Unix.

use std::fs;
use std::path::Path;
use std::process::Command;

use serde_json::Value;

fn provari() -> &'static Path {
    Path::new(env!("CARGO_BIN_EXE_provari"))
}

#[test]
fn cli_json_pause_and_resume_and_most_switch() {
    let dir = std::env::temp_dir().join(format!("provari-int-ckpt-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let ckpt = dir.join("run.ckpt");
    let proof = dir.join("win.pvr");
    let fen = "r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1";

    // Pause a bounded search midway through.
    let first = Command::new(provari())
        .args([
            "prove",
            fen,
            "--guide",
            "hand",
            "--most",
            "15",
            "--nodes",
            "200",
            "--memory",
            "8",
            "--checkpoint",
            ckpt.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let r1: Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(r1["found"], false, "{r1}");
    assert_eq!(r1["checkpoint"], ckpt.to_str().unwrap(), "{r1}");
    assert!(r1.get("resumed").is_none(), "{r1}");
    let n1 = r1["nodes"].as_u64().unwrap();
    assert!(n1 >= 200, "{r1}");

    // Resume switching from bounded (--most 15) to unbounded (passing FEN without --most),
    // keeping Proofs and skipping Table.
    let second = Command::new(provari())
        .args([
            "prove",
            fen,
            "--guide",
            "hand",
            "--nodes",
            "500000",
            "--checkpoint",
            ckpt.to_str().unwrap(),
            "--proofs",
            proof.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        second.status.success(),
        "{}",
        String::from_utf8_lossy(&second.stderr)
    );
    let r2: Value = serde_json::from_slice(&second.stdout).unwrap();
    assert_eq!(r2["found"], true, "{r2}");
    assert_eq!(r2["resumed"], true, "{r2}");
    assert!(r2.get("checkpoint").is_none(), "{r2}");
    assert!(r2.get("most").is_none(), "{r2}");
    assert_eq!(
        r2["nodes"].as_u64().unwrap(),
        n1 + r2["session_nodes"].as_u64().unwrap(),
        "{r2}"
    );
    assert!(r2["session_ms"].is_u64(), "{r2}");

    let check = Command::new(provari())
        .args(["check", proof.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        check.status.success(),
        "{}",
        String::from_utf8_lossy(&check.stdout)
    );

    // Repeating exact `--memory 8 --max-memory 8` must keep memory_mb == 8 (no +1 MB bump).
    let exact_ckpt = dir.join("exact-mem.ckpt");
    let e1 = Command::new(provari())
        .args([
            "prove",
            fen,
            "--guide",
            "hand",
            "--nodes",
            "100",
            "--memory",
            "8",
            "--max-memory",
            "8",
            "--checkpoint",
            exact_ckpt.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        e1.status.success(),
        "{}",
        String::from_utf8_lossy(&e1.stderr)
    );
    let er1: Value = serde_json::from_slice(&e1.stdout).unwrap();
    assert_eq!(er1["memory_mb"], 8, "{er1}");

    let e2 = Command::new(provari())
        .args([
            "prove",
            fen,
            "--guide",
            "hand",
            "--nodes",
            "100",
            "--memory",
            "8",
            "--max-memory",
            "8",
            "--checkpoint",
            exact_ckpt.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        e2.status.success(),
        "{}",
        String::from_utf8_lossy(&e2.stderr)
    );
    let er2: Value = serde_json::from_slice(&e2.stdout).unwrap();
    assert_eq!(er2["memory_mb"], 8, "{er2}");
    assert_eq!(er2["resumed"], true, "{er2}");

    // Pausing a `--shorten` run before the first win remembers `--shorten` on short-form resume.
    let pre_shorten_ckpt = dir.join("pre-shorten.ckpt");
    let ps1 = Command::new(provari())
        .args([
            "prove",
            "4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1",
            "--variant",
            "chess",
            "--guide",
            "hand",
            "--shorten",
            "--nodes",
            "10",
            "--memory",
            "8",
            "--checkpoint",
            pre_shorten_ckpt.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        ps1.status.success(),
        "{}",
        String::from_utf8_lossy(&ps1.stderr)
    );
    let psr1: Value = serde_json::from_slice(&ps1.stdout).unwrap();
    assert_eq!(psr1["found"], false, "{psr1}");
    let ps_hdr = provari::checkpoint::peek(&pre_shorten_ckpt).unwrap();
    assert!(
        ps_hdr.shorten_requested && ps_hdr.shorten.is_none(),
        "{ps_hdr:?}"
    );

    let ps2 = Command::new(provari())
        .args([
            "prove",
            "--guide",
            "hand",
            "--nodes",
            "2000000",
            "--checkpoint",
            pre_shorten_ckpt.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        ps2.status.success(),
        "{}",
        String::from_utf8_lossy(&ps2.stderr)
    );
    let psr2: Value = serde_json::from_slice(&ps2.stdout).unwrap();
    assert_eq!(psr2["found"], true, "{psr2}");
    assert_eq!(psr2["shorten"], true, "{psr2}");
    assert_eq!(psr2["shortest"], true, "{psr2}");
    assert_eq!(psr2["resumed"], true, "{psr2}");

    // Repeating `--memory 1 --max-memory 1` (0 MB nominal table, 1 MB proofs)
    // and `--memory 0 --max-memory 0` must both succeed on resume.
    for mem in ["1", "0"] {
        let small_ckpt = dir.join(format!("mem-{mem}.ckpt"));
        let expected: u64 = mem.parse().unwrap();
        for expect_resumed in [false, true] {
            let out = Command::new(provari())
                .args([
                    "prove",
                    fen,
                    "--guide",
                    "hand",
                    "--nodes",
                    "50",
                    "--memory",
                    mem,
                    "--max-memory",
                    mem,
                    "--checkpoint",
                    small_ckpt.to_str().unwrap(),
                    "--json",
                ])
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "mem={mem} resumed={expect_resumed}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let res: Value = serde_json::from_slice(&out.stdout).unwrap();
            assert_eq!(res["memory_mb"], expected, "{res}");
            assert_eq!(res["resumed"] == true, expect_resumed, "{res}");
        }
    }

    // Colliding `--proofs` and `--checkpoint` paths (including `./` aliases and
    // the proof writer's `.partial` temporary file) must be rejected upfront.
    let collide_proof = dir.join("same.pvr");
    let collide_partial = dir.join("same.partial");
    let no_ext_proof = dir.join("bare");
    let no_ext_partial = dir.join("bare.partial");
    for (proof_arg, ckpt_arg) in [
        (collide_proof.as_path(), collide_proof.as_path()),
        (collide_proof.as_path(), collide_partial.as_path()),
        (no_ext_proof.as_path(), no_ext_partial.as_path()),
    ] {
        let out = Command::new(provari())
            .args([
                "prove",
                fen,
                "--guide",
                "hand",
                "--nodes",
                "10",
                "--memory",
                "4",
                "--proofs",
                proof_arg.to_str().unwrap(),
                "--checkpoint",
                ckpt_arg.to_str().unwrap(),
                "--json",
            ])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "expected collision error for {proof_arg:?} vs {ckpt_arg:?}"
        );
    }
    let rel = Command::new(provari())
        .current_dir(&dir)
        .args([
            "prove",
            fen,
            "--guide",
            "hand",
            "--nodes",
            "10",
            "--memory",
            "4",
            "--proofs",
            "rel.pvr",
            "--checkpoint",
            "./rel.pvr",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(!rel.status.success(), "expected relative path collision");

    fs::remove_dir_all(dir).unwrap();
}

/// Adding or removing a Syzygy WDL material table under `--tablebase-wins`
/// changes which positions are 0-move tablebase wins and must reject resume
/// rather than letting a restored bounded table entry mask the new table into a
/// false refutation.
#[test]
fn tablebase_wins_rejects_changed_wdl_material_set() {
    let dir = std::env::temp_dir().join(format!("provari-tb-ckpt-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let tb = dir.join("tb");
    fs::create_dir_all(&tb).unwrap();
    // Synthetic single-value WDL tables (White wins): KRvK and KQvK.
    let krvk: [u8; 16] = [
        0x71, 0xe8, 0x23, 0x5d, 1, 0, 0x66, 0xee, 0x44, 0, 0x80, 4, 0x80, 0, 0, 0,
    ];
    let kqvk: [u8; 16] = [
        0x71, 0xe8, 0x23, 0x5d, 1, 0, 0x66, 0xee, 0x55, 0, 0x80, 4, 0x80, 0, 0, 0,
    ];
    fs::write(tb.join("KRvK.rtbw"), krvk).unwrap();

    let fen = "4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1";
    let ckpt = dir.join("tb.ckpt");
    let proof = dir.join("tb.pvr");

    // 1. Start with only KRvK.rtbw available and save a checkpoint at 1 node.
    let first = Command::new(provari())
        .args([
            "prove",
            fen,
            "--variant",
            "chess",
            "--guide",
            "hand",
            "--memory",
            "8",
            "--most",
            "2",
            "--tablebases",
            tb.to_str().unwrap(),
            "--tablebase-wins",
            "--nodes",
            "1",
            "--checkpoint",
            ckpt.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let r1: Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(r1["found"], false, "{r1}");

    // 2. Add KQvK.rtbw (same max piece count = 3). A fresh search proves mate 0
    //    and passes `provari check`, while resuming the old checkpoint must be
    //    rejected instead of returning `refuted: true`.
    fs::write(tb.join("KQvK.rtbw"), kqvk).unwrap();

    let fresh = Command::new(provari())
        .args([
            "prove",
            fen,
            "--variant",
            "chess",
            "--guide",
            "hand",
            "--memory",
            "8",
            "--most",
            "2",
            "--tablebases",
            tb.to_str().unwrap(),
            "--tablebase-wins",
            "--nodes",
            "10000",
            "--proofs",
            proof.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        fresh.status.success(),
        "{}",
        String::from_utf8_lossy(&fresh.stderr)
    );
    let rf: Value = serde_json::from_slice(&fresh.stdout).unwrap();
    assert_eq!(
        (&rf["found"], &rf["mate"]),
        (&Value::Bool(true), &Value::from(0)),
        "{rf}"
    );
    let checked = Command::new(provari())
        .args([
            "check",
            "--variant",
            "chess",
            "--tablebases",
            tb.to_str().unwrap(),
            proof.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        checked.status.success(),
        "{}",
        String::from_utf8_lossy(&checked.stdout)
    );

    let bad_resume = Command::new(provari())
        .args([
            "prove",
            fen,
            "--variant",
            "chess",
            "--guide",
            "hand",
            "--memory",
            "8",
            "--most",
            "2",
            "--tablebases",
            tb.to_str().unwrap(),
            "--tablebase-wins",
            "--nodes",
            "10000",
            "--checkpoint",
            ckpt.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        !bad_resume.status.success(),
        "resume should fail when WDL material set changed: {}",
        String::from_utf8_lossy(&bad_resume.stdout)
    );
    let rb: Value = serde_json::from_slice(&bad_resume.stdout).unwrap();
    assert!(rb.get("refuted").is_none(), "{rb}");
    assert!(
        rb["error"].as_str().is_some_and(|e| e.contains("WDL")),
        "{rb}"
    );

    // 3. Restoring the original WDL set allows the checkpoint to resume cleanly.
    fs::remove_file(tb.join("KQvK.rtbw")).unwrap();
    let ok_resume = Command::new(provari())
        .args([
            "prove",
            "--guide",
            "hand",
            "--tablebases",
            tb.to_str().unwrap(),
            "--tablebase-wins",
            "--nodes",
            "10000",
            "--checkpoint",
            ckpt.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        ok_resume.status.success(),
        "{}",
        String::from_utf8_lossy(&ok_resume.stderr)
    );
    let ro: Value = serde_json::from_slice(&ok_resume.stdout).unwrap();
    assert_eq!(ro["resumed"], true, "{ro}");

    fs::remove_dir_all(dir).unwrap();
}

/// Periodic `--checkpoint-every` slices shorter than `--progress` must still
/// carry the remaining progress interval across slices so progress lines are
/// emitted rather than suppressed indefinitely.
#[test]
fn periodic_checkpoints_preserve_progress_reports() {
    let dir = std::env::temp_dir().join(format!("provari-prog-ckpt-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let ckpt = dir.join("prog.ckpt");

    let out = Command::new(provari())
        .args([
            "prove",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "--guide",
            "hand",
            "--memory",
            "8",
            "--seconds",
            "0.25",
            "--checkpoint-every",
            "0.015",
            "--progress",
            "0.05",
            "--checkpoint",
            ckpt.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8(out.stderr).unwrap();
    let progress_lines = stderr
        .lines()
        .filter(|line| line.trim_start().starts_with('{'))
        .count();
    assert!(
        progress_lines >= 2,
        "expected >= 2 progress lines despite short --checkpoint-every, got {progress_lines}:\n{stderr}"
    );
    fs::remove_dir_all(dir).unwrap();
}

/// Registered proof-ending WDL tables that cannot be opened (e.g. `chmod 000`)
/// or decoded (e.g. corrupt header) must error before relying on or writing
/// cached checkpoint results, preventing false refutations when access is
/// later restored.
#[test]
fn tablebase_wins_rejects_unreadable_or_corrupt_wdl_tables() {
    let dir = std::env::temp_dir().join(format!("provari-tb-unreadable-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let tb = dir.join("tb");
    fs::create_dir_all(&tb).unwrap();

    let fen = "4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1";
    let kqvk_valid: [u8; 16] = [
        0x71, 0xe8, 0x23, 0x5d, 1, 0, 0x66, 0xee, 0x55, 0, 0x80, 4, 0x80, 0, 0, 0,
    ];
    let kqvk_path = tb.join("KQvK.rtbw");
    let ckpt = dir.join("run.ckpt");
    let proof = dir.join("win.pvr");

    // 1. Corrupt 16-byte WDL file (passes file-size check in open_dirs, fails
    //    header decode): rejected before searching or writing a checkpoint.
    fs::write(&kqvk_path, [0u8; 16]).unwrap();
    let bad_decode = Command::new(provari())
        .args([
            "prove",
            fen,
            "--variant",
            "chess",
            "--guide",
            "hand",
            "--memory",
            "8",
            "--most",
            "2",
            "--tablebases",
            tb.to_str().unwrap(),
            "--tablebase-wins",
            "--nodes",
            "1",
            "--checkpoint",
            ckpt.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        !bad_decode.status.success(),
        "corrupt WDL table should fail: {}",
        String::from_utf8_lossy(&bad_decode.stdout)
    );
    assert!(!ckpt.exists(), "should not write a checkpoint on bad WDL");

    // 2. On Unix (non-root), reproduce unreadable (`chmod 000`) KQvK.rtbw
    //    failing cleanly before creating a checkpoint, and also failing resume
    //    if an already-checkpointed WDL table becomes unreadable.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        fs::write(&kqvk_path, kqvk_valid).unwrap();
        fs::set_permissions(&kqvk_path, fs::Permissions::from_mode(0o000)).unwrap();
        let blocked = fs::File::open(&kqvk_path).is_err();
        if blocked {
            let unreadable = Command::new(provari())
                .args([
                    "prove",
                    fen,
                    "--variant",
                    "chess",
                    "--guide",
                    "hand",
                    "--memory",
                    "8",
                    "--most",
                    "2",
                    "--tablebases",
                    tb.to_str().unwrap(),
                    "--tablebase-wins",
                    "--nodes",
                    "1",
                    "--checkpoint",
                    ckpt.to_str().unwrap(),
                    "--json",
                ])
                .output()
                .unwrap();
            assert!(
                !unreadable.status.success(),
                "unreadable WDL table should fail: {}",
                String::from_utf8_lossy(&unreadable.stdout)
            );
            assert!(
                !ckpt.exists(),
                "should not write a checkpoint when WDL file is unreadable"
            );
        }
        fs::set_permissions(&kqvk_path, fs::Permissions::from_mode(0o644)).unwrap();

        // Save a valid checkpoint with readable KRvK + KQvK on an uncovered root,
        // then make KQvK unreadable and ensure resume rejects it.
        let krvk: [u8; 16] = [
            0x71, 0xe8, 0x23, 0x5d, 1, 0, 0x66, 0xee, 0x44, 0, 0x80, 4, 0x80, 0, 0, 0,
        ];
        fs::write(tb.join("KRvK.rtbw"), krvk).unwrap();
        let open_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let saved = Command::new(provari())
            .args([
                "prove",
                open_fen,
                "--variant",
                "chess",
                "--guide",
                "hand",
                "--memory",
                "8",
                "--most",
                "2",
                "--tablebases",
                tb.to_str().unwrap(),
                "--tablebase-wins",
                "--nodes",
                "10",
                "--checkpoint",
                ckpt.to_str().unwrap(),
                "--json",
            ])
            .output()
            .unwrap();
        assert!(
            saved.status.success(),
            "{}",
            String::from_utf8_lossy(&saved.stderr)
        );
        assert!(ckpt.is_file());

        fs::set_permissions(&kqvk_path, fs::Permissions::from_mode(0o000)).unwrap();
        if fs::File::open(&kqvk_path).is_err() {
            let bad_resume = Command::new(provari())
                .args([
                    "prove",
                    "--guide",
                    "hand",
                    "--tablebases",
                    tb.to_str().unwrap(),
                    "--tablebase-wins",
                    "--nodes",
                    "10",
                    "--checkpoint",
                    ckpt.to_str().unwrap(),
                    "--json",
                ])
                .output()
                .unwrap();
            assert!(
                !bad_resume.status.success(),
                "resume should fail when WDL table is unreadable: {}",
                String::from_utf8_lossy(&bad_resume.stdout)
            );
        }
        fs::set_permissions(&kqvk_path, fs::Permissions::from_mode(0o644)).unwrap();
    }

    // 3. With readable valid KQvK.rtbw, fresh prove returns mate 0 and verifies.
    fs::write(&kqvk_path, kqvk_valid).unwrap();
    let fresh = Command::new(provari())
        .args([
            "prove",
            fen,
            "--variant",
            "chess",
            "--guide",
            "hand",
            "--memory",
            "8",
            "--most",
            "2",
            "--tablebases",
            tb.to_str().unwrap(),
            "--tablebase-wins",
            "--nodes",
            "10000",
            "--proofs",
            proof.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        fresh.status.success(),
        "{}",
        String::from_utf8_lossy(&fresh.stderr)
    );
    let rf: Value = serde_json::from_slice(&fresh.stdout).unwrap();
    assert_eq!(
        (&rf["found"], &rf["mate"]),
        (&Value::Bool(true), &Value::from(0)),
        "{rf}"
    );
    let checked = Command::new(provari())
        .args([
            "check",
            "--variant",
            "chess",
            "--tablebases",
            tb.to_str().unwrap(),
            proof.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        checked.status.success(),
        "{}",
        String::from_utf8_lossy(&checked.stdout)
    );

    fs::remove_dir_all(dir).unwrap();
}

/// A symlink followed by `..` resolves the symlink first on the filesystem, so
/// `link/../test.pvr` (where `link -> real/sub`) aliases `real/test.pvr` even
/// before `test.pvr` exists. Both direct and `.partial` collisions must be
/// rejected upfront.
#[cfg(unix)]
#[test]
fn rejects_symlink_dotdot_proof_and_checkpoint_collisions() {
    use std::os::unix::fs::symlink;

    let dir = std::env::temp_dir().join(format!("provari-symlink-ckpt-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("real").join("sub")).unwrap();
    symlink(dir.join("real").join("sub"), dir.join("link")).unwrap();

    let fen = "4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1";
    for (ckpt_arg, proof_arg) in [
        ("real/test.pvr", "link/../test.pvr"),
        ("link/../test.pvr", "real/test.pvr"),
        ("real/test.partial", "link/../test.pvr"),
        ("link/../test.partial", "real/test.pvr"),
    ] {
        let out = Command::new(provari())
            .current_dir(&dir)
            .args([
                "prove",
                fen,
                "--variant",
                "chess",
                "--guide",
                "hand",
                "--memory",
                "8",
                "--shorten",
                "--nodes",
                "920",
                "--checkpoint",
                ckpt_arg,
                "--proofs",
                proof_arg,
                "--json",
            ])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "expected collision rejection for checkpoint={ckpt_arg} proofs={proof_arg}: {}",
            String::from_utf8_lossy(&out.stdout)
        );
    }

    // Distinct filenames through the same symlink alias succeed and verify.
    let ok = Command::new(provari())
        .current_dir(&dir)
        .args([
            "prove",
            fen,
            "--variant",
            "chess",
            "--guide",
            "hand",
            "--memory",
            "8",
            "--shorten",
            "--nodes",
            "920",
            "--checkpoint",
            "real/run.ckpt",
            "--proofs",
            "link/../test.pvr",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        ok.status.success(),
        "{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let checked = Command::new(provari())
        .current_dir(&dir)
        .args(["check", "--variant", "chess", "real/test.pvr"])
        .output()
        .unwrap();
    assert!(
        checked.status.success(),
        "{}",
        String::from_utf8_lossy(&checked.stdout)
    );

    fs::remove_dir_all(dir).unwrap();
}

#[cfg(unix)]
#[test]
fn sigint_pauses_cleanly_and_writes_resumable_checkpoint() {
    use std::ffi::c_int;
    use std::io::{BufRead, BufReader, Read};
    use std::os::unix::process::CommandExt;
    use std::process::Stdio;

    unsafe extern "C" {
        fn kill(pid: c_int, sig: c_int) -> c_int;
        fn signal(sig: c_int, handler: usize) -> usize;
    }
    const SIGINT: c_int = 2;
    const SIG_DFL: usize = 0;

    let dir = std::env::temp_dir().join(format!("provari-sigint-ckpt-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let ckpt = dir.join("sigint.ckpt");
    let fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    let mut command = Command::new(provari());
    command
        .args([
            "prove",
            fen,
            "--guide",
            "hand",
            "--seconds",
            "30",
            "--memory",
            "8",
            "--progress",
            "0.05",
            "--checkpoint",
            ckpt.to_str().unwrap(),
            "--json",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // Where the test runs with SIGINT ignored, as in a shell's background
    // job, provari would inherit that and keep it.
    // SAFETY: the closure only calls `signal`, which is async-signal-safe.
    unsafe {
        command.pre_exec(|| {
            signal(SIGINT, SIG_DFL);
            Ok(())
        });
    }
    let mut child = command.spawn().unwrap();

    // Wait for the first progress line so we know the search has started and
    // installed its SIGINT handler.
    let mut stderr = BufReader::new(child.stderr.take().unwrap());
    let mut line = String::new();
    let mut saw_progress = false;
    while stderr.read_line(&mut line).unwrap() > 0 {
        if line.trim_start().starts_with('{') {
            saw_progress = true;
            break;
        }
        line.clear();
    }
    assert!(saw_progress, "expected a JSON progress line before SIGINT");

    // SAFETY: `child` is still running and we own its PID.
    let rc = unsafe { kill(child.id() as c_int, SIGINT) };
    assert_eq!(rc, 0, "kill(SIGINT) failed");

    // To its end, so that a search that goes on is not left waiting for room
    // in the pipe.
    stderr.read_to_string(&mut line).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "provari did not exit cleanly after SIGINT: {:?}",
        output.status
    );
    let r1: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(r1["found"], false, "{r1}");
    assert_eq!(r1["paused"], true, "{r1}");
    assert_eq!(r1["checkpoint"], ckpt.to_str().unwrap(), "{r1}");
    let n1 = r1["nodes"].as_u64().unwrap();
    assert!(n1 > 0, "{r1}");
    assert!(ckpt.is_file());

    // Resume using the short form (no FEN) for another 500 nodes.
    let resumed = Command::new(provari())
        .args([
            "prove",
            "--guide",
            "hand",
            "--nodes",
            "500",
            "--checkpoint",
            ckpt.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        resumed.status.success(),
        "{}",
        String::from_utf8_lossy(&resumed.stderr)
    );
    let r2: Value = serde_json::from_slice(&resumed.stdout).unwrap();
    assert_eq!(r2["resumed"], true, "{r2}");
    assert!(r2["nodes"].as_u64().unwrap() >= n1 + 500, "{r2}");
    assert_eq!(r2["checkpoint"], ckpt.to_str().unwrap(), "{r2}");

    fs::remove_dir_all(dir).unwrap();
}
