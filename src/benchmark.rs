//! A benchmark owns its output and the adjacent run manifest. A restart
//! must have the same inputs, even when the same file names are reused.

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, Write};
use std::path::Path;
use std::sync::Mutex;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{Options, STACK};

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(&mut text, "{byte:02x}").unwrap();
    }
    text
}

fn sha256(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn file_hash(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hash = Sha256::new();
    let mut buffer = [0; 65536];
    loop {
        let n = file.read(&mut buffer).map_err(|e| e.to_string())?;
        if n == 0 {
            return Ok(hex(&hash.finalize()));
        }
        hash.update(&buffer[..n]);
    }
}

/// Hash the effective defaults, including a network or model found next
/// to the program. Decimal settings are strings for stable JSON across readers.
fn manifest(options: &Options, positions: &[u8]) -> Result<Value, String> {
    let settings = json!({
        "variant": options.variant,
        "attacker": options.attacker.map(|color| color.to_string()),
        "most": options.most,
        "seconds": options.time_limit().map(|n| n.to_string()),
        "nodes": options.nodes,
        "memory_mb": options.memory_mb(),
        "threads": options.threads,
        "workers": options.workers,
        "seed": options.seed,
        "guide": options.guide,
        "shorten": options.shorten,
        "trace": options.trace,
        "estimate": options.estimate,
        "drop_mates_at": options.drop_mates_at.map(|n| n.to_string()),
        "proofs": options.proofs,
        "tablebases": options.tablebases,
        "tablebase_wins": options.tablebase_wins,
        "tablebase_playout": options.tablebase_playout,
    });
    let mut data = json!({
        "schema": 1, "kind": "provari",
        "positions_sha256": sha256(positions),
        "binary_sha256": file_hash(&std::env::current_exe().map_err(|e| e.to_string())?)?,
        "files": {
            "network": options.network.as_deref().map(file_hash).transpose()?,
            "model": options.model.as_deref().map(file_hash).transpose()?,
        },
        "settings_sha256": sha256(settings.to_string().as_bytes()),
        "settings": settings,
    });
    data["run_sha256"] = json!(sha256(data.to_string().as_bytes()));
    Ok(data)
}

fn rows(text: &str, path: &Path) -> Result<Vec<Value>, String> {
    let mut seen = HashSet::new();
    let mut rows = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let at = |message: String| format!("{}, line {}: {message}", path.display(), i + 1);
        let row: Value = serde_json::from_str(line).map_err(|e| at(e.to_string()))?;
        let id = row["id"]
            .as_str()
            .filter(|id| !id.is_empty())
            .ok_or_else(|| at("no id, as a string".into()))?;
        if !seen.insert(id.to_owned()) {
            return Err(at(format!("duplicate id {id}")));
        }
        rows.push(row);
    }
    Ok(rows)
}

/// Check every ID before taking a batch. Two different strings can name
/// the same file, including when a later batch resumes an earlier one.
fn check_proof_names(dir: &Path, items: &[Value]) -> Result<(), String> {
    let mut folded = HashSet::new();
    let mut probe = false;
    for item in items {
        let id = item["id"].as_str().unwrap();
        if matches!(id, "." | "..") || id.contains(['/', '\\', ':', '\0']) {
            return Err(format!("proof id {id:?} must be a single file name"));
        }
        // Ordinary ASCII names distinct even without case need no test files.
        probe = probe || !id.is_ascii() || !folded.insert(id.to_ascii_lowercase());
    }
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if !probe {
        return Ok(());
    }

    // Let the destination filesystem decide case and Unicode equivalence.
    // Use a fresh subdirectory so no existing proof is opened or replaced.
    let scratch = dir.join(format!(".provari-names-{}", std::process::id()));
    let io = |e| format!("{}: {e}", scratch.display());
    fs::create_dir(&scratch).map_err(io)?;
    let check = items.iter().try_for_each(|item| {
        let id = item["id"].as_str().unwrap();
        let name = format!("{id}.{}", provari::chess::format::EXTENSION);
        File::create_new(scratch.join(&name))
            .map(drop)
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::AlreadyExists {
                    format!(
                        "proof name {name:?} conflicts with another id in {}",
                        dir.display()
                    )
                } else {
                    format!("cannot create proof {name:?} in {}: {e}", dir.display())
                }
            })
    });
    let cleanup = fs::remove_dir_all(&scratch).map_err(io);
    check.and(cleanup)
}

// A stopped writer leaves either the starting manifest or the finished
// one. Never truncate the only copy while recording the final result hash.
fn save(path: &Path, data: &Value) -> Result<(), String> {
    let tmp = path.with_added_extension(format!("tmp-{}", std::process::id()));
    let write = || -> std::io::Result<()> {
        let mut file = File::create_new(&tmp)?;
        writeln!(file, "{data}")?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)
    };
    write().map_err(|e| format!("{}: {e}", path.display()))
}

pub(super) fn run(
    free: &[String],
    options: &Options,
    job: impl Fn(&Value) -> Value + Sync,
) -> Result<(), String> {
    let input = Path::new(free.first().ok_or("needs an input file")?);
    let out = options.out.as_ref().ok_or("needs --out")?;
    let path = out.with_added_extension("run.json");
    let text = fs::read_to_string(input).map_err(|e| format!("{}: {e}", input.display()))?;
    let mut items = rows(&text, input)?;
    if let Some(dir) = &options.proofs {
        check_proof_names(dir, &items)?;
    }
    let mut meta = manifest(options, text.as_bytes())?;
    let fail = |message: &str| format!("{}: {message}, use a new --out", out.display());
    let io = |e: std::io::Error| format!("{}: {e}", out.display());
    let mut file = OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(out)
        .map_err(io)?;
    file.try_lock()
        .map_err(|e| format!("{}: {e}", out.display()))?;
    let mut previous = String::new();
    file.read_to_string(&mut previous).map_err(io)?;
    if path.try_exists().map_err(io)? {
        let mut saved: Value = serde_json::from_slice(&fs::read(&path).map_err(io)?)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let digest = saved
            .as_object_mut()
            .and_then(|m| m.remove("results_sha256"));
        if saved != meta {
            return Err(fail("different positions, program, network or settings"));
        }
        if let Some(digest) = digest {
            if digest != sha256(previous.as_bytes()) {
                return Err(fail("finished results have changed"));
            }
            return Ok(());
        }
    } else if !previous.is_empty() {
        return Err(fail("missing run manifest"));
    } else {
        save(&path, &meta)?;
    }
    let mut done = HashSet::new();
    for row in rows(&previous, out)? {
        if row["run_sha256"] != meta["run_sha256"] {
            return Err(fail("result belongs to another run"));
        }
        done.insert(row["id"].as_str().unwrap().to_owned());
    }
    let pending = items.len().saturating_sub(done.len());
    let through = options.through.unwrap_or(items.len());
    let mut index = 0;
    items.retain(|item| {
        index += 1;
        !done.remove(item["id"].as_str().unwrap()) && index <= through
    });
    if !done.is_empty() {
        return Err(fail("unknown position in results"));
    }
    if !previous.is_empty() && !previous.ends_with('\n') {
        writeln!(file).map_err(io)?;
    }
    let total = items.len();
    let queue = Mutex::new(items.iter());
    let output = Mutex::new((file, 0usize));
    let work = || -> Result<(), String> {
        loop {
            let Some(item) = queue.lock().unwrap().next() else {
                return Ok(());
            };
            let mut row = job(item);
            row["run_sha256"] = meta["run_sha256"].clone();
            let mut writer = output.lock().unwrap();
            writeln!(writer.0, "{row}").map_err(io)?;
            writer.1 += 1;
            eprint!("\r{}/{total}", writer.1);
        }
    };
    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        for _ in 0..options.workers {
            let thread = std::thread::Builder::new().stack_size(STACK);
            workers.push(thread.spawn_scoped(scope, work).map_err(io)?);
        }
        for worker in workers {
            worker.join().expect("benchmark worker failed")?;
        }
        Ok::<_, String>(())
    })?;
    eprintln!();
    let (mut file, _) = output.into_inner().unwrap();
    file.sync_all().map_err(io)?;
    if total < pending {
        return Ok(());
    }
    file.rewind().map_err(io)?;
    previous.clear();
    file.read_to_string(&mut previous).map_err(io)?;
    meta["results_sha256"] = json!(sha256(previous.as_bytes()));
    save(&path, &meta)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse;

    #[test]
    fn proof_names_are_checked_before_the_first_batch_and_on_resume() {
        let dir = std::env::temp_dir().join(format!("provari-names-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let input = dir.join("in.jsonl");
        let out = dir.join("out.jsonl");
        let path = out.with_added_extension("run.json");
        let proofs = dir.join("proofs");
        fs::create_dir(&proofs).unwrap();
        let (_, mut options) = parse(&[]).unwrap();
        options.out = Some(out.clone());
        options.proofs = Some(proofs.clone());
        options.through = Some(1);
        let free = [input.display().to_string()];
        let never = |_: &Value| -> Value { panic!("searched before checking all proof names") };
        let echo = |row: &Value| json!({ "id": row["id"] });
        let positions = "{\"id\":\"Sample1\"}\n{\"id\":\"sample1\"}\n";
        fs::write(&input, positions).unwrap();

        // The same two IDs are valid on a case-sensitive filesystem.
        let first = proofs.join("Sample1.pvr");
        fs::write(&first, "first proof").unwrap();
        let folds_case = proofs.join("sample1.pvr").exists();
        if folds_case {
            let error = run(&free, &options, never).unwrap_err();
            assert!(
                error.contains("sample1") && error.contains("proof"),
                "{error}"
            );
            assert!(!out.exists() && !path.exists());

            // An older run has already written its first row and proof.
            let meta = manifest(&options, positions.as_bytes()).unwrap();
            save(&path, &meta).unwrap();
            let row = json!({"id": "Sample1", "run_sha256": meta["run_sha256"]});
            fs::write(&out, format!("{row}\n")).unwrap();
            let before = (fs::read(&out).unwrap(), fs::read(&path).unwrap());
            options.through = None;
            assert_eq!(run(&free, &options, never).unwrap_err(), error);
            assert_eq!((fs::read(&out).unwrap(), fs::read(&path).unwrap()), before);
        } else {
            run(&free, &options, echo).unwrap();
            options.through = None;
            run(&free, &options, echo).unwrap();
            assert_eq!(fs::read_to_string(&out).unwrap().lines().count(), 2);
        }
        assert_eq!(fs::read_to_string(first).unwrap(), "first proof");
        assert_eq!(fs::read_dir(&proofs).unwrap().count(), 1);

        options.proofs = None;
        let plain = dir.join("no-proofs.jsonl");
        options.out = Some(plain.clone());
        run(&free, &options, echo).unwrap();
        assert_eq!(fs::read_to_string(plain).unwrap().lines().count(), 2);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn proof_ids_are_single_file_names() {
        let dir = std::env::temp_dir().join(format!("provari-proof-ids-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let input = dir.join("in.jsonl");
        let out = dir.join("out.jsonl");
        let free = [input.display().to_string()];
        let (_, mut options) = parse(&[]).unwrap();
        options.out = Some(out.clone());
        options.proofs = Some(dir.join("proofs"));
        options.through = Some(1);
        for id in [".", "..", "a/b", r"a\b", "C:game", "bad\0id"] {
            let second = json!({"id": id});
            fs::write(&input, format!("{{\"id\":\"first\"}}\n{second}\n")).unwrap();
            let error = run(&free, &options, |_| panic!("unexpected search")).unwrap_err();
            assert!(error.contains("proof") && error.contains("id"), "{error}");
            assert!(!out.exists());
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn only_matching_runs_resume() {
        let dir = std::env::temp_dir().join(format!("provari-resume-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir(&dir).unwrap();
        let input = dir.join("positions");
        let out = dir.join("results.jsonl");
        let path = out.with_added_extension("run.json");
        let net = dir.join("guide.nnue");
        fs::write(&net, "net 1").unwrap();
        let (_, mut options) = parse(&[]).unwrap();
        options.out = Some(out.clone());
        options.network = Some(net.clone());
        let positions = "{\"id\":\"a\"}\n{\"id\":\"b\"}\n";
        fs::write(&input, positions).unwrap();
        let free = [input.display().to_string()];
        let echo = |row: &Value| row.clone();
        let never = |_: &Value| -> Value { panic!("should not search") };
        options.through = Some(1);
        run(&free, &options, echo).unwrap();
        assert_eq!(fs::read_to_string(&out).unwrap().lines().count(), 1);
        run(&free, &options, never).unwrap();
        options.through = Some(2);
        run(&free, &options, |row| {
            assert_eq!(row["id"], "b");
            row.clone()
        })
        .unwrap();
        let bytes = fs::read(&out).unwrap();
        let complete = fs::read(&path).unwrap();
        let mut meta: Value = serde_json::from_slice(&complete).unwrap();
        assert_eq!(meta["results_sha256"], sha256(&bytes));
        assert_eq!(meta["files"]["network"], sha256(b"net 1"));
        run(&free, &options, never).unwrap();
        options.seed += 1;
        assert!(run(&free, &options, never).is_err());
        options.seed -= 1;
        fs::write(&net, "net 2").unwrap();
        assert!(run(&free, &options, never).is_err());
        fs::write(&net, "net 1").unwrap();
        fs::write(&input, "{\"id\":\"a\",\"fen\":\"other\"}").unwrap();
        assert!(run(&free, &options, never).is_err());
        fs::write(&input, positions).unwrap();
        assert_eq!(fs::read(&out).unwrap(), bytes);
        assert_eq!(fs::read(&path).unwrap(), complete);

        // Only the unfinished manifest permits more rows.
        let first = std::str::from_utf8(&bytes).unwrap().lines().next().unwrap();
        fs::write(&out, first).unwrap();
        assert!(run(&free, &options, never).is_err());
        meta.as_object_mut().unwrap().remove("results_sha256");
        fs::write(&path, meta.to_string()).unwrap();
        run(&free, &options, |row| {
            assert_eq!(row["id"], "b");
            row.clone()
        })
        .unwrap();
        assert_eq!(fs::read(&out).unwrap(), bytes);
        fs::remove_file(&path).unwrap();
        assert!(run(&free, &options, never).is_err());
        assert_eq!(fs::read(&out).unwrap(), bytes);
        fs::remove_dir_all(dir).unwrap();
    }
}
