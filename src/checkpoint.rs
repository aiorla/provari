//! Pause-and-restart checkpoints for long `provari prove` searches.
//!
//! A checkpoint is an ephemeral, same-version snapshot of a search's `Table`,
//! `Proofs`, move history, persistent aid cache (Atomic's AB probe weights),
//! and search metadata, written atomically so a paused, timed-out, or
//! memory-full search can resume without redoing its work. Checkpoints are not
//! archival evidence like `.pvr` proofs: upgrading `provari` rejects older
//! checkpoints cleanly rather than maintaining legacy decoders.
//!
//! File layout:
//! 1. A single UTF-8 JSON header line terminated by `\n`.
//! 2. One zstd frame (level 1) holding canonical little-endian `Table` runs,
//!    `Proofs` runs, move history, and aid cache entries.
//! 3. A 32-byte SHA-256 trailer over all preceding bytes (header + zstd frame).

use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use shakmaty::Color;

use crate::chess::Rules;
use crate::dfpn::Dfpn;
use crate::proofs::{CAN_RESIZE_MIN, Proofs};
use crate::table::{LEAST_CLUSTERS, Table};

/// Checkpoint wire schema version. Bump whenever serialized internals change, or what
/// they mean.
pub const SCHEMA: u64 = 10;

/// Fast streaming zstd compression level: skips zero/redundant bytes quickly
/// with a small workspace (~2–4 MB) even for multi-gigabyte tables.
const ZSTD_LEVEL: i32 = 1;

/// Maximum JSON header line size in bytes.
const HEADER_LIMIT: usize = 1 << 20;

/// Streaming buffer size for checkpoint disk I/O.
const IO_BUFFER: usize = 1 << 20;

/// Trailing SHA-256 digest length in bytes.
const TRAILER_LEN: usize = 32;

/// Unique suffix counter for temporary checkpoint files within a process.
static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Progress of an interrupted `--shorten` session saved inside a checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortenState {
    pub first: u32,
    pub first_ms: u64,
    pub first_nodes: u64,
    pub best: u32,
    pub ms: u64,
    pub nodes: u64,
    pub passes: u32,
}

/// Metadata stored in line 1 of a checkpoint file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    pub version: String,
    pub variant: String,
    pub root: String,
    pub root_hash: u64,
    pub root_counter: u32,
    pub attacker: Color,
    pub most: Option<u32>,
    pub tablebase_wins: bool,
    pub tablebase_pieces: u32,
    pub tablebase_wdl_sha256: String,
    /// The endings whose tables of distances to a win there were.
    pub distance_tables: Vec<String>,
    pub nodes: u64,
    pub elapsed_ms: u64,
    pub mates_kept: bool,
    pub mates_dropped: Option<u64>,
    pub short_drops: u64,
    pub proofs_full: bool,
    pub table_clusters: usize,
    pub proofs_places: usize,
    pub proofs_used: usize,
    pub shorten_requested: bool,
    pub shorten: Option<ShortenState>,
}

/// Parameters of the resuming run checked against a checkpoint's `Header`.
pub struct Compatibility<'a> {
    pub variant: &'a str,
    pub root: &'a str,
    pub root_hash: u64,
    pub root_counter: u32,
    pub attacker: Color,
    pub most: Option<u32>,
    pub tablebase_wins: bool,
    pub tablebase_pieces: u32,
    pub tablebase_wdl_sha256: &'a str,
    pub distance_tables: &'a [String],
}

/// Result of validating a checkpoint header against a resuming run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadPlan {
    /// Skip applying saved `Table` entries (still validating the stream) when
    /// switching between unbounded and bounded key spaces.
    pub skip_table: bool,
}

/// Metadata supplied by the caller when saving a checkpoint (fields the
/// `Dfpn` search itself does not hold).
pub struct Meta<'a> {
    pub variant: &'a str,
    pub root: String,
    pub root_hash: u64,
    pub root_counter: u32,
    pub most: Option<u32>,
    pub tablebase_pieces: u32,
    pub tablebase_wdl_sha256: String,
    pub distance_tables: Vec<String>,
    pub elapsed_ms: u64,
    pub shorten_requested: bool,
    pub shorten: Option<ShortenState>,
}

impl Header {
    /// Checks that a checkpoint can be resumed soundly under `want`.
    pub fn validate(&self, want: &Compatibility<'_>) -> Result<LoadPlan, String> {
        if let Some(error) = other_version(&self.version) {
            return Err(error);
        }
        if self.variant != want.variant {
            return Err(format!(
                "checkpoint is for --variant {}, not {}",
                self.variant, want.variant
            ));
        }
        if self.root_hash != want.root_hash
            || self.root_counter != want.root_counter
            || self.root != want.root
        {
            return Err(format!(
                "checkpoint is for root {:?}, not {:?}",
                self.root, want.root
            ));
        }
        if self.attacker != want.attacker {
            return Err(format!(
                "checkpoint is for --attacker {}, not {}",
                side(self.attacker),
                side(want.attacker)
            ));
        }
        if self.tablebase_wins != want.tablebase_wins {
            return Err(if self.tablebase_wins {
                "checkpoint used --tablebase-wins: pass --tablebase-wins to resume".into()
            } else {
                "checkpoint did not use --tablebase-wins: omit --tablebase-wins to resume".into()
            });
        }
        if self.tablebase_wins
            && (self.tablebase_pieces != want.tablebase_pieces
                || self.tablebase_wdl_sha256 != want.tablebase_wdl_sha256)
        {
            return Err(
                "checkpoint used a different --tablebases WDL set for --tablebase-wins: pass the \
                 same tables to resume"
                    .into(),
            );
        }
        let mut used = self.distance_tables.iter();
        if let Some(name) = used.find(|name| !want.distance_tables.contains(name)) {
            return Err(format!(
                "checkpoint used {} tables of distances to a win, {name} among them: pass \
                 --tablebases with them to resume",
                self.distance_tables.len()
            ));
        }
        let saved_bounded = self.most.is_some() || self.shorten.is_some();
        let want_bounded = want.most.is_some() || self.shorten.is_some();
        if !saved_bounded && want_bounded && self.short_drops > 0 {
            return Err("checkpoint dropped short proofs and cannot resume under --most".into());
        }
        Ok(LoadPlan {
            skip_table: saved_bounded != want_bounded,
        })
    }

    /// Nominal table megabytes matching `Table::new` (`0` for the minimum of
    /// `LEAST_CLUSTERS` created by `Table::new(0)`).
    fn table_mb(table_clusters: usize) -> usize {
        if table_clusters <= LEAST_CLUSTERS {
            0
        } else {
            Table::bytes_for_clusters(table_clusters).div_ceil(1 << 20)
        }
    }

    /// Nominal proofs megabytes matching `Proofs::new` (`0` for the 4-place
    /// minimum created by `Proofs::new(0)`).
    fn proofs_mb(proofs_places: usize) -> usize {
        if proofs_places <= 4 {
            0
        } else {
            Proofs::bytes_for_places(proofs_places).div_ceil(1 << 20)
        }
    }

    /// Chooses the `(table_clusters, proofs_places)` to allocate on resume.
    /// `Table` keeps its saved cluster count; `Proofs` can grow losslessly
    /// whenever the checkpoint has at least `CAN_RESIZE_MIN` places (~160 MB)
    /// and the user supplies a larger `--memory`.
    pub fn target_geometry(&self, memory_mb: Option<usize>) -> Result<(usize, usize), String> {
        let table_clusters = self.table_clusters;
        let saved_places = self.proofs_places;
        let table_mb = Self::table_mb(table_clusters);
        let saved_proofs_mb = Self::proofs_mb(saved_places);
        if self.proofs_full && saved_places < CAN_RESIZE_MIN {
            return Err(format!(
                "checkpoint proofs ({saved_proofs_mb} MB) filled and are below 160 MB, so they \
                 cannot be grown on resume: start fresh with more --memory"
            ));
        }
        let min_mb = table_mb.saturating_add(saved_proofs_mb);
        let mut target_places = saved_places;
        if let Some(mb) = memory_mb {
            if mb < min_mb {
                return Err(format!(
                    "--memory {mb} MB is smaller than the checkpoint's {min_mb} MB"
                ));
            }
            let avail_proofs_bytes = mb.saturating_sub(table_mb).saturating_mul(1 << 20);
            let want_places = Proofs::places_for_bytes(avail_proofs_bytes);
            if want_places > saved_places && saved_places >= CAN_RESIZE_MIN {
                let max_places = Proofs::places_for_bytes(isize::MAX as usize / 2);
                target_places = want_places.min(max_places);
            }
        }
        if self.proofs_full && target_places == saved_places {
            return Err(
                "the checkpoint's proofs filled their memory: resume with more --memory".into(),
            );
        }
        Ok((table_clusters, target_places))
    }

    /// Nominal megabytes matching `Options::memory_mb` for
    /// `(table_clusters, proofs_places)`.
    pub fn memory_mb_for(table_clusters: usize, proofs_places: usize) -> usize {
        Self::table_mb(table_clusters).saturating_add(Self::proofs_mb(proofs_places))
    }

    fn to_json(&self) -> Value {
        let shorten = self.shorten.map(|s| {
            json!({
                "first": s.first,
                "first_ms": s.first_ms,
                "first_nodes": s.first_nodes,
                "best": s.best,
                "ms": s.ms,
                "nodes": s.nodes,
                "passes": s.passes,
            })
        });
        json!({
            "provari_checkpoint": SCHEMA,
            "version": self.version,
            "variant": self.variant,
            "root": self.root,
            "root_hash": self.root_hash,
            "root_counter": self.root_counter,
            "attacker": side(self.attacker),
            "most": self.most,
            "tablebase_wins": self.tablebase_wins,
            "tablebase_pieces": self.tablebase_pieces,
            "tablebase_wdl_sha256": self.tablebase_wdl_sha256,
            "distance_tables": self.distance_tables,
            "nodes": self.nodes,
            "elapsed_ms": self.elapsed_ms,
            "mates_kept": self.mates_kept,
            "mates_dropped": self.mates_dropped,
            "short_drops": self.short_drops,
            "proofs_full": self.proofs_full,
            "table_clusters": self.table_clusters,
            "proofs_places": self.proofs_places,
            "proofs_used": self.proofs_used,
            "shorten_requested": self.shorten_requested,
            "shorten": shorten,
        })
    }

    fn from_json(value: &Value) -> Result<Header, String> {
        let schema = value["provari_checkpoint"]
            .as_u64()
            .ok_or("not a provari checkpoint")?;
        if schema != SCHEMA {
            let version = value["version"].as_str();
            return Err(version.and_then(other_version).unwrap_or_else(|| {
                format!("unsupported checkpoint format version {schema} (expected {SCHEMA})")
            }));
        }
        let text = |key: &str| {
            value[key]
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("damaged checkpoint header: bad {key}"))
        };
        let u64_field = |key: &str| {
            value[key]
                .as_u64()
                .ok_or_else(|| format!("damaged checkpoint header: bad {key}"))
        };
        let u32_field = |key: &str| {
            u64_field(key).and_then(|v| {
                u32::try_from(v).map_err(|_| format!("damaged checkpoint header: bad {key}"))
            })
        };
        let usize_field = |key: &str| {
            u64_field(key).and_then(|v| {
                usize::try_from(v).map_err(|_| format!("damaged checkpoint header: bad {key}"))
            })
        };
        let bool_field = |key: &str| {
            value[key]
                .as_bool()
                .ok_or_else(|| format!("damaged checkpoint header: bad {key}"))
        };
        let attacker = match value["attacker"].as_str() {
            Some("white") => Color::White,
            Some("black") => Color::Black,
            _ => return Err("damaged checkpoint header: bad attacker".into()),
        };
        let most = match &value["most"] {
            Value::Null => None,
            raw => Some(
                raw.as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or("damaged checkpoint header: bad most")?,
            ),
        };
        let mates_dropped = match &value["mates_dropped"] {
            Value::Null => None,
            raw => Some(
                raw.as_u64()
                    .ok_or("damaged checkpoint header: bad mates_dropped")?,
            ),
        };
        let shorten = match &value["shorten"] {
            Value::Null => None,
            obj if obj.is_object() => {
                let s_u64 = |k: &str| {
                    obj[k]
                        .as_u64()
                        .ok_or_else(|| format!("damaged checkpoint header: bad shorten.{k}"))
                };
                let s_u32 = |k: &str| {
                    s_u64(k).and_then(|v| {
                        u32::try_from(v)
                            .map_err(|_| format!("damaged checkpoint header: bad shorten.{k}"))
                    })
                };
                Some(ShortenState {
                    first: s_u32("first")?,
                    first_ms: s_u64("first_ms")?,
                    first_nodes: s_u64("first_nodes")?,
                    best: s_u32("best")?,
                    ms: s_u64("ms")?,
                    nodes: s_u64("nodes")?,
                    passes: s_u32("passes")?,
                })
            }
            _ => return Err("damaged checkpoint header: bad shorten".into()),
        };
        let names = |names: &Vec<Value>| {
            let names = names.iter().map(|name| name.as_str().map(str::to_owned));
            names.collect::<Option<_>>()
        };
        let distance_tables = value["distance_tables"]
            .as_array()
            .and_then(names)
            .ok_or("damaged checkpoint header: bad distance_tables")?;
        let table_clusters = usize_field("table_clusters")?;
        let proofs_places = usize_field("proofs_places")?;
        let proofs_used = usize_field("proofs_used")?;
        if table_clusters == 0 || proofs_places < 4 {
            return Err("damaged checkpoint header: invalid table or proofs geometry".into());
        }
        Ok(Header {
            version: text("version")?,
            variant: text("variant")?,
            root: text("root")?,
            root_hash: u64_field("root_hash")?,
            root_counter: u32_field("root_counter")?,
            attacker,
            most,
            tablebase_wins: bool_field("tablebase_wins")?,
            tablebase_pieces: u32_field("tablebase_pieces")?,
            tablebase_wdl_sha256: text("tablebase_wdl_sha256")?,
            distance_tables,
            nodes: u64_field("nodes")?,
            elapsed_ms: u64_field("elapsed_ms")?,
            mates_kept: bool_field("mates_kept")?,
            mates_dropped,
            short_drops: u64_field("short_drops")?,
            proofs_full: bool_field("proofs_full")?,
            table_clusters,
            proofs_places,
            proofs_used,
            shorten_requested: bool_field("shorten_requested")?,
            shorten,
        })
    }
}

/// Why this program can't go on from a checkpoint of provari `version`, if that is
/// another version.
pub fn other_version(version: &str) -> Option<String> {
    let current = env!("CARGO_PKG_VERSION");
    (version != current).then(|| {
        format!(
            "checkpoint was written by provari {version}, not provari {current}: finish it with \
             that version or start fresh"
        )
    })
}

/// Reads only the JSON header line from an existing checkpoint file.
pub fn peek(path: &Path) -> Result<Header, String> {
    let file = File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut reader = BufReader::with_capacity(4096, file);
    read_header_line(&mut reader, path)
}

/// Atomically writes a search checkpoint to `path` (via a sibling temporary
/// file, `sync_all`, and `rename`). Must be called while no helper threads are
/// running on `search`.
pub fn save<V: Rules>(path: &Path, search: &Dfpn<'_, V>, meta: Meta<'_>) -> Result<Header, String> {
    let (table_clusters, proofs_places) = search.geometry();
    let header = Header {
        version: env!("CARGO_PKG_VERSION").to_owned(),
        variant: meta.variant.to_owned(),
        root: meta.root,
        root_hash: meta.root_hash,
        root_counter: meta.root_counter,
        attacker: search.attacker(),
        most: meta.most,
        tablebase_wins: search.tablebase_wins(),
        tablebase_pieces: meta.tablebase_pieces,
        tablebase_wdl_sha256: meta.tablebase_wdl_sha256,
        distance_tables: meta.distance_tables,
        nodes: search.nodes,
        elapsed_ms: meta.elapsed_ms,
        mates_kept: search.mates_kept_flag(),
        mates_dropped: search.mates_dropped,
        short_drops: search.short_drops(),
        proofs_full: search.proofs_full(),
        table_clusters,
        proofs_places,
        proofs_used: search.proofs_kept().0,
        shorten_requested: meta.shorten_requested || meta.shorten.is_some(),
        shorten: meta.shorten,
    };
    let tmp = temp_path(path);
    let write_result = write_file(&tmp, &header, search);
    if let Err(error) = write_result {
        let _ = fs::remove_file(&tmp);
        return Err(format!("{}: {error}", path.display()));
    }
    fs::rename(&tmp, path).map_err(|error| {
        let _ = fs::remove_file(&tmp);
        format!("{}: {error}", path.display())
    })?;
    Ok(header)
}

fn write_file<V: Rules>(path: &Path, header: &Header, search: &Dfpn<'_, V>) -> io::Result<()> {
    let file = File::create(path)?;
    let mut writer = HashingWriter::new(BufWriter::with_capacity(IO_BUFFER, file));
    let mut line = header.to_json().to_string();
    line.push('\n');
    writer.write_all(line.as_bytes())?;
    {
        let mut encoder = zstd::stream::write::Encoder::new(&mut writer, ZSTD_LEVEL)?;
        search.write_checkpoint_body(&mut encoder)?;
        encoder.finish()?;
    }
    let (mut buf, digest) = writer.finish();
    buf.write_all(&digest)?;
    buf.flush()?;
    let file = buf.into_inner().map_err(io::IntoInnerError::into_error)?;
    file.sync_all()
}

/// Loads a checkpoint from `path` into `search`, verifying compatibility,
/// payload framing, and the trailing SHA-256 checksum. Must be called before
/// `solve` while no helper threads are running.
pub fn load<V: Rules>(
    path: &Path,
    search: &mut Dfpn<'_, V>,
    check: &Compatibility<'_>,
) -> Result<Header, String> {
    let io_err = |error: io::Error| format!("{}: {error}", path.display());
    let file = File::open(path).map_err(io_err)?;
    let len = file.metadata().map_err(io_err)?.len();
    if len < TRAILER_LEN as u64 {
        return Err(format!(
            "{}: damaged checkpoint: file is too short",
            path.display()
        ));
    }
    let body_len = len - TRAILER_LEN as u64;
    let mut reader = BufReader::with_capacity(IO_BUFFER, HashingReader::new(file.take(body_len)));
    let header = read_header_line(&mut reader, path)?;
    let plan = header.validate(check)?;
    {
        let damaged = |error: io::Error| format!("{}: damaged checkpoint: {error}", path.display());
        let mut decoder = zstd::stream::read::Decoder::with_buffer(&mut reader)
            .map_err(damaged)?
            .single_frame();
        search.read_checkpoint_body(
            &mut decoder,
            header.table_clusters,
            header.proofs_places,
            header.proofs_used,
            plan.skip_table,
            header.nodes,
            header.mates_kept,
            header.mates_dropped,
            header.short_drops,
        )?;
        let mut extra = [0u8; 1];
        if decoder.read(&mut extra).map_err(damaged)? != 0 {
            return Err(format!(
                "{}: damaged checkpoint: unexpected trailing payload",
                path.display()
            ));
        }
    }
    let mut leftover = [0u8; 1];
    if reader.read(&mut leftover).map_err(io_err)? != 0 {
        return Err(format!(
            "{}: damaged checkpoint: trailing bytes after compressed frame",
            path.display()
        ));
    }
    let hashing = reader.into_inner();
    let (take, actual) = hashing.finish();
    if take.limit() != 0 {
        return Err(format!(
            "{}: damaged checkpoint: unread bytes before checksum",
            path.display()
        ));
    }
    let mut file = take.into_inner();
    let mut expected = [0u8; TRAILER_LEN];
    file.read_exact(&mut expected).map_err(io_err)?;
    if actual[..] != expected[..] {
        return Err(format!(
            "{}: damaged checkpoint: checksum mismatch",
            path.display()
        ));
    }
    Ok(header)
}

fn read_header_line<R: BufRead>(reader: &mut R, path: &Path) -> Result<Header, String> {
    let mut line = Vec::new();
    let read = reader
        .take((HEADER_LIMIT + 1) as u64)
        .read_until(b'\n', &mut line)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    if read == 0 || !line.ends_with(b"\n") {
        return Err(format!(
            "{}: not a checkpoint: missing header line",
            path.display()
        ));
    }
    let value: Value = serde_json::from_slice(&line[..line.len() - 1])
        .map_err(|error| format!("{}: not a checkpoint: {error}", path.display()))?;
    Header::from_json(&value).map_err(|error| format!("{}: {error}", path.display()))
}

fn temp_path(path: &Path) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Relaxed);
    let pid = std::process::id();
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("checkpoint");
    let tmp_name = format!(".{name}.tmp.{pid}.{seq}");
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    }
}

fn side(color: Color) -> &'static str {
    match color {
        Color::White => "white",
        Color::Black => "black",
    }
}

struct HashingWriter<W> {
    inner: W,
    hasher: Sha256,
}

impl<W> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
        }
    }

    fn finish(self) -> (W, [u8; TRAILER_LEN]) {
        let digest: [u8; TRAILER_LEN] = self.hasher.finalize().into();
        (self.inner, digest)
    }
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

struct HashingReader<R> {
    inner: R,
    hasher: Sha256,
}

impl<R> HashingReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
        }
    }

    fn finish(self) -> (R, [u8; TRAILER_LEN]) {
        let digest: [u8; TRAILER_LEN] = self.hasher.finalize().into();
        (self.inner, digest)
    }
}

impl<R: Read> Read for HashingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::time::{Duration, Instant};

    use shakmaty::Color;

    use super::{Compatibility, LEAST_CLUSTERS, Meta, ShortenState, load, peek, save};
    use crate::board::{Position, from_fen};
    use crate::chess;
    use crate::dfpn::{Board as _, Dfpn, Guide};
    use crate::variant;

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "provari-ckpt-{name}-{}-{}",
            std::process::id(),
            super::TEMP_SEQ.fetch_add(1, super::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Pausing an Atomic search mid-way, saving a checkpoint, and resuming
    /// (both on 1 thread and 3 threads) preserves progress and produces an
    /// independently verified proof.
    #[test]
    fn pause_and_resume_atomic_preserves_progress_and_proof() {
        let dir = temp_dir("atomic");
        let path = dir.join("run.pvrc");
        let fen = "r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1";
        let root = from_fen(fen).unwrap().to_atomic();
        let board = Position::of(&root);
        let canon = chess::fen(&root);
        let deadline = Instant::now() + Duration::from_secs(60);

        // Baseline uninterrupted search.
        let mut baseline = Dfpn::new(&root, None, Guide::Hand, deadline, (4, 4));
        let base_len = baseline.solve(&root).unwrap();
        let base_nodes = baseline.nodes;
        assert!(base_nodes > 500, "{base_nodes}");

        // Pause roughly halfway through.
        let half = base_nodes / 2;
        let mut first = Dfpn::new(&root, None, Guide::Hand, deadline, (4, 4));
        first.set_limit(half);
        assert_eq!(first.solve(&root), None);
        assert!(first.stopped);

        let header = save(
            &path,
            &first,
            Meta {
                variant: "atomic",
                root: canon.clone(),
                root_hash: board.hash(),
                root_counter: board.halfmoves(),
                most: None,
                tablebase_pieces: 0,
                tablebase_wdl_sha256: String::new(),
                distance_tables: Vec::new(),
                elapsed_ms: 123,
                shorten_requested: false,
                shorten: None,
            },
        )
        .unwrap();
        assert_eq!(peek(&path).unwrap(), header);
        assert_eq!(header.nodes, first.nodes);
        assert_eq!(
            super::Header::memory_mb_for(header.table_clusters, header.proofs_places),
            8
        );
        assert_eq!(
            header.target_geometry(Some(8)).unwrap(),
            (header.table_clusters, header.proofs_places)
        );

        let compat = Compatibility {
            variant: "atomic",
            root: &canon,
            root_hash: board.hash(),
            root_counter: board.halfmoves(),
            attacker: Color::White,
            most: None,
            tablebase_wins: false,
            tablebase_pieces: 0,
            tablebase_wdl_sha256: "",
            distance_tables: &[],
        };
        let (clusters, places) = header.target_geometry(None).unwrap();

        // Resume on 1 thread and on 3 threads; both must finish and verify.
        for threads in [1usize, 3] {
            let mut resumed = Dfpn::try_with_threads_exact(
                &root,
                None,
                Guide::Hand,
                deadline,
                clusters,
                places,
                threads,
            )
            .unwrap();
            let loaded = load(&path, &mut resumed, &compat).unwrap();
            assert_eq!(loaded, header);
            let len = resumed.solve(&root).expect("resumed search must prove");
            assert!(len <= base_len + 4, "len={len} base={base_len}");
            if threads == 1 {
                // Resumed total nodes should stay very close to uninterrupted.
                let extra = resumed.nodes.saturating_sub(first.nodes);
                assert!(
                    extra < base_nodes,
                    "resumed did not reuse progress: first={} resumed={} base={base_nodes}",
                    first.nodes,
                    resumed.nodes
                );
            }
            let written = crate::format::from_search(&resumed, &root, len, None, 1).unwrap();
            let checked = crate::chess::check::check_proof("resumed", &written.bytes, None);
            assert_eq!(checked["valid"], true, "{checked}");
        }
        fs::remove_dir_all(dir).unwrap();
    }

    /// Dropping mates-in-one and short proofs before pausing persists the
    /// `mates_kept` and `short_drops` flags so the resumed search still writes
    /// a valid checked proof.
    #[test]
    fn preserves_dropped_short_proofs_state() {
        let dir = temp_dir("short-drops");
        let path = dir.join("short.pvrc");
        let fen = "r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1";
        let root = from_fen(fen).unwrap().to_atomic();
        let board = Position::of(&root);
        let canon = chess::fen(&root);
        let deadline = Instant::now() + Duration::from_secs(60);

        // Force tiny proof capacity via `drop_mates_at(0.0)` and check round-trip.
        let mut first = Dfpn::new(&root, None, Guide::Hand, deadline, (4, 4));
        first.set_drop_mates_at(0.0);
        first.set_limit(400);
        assert_eq!(first.solve(&root), None);
        assert!(!first.mates_kept_flag());

        let header = save(
            &path,
            &first,
            Meta {
                variant: "atomic",
                root: canon.clone(),
                root_hash: board.hash(),
                root_counter: board.halfmoves(),
                most: None,
                tablebase_pieces: 0,
                tablebase_wdl_sha256: String::new(),
                distance_tables: Vec::new(),
                elapsed_ms: 10,
                shorten_requested: false,
                shorten: None,
            },
        )
        .unwrap();
        assert!(!header.mates_kept);

        let compat = Compatibility {
            variant: "atomic",
            root: &canon,
            root_hash: board.hash(),
            root_counter: board.halfmoves(),
            attacker: Color::White,
            most: None,
            tablebase_wins: false,
            tablebase_pieces: 0,
            tablebase_wdl_sha256: "",
            distance_tables: &[],
        };
        let (clusters, places) = header.target_geometry(None).unwrap();
        let mut resumed =
            Dfpn::try_with_threads_exact(&root, None, Guide::Hand, deadline, clusters, places, 1)
                .unwrap();
        load(&path, &mut resumed, &compat).unwrap();
        assert!(!resumed.mates_kept_flag());
        let len = resumed.solve(&root).unwrap();
        let written = crate::format::from_search(&resumed, &root, len, None, 1).unwrap();
        let checked = crate::chess::check::check_proof("resumed", &written.bytes, None);
        assert_eq!(checked["valid"], true, "{checked}");
        fs::remove_dir_all(dir).unwrap();
    }

    /// An Antichess search taken up from a checkpoint goes on node for node as
    /// one taken up where it stopped: the checkpoint keeps all that it learned,
    /// how far off its starting numbers were included.
    #[test]
    fn an_antichess_search_resumes_as_if_never_saved() {
        let dir = temp_dir("antichess");
        let path = dir.join("run.pvrc");
        let root: shakmaty::variant::Antichess =
            chess::parse_fen("rnbqkbnr/1ppppppp/p7/8/8/4P3/PPPP1PPP/RNBQKBNR w - - 0 2").unwrap();
        let board = <variant::Antichess as crate::chess::Rules>::Board::of(&root);
        let canon = chess::fen(&root);
        let most = Some(25);

        let mut kept = Dfpn::<variant::Antichess>::for_rules(Color::White, (2, 2), 1).unwrap();
        kept.set_most(25);
        kept.set_limit(1_000);
        assert_eq!(kept.solve(&root), None);
        let header = save(
            &path,
            &kept,
            Meta {
                variant: "antichess",
                root: canon.clone(),
                root_hash: board.hash(),
                root_counter: board.halfmoves(),
                most,
                tablebase_pieces: 0,
                tablebase_wdl_sha256: String::new(),
                distance_tables: Vec::new(),
                elapsed_ms: 5,
                shorten_requested: false,
                shorten: None,
            },
        )
        .unwrap();
        let compat = Compatibility {
            variant: "antichess",
            root: &canon,
            root_hash: board.hash(),
            root_counter: board.halfmoves(),
            attacker: Color::White,
            most,
            tablebase_wins: false,
            tablebase_pieces: 0,
            tablebase_wdl_sha256: "",
            distance_tables: &[],
        };
        let mut resumed = Dfpn::<variant::Antichess>::for_rules(Color::White, (2, 2), 1).unwrap();
        resumed.set_most(25);
        load(&path, &mut resumed, &compat).unwrap();
        assert_eq!((header.nodes, resumed.nodes), (kept.nodes, kept.nodes));
        let [kept, resumed] = [kept, resumed].map(|mut search| {
            search.stopped = false;
            search.set_limit(3_000);
            assert_eq!(search.solve(&root), None);
            (search.nodes, search.root_numbers)
        });
        assert_eq!(resumed, kept);
        fs::remove_dir_all(dir).unwrap();
    }

    /// Checkpoints reject damaged bytes, truncated files, and incompatible
    /// settings (variant, root, attacker, tablebase_wins, antichess DTW, and
    /// short_drops into bounded `--most`).
    #[test]
    fn rejects_corruption_and_incompatible_resumes() {
        let dir = temp_dir("compat");
        let path = dir.join("run.pvrc");
        let root: shakmaty::variant::Antichess =
            chess::parse_fen("rnbqkbnr/ppp1pppp/3p4/8/8/4P3/PPPP1PPP/RNBQKBNR w - - 0 2").unwrap();
        let board = <variant::Antichess as crate::chess::Rules>::Board::of(&root);
        let canon = chess::fen(&root);
        let tables = ["KvK", "KvR", "RvR"].map(str::to_owned);

        let mut search = Dfpn::<variant::Antichess>::for_rules(Color::White, (2, 2), 1).unwrap();
        search.set_most(14);
        search.set_limit(200);
        assert_eq!(search.solve(&root), None);

        let header = save(
            &path,
            &search,
            Meta {
                variant: "antichess",
                root: canon.clone(),
                root_hash: board.hash(),
                root_counter: board.halfmoves(),
                most: Some(14),
                tablebase_pieces: 0,
                tablebase_wdl_sha256: String::new(),
                distance_tables: tables[..2].to_vec(),
                elapsed_ms: 5,
                shorten_requested: true,
                shorten: Some(ShortenState {
                    first: 20,
                    first_ms: 2,
                    first_nodes: 100,
                    best: 16,
                    ms: 5,
                    nodes: 200,
                    passes: 2,
                }),
            },
        )
        .unwrap();
        let (clusters, places) = header.target_geometry(None).unwrap();
        let ok = Compatibility {
            variant: "antichess",
            root: &canon,
            root_hash: board.hash(),
            root_counter: board.halfmoves(),
            attacker: Color::White,
            most: Some(14),
            tablebase_wins: false,
            tablebase_pieces: 0,
            tablebase_wdl_sha256: "",
            distance_tables: &tables[..2],
        };
        // Other versions' are named, whatever their schema.
        for (version, schema, says) in [
            ("0.10.0", 4, "written by provari 0.10.0"),
            (header.version.as_str(), 4, "format version 4"),
        ] {
            let mut other = header.to_json();
            other["version"] = version.into();
            other["provari_checkpoint"] = schema.into();
            let old = dir.join("old.pvrc");
            fs::write(&old, format!("{other}\n")).unwrap();
            let error = peek(&old).unwrap_err();
            assert!(error.contains(says), "{error}");
        }
        // Compatibility mismatches must all be rejected cleanly.
        assert!(header.validate(&ok).is_ok());
        assert!(
            header
                .validate(&Compatibility {
                    variant: "chess",
                    ..ok
                })
                .is_err()
        );
        assert!(
            header
                .validate(&Compatibility {
                    attacker: Color::Black,
                    ..ok
                })
                .is_err()
        );
        assert!(
            header
                .validate(&Compatibility {
                    root: "8/8/8/8/8/8/8/8 w - - 0 1",
                    ..ok
                })
                .is_err()
        );
        assert!(
            header
                .validate(&Compatibility {
                    tablebase_wins: true,
                    ..ok
                })
                .is_err()
        );
        // It goes on with more tables, never with fewer.
        for (given, resumes) in [(&tables[..], true), (&tables[1..], false)] {
            let want = Compatibility {
                distance_tables: given,
                ..ok
            };
            assert_eq!(header.validate(&want).is_ok(), resumes);
        }
        let mut dropped = header.clone();
        dropped.most = None;
        dropped.shorten = None;
        dropped.short_drops = 1;
        assert!(
            dropped
                .validate(&Compatibility {
                    most: Some(10),
                    ..ok
                })
                .is_err()
        );
        // A small (< 160 MB) proofs_full checkpoint rejects resume upfront even
        // without --memory, without misleadingly suggesting more --memory.
        let mut small_full = header.clone();
        small_full.proofs_full = true;
        let err_none = small_full.target_geometry(None).unwrap_err();
        assert!(err_none.contains("below 160 MB"), "{err_none}");
        let err_more = small_full.target_geometry(Some(512)).unwrap_err();
        assert!(err_more.contains("below 160 MB"), "{err_more}");
        // Changing the Syzygy WDL material set under --tablebase-wins must be
        // rejected even when the maximum piece count is unchanged.
        let mut tb_hdr = header.clone();
        tb_hdr.tablebase_wins = true;
        tb_hdr.tablebase_pieces = 3;
        tb_hdr.tablebase_wdl_sha256 = "aaaa".into();
        let tb_ok = Compatibility {
            tablebase_wins: true,
            tablebase_pieces: 3,
            tablebase_wdl_sha256: "aaaa",
            ..ok
        };
        assert!(tb_hdr.validate(&tb_ok).is_ok());
        assert!(
            tb_hdr
                .validate(&Compatibility {
                    tablebase_wdl_sha256: "bbbb",
                    ..tb_ok
                })
                .is_err()
        );
        // Nominal 0 MB table + 1 MB proofs must stay at 1 MB.
        let mut one_mb = header.clone();
        one_mb.table_clusters = LEAST_CLUSTERS;
        one_mb.proofs_places = crate::proofs::Proofs::places_for_bytes(1 << 20);
        assert_eq!(
            super::Header::memory_mb_for(one_mb.table_clusters, one_mb.proofs_places),
            1
        );
        assert_eq!(
            one_mb.target_geometry(Some(1)).unwrap(),
            (one_mb.table_clusters, one_mb.proofs_places)
        );
        assert!(one_mb.target_geometry(Some(0)).is_err());
        // A large (>= 160 MB) proofs_full checkpoint asks for more --memory and
        // grows when given it.
        let mut big_full = header.clone();
        big_full.proofs_places = crate::proofs::CAN_RESIZE_MIN;
        big_full.proofs_full = true;
        assert!(big_full.target_geometry(None).is_err());
        let (_, grown) = big_full.target_geometry(Some(512)).unwrap();
        assert!(grown > big_full.proofs_places);
        // Flipping a byte in the body or trailer must fail load.
        let orig = fs::read(&path).unwrap();
        for flip in [orig.len() - 1, orig.len() - 40] {
            let mut bad = orig.clone();
            bad[flip] ^= 0x01;
            let bad_path = dir.join(format!("bad-{flip}.pvrc"));
            fs::write(&bad_path, bad).unwrap();
            let mut dst =
                Dfpn::<variant::Antichess>::for_rules_exact(Color::White, clusters, places, 1)
                    .unwrap();
            assert!(load(&bad_path, &mut dst, &ok).is_err(), "flip={flip}");
        }
        // Truncating must fail load.
        let trunc_path = dir.join("trunc.pvrc");
        fs::write(&trunc_path, &orig[..orig.len() / 2]).unwrap();
        let mut dst =
            Dfpn::<variant::Antichess>::for_rules_exact(Color::White, clusters, places, 1).unwrap();
        assert!(load(&trunc_path, &mut dst, &ok).is_err());

        // Valid load succeeds and proves within 14 moves.
        let mut dst =
            Dfpn::<variant::Antichess>::for_rules_exact(Color::White, clusters, places, 1).unwrap();
        let loaded = load(&path, &mut dst, &ok).unwrap();
        assert_eq!(loaded, header);
        dst.set_most(14);
        let need = dst.solve(&root).unwrap();
        assert!(need <= 14);
        let written = crate::chess::format::from_search(&dst, &root, need, None).unwrap();
        let checked = crate::chess::check::check_proof("anti", &written.bytes, None);
        assert_eq!(checked["valid"], true, "{checked}");
        fs::remove_dir_all(dir).unwrap();
    }
}
