//! The tables that a command finds in the folders of `--tablebases`, or of UCI's
//! `SyzygyPath`: Syzygy's, and those of distances to a win (`distances`) in the
//! games that have them, Atomic and Antichess. They are told apart by their
//! files, in one folder or several.

use std::path::{Path, PathBuf};

use provari::distances::varibases::Kind;
use provari::distances::{self, Tablebases, Tabled};
use provari::tablebase::{self, Syzygy, Variant};

/// A game's tables. The command owns Syzygy's, so that UCI can release their
/// caches when the path or the game changes.
pub struct Opened<K: Tabled<Shakmaty: Variant>> {
    pub distances: Option<Tablebases<K>>,
    pub syzygy: Option<Syzygy<K::Shakmaty>>,
}

impl<K: Tabled<Shakmaty: Variant>> Default for Opened<K> {
    fn default() -> Self {
        Opened {
            distances: None,
            syzygy: None,
        }
    }
}

impl<K: Tabled<Shakmaty: Variant>> Opened<K> {
    /// Opens the tables in a list of folders, separated as `PATH` separates
    /// them, each of which has to hold some.
    pub fn open(spec: Option<&Path>) -> Result<Opened<K>, String> {
        let Some(spec) = spec else {
            return Ok(Opened::default());
        };
        let (mut distances, mut syzygy) = (Vec::new(), Vec::new());
        let mut tells = false;
        for dir in folders(spec) {
            let failed = |e| format!("{}: {e}", dir.display());
            let kinds = distances::kinds::<K>(&dir).map_err(failed)?;
            let has_syzygy = tablebase::dir_has_files::<K::Shakmaty>(&dir).map_err(failed)?;
            if kinds.is_empty() && !has_syzygy {
                let game = K::Shakmaty::NAME;
                return Err(format!("{} holds no {game} tablebases", dir.display()));
            }
            tells |= kinds.contains(&Kind::Dtw);
            if !kinds.is_empty() {
                distances.push(dir.clone());
            }
            if has_syzygy {
                syzygy.push(dir);
            }
        }
        if distances.is_empty() && syzygy.is_empty() {
            return Err(format!("{}: no tablebase directories", spec.display()));
        }
        // The other kinds are of no use by themselves, but Syzygy's tables beside them are.
        if !tells && distances.iter().all(|dir| syzygy.contains(dir)) {
            distances.clear();
        }
        let some = |dirs: Vec<PathBuf>| (!dirs.is_empty()).then_some(dirs);
        Ok(Opened {
            distances: some(distances)
                .map(|dirs| Tablebases::open(&dirs))
                .transpose()?,
            syzygy: some(syzygy)
                .map(|dirs| Syzygy::open_dirs(&dirs))
                .transpose()?,
        })
    }

    /// What there is, for UCI to tell: Syzygy's tables, then the others.
    pub fn told(&self) -> impl Iterator<Item = String> {
        let game = K::Shakmaty::NAME.to_ascii_lowercase();
        let syzygy = self.syzygy.as_ref().map(Syzygy::max_pieces);
        let syzygy = syzygy.map(|pieces| format!("{game} up to {pieces} pieces"));
        let distances = self.distances.map(|tables| tables.names().len());
        let distances =
            distances.map(|count| format!("{count} {game} tables of distances to a win"));
        syzygy.into_iter().chain(distances)
    }

    /// The endings whose tables of distances there are, and those that have tables of
    /// `dtw50` and what this needs too.
    pub fn names(&self) -> Vec<String> {
        let Some(tables) = self.distances else {
            return Vec::new();
        };
        let by_rule = tables.names_by_rule().map(|name| format!("{name}.dtw50"));
        tables.names().iter().cloned().chain(by_rule).collect()
    }
}

/// The folders of a list, separated as `PATH` separates them.
fn folders(spec: &Path) -> impl Iterator<Item = PathBuf> {
    std::env::split_paths(spec).filter(|dir| !dir.as_os_str().is_empty())
}

/// Those of a list's folders that hold a game's tables: Syzygy's, or others that
/// `other` finds.
fn matching<S: Variant>(spec: &Path, other: impl Fn(&Path) -> bool) -> Option<PathBuf> {
    let ours = |dir: &PathBuf| tablebase::dir_has_files::<S>(dir).unwrap_or(false) || other(dir);
    let kept: Vec<PathBuf> = folders(spec).filter(ours).collect();
    let list = (!kept.is_empty()).then(|| std::env::join_paths(kept).ok());
    list.flatten().map(PathBuf::from)
}

/// Those of a list's folders that hold Syzygy's tables of a game.
pub fn with_syzygy<S: Variant>(spec: &Path) -> Option<PathBuf> {
    matching::<S>(spec, |_| false)
}

/// Those of a list's folders that hold any tables of a game that also has those
/// of distances.
pub fn with_tables<K: Tabled<Shakmaty: Variant>>(spec: &Path) -> Option<PathBuf> {
    let kinds = |dir: &Path| distances::kinds::<K>(dir).unwrap_or_default();
    // The other kinds are of no use by themselves.
    let distances = folders(spec).any(|dir| kinds(&dir).contains(&Kind::Dtw));
    matching::<K::Shakmaty>(spec, |dir| distances && !kinds(dir).is_empty())
}
