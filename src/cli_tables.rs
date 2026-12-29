//! The tables that a command finds in the folders of `--tablebases`, or of UCI's
//! `SyzygyPath`: Syzygy's, and those of distances to a win (`distances`) in the
//! games that have them, Atomic and Antichess. They are told apart by their
//! files, in one folder or several.

use std::path::{Path, PathBuf};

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
        for dir in folders(spec) {
            let failed = |e| format!("{}: {e}", dir.display());
            let has_distances = distances::dir_has_files::<K>(&dir).map_err(failed)?;
            let has_syzygy = tablebase::dir_has_files::<K::Shakmaty>(&dir).map_err(failed)?;
            if !has_distances && !has_syzygy {
                let game = K::Shakmaty::NAME;
                return Err(format!("{} holds no {game} tablebases", dir.display()));
            }
            if has_distances {
                distances.push(dir.clone());
            }
            if has_syzygy {
                syzygy.push(dir);
            }
        }
        if distances.is_empty() && syzygy.is_empty() {
            return Err(format!("{}: no tablebase directories", spec.display()));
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

    /// The endings whose tables of distances there are.
    pub fn names(&self) -> Vec<String> {
        let names = self.distances.map(Tablebases::names);
        names.into_iter().flatten().cloned().collect()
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
    matching::<K::Shakmaty>(spec, |dir| {
        distances::dir_has_files::<K>(dir).unwrap_or(false)
    })
}
