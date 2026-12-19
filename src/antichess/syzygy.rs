//! Antichess Syzygy WDL (and optional DTZ) tablebases (`.gtbw`/`.stbw` and
//! `.gtbz`/`.stbz`), backed by the shared [`crate::tablebase::Syzygy`] engine.

use std::path::Path;
#[cfg(any(unix, windows))]
use std::{io, path::PathBuf};

use shakmaty::variant::Antichess;

/// Antichess Syzygy tablebases, shared across every worker and search thread.
pub type Syzygy = crate::tablebase::Syzygy<Antichess>;

impl Syzygy {
    /// Only a complete prefix of the WDL tables can end new proof lines.
    /// Reading an existing proof still follows the limit in its header.
    pub fn proof_verdict(&self, pos: &Antichess) -> Option<bool> {
        use shakmaty::Position;
        if pos.board().occupied().count() > self.proof_pieces as usize {
            return None;
        }
        crate::lines::Verdicts::verdict(self, pos)
    }

    pub fn proof_verdict_pos(
        &self,
        pos: &crate::chess::position::Position<crate::chess::position::Anti>,
    ) -> Option<bool> {
        if pos.pieces() > self.proof_pieces || pos.halfmoves() != 0 {
            return None;
        }
        let anti = pos.to_antichess()?;
        self.proof_verdict(&anti)
    }
}

/// Default minimum attacker moves left at which Syzygy tables are probed on
/// expansion (`0` probes every covered position).
pub const DEFAULT_FROM: u32 = 0;

/// Whether `path` ends in an Antichess Syzygy WDL extension (`.gtbw` or
/// `.stbw`).
pub fn is_wdl_file(path: &Path) -> bool {
    crate::tablebase::is_wdl_file::<Antichess>(path)
}

/// Whether `path` ends in an Antichess Syzygy WDL or DTZ extension.
pub fn is_syzygy_file(path: &Path) -> bool {
    crate::tablebase::is_syzygy_file::<Antichess>(path)
}

/// Whether `dir` holds at least one Antichess Syzygy WDL file.
#[cfg(any(unix, windows))]
pub fn dir_has_wdl(dir: &Path) -> io::Result<bool> {
    crate::tablebase::dir_has_wdl::<Antichess>(dir)
}

/// Whether `dir` holds at least one Antichess Syzygy WDL or DTZ file.
#[cfg(any(unix, windows))]
pub fn dir_has_files(dir: &Path) -> io::Result<bool> {
    crate::tablebase::dir_has_files::<Antichess>(dir)
}

/// Opens Antichess Syzygy WDL (and optional DTZ) tables from `directories`.
#[cfg(any(unix, windows))]
pub fn open(directories: &[PathBuf]) -> Result<Syzygy, String> {
    Syzygy::open_dirs(directories)
}

#[cfg(all(test, any(unix, windows)))]
mod tests {
    use std::path::{Path, PathBuf};

    use shakmaty::variant::Antichess;

    use super::{Syzygy, dir_has_files, dir_has_wdl, open};

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("provari-acsyz-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn touch(dir: &Path, name: &str) {
        std::fs::write(dir.join(name), [0u8; 16]).unwrap();
    }

    #[test]
    fn opens_wdl_and_dtz_across_directories_and_rejects_dtz_only() {
        let giveaway = temp_dir("giveaway");
        let pawnless = temp_dir("pawnless");
        let dtz_only = temp_dir("dtz-only");
        let tolius = temp_dir("tolius");
        touch(&giveaway, "KRPvKP.gtbw");
        touch(&giveaway, "KRPvKP.gtbz");
        touch(&pawnless, "BBBvBB.stbw");
        touch(&pawnless, "BBBvBB.stbz");
        touch(&dtz_only, "KRPvKP.gtbz");
        touch(&tolius, "BBBvK.an0");

        assert!(dir_has_wdl(&giveaway).unwrap());
        assert!(dir_has_wdl(&pawnless).unwrap());
        assert!(!dir_has_wdl(&dtz_only).unwrap());
        assert!(dir_has_files(&dtz_only).unwrap());
        assert!(!dir_has_files(&tolius).unwrap());

        let syz: Syzygy = open(&[giveaway.clone(), pawnless.clone()]).unwrap();
        assert_eq!(syz.count, 2);
        assert_eq!(syz.dtz_count, 2);
        assert_eq!(syz.max_pieces(), 5);
        assert_eq!(syz.max_dtz_pieces(), 5);
        assert!(syz.has_piece_count(5));
        assert!(!syz.has_piece_count(6));
        assert!(!syz.has_piece_count(4));

        let pos_krp: Antichess =
            crate::chess::parse_fen("8/1p6/8/2k5/8/2P5/4R3/4K3 w - - 0 1").unwrap();
        let pos_swapped: Antichess =
            crate::chess::parse_fen("4k3/4r3/2p5/8/2K5/8/1P6/8 w - - 0 1").unwrap();
        let pos_bbb: Antichess =
            crate::chess::parse_fen("2b1b3/8/8/8/8/8/8/B1B1B3 w - - 0 1").unwrap();
        let pos_missing: Antichess =
            crate::chess::parse_fen("8/1p6/8/2k5/8/2P5/4Q3/4K3 w - - 0 1").unwrap();
        assert!(syz.has_material(&crate::chess::position::Position::of(&pos_krp)));
        assert!(syz.has_material(&crate::chess::position::Position::of(&pos_swapped)));
        assert!(syz.has_material(&crate::chess::position::Position::of(&pos_bbb)));
        assert!(!syz.has_material(&crate::chess::position::Position::of(&pos_missing)));

        let err = open(std::slice::from_ref(&dtz_only)).unwrap_err();
        assert!(err.contains("no Antichess Syzygy WDL tables"), "{err}");

        for dir in [giveaway, pawnless, dtz_only, tolius] {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}
