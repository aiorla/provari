//! Antichess Syzygy WDL (and optional DTZ) tablebases (`.gtbw`/`.stbw` and
//! `.gtbz`/`.stbz`), backed by the shared [`crate::tablebase::Syzygy`] engine.

use std::path::Path;
#[cfg(any(unix, windows))]
use std::{io, path::PathBuf};

use shakmaty::variant::Antichess;
use shakmaty::{Bitboard, Board, Color, Role};

use crate::chess::format::Decided;
use crate::chess::position::{Anti, Position, side};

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

    /// The same, on provari's own board, at a 50-move counter of 0.
    pub fn proof_verdict_pos(&self, pos: &Position<Anti>) -> Option<Decided> {
        let told = pos.pieces() <= self.proof_pieces && !may_reach_locked_position(pos);
        told.then(|| self.decides(pos)).flatten()
    }
}

/// Default minimum attacker moves left at which Syzygy tables are probed on
/// expansion (`0` probes every covered position).
pub const DEFAULT_FROM: u32 = 0;

/// Whether a position may come to the material that Lichess draws and Syzygy
/// plays on (`rules::insufficient_material`): a bishop and a pawn each, the
/// pawns face to face, where a side may still win by walling its bishop in
/// behind its pawn. As a pawn leaves its file only by capturing, which leaves
/// too few pieces for that, four pieces have to be two a side, all bishops and
/// pawns, with a white pawn below a black one on its file. With more, each side
/// needs two and a pawn. Bishops alone can never capture or run out of moves,
/// so Syzygy draws them too.
pub fn may_reach_locked(board: &Board) -> bool {
    may_reach_locked_bits(
        board.occupied(),
        board.bishops(),
        board.pawns(),
        board.white(),
        board.black(),
    )
}

pub(crate) fn may_reach_locked_position(pos: &Position<Anti>) -> bool {
    may_reach_locked_bits(
        pos.occupied,
        pos.roles[Role::Bishop as usize],
        pos.roles[Role::Pawn as usize],
        pos.colors[side(Color::White)],
        pos.colors[side(Color::Black)],
    )
}

fn may_reach_locked_bits(
    occupied: Bitboard,
    bishops: Bitboard,
    pawns: Bitboard,
    white: Bitboard,
    black: Bitboard,
) -> bool {
    let (above, below) = (pawns & black, pawns & white);
    if white.count() < 2 || black.count() < 2 || above.is_empty() || below.is_empty() {
        return false;
    }
    occupied.count() > 4
        || occupied == bishops | pawns
            && below.into_iter().any(|pawn| {
                let faces = |other: shakmaty::Square| {
                    other.file() == pawn.file() && other.rank() > pawn.rank()
                };
                above.into_iter().any(faces)
            })
}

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

    use shakmaty::{Position as _, variant::Antichess};

    use super::{
        Syzygy, dir_has_files, dir_has_wdl, may_reach_locked, may_reach_locked_position, open,
    };
    use crate::antichess::rules::parse_fen;
    use crate::chess::position::Position;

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
        let distances = temp_dir("distances");
        touch(&giveaway, "KRPvKP.gtbw");
        touch(&giveaway, "KRPvKP.gtbz");
        touch(&pawnless, "BBBvBB.stbw");
        touch(&pawnless, "BBBvBB.stbz");
        touch(&dtz_only, "KRPvKP.gtbz");
        touch(&distances, "BBBvK.antichess.dtw.vbt");

        assert!(dir_has_wdl(&giveaway).unwrap());
        assert!(dir_has_wdl(&pawnless).unwrap());
        assert!(!dir_has_wdl(&dtz_only).unwrap());
        assert!(dir_has_files(&dtz_only).unwrap());
        assert!(!dir_has_files(&distances).unwrap());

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

        for dir in [giveaway, pawnless, dtz_only, distances] {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    /// Of four pieces, only a bishop and a pawn a side, or what may become them
    /// by promoting, with a white pawn below a black one on its file. Of more,
    /// all where both sides have two pieces and a pawn.
    #[test]
    fn tells_what_may_reach_locked_pawns() {
        for (fen, may_lock) in [
            ("8/7b/8/8/5p2/5P2/8/B7 w - - 0 1", true),
            ("8/7b/5p2/8/8/5P2/8/B7 w - - 0 1", true),
            ("8/8/8/8/5p2/5P2/7p/B7 w - - 0 1", true),
            ("8/7p/8/8/5p2/5P2/1P6/8 w - - 0 1", true),
            // On other files, or past each other.
            ("8/7b/8/8/4p3/5P2/8/B7 w - - 0 1", false),
            ("8/7b/8/5P2/5p2/8/8/B7 w - - 0 1", false),
            // Another piece, a side without a pawn or with three pieces, and
            // three pieces in all.
            ("8/7b/8/8/5p2/5P2/8/N7 w - - 0 1", false),
            ("8/7b/8/8/8/5P2/1P6/B7 w - - 0 1", false),
            ("8/8/8/8/5p2/7p/8/BB6 w - - 0 1", false),
            ("8/7b/8/8/5p2/5P2/8/8 w - - 0 1", false),
            // Five pieces.
            ("8/7b/8/8/8/3b4/8/B2B1R2 w - - 0 1", false),
            ("8/7b/8/8/5P2/5P2/8/B6b w - - 0 1", false),
            ("8/7p/8/8/5P2/5P2/8/B6B w - - 0 1", false),
            ("8/7b/8/8/5p2/5P2/8/B6N w - - 0 1", true),
            ("8/7p/8/8/5p2/5P2/1P6/8 w - - 0 1", true),
        ] {
            let pos = parse_fen(fen).unwrap();
            assert_eq!(may_reach_locked(pos.board()), may_lock, "{fen}");
            let own = Position::of(&pos);
            assert_eq!(may_reach_locked_position(&own), may_lock, "{fen}");
        }
    }
}
