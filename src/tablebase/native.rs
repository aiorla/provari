//! Zero-copy native Syzygy WDL and DTZ table reader and encoder supporting
//! standard chess (`.rtbw`/`.rtbz`, up to 7 pieces), Atomic (`.atbw`/`.atbz`,
//! up to 6 pieces), and Antichess (`.gtbw`/`.stbw`/`.gtbz`/`.stbz`, up to 6
//! pieces).
//!
//! Follows the Syzygy tablebase format by Ronald de Man as implemented in
//! Stockfish (`syzygy/tbprobe.cpp`, GPL-3.0-or-later), `varifish`, and
//! `shakmaty-syzygy` (Niklas Fiekas, GPL-3.0-or-later, including the no-king
//! Antichess encodings).
//!
//! Tables are lazily memory-mapped on first access (closing file descriptors
//! immediately and advising `MADV_RANDOM` on Unix) or backed by in-memory byte
//! slices in WebAssembly. Decompression reads directly from the backing slice
//! with zero heap or stack block copies and `const` combinatorial lookup
//! tables.

use std::collections::HashMap;
#[cfg(any(unix, windows))]
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

#[cfg(any(unix, windows))]
use memmap2::Mmap;
use shakmaty::{Bitboard, Color, Piece, Role};
use shakmaty_syzygy::Wdl;

use crate::chess::position::{Kind, Position};

/// Maximum pieces supported by any Syzygy table format.
pub(crate) const MAX_PIECES: usize = 7;

/// Maximum Huffman symbols per subtable (12-bit symbol IDs).
const SYM_COUNT: usize = 4096;

/// Subtable flags.
const FLAG_STM: u8 = 1;
const FLAG_MAPPED: u8 = 2;
const FLAG_WIN_PLIES: u8 = 4;
const FLAG_LOSS_PLIES: u8 = 8;
const FLAG_WIDE: u8 = 16;
const FLAG_SINGLE_VALUE: u8 = 128;

/// Layout flags at byte 4 of every Syzygy table.
const LAYOUT_SPLIT: u8 = 1;
const LAYOUT_HAS_PAWNS: u8 = 2;

/// Variant-specific Syzygy table format parameters.
#[derive(Clone, Copy, Debug)]
pub struct Format {
    pub(crate) wdl_ext: &'static str,
    pub(crate) dtz_ext: &'static str,
    pub(crate) wdl_magic: [u8; 4],
    pub(crate) dtz_magic: [u8; 4],
    pub(crate) pawnless_wdl_ext: Option<&'static str>,
    pub(crate) pawnless_dtz_ext: Option<&'static str>,
    pub(crate) pawnless_wdl_magic: Option<[u8; 4]>,
    pub(crate) pawnless_dtz_magic: Option<[u8; 4]>,
    pub(crate) max_pieces: u32,
    pub(crate) one_king: bool,
    pub(crate) connected_kings: bool,
    pub(crate) captures_compulsory: bool,
}

pub(crate) const CHESS_FORMAT: Format = Format {
    wdl_ext: "rtbw",
    dtz_ext: "rtbz",
    wdl_magic: [0x71, 0xe8, 0x23, 0x5d],
    dtz_magic: [0xd7, 0x66, 0x0c, 0xa5],
    pawnless_wdl_ext: None,
    pawnless_dtz_ext: None,
    pawnless_wdl_magic: None,
    pawnless_dtz_magic: None,
    max_pieces: 7,
    one_king: true,
    connected_kings: false,
    captures_compulsory: false,
};

pub(crate) const ATOMIC_FORMAT: Format = Format {
    wdl_ext: "atbw",
    dtz_ext: "atbz",
    wdl_magic: [0x55, 0x8d, 0xa4, 0x49],
    dtz_magic: [0x91, 0xa9, 0x5e, 0xeb],
    pawnless_wdl_ext: None,
    pawnless_dtz_ext: None,
    pawnless_wdl_magic: None,
    pawnless_dtz_magic: None,
    max_pieces: 6,
    one_king: true,
    connected_kings: true,
    captures_compulsory: false,
};

pub(crate) const ANTICHESS_FORMAT: Format = Format {
    wdl_ext: "gtbw",
    dtz_ext: "gtbz",
    wdl_magic: [0xbc, 0x55, 0xbc, 0x21],
    dtz_magic: [0xd6, 0xf5, 0x1b, 0x50],
    pawnless_wdl_ext: Some("stbw"),
    pawnless_dtz_ext: Some("stbz"),
    pawnless_wdl_magic: Some([0x7b, 0xf6, 0x93, 0x15]),
    pawnless_dtz_magic: Some([0xe4, 0xcf, 0xe7, 0x23]),
    max_pieces: 6,
    one_king: false,
    connected_kings: true,
    captures_compulsory: true,
};

/// Result of a raw DTZ table lookup (without 1-ply side-to-move search).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RawDtz {
    /// Raw DTZ offset bounds `(lower_plies, upper_plies)` above
    /// `dtz_before_zeroing`: `lower_plies <= true_offset <= upper_plies`.
    /// Precise tables have `lower_plies == upper_plies`; rounded tables have
    /// `upper_plies == lower_plies + 1`; Antichess `FLAG_SINGLE_VALUE` DTZ
    /// tables span `lower_plies == 0` up to `upper_plies == 3` (`1..=4` plies).
    Value { lower_plies: u32, upper_plies: u32 },
    /// The one-sided DTZ table stores the opposite side to move.
    ChangeStm,
}

/// Maps squares into the a1-d1-d4 triangle (`0..=9`).
#[rustfmt::skip]
const TRIANGLE: [usize; 64] = [
    6, 0, 1, 2, 2, 1, 0, 6,
    0, 7, 3, 4, 4, 3, 7, 0,
    1, 3, 8, 5, 5, 8, 3, 1,
    2, 4, 5, 9, 9, 5, 4, 2,
    2, 4, 5, 9, 9, 5, 4, 2,
    1, 3, 8, 5, 5, 8, 3, 1,
    0, 7, 3, 4, 4, 3, 7, 0,
    6, 0, 1, 2, 2, 1, 0, 6,
];

/// Inverse of `TRIANGLE`.
const INV_TRIANGLE: [usize; 10] = [1, 2, 3, 10, 11, 19, 0, 9, 18, 27];

/// Maps the b1-h1-h7 triangle to `0..=27`.
#[rustfmt::skip]
const LOWER: [u64; 64] = [
    28,  0,  1,  2,  3,  4,  5,  6,
     0, 29,  7,  8,  9, 10, 11, 12,
     1,  7, 30, 13, 14, 15, 16, 17,
     2,  8, 13, 31, 18, 19, 20, 21,
     3,  9, 14, 18, 32, 22, 23, 24,
     4, 10, 15, 19, 22, 33, 25, 26,
     5, 11, 16, 20, 23, 25, 34, 27,
     6, 12, 17, 21, 24, 26, 27, 35,
];

/// Twist map for identical-piece leading groups (`min_like_man >= 3`).
#[rustfmt::skip]
const MULT_TWIST: [usize; 64] = [
    15, 63, 55, 47, 40, 48, 56, 12,
    62, 11, 39, 31, 24, 32,  8, 57,
    54, 38,  7, 23, 16,  4, 33, 49,
    46, 30, 22,  3,  0, 17, 25, 41,
    45, 29, 21,  2,  1, 18, 26, 42,
    53, 37,  6, 20, 19,  5, 34, 50,
    61, 10, 36, 28, 27, 35,  9, 58,
    14, 60, 52, 44, 43, 51, 59, 13,
];

const Z0: u64 = u64::MAX;

/// Encoding of all 462 configurations of two non-adjacent kings.
#[rustfmt::skip]
const KK_IDX: [[u64; 64]; 10] = [[
     Z0,  Z0,  Z0,   0,   1,   2,   3,   4,
     Z0,  Z0,  Z0,   5,   6,   7,   8,   9,
     10,  11,  12,  13,  14,  15,  16,  17,
     18,  19,  20,  21,  22,  23,  24,  25,
     26,  27,  28,  29,  30,  31,  32,  33,
     34,  35,  36,  37,  38,  39,  40,  41,
     42,  43,  44,  45,  46,  47,  48,  49,
     50,  51,  52,  53,  54,  55,  56,  57,
], [
     58,  Z0,  Z0,  Z0,  59,  60,  61,  62,
     63,  Z0,  Z0,  Z0,  64,  65,  66,  67,
     68,  69,  70,  71,  72,  73,  74,  75,
     76,  77,  78,  79,  80,  81,  82,  83,
     84,  85,  86,  87,  88,  89,  90,  91,
     92,  93,  94,  95,  96,  97,  98,  99,
    100, 101, 102, 103, 104, 105, 106, 107,
    108, 109, 110, 111, 112, 113, 114, 115,
], [
    116, 117,  Z0,  Z0,  Z0, 118, 119, 120,
    121, 122,  Z0,  Z0,  Z0, 123, 124, 125,
    126, 127, 128, 129, 130, 131, 132, 133,
    134, 135, 136, 137, 138, 139, 140, 141,
    142, 143, 144, 145, 146, 147, 148, 149,
    150, 151, 152, 153, 154, 155, 156, 157,
    158, 159, 160, 161, 162, 163, 164, 165,
    166, 167, 168, 169, 170, 171, 172, 173,
], [
    174,  Z0,  Z0,  Z0, 175, 176, 177, 178,
    179,  Z0,  Z0,  Z0, 180, 181, 182, 183,
    184,  Z0,  Z0,  Z0, 185, 186, 187, 188,
    189, 190, 191, 192, 193, 194, 195, 196,
    197, 198, 199, 200, 201, 202, 203, 204,
    205, 206, 207, 208, 209, 210, 211, 212,
    213, 214, 215, 216, 217, 218, 219, 220,
    221, 222, 223, 224, 225, 226, 227, 228,
], [
    229, 230,  Z0,  Z0,  Z0, 231, 232, 233,
    234, 235,  Z0,  Z0,  Z0, 236, 237, 238,
    239, 240,  Z0,  Z0,  Z0, 241, 242, 243,
    244, 245, 246, 247, 248, 249, 250, 251,
    252, 253, 254, 255, 256, 257, 258, 259,
    260, 261, 262, 263, 264, 265, 266, 267,
    268, 269, 270, 271, 272, 273, 274, 275,
    276, 277, 278, 279, 280, 281, 282, 283,
], [
    284, 285, 286, 287, 288, 289, 290, 291,
    292, 293,  Z0,  Z0,  Z0, 294, 295, 296,
    297, 298,  Z0,  Z0,  Z0, 299, 300, 301,
    302, 303,  Z0,  Z0,  Z0, 304, 305, 306,
    307, 308, 309, 310, 311, 312, 313, 314,
    315, 316, 317, 318, 319, 320, 321, 322,
    323, 324, 325, 326, 327, 328, 329, 330,
    331, 332, 333, 334, 335, 336, 337, 338,
], [
     Z0,  Z0, 339, 340, 341, 342, 343, 344,
     Z0,  Z0, 345, 346, 347, 348, 349, 350,
     Z0,  Z0, 441, 351, 352, 353, 354, 355,
     Z0,  Z0,  Z0, 442, 356, 357, 358, 359,
     Z0,  Z0,  Z0,  Z0, 443, 360, 361, 362,
     Z0,  Z0,  Z0,  Z0,  Z0, 444, 363, 364,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 445, 365,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 446,
], [
     Z0,  Z0,  Z0, 366, 367, 368, 369, 370,
     Z0,  Z0,  Z0, 371, 372, 373, 374, 375,
     Z0,  Z0,  Z0, 376, 377, 378, 379, 380,
     Z0,  Z0,  Z0, 447, 381, 382, 383, 384,
     Z0,  Z0,  Z0,  Z0, 448, 385, 386, 387,
     Z0,  Z0,  Z0,  Z0,  Z0, 449, 388, 389,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 450, 390,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 451,
], [
    452, 391, 392, 393, 394, 395, 396, 397,
     Z0,  Z0,  Z0,  Z0, 398, 399, 400, 401,
     Z0,  Z0,  Z0,  Z0, 402, 403, 404, 405,
     Z0,  Z0,  Z0,  Z0, 406, 407, 408, 409,
     Z0,  Z0,  Z0,  Z0, 453, 410, 411, 412,
     Z0,  Z0,  Z0,  Z0,  Z0, 454, 413, 414,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 455, 415,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 456,
], [
    457, 416, 417, 418, 419, 420, 421, 422,
     Z0, 458, 423, 424, 425, 426, 427, 428,
     Z0,  Z0,  Z0,  Z0,  Z0, 429, 430, 431,
     Z0,  Z0,  Z0,  Z0,  Z0, 432, 433, 434,
     Z0,  Z0,  Z0,  Z0,  Z0, 435, 436, 437,
     Z0,  Z0,  Z0,  Z0,  Z0, 459, 438, 439,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 460, 440,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 461,
]];

/// Encoding of a pair of identical pieces (`min_like_man == 2`, Antichess).
#[rustfmt::skip]
const PP_IDX: [[u64; 64]; 10] = [[
      0,  Z0,   1,   2,   3,   4,   5,   6,
      7,   8,   9,  10,  11,  12,  13,  14,
     15,  16,  17,  18,  19,  20,  21,  22,
     23,  24,  25,  26,  27,  28,  29,  30,
     31,  32,  33,  34,  35,  36,  37,  38,
     39,  40,  41,  42,  43,  44,  45,  46,
     Z0,  47,  48,  49,  50,  51,  52,  53,
     54,  55,  56,  57,  58,  59,  60,  61,
], [
     62,  Z0,  Z0,  63,  64,  65,  Z0,  66,
     Z0,  67,  68,  69,  70,  71,  72,  Z0,
     73,  74,  75,  76,  77,  78,  79,  80,
     81,  82,  83,  84,  85,  86,  87,  88,
     89,  90,  91,  92,  93,  94,  95,  96,
     Z0,  97,  98,  99, 100, 101, 102, 103,
     Z0, 104, 105, 106, 107, 108, 109,  Z0,
    110,  Z0, 111, 112, 113, 114,  Z0, 115,
], [
    116,  Z0,  Z0,  Z0, 117,  Z0,  Z0, 118,
     Z0, 119, 120, 121, 122, 123, 124,  Z0,
     Z0, 125, 126, 127, 128, 129, 130,  Z0,
    131, 132, 133, 134, 135, 136, 137, 138,
     Z0, 139, 140, 141, 142, 143, 144, 145,
     Z0, 146, 147, 148, 149, 150, 151,  Z0,
     Z0, 152, 153, 154, 155, 156, 157,  Z0,
    158,  Z0,  Z0, 159, 160,  Z0,  Z0, 161,
], [
    162,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 163,
     Z0, 164,  Z0, 165, 166, 167, 168,  Z0,
     Z0, 169, 170, 171, 172, 173, 174,  Z0,
     Z0, 175, 176, 177, 178, 179, 180,  Z0,
     Z0, 181, 182, 183, 184, 185, 186,  Z0,
     Z0,  Z0, 187, 188, 189, 190, 191,  Z0,
     Z0, 192, 193, 194, 195, 196, 197,  Z0,
    198,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 199,
], [
    200,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 201,
     Z0, 202,  Z0,  Z0, 203,  Z0, 204,  Z0,
     Z0,  Z0, 205, 206, 207, 208,  Z0,  Z0,
     Z0, 209, 210, 211, 212, 213, 214,  Z0,
     Z0,  Z0, 215, 216, 217, 218, 219,  Z0,
     Z0,  Z0, 220, 221, 222, 223,  Z0,  Z0,
     Z0, 224,  Z0, 225, 226,  Z0, 227,  Z0,
    228,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 229,
], [
    230,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 231,
     Z0, 232,  Z0,  Z0,  Z0,  Z0, 233,  Z0,
     Z0,  Z0, 234,  Z0, 235, 236,  Z0,  Z0,
     Z0,  Z0, 237, 238, 239, 240,  Z0,  Z0,
     Z0,  Z0,  Z0, 241, 242, 243,  Z0,  Z0,
     Z0,  Z0, 244, 245, 246, 247,  Z0,  Z0,
     Z0, 248,  Z0,  Z0,  Z0,  Z0, 249,  Z0,
    250,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 251,
], [
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 259,
     Z0, 252,  Z0,  Z0,  Z0,  Z0, 260,  Z0,
     Z0,  Z0, 253,  Z0,  Z0, 261,  Z0,  Z0,
     Z0,  Z0,  Z0, 254, 262,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0, 255,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0, 256,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 257,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 258,
], [
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 268,  Z0,
     Z0,  Z0, 263,  Z0,  Z0, 269,  Z0,  Z0,
     Z0,  Z0,  Z0, 264, 270,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0, 265,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0, 266,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 267,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
], [
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0, 274,  Z0,  Z0,
     Z0,  Z0,  Z0, 271, 275,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0, 272,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0, 273,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
], [
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0, 277,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0, 276,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
]];

/// The a7-a5-c5 triangle mask used in `PP_IDX` tie-breaking.
const TEST45: u64 = 0x1_0307_0000_0000;

struct Maps {
    /// `binomial[k][n]` = C(n, k) for `k <= 6`, `n < 64`.
    binomial: [[u64; 64]; 7],
    map_pawns: [usize; 64],
    lead_pawn_idx: [[u64; 64]; 7],
    lead_pawns_size: [[u64; 4]; 7],
    mult_idx: [[u64; 10]; 6],
    mult_factor: [u64; 6],
}

static MAPS: Maps = Maps::new();

impl Maps {
    const fn new() -> Maps {
        let mut binomial = [[0u64; 64]; 7];
        binomial[0][0] = 1;
        let mut n = 1;
        while n < 64 {
            let mut k = 0;
            while k < 7 && k <= n {
                binomial[k][n] = (if k > 0 { binomial[k - 1][n - 1] } else { 0 })
                    + (if k < n { binomial[k][n - 1] } else { 0 });
                k += 1;
            }
            n += 1;
        }

        let mut map_pawns = [0usize; 64];
        let mut lead_pawn_idx = [[0u64; 64]; 7];
        let mut lead_pawns_size = [[0u64; 4]; 7];
        let mut available = 48usize;
        let mut lead_cnt = 1;
        while lead_cnt < 7 {
            let mut file = 0;
            while file < 4 {
                let mut idx = 0u64;
                let mut rank = 1;
                while rank < 7 {
                    let sq = file + 8 * rank;
                    if lead_cnt == 1 {
                        available -= 1;
                        map_pawns[sq] = available;
                        available -= 1;
                        map_pawns[sq ^ 7] = available;
                    }
                    lead_pawn_idx[lead_cnt][sq] = idx;
                    idx += binomial[lead_cnt - 1][map_pawns[sq]];
                    rank += 1;
                }
                lead_pawns_size[lead_cnt][file] = idx;
                file += 1;
            }
            lead_cnt += 1;
        }

        let mut mult_idx = [[0u64; 10]; 6];
        let mut mult_factor = [0u64; 6];
        let mut i = 0;
        while i < 6 {
            let mut s = 0u64;
            let mut j = 0;
            while j < 10 {
                mult_idx[i][j] = s;
                s += if i == 0 {
                    1
                } else {
                    binomial[i][MULT_TWIST[INV_TRIANGLE[j]]]
                };
                j += 1;
            }
            mult_factor[i] = s;
            i += 1;
        }

        Maps {
            binomial,
            map_pawns,
            lead_pawn_idx,
            lead_pawns_size,
            mult_idx,
            mult_factor,
        }
    }
}

/// Backing storage for a table file: read-only memory map on native targets
/// (with FD closed immediately), or an `Arc<[u8]>` slice in memory / Wasm.
enum Mapping {
    #[cfg(any(unix, windows))]
    Mmap(Mmap),
    Memory(Arc<[u8]>),
}

impl Mapping {
    #[inline(always)]
    fn bytes(&self) -> &[u8] {
        match self {
            #[cfg(any(unix, windows))]
            Mapping::Mmap(m) => m,
            Mapping::Memory(b) => b,
        }
    }
}

/// Source used to open a table lazily on first probe.
enum TableSource {
    #[cfg(any(unix, windows))]
    File(PathBuf),
    Memory(Arc<[u8]>),
}

impl TableSource {
    fn label(&self) -> String {
        match self {
            #[cfg(any(unix, windows))]
            TableSource::File(path) => path.display().to_string(),
            TableSource::Memory(_) => "in-memory table".to_owned(),
        }
    }

    fn open(&self) -> Option<Mapping> {
        match self {
            #[cfg(any(unix, windows))]
            TableSource::File(path) => {
                let file = File::open(path).ok()?;
                // SAFETY: Syzygy tablebase files are immutable read-only datasets.
                let mmap = unsafe { Mmap::map(&file).ok()? };
                drop(file);
                #[cfg(unix)]
                let _ = mmap.advise(memmap2::Advice::Random);
                Some(Mapping::Mmap(mmap))
            }
            TableSource::Memory(bytes) => Some(Mapping::Memory(bytes.clone())),
        }
    }
}

#[inline(always)]
fn u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

#[inline(always)]
fn u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline(always)]
fn u32_be(bytes: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline(always)]
fn u64_be(bytes: &[u8], off: usize) -> u64 {
    u64::from_be_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

#[inline(always)]
fn fits(off: usize, count: usize, elem: usize, end: usize) -> bool {
    count
        .checked_mul(elem)
        .and_then(|n| off.checked_add(n))
        .is_some_and(|stop| stop <= end)
}

#[inline(always)]
fn offdiag(sq: usize) -> bool {
    (sq & 7) != (sq >> 3)
}

#[inline(always)]
fn flip_diag(sq: usize) -> usize {
    ((sq >> 3) | (sq << 3)) & 63
}

fn nibble_to_piece(nibble: u8) -> Option<Piece> {
    let color = Color::from_white((nibble & 8) == 0);
    let role = match nibble & 7 {
        1 => Role::Pawn,
        2 => Role::Knight,
        3 => Role::Bishop,
        4 => Role::Rook,
        5 => Role::Queen,
        6 => Role::King,
        _ => return None,
    };
    Some(Piece { color, role })
}

#[inline(always)]
fn side_keys_of(pieces: &[Piece]) -> (u32, u32) {
    let mut white = 0u32;
    let mut black = 0u32;
    for &p in pieces {
        let shift = (p.role as u32 - 1) * 4;
        if p.color.is_white() {
            white += 1 << shift;
        } else {
            black += 1 << shift;
        }
    }
    (white, black)
}

#[inline(always)]
pub(crate) fn canonical_key(white: u32, black: u32) -> u64 {
    let (hi, lo) = if white >= black {
        (white, black)
    } else {
        (black, white)
    };
    (u64::from(hi) << 24) | u64::from(lo)
}

#[inline(always)]
fn side_unique_roles(key: u32) -> usize {
    let mut count = 0;
    for shift in (0..24).step_by(4) {
        if ((key >> shift) & 0xF) == 1 {
            count += 1;
        }
    }
    count
}

#[inline(always)]
fn min_like_man(white: u32, black: u32) -> usize {
    let mut min_c = usize::MAX;
    for key in [white, black] {
        for shift in (0..24).step_by(4) {
            let c = ((key >> shift) & 0xF) as usize;
            if c >= 2 && c < min_c {
                min_c = c;
            }
        }
    }
    if min_c == usize::MAX { 0 } else { min_c }
}

/// Piece grouping and index multipliers for one subtable.
#[derive(Clone)]
struct GroupData {
    pieces: [Piece; MAX_PIECES],
    piece_count: usize,
    lens: [usize; MAX_PIECES],
    group_count: usize,
    factors: [u64; MAX_PIECES + 1],
}

impl Default for GroupData {
    fn default() -> Self {
        GroupData {
            pieces: [Piece {
                color: Color::White,
                role: Role::Pawn,
            }; MAX_PIECES],
            piece_count: 0,
            lens: [0; MAX_PIECES],
            group_count: 0,
            factors: [0; MAX_PIECES + 1],
        }
    }
}

impl GroupData {
    fn new(
        pieces: &[Piece],
        order: [usize; 2],
        file: usize,
        white_key: u32,
        black_key: u32,
        connected_kings: bool,
    ) -> Option<GroupData> {
        let count = pieces.len();
        if !(2..=MAX_PIECES).contains(&count) {
            return None;
        }
        let has_pawns = ((white_key | black_key) & 0xF) != 0;
        let pp = (white_key & 0xF) != 0 && (black_key & 0xF) != 0;
        let unique = side_unique_roles(white_key) + side_unique_roles(black_key);
        let min_like = min_like_man(white_key, black_key);

        let first_len = if has_pawns {
            0
        } else if unique >= 3 {
            3
        } else if unique == 2 {
            2
        } else {
            min_like
        };
        if first_len > count {
            return None;
        }

        let mut lens = [0usize; MAX_PIECES];
        let mut group_count = 0;
        if first_len > 0 {
            lens[0] = first_len;
            group_count = 1;
        }
        let mut i = first_len;
        while i < count {
            let mut j = i + 1;
            while j < count && pieces[j] == pieces[i] {
                j += 1;
            }
            if group_count >= MAX_PIECES {
                return None;
            }
            lens[group_count] = j - i;
            group_count += 1;
            i = j;
        }
        if group_count == 0
            || lens[..group_count]
                .iter()
                .any(|&l| l >= MAPS.binomial.len())
        {
            return None;
        }

        let mut factors = [0u64; MAX_PIECES + 1];
        let mut free_squares = 64usize.checked_sub(lens[0] + if pp { lens[1] } else { 0 })?;
        let mut next = if pp { 2 } else { 1 };
        let mut idx = 1u64;
        let mut k = 0usize;

        while next < group_count || k == order[0] || k == order[1] {
            if k == order[0] {
                factors[0] = idx;
                let mult = if has_pawns {
                    *MAPS.lead_pawns_size.get(lens[0])?.get(file)?
                } else if unique >= 3 {
                    31_332
                } else if unique == 2 {
                    if connected_kings { 518 } else { 462 }
                } else if min_like == 2 {
                    278
                } else {
                    *MAPS.mult_factor.get(min_like.checked_sub(1)?)?
                };
                idx = idx.checked_mul(mult)?;
            } else if k == order[1] {
                if !pp {
                    return None;
                }
                factors[1] = idx;
                let avail = 48usize.checked_sub(lens[0])?;
                idx = idx.checked_mul(MAPS.binomial[lens[1]][avail])?;
            } else {
                if next >= group_count {
                    return None;
                }
                factors[next] = idx;
                idx = idx.checked_mul(MAPS.binomial[lens[next]][free_squares])?;
                free_squares = free_squares.checked_sub(lens[next])?;
                next += 1;
            }
            k += 1;
        }
        factors[group_count] = idx;

        let mut arr = [Piece {
            color: Color::White,
            role: Role::Pawn,
        }; MAX_PIECES];
        arr[..count].copy_from_slice(pieces);

        Some(GroupData {
            pieces: arr,
            piece_count: count,
            lens,
            group_count,
            factors,
        })
    }
}

/// Decompression metadata for one `(file, side)` subtable.
#[derive(Default)]
struct PairsData {
    flags: u8,
    groups: GroupData,
    block_size: usize,
    span: u64,
    blocks_num: u32,
    block_length_size: u32,
    min_sym_len: u8,
    lowest_sym: Vec<u16>,
    base: Vec<u64>,
    btree: Vec<[u16; 2]>,
    symlen: Vec<u8>,
    sparse_index: usize,
    sparse_index_size: usize,
    block_lengths: usize,
    data: usize,
    dtz_map_by_wdl: [u16; 4],
}

impl PairsData {
    #[inline(always)]
    fn left(&self, sym: usize) -> usize {
        usize::from(self.btree[sym][0])
    }

    #[inline(always)]
    fn right(&self, sym: usize) -> usize {
        usize::from(self.btree[sym][1])
    }

    #[inline(always)]
    fn sym_len(&self, sym: usize) -> i32 {
        i32::from(self.symlen[sym])
    }
}

const WHITE_COL: u8 = 0;
const GREY_COL: u8 = 1;
const BLACK_COL: u8 = 2;

fn set_symlen(
    btree: &[[u16; 2]],
    symlen: &mut [u8],
    colour: &mut [u8],
    sym: usize,
    cyclic: &mut bool,
) -> u8 {
    colour[sym] = GREY_COL;
    let sr = usize::from(btree[sym][1]);
    if sr == 0xFFF {
        colour[sym] = BLACK_COL;
        return 0;
    }
    let sl = usize::from(btree[sym][0]);
    if sl >= btree.len() || sr >= btree.len() || colour[sl] == GREY_COL || colour[sr] == GREY_COL {
        *cyclic = true;
        colour[sym] = BLACK_COL;
        return 0;
    }
    for child in [sl, sr] {
        if colour[child] == WHITE_COL {
            symlen[child] = set_symlen(btree, symlen, colour, child, cyclic);
        }
    }
    colour[sym] = BLACK_COL;
    symlen[sl].wrapping_add(symlen[sr]).wrapping_add(1)
}

fn parse_pairs(
    bytes: &[u8],
    mut ptr: usize,
    groups: GroupData,
    is_dtz: bool,
    captures_compulsory: bool,
) -> Option<(PairsData, usize)> {
    let end = bytes.len();
    if !fits(ptr, 1, 1, end) {
        return None;
    }
    let flags = bytes[ptr];
    ptr += 1;

    if (flags & FLAG_SINGLE_VALUE) != 0 {
        if !fits(ptr, 1, 1, end) {
            return None;
        }
        let single_value = if !is_dtz {
            bytes[ptr]
        } else {
            u8::from(captures_compulsory)
        };
        ptr += 1;
        return Some((
            PairsData {
                flags,
                groups,
                min_sym_len: single_value,
                ..PairsData::default()
            },
            ptr,
        ));
    }

    if !fits(ptr, 9, 1, end) {
        return None;
    }
    let block_shift = bytes[ptr];
    let span_shift = bytes[ptr + 1];
    if block_shift >= 32 || span_shift >= 64 {
        return None;
    }
    let block_size = 1usize << block_shift;
    let span = 1u64 << span_shift;
    let padding = bytes[ptr + 2];
    let blocks_num = u32_le(bytes, ptr + 3);
    let max_sym_len = bytes[ptr + 7];
    let min_sym_len = bytes[ptr + 8];
    ptr += 9;

    let block_length_size = blocks_num.checked_add(u32::from(padding))?;
    if block_length_size == 0 || min_sym_len == 0 || min_sym_len > max_sym_len || max_sym_len >= 64
    {
        return None;
    }

    let tb_size = groups.factors[groups.group_count];
    let sparse_index_size = usize::try_from(tb_size.div_ceil(span)).ok()?;

    let h = usize::from(max_sym_len - min_sym_len) + 1;
    if !fits(ptr, h, 2, end) {
        return None;
    }
    let mut lowest_sym = vec![0u16; h];
    for (i, slot) in lowest_sym.iter_mut().enumerate() {
        *slot = u16_le(bytes, ptr + 2 * i);
    }
    let mut base = vec![0u64; h];
    for i in (0..h - 1).rev() {
        base[i] = base[i + 1]
            .wrapping_add(u64::from(lowest_sym[i]))
            .wrapping_sub(u64::from(lowest_sym[i + 1]))
            / 2;
        if base[i].wrapping_mul(2) < base[i + 1] {
            return None;
        }
    }
    for (i, slot) in base.iter_mut().enumerate() {
        *slot <<= 64 - i - usize::from(min_sym_len);
    }
    ptr += h * 2;

    if !fits(ptr, 2, 1, end) {
        return None;
    }
    let sym_count = usize::from(u16_le(bytes, ptr));
    ptr += 2;
    if sym_count > SYM_COUNT || !fits(ptr, sym_count, 3, end) {
        return None;
    }
    let btree: Vec<[u16; 2]> = bytes[ptr..ptr + 3 * sym_count]
        .as_chunks::<3>()
        .0
        .iter()
        .map(|lr| {
            [
                (u16::from(lr[1] & 0xF) << 8) | u16::from(lr[0]),
                (u16::from(lr[2]) << 4) | u16::from(lr[1] >> 4),
            ]
        })
        .collect();
    ptr += sym_count * 3 + (sym_count & 1);

    let mut symlen = vec![0u8; sym_count];
    let mut colour = vec![WHITE_COL; sym_count];
    let mut cyclic = false;
    for sym in 0..sym_count {
        if colour[sym] == WHITE_COL {
            symlen[sym] = set_symlen(&btree, &mut symlen, &mut colour, sym, &mut cyclic);
        }
    }
    if cyclic {
        return None;
    }

    Some((
        PairsData {
            flags,
            groups,
            block_size,
            span,
            blocks_num,
            block_length_size,
            min_sym_len,
            lowest_sym,
            base,
            btree,
            symlen,
            sparse_index: 0,
            sparse_index_size,
            block_lengths: 0,
            data: 0,
            dtz_map_by_wdl: [0; 4],
        },
        ptr,
    ))
}

struct FileData {
    sides: Vec<PairsData>,
}

/// One parsed, memory-mapped Syzygy WDL or DTZ table.
pub(crate) struct MappedTable {
    mapping: Mapping,
    is_dtz: bool,
    has_pawns: bool,
    is_symmetric: bool,
    connected_kings: bool,
    white_key: u32,
    black_key: u32,
    num_unique_pieces: usize,
    min_like_man: usize,
    map_ptr: usize,
    files: Vec<FileData>,
}

impl MappedTable {
    fn open(
        source: &TableSource,
        format: Format,
        expected_canonical: u64,
        expected_pieces: usize,
        is_dtz: bool,
    ) -> Option<MappedTable> {
        let mapping = source.open()?;
        let bytes = mapping.bytes();
        let end = bytes.len();
        if end < 16 || end % 64 != 16 {
            return None;
        }

        let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
        let layout = bytes[4];
        let has_pawns = (layout & LAYOUT_HAS_PAWNS) != 0;
        let split = (layout & LAYOUT_SPLIT) != 0;

        let (main_magic, pawnless_magic) = if is_dtz {
            (format.dtz_magic, format.pawnless_dtz_magic)
        } else {
            (format.wdl_magic, format.pawnless_wdl_magic)
        };
        if magic != main_magic && (has_pawns || pawnless_magic != Some(magic)) {
            return None;
        }

        let hi = (expected_canonical >> 24) as u32;
        let lo = (expected_canonical & 0xFF_FFFF) as u32;
        let is_symmetric = hi == lo;
        if split == is_symmetric {
            return None;
        }
        let expected_has_pawns = ((hi | lo) & 0xF) != 0;
        if has_pawns != expected_has_pawns {
            return None;
        }
        let pp = (hi & 0xF) != 0 && (lo & 0xF) != 0;
        let num_files = if has_pawns { 4 } else { 1 };
        let num_sides = if !is_dtz && !is_symmetric { 2 } else { 1 };

        let mut ptr = 5usize;
        let mut group_files: Vec<Vec<GroupData>> = Vec::with_capacity(num_files);
        for f in 0..num_files {
            if !fits(ptr, 1 + usize::from(pp) + expected_pieces, 1, end) {
                return None;
            }
            let order = [
                [
                    usize::from(bytes[ptr] & 0xF),
                    if pp {
                        usize::from(bytes[ptr + 1] & 0xF)
                    } else {
                        0xF
                    },
                ],
                [
                    usize::from(bytes[ptr] >> 4),
                    if pp {
                        usize::from(bytes[ptr + 1] >> 4)
                    } else {
                        0xF
                    },
                ],
            ];
            ptr += 1 + usize::from(pp);

            let mut side_groups = Vec::with_capacity(num_sides);
            for (s, &side_order) in order.iter().enumerate().take(num_sides) {
                let mut pieces = [Piece {
                    color: Color::White,
                    role: Role::Pawn,
                }; MAX_PIECES];
                for (k, slot) in pieces.iter_mut().take(expected_pieces).enumerate() {
                    let b = bytes[ptr + k];
                    let nibble = if s == 0 { b & 0xF } else { b >> 4 };
                    *slot = nibble_to_piece(nibble)?;
                }
                let (sw, sb) = side_keys_of(&pieces[..expected_pieces]);
                if canonical_key(sw, sb) != expected_canonical {
                    return None;
                }
                side_groups.push(GroupData::new(
                    &pieces[..expected_pieces],
                    side_order,
                    f,
                    sw,
                    sb,
                    format.connected_kings,
                )?);
            }
            ptr += expected_pieces;
            group_files.push(side_groups);
        }
        ptr += ptr & 1;

        let first_pieces = &group_files[0][0].pieces[..expected_pieces];
        if (first_pieces[0].role == Role::Pawn) != has_pawns {
            return None;
        }
        let (white_key, black_key) = side_keys_of(first_pieces);
        let num_unique_pieces = side_unique_roles(white_key) + side_unique_roles(black_key);
        let min_like = min_like_man(white_key, black_key);

        let mut files = Vec::with_capacity(num_files);
        for side_groups in group_files {
            let mut sides = Vec::with_capacity(num_sides);
            for groups in side_groups {
                let (pairs, next_ptr) =
                    parse_pairs(bytes, ptr, groups, is_dtz, format.captures_compulsory)?;
                ptr = next_ptr;
                sides.push(pairs);
            }
            files.push(FileData { sides });
        }

        let mut map_ptr = 0usize;
        if is_dtz {
            map_ptr = ptr;
            for file in &mut files {
                let flags = file.sides[0].flags;
                if (flags & FLAG_MAPPED) != 0 {
                    let mut by_wdl = [0u16; 4];
                    if (flags & FLAG_WIDE) != 0 {
                        ptr += ptr & 1;
                        for slot in &mut by_wdl {
                            if !fits(ptr, 2, 1, end) {
                                return None;
                            }
                            *slot = u16::try_from((ptr - map_ptr) / 2 + 1).ok()?;
                            let step = 2 * usize::from(u16_le(bytes, ptr)) + 2;
                            if !fits(ptr, step, 1, end) {
                                return None;
                            }
                            ptr += step;
                        }
                    } else {
                        for slot in &mut by_wdl {
                            if !fits(ptr, 1, 1, end) {
                                return None;
                            }
                            *slot = u16::try_from(ptr - map_ptr + 1).ok()?;
                            let step = usize::from(bytes[ptr]) + 1;
                            if !fits(ptr, step, 1, end) {
                                return None;
                            }
                            ptr += step;
                        }
                    }
                    file.sides[0].dtz_map_by_wdl = by_wdl;
                }
            }
            ptr += ptr & 1;
        }

        for file in &mut files {
            for side in &mut file.sides {
                side.sparse_index = ptr;
                if side.sparse_index_size > 0 && !fits(ptr, side.sparse_index_size, 6, end) {
                    return None;
                }
                ptr += side.sparse_index_size * 6;
            }
        }

        for file in &mut files {
            for side in &mut file.sides {
                side.block_lengths = ptr;
                let count = usize::try_from(side.block_length_size).ok()?;
                if count > 0 && !fits(ptr, count, 2, end) {
                    return None;
                }
                ptr += count * 2;
            }
        }

        for file in &mut files {
            for side in &mut file.sides {
                ptr = (ptr + 0x3F) & !0x3F;
                side.data = ptr;
                let blocks = usize::try_from(side.blocks_num).ok()?;
                if blocks > 0 && !fits(ptr, blocks, side.block_size, end) {
                    return None;
                }
                ptr += blocks * side.block_size;
            }
        }

        Some(MappedTable {
            mapping,
            is_dtz,
            has_pawns,
            is_symmetric,
            connected_kings: format.connected_kings,
            white_key,
            black_key,
            num_unique_pieces,
            min_like_man: min_like,
            map_ptr,
            files,
        })
    }

    /// Encodes `pos` directly from `Position<K>` into `(subtable, index)`.
    /// Returns `None` for DTZ tables when the one-sided table stores the
    /// opposite side to move (`ChangeStm`).
    #[inline]
    fn encode<K: Kind>(&self, pos: &Position<K>, pos_white_key: u32) -> Option<(&PairsData, u64)> {
        let turn_black = pos.turn().is_black();
        let symmetric_btm = self.is_symmetric && turn_black;
        let black_stronger = pos_white_key != self.white_key;
        let flip = symmetric_btm || black_stronger;
        let bside = turn_black ^ flip;

        let mut squares = [0usize; MAX_PIECES];
        let mut size = 0usize;
        let mut used = Bitboard::EMPTY;

        let file_idx = if self.has_pawns {
            let ref_pawn = self.files[0].sides[0].groups.pieces[0];
            let color = ref_pawn.color ^ flip;
            let lead_pawns = pos.by_piece(Piece {
                color,
                role: Role::Pawn,
            });
            used |= lead_pawns;
            let flip_sq = if flip { 56 } else { 0 };
            for sq in lead_pawns {
                squares[size] = (sq as usize) ^ flip_sq;
                size += 1;
            }
            for i in 1..size {
                if MAPS.map_pawns[squares[0]] < MAPS.map_pawns[squares[i]] {
                    squares.swap(0, i);
                }
            }
            let f = squares[0] & 7;
            if f >= 4 { f ^ 7 } else { f }
        } else {
            0
        };

        let file = &self.files[file_idx];
        let side = &file.sides[if bside { file.sides.len() - 1 } else { 0 }];

        if self.is_dtz
            && ((side.flags & FLAG_STM) != 0) != bside
            && (!self.is_symmetric || self.has_pawns)
        {
            return None;
        }

        let lead_pawns_count = size;
        let piece_count = side.groups.piece_count;
        let flip_sq = if flip { 56 } else { 0 };
        for &piece in &side.groups.pieces[lead_pawns_count..piece_count] {
            let color = piece.color ^ flip;
            let bb = pos.by_piece(Piece {
                color,
                role: piece.role,
            }) & !used;
            let sq = bb.first()?;
            squares[size] = (sq as usize) ^ flip_sq;
            size += 1;
            used.add(sq);
        }

        if (squares[0] & 7) >= 4 {
            for s in &mut squares[..size] {
                *s ^= 7;
            }
        }

        let mut idx = if self.has_pawns {
            let mut idx = MAPS.lead_pawn_idx[lead_pawns_count][squares[0]];
            squares[1..lead_pawns_count].sort_unstable_by_key(|&s| MAPS.map_pawns[s]);
            for (i, &s) in squares.iter().enumerate().take(lead_pawns_count).skip(1) {
                idx += MAPS.binomial[i][MAPS.map_pawns[s]];
            }
            idx
        } else {
            if (squares[0] >> 3) >= 4 {
                for s in &mut squares[..size] {
                    *s ^= 56;
                }
            }
            for i in 0..side.groups.lens[0] {
                let s = squares[i];
                if (s & 7) == (s >> 3) {
                    continue;
                }
                if (s >> 3) > (s & 7) {
                    for sq in &mut squares[i..size] {
                        *sq = flip_diag(*sq);
                    }
                }
                break;
            }

            if self.num_unique_pieces > 2 {
                let s0 = squares[0];
                let s1 = squares[1];
                let s2 = squares[2];
                let adjust1 = u64::from(s1 > s0);
                let adjust2 = u64::from(s2 > s0) + u64::from(s2 > s1);
                if offdiag(s0) {
                    (TRIANGLE[s0] as u64) * 63 * 62
                        + (s1 as u64 - adjust1) * 62
                        + (s2 as u64 - adjust2)
                } else if offdiag(s1) {
                    6 * 63 * 62 + (s0 >> 3) as u64 * 28 * 62 + LOWER[s1] * 62 + s2 as u64 - adjust2
                } else if offdiag(s2) {
                    6 * 63 * 62
                        + 4 * 28 * 62
                        + (s0 >> 3) as u64 * 7 * 28
                        + ((s1 >> 3) as u64 - adjust1) * 28
                        + LOWER[s2]
                } else {
                    6 * 63 * 62
                        + 4 * 28 * 62
                        + 4 * 7 * 28
                        + (s0 >> 3) as u64 * 7 * 6
                        + ((s1 >> 3) as u64 - adjust1) * 6
                        + ((s2 >> 3) as u64 - adjust2)
                }
            } else if self.num_unique_pieces == 2 {
                let s0 = squares[0];
                let s1 = squares[1];
                if self.connected_kings {
                    let adjust = u64::from(s1 > s0);
                    if offdiag(s0) {
                        (TRIANGLE[s0] as u64) * 63 + (s1 as u64 - adjust)
                    } else if offdiag(s1) {
                        6 * 63 + (s0 >> 3) as u64 * 28 + LOWER[s1]
                    } else {
                        6 * 63 + 4 * 28 + (s0 >> 3) as u64 * 7 + ((s1 >> 3) as u64 - adjust)
                    }
                } else {
                    KK_IDX[TRIANGLE[s0]][s1]
                }
            } else if self.min_like_man == 2 {
                if TRIANGLE[squares[0]] > TRIANGLE[squares[1]] {
                    squares.swap(0, 1);
                }
                if (squares[0] & 7) >= 4 {
                    for s in &mut squares[..size] {
                        *s ^= 7;
                    }
                }
                if (squares[0] >> 3) >= 4 {
                    for s in &mut squares[..size] {
                        *s ^= 56;
                    }
                }
                if (squares[0] >> 3) > (squares[0] & 7)
                    || (!offdiag(squares[0]) && (squares[1] >> 3) > (squares[1] & 7))
                {
                    for s in &mut squares[..size] {
                        *s = flip_diag(*s);
                    }
                }
                if ((TEST45 >> squares[1]) & 1) != 0 && TRIANGLE[squares[0]] == TRIANGLE[squares[1]]
                {
                    squares.swap(0, 1);
                    for s in &mut squares[..size] {
                        *s = flip_diag(*s ^ 56);
                    }
                }
                PP_IDX[TRIANGLE[squares[0]]][squares[1]]
            } else {
                let lead = side.groups.lens[0];
                for i in 1..lead {
                    if TRIANGLE[squares[0]] > TRIANGLE[squares[i]] {
                        squares.swap(0, i);
                    }
                }
                if (squares[0] & 7) >= 4 {
                    for s in &mut squares[..size] {
                        *s ^= 7;
                    }
                }
                if (squares[0] >> 3) >= 4 {
                    for s in &mut squares[..size] {
                        *s ^= 56;
                    }
                }
                if (squares[0] >> 3) > (squares[0] & 7) {
                    for s in &mut squares[..size] {
                        *s = flip_diag(*s);
                    }
                }
                for i in 1..lead {
                    for j in (i + 1)..lead {
                        if MULT_TWIST[squares[i]] > MULT_TWIST[squares[j]] {
                            squares.swap(i, j);
                        }
                    }
                }
                let mut idx = MAPS.mult_idx[lead - 1][TRIANGLE[squares[0]]];
                for (i, &s) in squares.iter().enumerate().take(lead).skip(1) {
                    idx += MAPS.binomial[i][MULT_TWIST[s]];
                }
                idx
            }
        };

        idx *= side.groups.factors[0];

        let mut remaining_pawns = (self.white_key & 0xF) != 0 && (self.black_key & 0xF) != 0;
        let mut group_sq = side.groups.lens[0];
        for g in 1..side.groups.group_count {
            let len = side.groups.lens[g];
            let factor = side.groups.factors[g];
            let (prev_squares, rest) = squares.split_at_mut(group_sq);
            let group_squares = &mut rest[..len];
            group_squares.sort_unstable();
            let pawn_shift = if remaining_pawns { 8 } else { 0 };
            let mut n = 0u64;
            for (i, &sq) in group_squares.iter().enumerate() {
                let adjust = prev_squares.iter().filter(|&&prev| sq > prev).count();
                n += MAPS.binomial[i + 1][sq - adjust - pawn_shift];
            }
            remaining_pawns = false;
            idx += n * factor;
            group_sq += len;
        }

        Some((side, idx))
    }

    #[inline]
    fn decompress_pairs(&self, d: &PairsData, idx: u64) -> u16 {
        if (d.flags & FLAG_SINGLE_VALUE) != 0 {
            return u16::from(d.min_sym_len);
        }
        let bytes = self.mapping.bytes();
        let k = (idx / d.span) as usize;
        let entry = d.sparse_index + 6 * k;
        let mut block = u32_le(bytes, entry);
        let mut offset = i32::from(u16_le(bytes, entry + 4));
        let diff = (idx % d.span).wrapping_sub(d.span / 2) as i32;
        offset = offset.wrapping_add(diff);

        if block >= d.block_length_size {
            block = d.block_length_size - 1;
        }
        let block_length = |b: u32| i32::from(u16_le(bytes, d.block_lengths + 2 * b as usize));
        while offset < 0 && block > 0 {
            block -= 1;
            offset += block_length(block) + 1;
        }
        while offset > block_length(block) && block + 1 < d.block_length_size {
            offset -= block_length(block) + 1;
            block += 1;
        }

        let mut ptr = d.data + (block as usize) * d.block_size;
        let mut buf64 = if ptr + 8 <= bytes.len() {
            u64_be(bytes, ptr)
        } else {
            let mut tmp = [0u8; 8];
            let avail = bytes.len().saturating_sub(ptr).min(8);
            tmp[..avail].copy_from_slice(&bytes[ptr..ptr + avail]);
            u64::from_be_bytes(tmp)
        };
        ptr += 8;
        let mut buf64_size = 64i32;

        let mut sym;
        let base_len = d.base.len();
        let min_sym_len = usize::from(d.min_sym_len);
        loop {
            let mut len = 0usize;
            while len + 1 < base_len && buf64 < d.base[len] {
                len += 1;
            }
            sym = ((buf64.wrapping_sub(d.base[len])) >> (64 - len - min_sym_len)) as usize;
            sym = sym.wrapping_add(usize::from(d.lowest_sym[len])) & (SYM_COUNT - 1);

            let sl = d.sym_len(sym) + 1;
            if offset < sl {
                break;
            }
            offset -= sl;
            let bits = len + min_sym_len;
            buf64 <<= bits;
            buf64_size -= bits as i32;

            if buf64_size <= 32 {
                buf64_size += 32;
                let refill = if ptr + 4 <= bytes.len() {
                    u32_be(bytes, ptr)
                } else {
                    let mut tmp = [0u8; 4];
                    let avail = bytes.len().saturating_sub(ptr).min(4);
                    tmp[..avail].copy_from_slice(&bytes[ptr..ptr + avail]);
                    u32::from_be_bytes(tmp)
                };
                buf64 |= u64::from(refill)
                    .checked_shl((64 - buf64_size) as u32)
                    .unwrap_or(0);
                ptr += 4;
            }
        }

        while d.symlen[sym] != 0 {
            let left = d.left(sym);
            let left_len = d.sym_len(left) + 1;
            if offset < left_len {
                sym = left;
            } else {
                offset -= left_len;
                sym = d.right(sym);
            }
        }
        d.btree[sym][0]
    }

    #[inline]
    pub(crate) fn probe_wdl<K: Kind>(&self, pos: &Position<K>, pos_white_key: u32) -> Option<Wdl> {
        let (side, idx) = self.encode(pos, pos_white_key)?;
        match self.decompress_pairs(side, idx) {
            0 => Some(Wdl::Loss),
            1 => Some(Wdl::BlessedLoss),
            2 => Some(Wdl::Draw),
            3 => Some(Wdl::CursedWin),
            4 => Some(Wdl::Win),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn probe_dtz<K: Kind>(
        &self,
        pos: &Position<K>,
        pos_white_key: u32,
        wdl: Wdl,
    ) -> Option<RawDtz> {
        let wdl_idx = match wdl {
            Wdl::Win => 0usize,
            Wdl::Loss => 1,
            Wdl::CursedWin => 2,
            Wdl::BlessedLoss => 3,
            Wdl::Draw => {
                return Some(RawDtz::Value {
                    lower_plies: 0,
                    upper_plies: 0,
                });
            }
        };
        let Some((side, idx)) = self.encode(pos, pos_white_key) else {
            return Some(RawDtz::ChangeStm);
        };
        let mut res = self.decompress_pairs(side, idx);
        if (side.flags & FLAG_MAPPED) != 0 {
            let bytes = self.mapping.bytes();
            let base = usize::from(side.dtz_map_by_wdl[wdl_idx]) + usize::from(res);
            res = if (side.flags & FLAG_WIDE) != 0 {
                let off = self.map_ptr + 2 * base;
                if off + 2 > bytes.len() {
                    return None;
                }
                u16_le(bytes, off)
            } else {
                let off = self.map_ptr + base;
                if off >= bytes.len() {
                    return None;
                }
                u16::from(bytes[off])
            };
        }
        let stores_plies = match wdl {
            Wdl::Win => (side.flags & FLAG_WIN_PLIES) != 0,
            Wdl::Loss => (side.flags & FLAG_LOSS_PLIES) != 0,
            Wdl::CursedWin | Wdl::BlessedLoss => false,
            Wdl::Draw => true,
        };
        let plies = if stores_plies {
            u32::from(res)
        } else {
            2 * u32::from(res)
        };
        let upper_plies = plies + u32::from(!stores_plies);
        // Antichess `FLAG_SINGLE_VALUE` DTZ tables (`min_sym_len == 1`) store
        // one dummy value for tables whose quiet positions can have true DTZ
        // as low as 1 ply (e.g. 1-ply stalemate losses in `RBPPvP.gtbz`) or 2
        // plies (`KvP.gtbz`), while still reaching up to 4 plies (TalkChess
        // p=698093). Keep `upper_plies` conservative and `lower_plies = 0` so
        // lower-bound pruning never falsely refutes a forced win.
        let lower_plies = if (side.flags & FLAG_SINGLE_VALUE) != 0 && side.min_sym_len != 0 {
            0
        } else {
            plies
        };
        Some(RawDtz::Value {
            lower_plies,
            upper_plies,
        })
    }
}

/// Slot in an open-addressed table map: `key == 0` means empty.
struct TableSlot {
    key: u64,
    pieces: usize,
    source: Option<TableSource>,
    loaded: OnceLock<Option<MappedTable>>,
}

/// Flat open-addressed hash table mapping canonical 48-bit material keys to
/// lazily-mapped [`MappedTable`]s in O(1) without hashing `Material` structs.
struct TableMap {
    slots: Box<[TableSlot]>,
}

impl TableMap {
    fn from_entries(entries: Vec<(u64, usize, TableSource)>) -> TableMap {
        if entries.is_empty() {
            return TableMap {
                slots: Box::new([]),
            };
        }
        let len = (entries.len().saturating_mul(4))
            .next_power_of_two()
            .max(16);
        let mask = len - 1;
        let mut slots: Vec<TableSlot> = (0..len)
            .map(|_| TableSlot {
                key: 0,
                pieces: 0,
                source: None,
                loaded: OnceLock::new(),
            })
            .collect();
        for (key, pieces, source) in entries {
            if key == 0 {
                continue;
            }
            let mut idx = Self::slot(key, mask);
            while slots[idx].key != 0 && slots[idx].key != key {
                idx = (idx + 1) & mask;
            }
            slots[idx].key = key;
            slots[idx].pieces = pieces;
            slots[idx].source = Some(source);
        }
        TableMap {
            slots: slots.into_boxed_slice(),
        }
    }

    #[inline(always)]
    fn slot(key: u64, mask: usize) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & mask
    }

    #[inline(always)]
    fn contains(&self, key: u64) -> bool {
        if self.slots.is_empty() || key == 0 {
            return false;
        }
        let mask = self.slots.len() - 1;
        let mut idx = Self::slot(key, mask);
        loop {
            let slot_key = self.slots[idx].key;
            if slot_key == key {
                return true;
            }
            if slot_key == 0 {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn get(&self, key: u64, format: Format, is_dtz: bool) -> Option<&MappedTable> {
        if self.slots.is_empty() || key == 0 {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut idx = Self::slot(key, mask);
        loop {
            let slot = &self.slots[idx];
            if slot.key == key {
                return slot
                    .loaded
                    .get_or_init(|| {
                        let source = slot.source.as_ref()?;
                        MappedTable::open(source, format, key, slot.pieces, is_dtz)
                    })
                    .as_ref();
            }
            if slot.key == 0 {
                return None;
            }
            idx = (idx + 1) & mask;
        }
    }
}

/// Collection of lazily-mapped WDL and optional DTZ Syzygy tables for a variant.
pub(crate) struct NativeStore {
    format: Format,
    wdl: TableMap,
    dtz: TableMap,
    pub wdl_count: usize,
    pub dtz_count: usize,
    pub max_pieces: u32,
    pub max_dtz_pieces: u32,
    pub piece_mask: u8,
    pub dtz_piece_mask: u8,
}

/// The most pieces up to which every ending has its table, by how many endings of
/// each number of pieces have one: 0 where not even the smallest all do.
fn whole(one_king: bool, counts: [usize; MAX_PIECES + 1]) -> u32 {
    // In Antichess each side has a nonempty multiset of six roles (including kings):
    // for n pieces there are C(n+5,5). Elsewhere it has a king and a multiset of the
    // other five: for n of those C(n+4,4). Pair the sides without regard to colour,
    // counting equal-sized pairs just once.
    let (fewest, endings) = if one_king {
        (3, [5, 30, 110, 365, 1001])
    } else {
        (2, [21, 126, 567, 1932, 5754])
    };
    let mut limit = 0;
    for (size, needed) in (fewest..).zip(endings) {
        if counts[size as usize] != needed {
            break;
        }
        limit = size;
    }
    limit
}

#[test]
fn a_set_is_whole_up_to_the_first_gap() {
    let mut counts = [0, 0, 21, 126, 567, 1932, 5754, 0];
    assert_eq!(whole(false, counts), 6);
    counts[5] -= 1;
    assert_eq!(whole(false, counts), 4);
    counts[2] -= 1;
    assert_eq!(whole(false, counts), 0);

    let mut counts = [0, 0, 0, 5, 30, 110, 365, 1001];
    assert_eq!(whole(true, counts), 7);
    counts[6] = 12;
    assert_eq!(whole(true, counts), 5);
    counts[3] -= 1;
    assert_eq!(whole(true, counts), 0);
}

impl NativeStore {
    /// The most pieces up to which every ending has its WDL table, whatever other
    /// tables there are. DTZ tables and duplicates do not count.
    pub(super) fn whole(&self) -> u32 {
        let mut counts = [0; MAX_PIECES + 1];
        for slot in &self.wdl.slots {
            if slot.key != 0 {
                counts[slot.pieces] += 1;
            }
        }
        whole(self.format.one_king, counts)
    }

    /// Validates that every registered WDL table eligible for `--tablebase-wins`
    /// (up to `proof_pieces`) can be opened and decoded, then returns the
    /// canonical SHA-256 hex digest of their sorted material keys (or empty
    /// when none are eligible).
    pub(super) fn wdl_fingerprint(&self, proof_pieces: u32) -> Result<String, String> {
        use sha2::{Digest, Sha256};
        use std::fmt::Write as _;

        let mut keys = Vec::new();
        for slot in &self.wdl.slots {
            if slot.key == 0 || slot.pieces > proof_pieces as usize {
                continue;
            }
            let opened = slot
                .loaded
                .get_or_init(|| {
                    let source = slot.source.as_ref()?;
                    MappedTable::open(source, self.format, slot.key, slot.pieces, false)
                })
                .is_some();
            if !opened {
                let what = slot
                    .source
                    .as_ref()
                    .map_or_else(|| "Syzygy WDL table".to_owned(), TableSource::label);
                return Err(format!("{what}: cannot open or decode Syzygy WDL table"));
            }
            keys.push(slot.key);
        }
        if keys.is_empty() {
            return Ok(String::new());
        }
        keys.sort_unstable();
        let mut hasher = Sha256::new();
        for key in keys {
            hasher.update(key.to_le_bytes());
        }
        let digest: [u8; 32] = hasher.finalize().into();
        let mut hex = String::with_capacity(64);
        for byte in digest {
            let _ = write!(hex, "{byte:02x}");
        }
        Ok(hex)
    }

    #[cfg(any(unix, windows))]
    pub(crate) fn open_dirs(
        format: Format,
        name: &str,
        directories: &[PathBuf],
    ) -> Result<NativeStore, String> {
        if directories.is_empty() {
            return Err(format!("no {name} Syzygy directories given"));
        }
        let mut wdl_map: HashMap<u64, (usize, PathBuf)> = HashMap::new();
        let mut dtz_map: HashMap<u64, (usize, PathBuf)> = HashMap::new();
        let mut piece_mask = 0u8;
        let mut dtz_piece_mask = 0u8;
        let mut max_pieces = 0u32;
        let mut max_dtz_pieces = 0u32;

        for dir in directories {
            let named = |error: io::Error| format!("{}: {error}", dir.display());
            let entries = fs::read_dir(dir).map_err(named)?;
            let mut added = 0usize;
            for entry in entries {
                let path = entry.map_err(named)?.path();
                let Some((pieces, key, is_dtz)) = parse_filename(format, &path) else {
                    continue;
                };
                if pieces > format.max_pieces {
                    continue;
                }
                let meta = fs::metadata(&path).map_err(named)?;
                if !meta.is_file() {
                    continue;
                }
                if meta.len() % 64 != 16 {
                    return Err(format!("{}: unexpected file size", path.display()));
                }
                added += 1;
                if is_dtz {
                    dtz_piece_mask |= 1u8 << pieces;
                    max_dtz_pieces = max_dtz_pieces.max(pieces);
                    dtz_map.insert(key, (pieces as usize, path));
                } else {
                    piece_mask |= 1u8 << pieces;
                    max_pieces = max_pieces.max(pieces);
                    wdl_map.insert(key, (pieces as usize, path));
                }
            }
            if added == 0 {
                return Err(format!("{}: no {name} tables", dir.display()));
            }
        }
        if wdl_map.is_empty() {
            return Err(format!(
                "{}: no {name} Syzygy WDL tables",
                directories[0].display(),
            ));
        }

        let wdl_count = wdl_map.len();
        let dtz_count = dtz_map.len();
        let wdl_entries = wdl_map
            .into_iter()
            .map(|(k, (p, path))| (k, p, TableSource::File(path)))
            .collect();
        let dtz_entries = dtz_map
            .into_iter()
            .map(|(k, (p, path))| (k, p, TableSource::File(path)))
            .collect();
        Ok(NativeStore {
            format,
            wdl: TableMap::from_entries(wdl_entries),
            dtz: TableMap::from_entries(dtz_entries),
            wdl_count,
            dtz_count,
            max_pieces,
            max_dtz_pieces,
            piece_mask,
            dtz_piece_mask,
        })
    }

    pub(crate) fn from_memory(
        format: Format,
        files: &HashMap<PathBuf, Arc<[u8]>>,
    ) -> io::Result<NativeStore> {
        let mut wdl_map: HashMap<u64, (usize, Arc<[u8]>)> = HashMap::new();
        let mut dtz_map: HashMap<u64, (usize, Arc<[u8]>)> = HashMap::new();
        let mut piece_mask = 0u8;
        let mut dtz_piece_mask = 0u8;
        let mut max_pieces = 0u32;
        let mut max_dtz_pieces = 0u32;

        for (path, bytes) in files {
            let Some((pieces, key, is_dtz)) = parse_filename(format, path) else {
                continue;
            };
            if pieces > format.max_pieces {
                continue;
            }
            if bytes.len() % 64 != 16 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unexpected file size",
                ));
            }
            if is_dtz {
                dtz_piece_mask |= 1u8 << pieces;
                max_dtz_pieces = max_dtz_pieces.max(pieces);
                dtz_map.insert(key, (pieces as usize, bytes.clone()));
            } else {
                piece_mask |= 1u8 << pieces;
                max_pieces = max_pieces.max(pieces);
                wdl_map.insert(key, (pieces as usize, bytes.clone()));
            }
        }

        let wdl_count = wdl_map.len();
        let dtz_count = dtz_map.len();
        let wdl_entries = wdl_map
            .into_iter()
            .map(|(k, (p, b))| (k, p, TableSource::Memory(b)))
            .collect();
        let dtz_entries = dtz_map
            .into_iter()
            .map(|(k, (p, b))| (k, p, TableSource::Memory(b)))
            .collect();
        Ok(NativeStore {
            format,
            wdl: TableMap::from_entries(wdl_entries),
            dtz: TableMap::from_entries(dtz_entries),
            wdl_count,
            dtz_count,
            max_pieces,
            max_dtz_pieces,
            piece_mask,
            dtz_piece_mask,
        })
    }

    #[inline(always)]
    pub(crate) fn has_wdl_material(&self, key: u64) -> bool {
        self.wdl.contains(key)
    }

    #[inline(always)]
    pub(crate) fn has_dtz_material(&self, key: u64) -> bool {
        self.dtz.contains(key)
    }

    #[inline]
    pub(crate) fn probe_wdl_raw<K: Kind>(&self, pos: &Position<K>) -> Option<Wdl> {
        let (white_key, black_key) = pos.side_material_keys();
        let key = canonical_key(white_key, black_key);
        let table = self.wdl.get(key, self.format, false)?;
        table.probe_wdl(pos, white_key)
    }

    #[inline]
    pub(crate) fn probe_dtz_raw<K: Kind>(&self, pos: &Position<K>, wdl: Wdl) -> Option<RawDtz> {
        let (white_key, black_key) = pos.side_material_keys();
        let key = canonical_key(white_key, black_key);
        let table = self.dtz.get(key, self.format, true)?;
        table.probe_dtz(pos, white_key, wdl)
    }
}

/// Parses `(piece_count, canonical_material_key, is_dtz)` from a Syzygy
/// filename such as `KBNvK.rtbw` or `BBBBvB.stbz`.
pub(crate) fn parse_filename(format: Format, path: &Path) -> Option<(u32, u64, bool)> {
    let ext = path.extension()?.to_str()?;
    let (pieces, key) = parse_ending(path.file_stem()?.to_str()?)?;
    if format.one_king && !one_king_each(key) {
        return None;
    }
    let has_pawn = ((key >> 24 | key) & 0xF) != 0;
    let is_dtz = if ext == format.wdl_ext {
        false
    } else if format.pawnless_wdl_ext == Some(ext) {
        if has_pawn {
            return None;
        }
        false
    } else if ext == format.dtz_ext {
        true
    } else if format.pawnless_dtz_ext == Some(ext) {
        if has_pawn {
            return None;
        }
        true
    } else {
        return None;
    };
    Some((pieces, key, is_dtz))
}

/// The pieces a side can have, each counted in four bits of its half of a material
/// key, from the lowest.
const PIECES: &str = "PNBRQK";

/// An ending's number of pieces and canonical material key, by its name (`KBNvK`).
pub(crate) fn parse_ending(name: &str) -> Option<(u32, u64)> {
    let (left, right) = name.split_once('v')?;
    if left.is_empty() || right.is_empty() {
        return None;
    }
    let pieces = (left.len() + right.len()) as u32;
    if !(2..8).contains(&pieces) {
        return None;
    }
    let encode = |side: &str| {
        side.chars()
            .try_fold(0, |key, piece| Some(key + (1 << (4 * PIECES.find(piece)?))))
    };
    Some((pieces, canonical_key(encode(left)?, encode(right)?)))
}

/// Whether each side of an ending has one king, as in every game but Antichess.
pub(crate) fn one_king_each(key: u64) -> bool {
    let kings = [key >> 20, key >> 44];
    kings.iter().all(|count| count & 0xF == 1)
}

/// An ending's name, as its tables' files have it, by its canonical material key: the
/// side with more pieces first, or with the better ones.
pub(crate) fn ending_name(key: u64) -> String {
    let side = |key: u64| -> String {
        let count = |at: usize| (key >> (4 * at) & 0xF) as usize;
        let pieces = PIECES.char_indices().rev();
        let pieces = pieces.flat_map(|(at, piece)| std::iter::repeat_n(piece, count(at)));
        pieces.collect()
    };
    let (better, other) = (side(key >> 24), side(key & 0xFF_FFFF));
    if other.len() > better.len() {
        format!("{other}v{better}")
    } else {
        format!("{better}v{other}")
    }
}

#[test]
fn an_ending_is_named_as_its_files() {
    for name in ["KRvK", "KBNvK", "KQvKR", "KPPvKP", "KRNvKRP", "KPPPvKQ"] {
        let (pieces, key) = parse_ending(name).unwrap();
        assert_eq!(ending_name(key), name);
        assert_eq!(pieces as usize, name.len() - 1);
        let (first, second) = name.split_once('v').unwrap();
        let turned = format!("{second}v{first}");
        assert_eq!(parse_ending(&turned), Some((pieces, key)));
    }
    for name in ["", "KR", "v", "KRv", "KRvKX", "KRvKvK", "KRRRRvKRR"] {
        assert_eq!(parse_ending(name), None, "{name}");
    }

    // Only in Antichess a side can have no king, or several.
    for (name, table) in [("KRvK", true), ("KKvK", false), ("RvK", false)] {
        let read = |format, extension| {
            parse_filename(format, Path::new(&format!("{name}.{extension}"))).is_some()
        };
        assert_eq!(read(CHESS_FORMAT, "rtbw"), table, "{name}");
        assert!(read(ANTICHESS_FORMAT, "stbw"), "{name}");
    }
}
