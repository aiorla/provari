//! Proof files of earlier programs, a small win of every game in `data/`: those of
//! version 2 are by provari 0.9.0, those of version 3 by 0.10.0. Every later release
//! reads them, and counts and walks them as the program that wrote them did.

mod common;

use std::fs;
use std::path::Path;

use serde_json::json;

use common::check_played_out;
use provari::board::Atom;
use provari::chess::check::check_proof;
use provari::chess::format::{Walked, decode, write_as};
use provari::chess::position::{Anti, Chess960, Crazy, Standard, ThreeChecks};
use provari::lines;

/// Holds a file against the attacker moves, the positions won and the highest counter
/// that the checker told of it, and against the file that its moves write again.
fn reads<K: Walked>(version: u8, moves: u32, won: u64, highest_counter: Option<u32>) {
    let name = format!("{}-v{version}.pvr", K::NAME);
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let bytes = fs::read(data.join(&name)).unwrap();
    let checked = check_proof(&name, &bytes, None);
    assert_eq!(checked["valid"], true, "{checked}");
    assert_eq!(checked["moves"], moves, "{checked}");
    assert_eq!(checked["won_positions"], won, "{checked}");
    assert_eq!(
        checked["highest_counter"],
        json!(highest_counter),
        "{checked}"
    );

    let (header, indices) = decode(&bytes).unwrap();
    assert_eq!(header.version, version);
    let (root, _) = lines::open::<K>(&bytes, &()).unwrap();
    let mut written = indices.iter();
    let again = write_as::<K>(
        version,
        &root,
        header.attacker,
        moves,
        None,
        None,
        |_, _, legal| legal.get(*written.next()? as usize).copied(),
    );
    let again = again.unwrap();
    assert_eq!(decode(&again.bytes).unwrap(), (header, indices), "{name}");
    assert_eq!(again.walked, won, "{name}");
    let mut seed = won;
    check_played_out::<K>(&again, |n| {
        seed = seed.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
        (seed >> 33) as usize % n
    });
}

#[test]
fn version_2() {
    reads::<Standard>(2, 7, 420, Some(86));
    reads::<Chess960>(2, 8, 254, Some(91));
    reads::<ThreeChecks>(2, 11, 723, Some(79));
    reads::<Crazy>(2, 9, 1557, None);
    reads::<Anti>(2, 9, 426, Some(96));
    reads::<Atom>(2, 8, 283, Some(99));
}

#[test]
fn version_3() {
    reads::<Standard>(3, 7, 246, Some(86));
    reads::<Chess960>(3, 8, 227, Some(91));
    reads::<ThreeChecks>(3, 11, 572, Some(79));
    reads::<Crazy>(3, 9, 1515, None);
    reads::<Anti>(3, 9, 326, Some(94));
    reads::<Atom>(3, 8, 249, Some(99));
}
