<div align="center">

<h1>provari</h1>

Finds forced wins in Atomic chess and other variants, and proves them.

[Download](https://github.com/aiorla/provari/releases/latest)
·
[Try it in your browser](https://solvedchess.com/provari)
·
[Guide](docs/USAGE.md)
·
[Benchmarks](docs/BENCHMARKS.md)
·
[Report a bug](https://github.com/aiorla/provari/issues)

[![Release](https://img.shields.io/github/v/release/aiorla/provari?label=release)](https://github.com/aiorla/provari/releases/latest)
[![License](https://img.shields.io/github/license/aiorla/provari)](LICENSE)
[![Tests](https://img.shields.io/github/actions/workflow/status/aiorla/provari/test.yml?label=tests)](https://github.com/aiorla/provari/actions/workflows/test.yml)

</div>

## Overview

Give provari a position of [Atomic chess](https://lichess.org/variant/atomic)
— or chess, Chess960, Three-check, Crazyhouse or Antichess with `--variant`
([Games](docs/USAGE.md#games)) — and it searches for a forced win. When it
finds one, it writes a compact proof tree that `provari check` verifies on its
own, sharing no code with the search.

- **Neural-guided proof-number search** that finds forced wins engines miss.
- **Small, independently checked proofs**: the 15-move win below takes 610 bytes.
- **Multithreaded with Syzygy tablebases** for chess, Atomic and Antichess.
- **UCI engine and browser build**: use in chess GUIs or at
  [solvedchess.com/provari](https://solvedchess.com/provari).

## Benchmarks

Single-thread results for provari 0.8.0 in Atomic and December 2026
development builds in standard chess and Antichess. Every provari proof
passed `provari check` without tablebases. The rival column counts verified
mate bounds in standard chess and engine claims in Antichess and Atomic.

| Variant | Against | Suite | provari | Rival |
|---|---|---|---:|---:|
| Standard | The Huntsman 1 | matetrack #10+ (10 s) | **2,328 / 2,472** | 2,126 |
| Antichess | Fairy-Stockfish | antichess-e3-v1 (10 min) | **68 / 100** | 51 |
| Atomic | Multi-Variant Stockfish | high200 (60 s) | **37 / 200** | 16 |

Of Fairy-Stockfish's 51 claims, 44 stopped at a tablebase score.
[Full results and settings](docs/BENCHMARKS.md)

## Getting started

### Download

Download the archive for your computer from the
[latest release](https://github.com/aiorla/provari/releases/latest) (Linux
needs Ubuntu 22.04, Debian 12 or newer, glibc 2.34):

| Computer | Archive |
|---|---|
| Windows on Intel or AMD | `windows-x86-64` |
| Linux on Intel or AMD | `linux-x86-64` |
| Linux on 64-bit ARM | `linux-arm64` |
| Mac with Apple silicon | `macos-apple-silicon` |

Run `sh fetch.sh` in the archive's folder (from Git Bash on Windows) to
download the neural networks next to the program, or fetch only what you need
(`sh fetch.sh . atomic atomic-model`). Optional Syzygy tablebases from
[tablebase.lichess.ovh](https://tablebase.lichess.ovh/tables/) can be passed
with `--tablebases DIR1:DIR2` (`;` on Windows).

### Quick start

```sh
provari prove 'r1b1kbnr/ppp3pp/n4q2/3pppN1/1P1PP3/8/P1P2PPP/RNBQKB1R w KQkq - 0 1' --proofs win.pvr
```

searches for up to 10 seconds and prints:

```
White mates in 15, found in 535 ms and 326k nodes.
Longest line: 1. dxe5 Bd7 2. Bb5 Nxb4 3. exd5 Bd6 4. Ba3 Rd8 5. Qh5+ g6 6. Qe2+ Be5 7. Ne6 Ra8 8. Ng7+ Kd8 9. Ne6+ Ke8 10. Qd2 Bd6 11. Ng7+ Kf8 12. Qd5 Be6 13. Nxf5 Ke8 14. Qe6+ Ne7 15. Qxe7#
Proof written to win.pvr (816 moves).
```

Verify with `provari check win.pvr`, and inspect lines with
`provari line win.pvr`. In Windows Command Prompt, quote the FEN with double
quotes.

## Usage

| Command | What it does |
|---|---|
| `provari prove FEN` | Searches one position for a win. |
| `provari bench POSITIONS.jsonl --out RESULTS.jsonl` | Searches a file of positions in parallel. |
| `provari check PROOF...` | Verifies proofs. |
| `provari line PROOF [MOVES]` | Shows a proof's lines, or writes its tree as PGN. |
| `provari refine PROOF --out REFINED.pvr` | Makes a proof smaller. |
| `provari eval [--variant V] NETWORK < FENS` | Prints a network's evaluations. |
| `provari uci` | Runs as a UCI engine. |

Common `prove`/`bench` flags: `--variant`, `--seconds`, `--threads`,
`--memory`, `--tablebases`, `--proofs`, `--shorten`, `--json`. See
[docs/USAGE.md](docs/USAGE.md), [docs/FORMAT.md](docs/FORMAT.md) or
`provari --help` for every command, option and proof-format detail.

## Building from source

With [Rust](https://rustup.rs):

```sh
cargo build --release
data/fetch.sh target/release
```

Run `cargo test` for the test suite. See
[the browser build](docs/USAGE.md#the-browser-build) for WebAssembly.

## Acknowledgements

- [shakmaty](https://github.com/niklasf/shakmaty) and
  [shakmaty-syzygy](https://github.com/niklasf/shakmaty-syzygy) by Niklas
  Fiekas, for the rules and the tablebases.
- [Atomic-Stockfish](https://github.com/Belzedar94/Atomic-Stockfish), which
  derives from [Stockfish](https://github.com/official-stockfish/Stockfish)
  (Copyright (C) 2004-2026 The Stockfish developers) and
  [Fairy-Stockfish](https://github.com/fairy-stockfish/Fairy-Stockfish), and
  [varifish](https://github.com/aiorla/varifish), which derives from
  Stockfish and Atomic-Stockfish: provari's network evaluation and native
  Syzygy probing translate theirs.
- The networks that guide its searches, which `fetch.sh` downloads: for
  Atomic, varifish's `atomic-b0d279b9e021`, pruned for provari, trained on
  positions of varifish's games labelled by networks that derive from
  `atomic_run3b_e202_l05`, which Belzedar trained for Atomic-Stockfish and
  which provari carried before it; for chess and Chess960, Stockfish's
  network, unchanged, trained by the Stockfish developers on
  [Leela Chess Zero](https://storage.lczero.org/files/training_data)'s data
  under the
  [Open Database License](https://opendatacommons.org/licenses/odbl/odbl-10.txt);
  for Three-check, Crazyhouse and Antichess, varifish's, trained on
  positions of games that
  [Fairy-Stockfish](https://github.com/fairy-stockfish/Fairy-Stockfish)
  played and scored with networks by nishibuya, Belzedar and Fabian
  Fichter.

## License

provari is free software under the
[GNU General Public License, version 3](LICENSE) or later. You may use it,
share it, sell it or build on it; whenever you distribute it, include the
license and the source code, or where to find it, and share your changes
under the same license. It comes without any warranty.

Chess's network is Stockfish's, under Stockfish's license, the same. The
other games' networks are provari's and varifish's own, under the same
license.
