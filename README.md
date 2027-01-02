# provari

provari finds forced wins and produces independently verifiable proofs in
standard chess, Chess960, Atomic, Antichess, Crazyhouse and Three-check.
Written in Rust, it uses multithreaded depth-first proof-number search
(df-pn) guided by neural networks.

[Download](https://github.com/aiorla/provari/releases/latest) ·
[Prove online](https://solvedchess.com/provari) ·
[User guide](docs/USAGE.md) ·
[Issues](https://github.com/aiorla/provari/issues)

## Benchmarks

The Antichess benchmark runs provari 0.13.0 on two disjoint sets of
positions, once with the distance tables of [varibases] (20.4 GB) and once
with Syzygy’s WDL and DTZ (10.5 GB), both of up to five pieces. Each
position gets a blind search with shortening, then a fresh search with a
verified bound N in White moves.

| [Antichess v2](docs/BENCHMARKS.md#antichess) | Tables | Blind wins | Blind within N | Given N |
| --- | --- | ---: | ---: | ---: |
| Varied, 60 s per search | varibases | **136 / 140** | **123 / 140** | **127 / 140** |
| | Syzygy | 129 / 140 | 106 / 140 | 112 / 140 |
| Challenge, 300 s per search | varibases | **28 / 28** | **26 / 28** | **27 / 28** |
| | Syzygy | 21 / 28 | 17 / 28 | 19 / 28 |

The comparisons with other programs used provari 0.13.0 in Atomic and
December 2026 development builds in standard chess and Antichess.

| Variant | Suite | Time per position | provari proofs | Best rival tested |
| --- | --- | ---: | ---: | --- |
| Standard chess | [matetrack #10+](docs/BENCHMARKS.md#standard-chess) | 10 s | **2,407 / 2,472** | 2,162 verified mate bounds · The Huntsman 1 |
| Atomic | [high200](docs/BENCHMARKS.md#atomic) | 60 s | **60 / 200** | 16 mate claims · Multi-Variant Stockfish |
| Antichess | [antichess-e3-v1](docs/BENCHMARKS.md#antichess-v1) | 10 min | **68 / 100** | 53 win claims · [varifish] |

Each search used one thread. These Atomic and Antichess runs used Syzygy
tables through five pieces. Every provari proof passed `provari check`
without tablebases.

On Antichess v1, 45 of varifish’s 53 claims and 44 of Fairy-Stockfish’s 51
came from tablebase scores. [Full results and settings](docs/BENCHMARKS.md)

<a name="quick-start"></a>

## Usage

In [this Atomic position][example], a **599-byte proof** shows that
**1. dxe5** wins within **11 moves**. After finding a win, `--shorten`
uses the remaining search budget to look for a shorter one.

Run in the extracted release directory (Git Bash on Windows).

```sh
sh fetch.sh . atomic atomic-model
fen="r1b1kbnr/ppp3pp/n4q2/3pppN1/1P1PP3/8/P1P2PPP/RNBQKB1R w KQkq - 0 1"
./provari prove "$fen" --shorten --nodes 2000000 --proofs win.pvr
./provari check win.pvr
./provari line win.pvr
```

`check` reads the winning side’s moves from the [`.pvr` file](docs/FORMAT.md),
generates every legal defence and reports `"valid":true` on success.
Default proofs need no networks or tablebases to verify. Use `line` to
explore the defences.

By default, `prove` searches Atomic for up to 10 seconds. A timeout is
inconclusive. For long searches, add [`--checkpoint run.ckpt`](docs/USAGE.md#pausing-and-resuming)
to save progress. To resume for up to another hour, run

```sh
./provari prove --checkpoint run.ckpt --seconds 3600 --proofs win.pvr
```

In Atomic and Antichess, the [tables of varibases](docs/USAGE.md#distance-tables)
tell the shortest win of every ending of up to five pieces. Give their folder to
`--tablebases`, with Syzygy’s if you have them.

Run `sh fetch.sh` for every game, or `sh fetch.sh . chess chess-model`
for the pair shared by [standard chess and Chess960](docs/USAGE.md#games).
Use `--variant chess` or `--variant chess960` to search them.
[`provari uci`](docs/USAGE.md#uci) returns `bestmove 0000` if it finds no win.

## Builds

Binaries are available for Windows x86-64, Linux x86-64 and ARM64
(glibc 2.34+), and macOS on Apple silicon.

With [Rust](https://rustup.rs), run `cargo build --release` and
`sh data/fetch.sh target/release`. See also the
[WebAssembly build](docs/USAGE.md#the-browser-build).

## Acknowledgements

- Niklas Fiekas wrote [shakmaty] and [shakmaty-syzygy].
- Network evaluation and Syzygy probing derive from [Atomic-Stockfish]
  and [varifish], both based on [Stockfish] (Copyright (C) 2004-2026
  The Stockfish developers).
- Standard chess and Chess960 use Stockfish’s NNUE, originally trained on
  [Leela Chess Zero data][lc0] under the [ODbL]. For native searches,
  provari teaches it further on proof numbers from its own searches.
- Atomic’s network is varifish’s, taught further on positions from provari’s
  own searches. varifish trained it on self-play data labelled by networks
  derived from Belzedar’s `atomic_run3b_e202_l05`.
- The other varifish networks use games played and scored by [Fairy-Stockfish]
  with networks by nishibuya (Three-check), Belzedar (Crazyhouse) and
  Fabian Fichter (Antichess). Antichess also used varifish self-play.

## License

provari and its networks are licensed under the [GNU GPL v3 or later](LICENSE).

[example]: https://solvedchess.com/atomic?fen=r1b1kbnr%2Fppp3pp%2Fn4q2%2F3pppN1%2F1P1PP3%2F8%2FP1P2PPP%2FRNBQKB1R%20w%20KQkq%20-%200%201#prove
[shakmaty]: https://github.com/niklasf/shakmaty
[shakmaty-syzygy]: https://github.com/niklasf/shakmaty-syzygy
[Stockfish]: https://github.com/official-stockfish/Stockfish
[Atomic-Stockfish]: https://github.com/Belzedar94/Atomic-Stockfish
[varifish]: https://github.com/aiorla/varifish
[varibases]: https://github.com/aiorla/varibases
[Fairy-Stockfish]: https://github.com/fairy-stockfish/Fairy-Stockfish
[lc0]: https://storage.lczero.org/files/training_data
[ODbL]: https://opendatacommons.org/licenses/odbl/odbl-10.txt
