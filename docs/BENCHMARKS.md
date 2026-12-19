# Benchmarks

Each table names the builds tested. Each search used one thread.
Every provari win passed the independent `provari check`.
For engines, a claim is what the engine reported. Only the standard chess
table also counts independently verified engine bounds. PAR-2 averages the
time per position, charging twice the limit for each unsolved position.

## Standard chess

The 2,472 mates in 10 or more from
[matetrack at d2706860](https://github.com/vondele/matetrack/blob/d2706860/matetrack.epd)
ran for up to 10 seconds each, with 1 GB per search, no tables and seven
workers on a Ryzen 7 7700 with SMT off.

| Program | Verified (≤ 10 s) | Claimed | Best mate | PAR-2 |
|---|---:|---:|---:|---:|
| **provari dev (2026-12-15)** | **2,407** (97.4%) | 2,407 | **2,268** | **0.8 s** |
| The Huntsman 1 (136b8005) | 2,162 (87.5%) | 2,197 | 1,773 | 3.1 s |
| Stockfish (96b1f64e) | 1,698 (68.7%) | 1,729 | 1,319 | 7.0 s |

The time limit applies to finding the mate. Verification happens afterwards.
A claim counts as **verified** when independent evidence shows a win
within the claimed length, even if the proof follows a different line.
An unconfirmed claim may still be correct. **Best mate** counts reported
lengths at least as good as matetrack's reference, including unverified
engine claims. It does not establish optimality.

The provari x86-64-v3 executable had SHA-256
`a252d2819954fefe5d30eb127e274c874e71e22d2515efd9816a9a21e4aef298` and used
[`chess-f12a5c2e781c.nnue`](https://github.com/aiorla/varifish/releases/download/networks/chess-f12a5c2e781c.nnue).
Stockfish used
[`chess-cffaa7088d7d.nnue`](https://github.com/aiorla/varifish/releases/download/networks/chess-cffaa7088d7d.nnue).
The Huntsman ran with `Use NNUE` off. MateProver 0.3.0 proved 896 positions
with `--single-thread -M 1024 --time-limit 10 -z 126 -`.

To reconstruct the input with Python 3
from the linked EPD, keep its original line numbers and reverse the attacker
for negative mates.

```sh
python3 - <<'POSITIONS' > matetrack-m10.jsonl
import json, re
for i, line in enumerate(open("matetrack.epd"), 1):
    mate = int(re.search(r"\bbm #(-?\d+);", line)[1])
    if abs(mate) >= 10:
        fields = line.split()[:4]
        white = (fields[1] == "w") == (mate > 0)
        print(json.dumps({"id": f"m{i:04}", "fen": " ".join(fields) + " 0 1",
                          "attacker": "white" if white else "black", "best": abs(mate)}))
POSITIONS
provari bench --variant chess matetrack-m10.jsonl --seconds 10 --memory 1024 \
    --workers 7 --shorten --network chess-f12a5c2e781c.nnue \
    --proofs chess-proofs --out chess.jsonl
provari check --variant chess chess-proofs/*.pvr
```

The JSONL SHA-256 is `46093992c1bb156726a363b271e30c0f12e0d856b383e6d6ece3959b0ba3f10b`.
Use fresh output paths for each run. The commands reproduce the settings.
Newer builds and other hardware can give different results.

## Antichess

On 9–10 December 2026, the 100 forced White wins in
[antichess-e3-v1](https://github.com/aiorla/provari/blob/v0.8.0/data/antichess-e3-v1.jsonl)
([selection and hashes](https://github.com/aiorla/provari/blob/v0.8.0/data/antichess-e3-v1.manifest.json)) ran twice,
with and without tables. Each position had 10 minutes and 4 GB, with seven
workers on a Ryzen 7 7700 with SMT off. The suite samples 91 families from
Tolius's 1. e3 solution and gives equal weight to four difficulty bands.

| Program | With 5p Syzygy | PAR-2 | Without tablebases | PAR-2 |
|---|---:|---:|---:|---:|
| **provari dev (2026-12)** | **68 / 100** | **524.5 s** | **63 / 100** | **587.2 s** |
| [varifish](https://github.com/aiorla/varifish) dev (2026-12) | 53 / 100* | 652.1 s | 32 / 100* | 881.7 s |
| Fairy-Stockfish (47794413) | 51 / 100* | 681.1 s | 17 / 100* | 1051.9 s |

`*` Engine claims include 45 of 53 varifish wins and 44 of 51 Fairy-Stockfish
wins called at a tablebase score (thresholds 19,754 and 14,800 cp respectively).
All provari proofs played to the end and checked without tables.
LosingLoeser (f88e9e88) hit the 4 GB limit on all 100 positions in its table-free run.

All three programs in the Syzygy column used only the 1,386 pawned Lichess
`giveaway` WDL and DTZ files for 2–5 pieces. The provari x86-64-v3 build
had `--features antichess-tablebases` enabled. No Tolius or pawnless tables
were used. provari and varifish shared `antichess-f0223e0d8dbd.nnue`.
Fairy-Stockfish used `antichess-dd3cbe53cd4e.nnue`.

```sh
provari bench --variant antichess data/antichess-e3-v1.jsonl \
    --seconds 600 --memory 4096 --workers 7 --network antichess-f0223e0d8dbd.nnue \
    --tablebases GIVEAWAY_DIR --proofs antichess-proofs --out antichess.jsonl
provari check --variant antichess antichess-proofs/*.pvr
```

Omit `--tablebases` and change both output paths for the second run.
Leave `--tablebase-wins` off in both.

## Atomic

[high200](https://github.com/aiorla/provari/blob/v0.8.0/data/high200.jsonl)
contains 200 positions with White to move. Atomic-Stockfish evaluated each
at +15 or higher after at least 100 million nodes without finding mate.
The selection favours positions that were hard for the screening engine.
Some may overlap with positions used to tune provari.

Each program searched each position once per limit on an Apple M2, with
four workers, 1 GB per search and Syzygy tables through five pieces.
On 12 December 2026, provari 0.8.0 used the tables for guidance and played
every win to the end. Every proof passed `provari check` without tables. The
other rows count mate claims from the original October 2026 engine runs.

| Program | 1 s | 10 s | 60 s |
|---|---:|---:|---:|
| **provari 0.8.0** | **13** | **26** | **37** |
| [varifish](https://github.com/aiorla/varifish) 0.1.0 | 5 | 8 | 15 |
| Atomic-Stockfish (38255c52) | 4 | 8 | 14 |
| Multi-Variant Stockfish (3851b9df) | 4 | 9 | 16 |

To repeat provari's row, use the 0.8.0 network and model next to the
program. Replace `DIR` with the folder containing the Atomic WDL and DTZ files.

```sh
for seconds in 1 10 60; do
    provari bench data/high200.jsonl --seconds "$seconds" --memory 1024 \
        --threads 1 --shorten --workers 4 --tablebases DIR \
        --proofs "proofs-$seconds" --out "results-$seconds.jsonl"
    provari check --variant atomic "proofs-$seconds"/*.pvr --workers 4
done
```

The engines used `go movetime`, `Threads` 1, `Hash` 1024 and the same tables.
varifish and Atomic-Stockfish used Atomic-Stockfish's `atomic_run3b_e202_l05`.
