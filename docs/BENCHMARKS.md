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

The [antichess-e3-v2 positions](../data/antichess-e3-v2.jsonl)
come from the `1.e3` solution based on Tolius's work. Each of
`1...b5`, `1...b6`, `1...c5` and `1...e6` contributes 35 varied
positions and seven challenge positions. White moves first in every
position. The reference N (`most`) is a verified upper bound in White
moves. It comes from the checked solution for `b5` and `c5` and from
independently checked proofs for `b6` and `e6`. A shorter proof can exist.

Each position got two searches from scratch. The blind search used
`--shorten` and received no bound. **Blind win** counts any checked win
and **Blind ≤ N** counts those within N. The last four columns compare
the final blind proof with N over the whole set. **Given N** counts
checked wins in the second search, with N supplied and shortening off.
Any winning move qualifies. The final win or improvement must occur by
the deadline. Writing and verifying the proof can finish later.

| Program | Set | Blind win | Blind ≤ N | Given N | Shorter | Equal | Longer | Missed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **provari 0.13.0**, varibases | Varied (60 s) | 136 / 140 | 123 / 140 | 127 / 140 | 75 | 48 | 13 | 4 |
| **provari 0.13.0**, varibases | Challenge (300 s) | 28 / 28 | 26 / 28 | 27 / 28 | 23 | 3 | 2 | 0 |
| **provari 0.13.0**, Syzygy | Varied (60 s) | 129 / 140 | 106 / 140 | 112 / 140 | 63 | 43 | 23 | 11 |
| **provari 0.13.0**, Syzygy | Challenge (300 s) | 21 / 28 | 17 / 28 | 19 / 28 | 14 | 3 | 4 | 7 |
| provari 0.10.0, varibases | Varied (60 s) | 135 / 140 | 125 / 140 | 129 / 140 | 76 | 49 | 10 | 5 |
| provari 0.10.0, varibases | Challenge (300 s) | 26 / 28 | 23 / 28 | 25 / 28 | 21 | 2 | 3 | 2 |
| provari 0.10.0, Syzygy | Varied (60 s) | 130 / 140 | 109 / 140 | 114 / 140 | 61 | 48 | 21 | 10 |
| provari 0.10.0, Syzygy | Challenge (300 s) | 22 / 28 | 13 / 28 | 22 / 28 | 10 | 3 | 9 | 6 |
| provari 0.9.0, Syzygy with pawns | Varied (60 s) | 119 / 140 | 73 / 140 | 95 / 140 | 33 | 40 | 46 | 21 |
| provari 0.9.0, Syzygy with pawns | Challenge (300 s) | 14 / 28 | 4 / 28 | 7 / 28 | 4 | 0 | 10 | 14 |

Both kinds of tables go up to five pieces. Those of
[varibases](USAGE.md#distance-tables) tell the moves to a win and take
20.4 GB. 0.10.0 read them in an earlier format of 28.6 GB with the same
distances. Syzygy's tell the outcome and the distance to the next
capture or pawn move and take 10.5 GB. **Syzygy with pawns** is their
endings with pawns alone (9.6 GB), the tables that 0.9.0 had.

Provari 0.9.0 with those selected the positions at 5, 60 and 300 seconds
and was then measured again on the fixed sets. Challenge favours its
late wins and misses at the full limit, so a later version gains more
there than on positions chosen without it. Requiring standalone proofs
for `b6` and `e6` favours positions it can prove. With varibases, blind
search in 0.13.0 won 35/35 each on `b5` and `e6` and 33/35 each on `b6`
and `c5` of varied. On challenge it won 7/7 each on `b5`, `b6`, `c5` and
`e6`. These scores describe the selected positions.

None of the 168 boards matched the 2,908 historical boards checked
before calibration. In the source tree, 16 varied and 15 challenge
positions share a family with earlier development data. Families group
positions by Black's non-forced choices. Use these results for comparisons
on this fixed workload. Independent validation needs fresh branches.

Grouping by the first six non-forced Black choices, including the
reply, gives 59 branches on varied and 12 on challenge. The seven
`b5` challenge positions share one early branch, as do the seven
`e6` positions. At eleven choices, `b5` has seven different paths
and `e6` splits six and one. Compare builds on the same set and time
limit. See the [earlier comparison](#antichess-v1) for rival results
on different positions.

The runs of December 2026 and of 2 January 2027 used a Ryzen 7 7700 with
SMT off, seven workers, one thread and 4 GiB per search, with
`antichess-f0223e0d8dbd.nnue`. The tables were varibases' 2,646 `dtw` files, or
[Lichess's](https://tablebase.lichess.ovh/tables/antichess/) for two to five
pieces: `2-3-4-5-giveaway`, the endings with pawns (1,386 WDL and 1,386 DTZ
files), and `2-3-4-5-pawnless` (1,260 of each). Every proof played to the end
and checked without tables.

- Input SHA-256 `ce06fa5ae20585026f8e7eae62f2df34eda9388162bfec9dee85d42309169317`
- x86-64-v3 executable of 0.13.0, built before its last changes, which leave these searches the same, SHA-256 `e3f1367143268ce8fa330585404e99f3b3b0f0416cc1a634f6c23c26c96c6b69`
- x86-64-v3 executable of 0.10.0, built before the change of its proof format, SHA-256 `2ecc60b04b4e3cc664d3c22b364e9993d175bacef58e0ea9d3574be7df371aa5`
- x86-64-v3 executable of 0.9.0, SHA-256 `0ed1a2ce9dfba1b2acf26a06ad59d361b7f7ff3dfc8c484a5e9d2e76a323dc06`

Run from the repository root with a fresh directory for the results.
Set `TABLES` to the folder of varibases' tables, or to Syzygy's two folders
with a colon between them, and put the network in the working directory. Use
Python 3 to split the inputs.

```sh
# varibases' tables: sh varibases/download.sh antichess tables dtw 5
mkdir antichess-v2
python3 - <<'POSITIONS'
import json
from pathlib import Path

rows = [json.loads(line) for line in Path("data/antichess-e3-v2.jsonl").read_text().splitlines()]
for name in ("varied", "challenge"):
    for mode in ("blind", "bounded"):
        with open(f"antichess-v2/{name}-{mode}.jsonl", "x") as out:
            for row in rows:
                if row["set"] == name:
                    task = {"id": row["id"], "fen": row["fen"]}
                    if mode == "bounded":
                        task["most"] = row["most"]
                    print(json.dumps(task), file=out)
POSITIONS
for name in challenge varied; do
    seconds=60
    if [ "$name" = challenge ]; then seconds=300; fi
    for mode in blind bounded; do
        prefix=antichess-v2/$name-$mode
        extra=
        if [ "$mode" = blind ]; then extra=--shorten; fi
        provari bench "$prefix.jsonl" --variant antichess --seconds "$seconds" \
            --memory 4096 --threads 1 --workers 7 --network antichess-f0223e0d8dbd.nnue \
            --tablebases "$TABLES" $extra --proofs "$prefix-proofs" --out "$prefix-results.jsonl"
        provari check --variant antichess --workers 1 --memory 49152 \
            "$prefix-proofs"/*.pvr > "$prefix-checks.jsonl"
    done
done
```

## Antichess v1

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

[high200](../data/high200.jsonl)
contains 200 positions with White to move. Atomic-Stockfish evaluated each
at +15 or higher after at least 100 million nodes without finding mate.
The selection favours positions that were hard for the screening engine.
Some may overlap with positions used to tune provari.

Each program searched each position once per limit on an Apple M2, with
four workers, 1 GB per search and Syzygy tables through five pieces.
On 2 January 2027, provari 0.13.0 used the tables for guidance and played
every win to the end. Every proof passed `provari check` without tables. The
other rows count mate claims from the original October 2026 engine runs.

| Program | 1 s | 10 s | 60 s |
|---|---:|---:|---:|
| **provari 0.13.0** | **20** | **40** | **60** |
| [varifish](https://github.com/aiorla/varifish) 0.1.0 | 5 | 8 | 15 |
| Atomic-Stockfish (38255c52) | 4 | 8 | 14 |
| Multi-Variant Stockfish (3851b9df) | 4 | 9 | 16 |

To repeat provari's row, use the 0.13.0 network and model next to the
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
