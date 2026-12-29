# Using provari

This guide explains every command and option of provari. For what provari
is and a quick start, see the [README](../README.md); for benchmark results and
how they were run, see [BENCHMARKS.md](BENCHMARKS.md).

- [Games](#games)
- [Proving a position](#proving-a-position)
- [Searching many positions](#searching-many-positions)
- [Checking proofs](#checking-proofs)
- [Exploring a proof](#exploring-a-proof)
- [Making a proof smaller](#making-a-proof-smaller)
- [Distance tables](#distance-tables)
- [UCI](#uci)
- [Evaluating positions](#evaluating-positions)
- [Proof files](#proof-files)
- [The browser build](#the-browser-build)

## Games

provari searches Atomic by default. `--variant chess`, `chess960`,
`3check` (Three-check), `crazyhouse` or `antichess` names another game for
`prove`, `bench`, `check` and `eval`; `line` and `refine` read the game from
the proof, and `uci` from `UCI_Variant`. Every game follows Lichess's rules.
The provability model is Atomic's alone. Standard chess, Chess960, Atomic and
Antichess accept Syzygy endgame tablebases via `--tablebases DIR[:DIR]` (WDL
and optional DTZ: `.rtbw`/`.rtbz` for chess and Chess960, `.atbw`/`.atbz` for
Atomic, `.gtbw`/`.stbw` and `.gtbz`/`.stbz` for Antichess). By default every
variant proves exact mates (or variant wins), using tablebases to refute
non-winning lines, enforce DTZ distance/50-move bounds, and play out winning
DTZ endgames into self-contained proofs (`"tablebases": 0`) that check without
tablebases; `--tablebase-wins` lets proofs end at tablebase wins instead. Each
game's search is guided by its network: Atomic's by provari's network and
model, chess, Three-check, Crazyhouse and Antichess by varifish's network for
the game, and Chess960 by chess's, each taken by its name from the working
directory or next to the program, where `fetch.sh` puts them (`fetch.sh [DIR
[WHAT...]]` also accepts individual names: `atomic`, `atomic-model`, `chess`,
`3check`, `crazyhouse`, `antichess`; `--network FILE` names another);
`--guide hand` searches without. In Atomic and Antichess, `--tablebases` also
takes [varibases' tables](#distance-tables) of the moves to a win. Building with
`--features antichess` adds the `serve` command, which keeps one Antichess
search ready for another program.

In Chess960 the king and rook castle from their own starting squares.
The root FEN in a proof keeps the castling rights in X-FEN or Shredder-FEN
notation (`HAha` for the rooks' files). Other games drop any castling
rights that require a king off the e-file or a rook outside a corner.

In Chess960, UCI writes castling as the king's move to its rook's square,
including in JSON progress lines. With a king on e1 and a rook on h1,
kingside castling is `e1h1` in Chess960 and `e1g1` in standard chess.

In Antichess, after a capture takes the last piece of one colour, it must be
that colour's turn. For example, `8/8/8/8/8/8/8/k7 w - - 0 1` is a win for
White. With Black to move, provari rejects the position, including at the
root of a proof.

## Proving a position

Each line must win for the attacker. In Antichess the attacker wins when
it is their turn and they have no pieces or no legal moves. In the other
games the attacker wins by checkmate, by exploding the defender's king in
Atomic or by giving a third check in Three-check. With `--tablebase-wins`,
a line may also end at a proven tablebase win for the attacker.

The 50-move rule applies in every game except Crazyhouse. No line of a
proof repeats a position. Any win counts. Use `--shorten` to look for
a shorter one.

`provari prove` says what it found: a win with its length and a longest line,
or that there is none, or, when its budget runs out first, the line the search
was on, the hardest it met. If the game is already over, it says how it ended.
If something goes wrong, such as a bad FEN or a proof it cannot write, it says
what on standard error and exits with 2.

On a terminal, provari updates the status line every second.

```
  4 s   836k nodes   181k/s  pn 2.1k (peak 7.4k)    1. d6 (3 left) Bg7 2. dxc7 (1 left) d5
```

After the elapsed time, nodes searched and nodes per second come the root's
proof number (`pn`) and the highest value reported in this search pass
(`peak`). The search uses proof numbers to choose which moves to explore.
They can rise or fall and do not tell you how much time remains. The line
shows how many defences are still open after each attacker move.

With `--json`, for programs, it prints a line of JSON instead: whether it
`found` a win, the win's length in moves (`mate`), the nodes searched, the
time taken, and the budgets it had; without a win, the root's proof and
disproof numbers (`root`). A game already over has `over` and `winner`, and
an error `error`. `--progress S` then prints a JSON line every S seconds on
standard error with the status line's numbers and more, and a search cut
short gives its line (`line`, in UCI notation) with the moves still open
where each was played (`open`). Keeping that line costs some time, so
without `--progress` a search keeps none.

| Option | Default | What it does |
|---|---|---|
| `--variant V` | `atomic` | The game: `atomic`, `chess`, `chess960`, `3check`, `crazyhouse` or `antichess`. |
| `--seconds S` | 10 | The time budget. |
| `--nodes N` | none | A node budget; with `--seconds`, whichever comes first. |
| `--memory MB` | from the budget | Each search's memory: 192 MB for 10 s, 1.5 GB for 60 s. |
| `--threads N` | 1 | Each search's threads, which share its memory; its default memory grows with them. |
| `--max-memory MB` | half the machine's memory | The most memory the searches may take together. |
| `--attacker white\|black` | the side to move | Whose win to prove. |
| `--most N` | none | Only wins in at most N moves (with `--tablebase-wins`, a tablebase win counts where reached). |
| `--shorten` | off | After a win, looks for shorter ones within the budget. |
| `--checkpoint PATH` | none | Save progress to `PATH` when `prove` stops unfinished and resume from it later. |
| `--checkpoint-every S` | none | Also save a checkpoint every S seconds while running (requires `--checkpoint`). |
| `--tablebases DIR` | none | Folders of tables, separated by `:` (`;` on Windows): Syzygy WDL/DTZ (`.rtbw`/`.rtbz`, `.atbw`/`.atbz`, `.gtbw`/`.stbw`/`.gtbz`/`.stbz`), and [varibases' tables](#distance-tables) for Atomic and Antichess (`.dtw.vbt`). |
| `--tablebase-wins` | off | Allow lines to end at tablebase wins. A proof that uses such an ending needs the tables to check it. |
| `--tablebase-playout M` | `auto` | For searches without a move bound, `auto` tries DTZ-guided play at the root and in selected small endings. Set a piece-count cap `N` or use `0` to disable playout while keeping refutations and bounds. |
| `--proofs PATH` | none | Where to write the proof (for `bench`, a folder). |
| `--out PATH` | | Where `bench` writes. |
| `--through N` | all | Run through position N of the same input, counting completed positions. |
| `--workers N` | 1 | Searches or checks at a time. |
| `--progress S` | 1 for the status line, else none | How often a search reports its progress, in seconds; 0 for never. |
| `--json` | off | Prints the result, and the progress, as JSON. |
| `--guide model\|network\|hand\|none` | the strongest available | What guides the search. |
| `--model FILE`, `--network FILE` | the game's own, by name in the working directory or next to the program | Another model or network. Atomic's network is one of varifish's (SFNNv20) pruned for provari, from provari's `networks` release, and a model is fitted to one network; another game's network is varifish's for it, from varifish's `networks` release. `data/networks.txt` names each game's, and `fetch.sh` downloads them; a search without its own says where to download it and searches without it (with the hand-crafted guide in Atomic). |
| `--seed S` | 0 | Varies the search, deterministically. |

### Pausing and resuming

Pass `--checkpoint FILE` to `provari prove` to save the search's full state
(table, proofs, move history, and Atomic's probe cache) whenever a search
stops before finishing — whether from `--seconds`, `--nodes`, full proofs,
`Ctrl+C`/`SIGTERM`, or while shortening (`--shorten`). Add
`--checkpoint-every S` to also write periodic checkpoints every `S` seconds
during long runs. Each write streams compressed data with a SHA-256 trailer
into a sibling temporary file and atomically renames it into place, so a crash
mid-write leaves any previous checkpoint intact.

With `--checkpoint`, the first `Ctrl+C` or `SIGTERM` unwinds the search
cleanly, saves the checkpoint, and exits with status 0 (`"paused": true` in
`--json`); a second signal terminates immediately. If a `--shorten` run stops
after finding a win, `--proofs` still receives the best proof found so far and
the checkpoint records the shortening state so resuming continues from the
next shorter bound.

To resume, repeat the command or use the short form:

```sh
provari prove --checkpoint run.ckpt --seconds 3600 --proofs win.pvr
```

When the FEN is omitted on resume, provari infers `--variant`, the root FEN,
`--attacker`, `--most`, and `--shorten` (including any in-progress shortening
state) from the checkpoint. `--seconds` and `--nodes` budget the additional
work of the new invocation; `--json` reports cumulative `nodes` and `ms`
alongside `"resumed": true`, `session_nodes`, and `session_ms`.

- **Threads and bounds**: `--threads` can change freely between runs (single-
  and multi-threaded tables convert on load). Switching between bounded
  (`--most`) and unbounded search keeps stored proofs and skips incompatible
  table entries, except that an unbounded checkpoint that already dropped
  short proofs cannot resume under `--most`.
- **Memory**: Resuming keeps the saved table size and refuses a `--memory`
  smaller than the checkpoint. When the saved proofs table is at least 160 MB,
  passing a larger `--memory` grows it losslessly, allowing a `proofs_full`
  checkpoint to continue with more memory.
- **Compatibility**: Checkpoints are ephemeral scratch files tied to the
  current `provari` version (unlike archival `.pvr` proofs). Resuming also
  requires matching variant, root position, attacker, and `--tablebase-wins`
  mode, the same Syzygy WDL tablebase set when `--tablebase-wins` was used,
  and at least the [varibases tables](#distance-tables) that the checkpoint
  used. Use distinct paths for `--checkpoint` and `--proofs`.

## Searching many positions

`provari bench` reads a JSON-lines file, a position on each line:

```json
{"id": "q1", "fen": "r1b1kbnr/ppp3pp/n4q2/3pppN1/1P1PP3/8/P1P2PPP/RNBQKB1R w KQkq - 0 1"}
```

with an optional `attacker` and `most`. Use a unique string ID for each
position. With `--proofs DIR`, use a single filename per ID. Avoid `.`,
`..` and IDs containing `/`, `\`, `:` or a null character. The `ID.pvr`
names must be distinct on that filesystem. For example, `Q1` and `q1`
conflict on a case-insensitive disk. Provari checks every ID before the
first search, even with `--through` or on resume.

With `--out results.jsonl`, keep `results.jsonl.run.json` beside
the results. It records SHA-256 hashes of the input, executable, network,
model and settings. Each new result carries the run's `run_sha256`. When the
whole suite finishes, the manifest also records the results' SHA-256.

Repeat the command to resume. For batches, keep the input file unchanged
and increase `--through`, for example from 100 to 200. A changed run,
damaged results or older output without a manifest needs a new `--out`
and a fresh proof directory. Only one writer may use an output at a time.
Keep tablebase files fixed throughout a run. The manifest records the
configured tablebase paths without reading the entire collection.

## Checking proofs

`provari check` replays each proof, generating every defence itself, with
the rules of [shakmaty](https://github.com/niklasf/shakmaty) and none of the
search's code. It prints a JSON line for each proof with `valid`: true,
false, or null when it cannot check it (tablebases missing, or past its
limits, such as `--seconds S` per proof). It exits with 1 unless every proof
is valid. It reads every game's proofs, and `--variant V` also refuses one
of another game; `--tablebases DIR` gives it Syzygy WDL tables (`.rtbw`,
`.atbw`, `.gtbw`/`.stbw`), for proofs whose lines end at them (`--tablebase-wins`).
On 64-bit systems the checker maps the files as it needs them. Keep the
files on reliable storage and leave them unchanged during search and verification.

Antichess can use partial Syzygy sets to guide search. With `--tablebase-wins`
a proof can stop only up to the largest piece count with every WDL material
from two pieces up, including both pawned and pawnless tables. For instance,
complete 2–4 piece WDL plus partial 5-piece WDL allows stops through four pieces.
DTZ files are optional.

For a valid proof, `highest_counter` gives a halfmove counter: the root is won
within the proof's moves at any counter up to it. It is `null` in Crazyhouse.
A check walks at most 50 million positions, which take up to 10 GB. For larger
proofs, `--memory MB` sets the memory its walks may take, 5,000 positions a MB,
shared among `--workers`.

## Exploring a proof

`provari line PROOF [MOVES]` shows, after the moves given (SAN or UCI), the
proof's move, every defence with the moves it lasts, and a longest line. It
reads every game's proofs; `--tablebases DIR` gives it the proof's game's Syzygy tables.
`--pgn FILE` writes the proof's tree for a PGN viewer, and `--until N` stops
its lines once the proof wins within N moves, which keeps the tree small.

## Making a proof smaller

`provari refine PROOF --out REFINED.pvr --nodes N` makes a proof smaller:
where its subproofs are largest first, it searches the winning side's other
moves and keeps one whose proof comes out smaller, if the whole proof still
holds and shrinks. `--nodes N`, `--seconds S` or both budget all its
searches together; nodes alone repeat a run exactly. `--objective size`, the
default, makes the proof's tree smaller, its positions counted along every
line; `--objective positions` the distinct positions it lists. It reads
every game's proofs, from either side's move, searches with the game's own
search, writes them again, and prints what changed as a JSON line. The
searches accept `--seed`, `--network` and `--guide` as in `prove`. Atomic
also accepts `--model`.

In chess, Chess960, Atomic and Antichess, use `--tablebases DIR` to guide
the search. A self-contained proof stays self-contained unless you pass
`--tablebase-wins`. If the input already ends lines at tablebase wins,
supply those tables for refinement. [Distance tables](#distance-tables) tell a
win at once, but its proof takes time to write, so each position in it counts
as a node. Check the refined proof like any other.

## Distance tables

For Antichess and Atomic, provari reads the tables of
[varibases](https://github.com/aiorla/varibases) that tell the distance to a
win. A table covers one ending, such as `KRPvK.atomic.dtw.vbt`, and tells for
each position in how many moves the side to move wins or loses with best play,
or that it is a draw. Its `download.sh` gets those of all endings of up to five
pieces, 3.7 GB (145 files) for Atomic and 28.6 GB (2,646 files) for Antichess, or
269 MB (714 files) up to four. varibases can also make them. It has `.wdl.vbt`
files too, which only tell who wins. Provari does not need them.

```sh
sh varibases/download.sh atomic tables dtw 5
./provari prove --tablebases tables "$fen" --proofs win.pvr
```

Give the folder to `--tablebases`, with others if you have them. The search
then knows the shortest win of every position in the tables, and which have
none, also with `--most`. Its proofs play these wins out to the end, so
`check` and `line` need no tables. They take only folders that hold Syzygy's.
A long win's proof can take longer to write than the win took to find. Two of
Atomic's wins in 50 moves took 2 and 5 seconds, for files of 0.1 and 0.3 MB.
Without `--proofs` the search only follows a longest line, which is quick,
unless `--tablebase-wins` lets lines end at Syzygy's tables.

The tables do not know the 50-move rule. Where a win could run into it, the
search goes on. In Atomic it asks Syzygy's tables first, if you have them too.

The files need not fit in memory. A search reads only parts of them, which the
system keeps in memory while there is room. Every ending that a table's captures
and promotions lead to needs its table too, as the proof of a win may go through
it. Otherwise provari names the missing one and stops.

## UCI

`provari uci` makes provari an engine for chess GUIs, of the game that
`UCI_Variant` names: `atomic`, `chess`, `chess960`, `3check`,
`crazyhouse` or `antichess`, chess with `UCI_Chess960` on being Chess960,
as GUIs ask for it. `--variant V` sets the initial game. A custom network
(`--network FILE`) guides that game alone, with chess's network also used
for Chess960. Other games take their own defaults, as `prove` does.

You can install just the files for the games you play. The first `go` loads
the selected game's guide, which counts against that search's time limit.
Consecutive searches reuse the same files. If a default file is missing,
provari warns and searches without it where possible. If a guide cannot
load, for example when an Atomic model needs a missing network, provari
reports why in an `info string`, sends `bestmove 0000` and stays available
for other games.

Each `go` searches for a win as `provari prove` does, limited by `mate N`, `nodes`,
`movetime` or the clock, or with `infinite` until `stop`. A win is reported
as a mate (`score mate N`), or as a tablebase win (`score cp`, 20000 less the
line's plies) when its lines may end in the tablebases, which under `mate N`
they never do: that search plays tablebase wins out. Without a win the
best move is `0000`, and an `info string` says why. While it searches, every
second (`--progress S`), it sends the time, the nodes, their speed, how full
its memory is, and the root move it has searched most (`currmove`). An
`info string` gives the proof number, its peak and the line as `provari prove`
shows them. With `UCI_ShowCurrLine` it also sends the line in UCI notation
(`currline`).

| Option | Default | What it does |
|---|---|---|
| `Hash` | 1024 | Each search's memory in MB. |
| `Threads` | 1 | Each search's threads, which share its memory. |
| `SyzygyPath` | empty | The tablebases' folders, separated by `:` (`;` on Windows): Syzygy's for chess, Atomic and Antichess, and [varibases' tables](#distance-tables) for the last two. |
| `TablebaseWins` | false | Allow tablebase endings (`score cp`, 20000 minus the line's plies). A win played to the end gets `score mate N`. The command `go mate N` always requires a win played to the end. |
| `TablebasePlayout` | `Auto` | DTZ-guided mate playout: `Auto`, `0` (off), or a piece-count cap (`3`–`7`). |
| `Attacker` | `Mover` | Whose win to search for: `Mover`, `White` or `Black`. |
| `Shorten` | false | After a win, looks for shorter ones and reports each. |
| `UCI_ShowCurrLine` | false | Sends the line being searched (`currline`). |
| `UCI_Chess960` | false | Plays Chess960 where `UCI_Variant` is chess, and writes every castling as the king's move to its rook's square, as Chess960's GUIs read it. |
| `UCI_Variant` | `atomic`, or `--variant`'s | The game: `atomic`, `chess`, `chess960`, `3check`, `crazyhouse` or `antichess`. |

## Evaluating positions

`provari eval [--variant V] NETWORK < FENS` reads a FEN a line and prints the
network's evaluation of each for the side to move. Atomic and Antichess
accept whole networks and networks pruned for provari. Chess, Chess960,
Three-check and Crazyhouse use whole networks. Chess960 uses the chess
network.

## Proof files

Every game's proofs are written in the format of [FORMAT.md](FORMAT.md),
version 3, as `NAME.pvr`: only the attacker's moves, compressed, as the
checker generates the defences itself. Proofs in version 2, which provari
0.6.0 to 0.9.0 write, are read too. Those releases cannot read version 3.

## The browser build

For the browser, `web/build.sh` builds the WebAssembly version into
`web/dist` (or the folder given last), with `web/worker.js`, which runs it in
a page's worker and a search's other threads in workers of their own. One
module proves every game; a page's worker loads one game (`load`'s `game`,
Atomic by default) and the files the build gives it:

```sh
web/build.sh --network atomic=data/network-3d76258c556c.nnue \
    --model data/model-51be8f472304.json --tablebases DIR \
    --network chess=data/chess-c4ea7c94357a.nnue \
    --network chess960=data/chess-c4ea7c94357a.nnue \
    --network 3check=data/3check-ae396b7e8123.nnue \
    --network crazyhouse=data/crazyhouse-b39a7a9b9831.nnue \
    --network antichess=data/antichess-f0223e0d8dbd.nnue \
    [--share DIR]... [OUT]
```

Here with the files `data/fetch.sh` fetches, as `data/networks.txt` names
them: Atomic's network and model, as `prove` takes them, and the 3-4 piece
tables from DIR, in a folder named after their contents, which the worker
fetches all at once when a proof or a search first needs them; and for
chess, Chess960 (chess's network), Three-check, Crazyhouse and Antichess,
varifish's network for the game, whose search it guides, as `--network`
does. A game without a network is searched without one. With `--share DIR`,
a folder served beside the build's (varifish's build for a game, say), a
file whose bytes are already there is named there rather than copied, so
that a browser fetches it once for both. `manifest.json`
names each game's files under `games`. The threads share memory, which
browsers allow only on a cross-origin isolated page (served with
`Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: require-corp`). The build needs clang for
zstd's C code, `rustup target add wasm32-wasip1-threads` and
`rustup component add llvm-tools`. `node web/compare.mjs` checks that the
manifest lists the same games as the native engine's `UCI_Variant`, then
compares the browser and native builds for each game, with the worker
running in Node (`web/node.mjs`).
