// Checks the browser build against the native one: the same searches with
// node budgets, so that both repeat exactly, must find the same wins in the
// same nodes and write the same moves; each proof must pass the other
// build's checker; the page's view of a proof must agree with `provari
// line`, move by move along a longest line, and its PGN tree with
// `provari line --pgn`; searches limited to short wins must agree too, and
// so must shortening a win, each shorter win's proof handed over valid, and
// a win for the side not to move; and the same for every other game the
// build proves, each in a worker of its own. Threads must prove again what one thread
// proves, each proof passing both checkers, and a thread that traps must say
// so to the page. A search that the page stops must reply at once, its
// threads' workers closing, as each must once its search ends. The largest
// search a page asks for must get all its memory, in every game, and where
// the browser has less, as much as there is.
// Searches that find no win must estimate the same of what they still need.
// It reports the speeds, and checks that the worker gives a browser without
// relaxed SIMD the plain build. The build runs in the worker, as a page runs
// it, under Node (node.mjs).
// Usage, after web/build.sh and a native release build:
//   node web/compare.mjs [NODES] [DIR] [BUILD]
// where DIR is web/build.sh's output, web/dist by default, and BUILD the
// manifest's build: wasm (the plain one, by default) or relaxed.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import vm from "node:vm";
import { zstdDecompressSync } from "node:zlib";
import { BrowserWorker } from "./node.mjs";

const nodes = Number(process.argv[2] ?? 2_000_000);
const dist = process.argv[3] ?? new URL("./dist/", import.meta.url).pathname;
const native = new URL("../target/release/provari", import.meta.url).pathname;
const manifest = JSON.parse(readFileSync(join(dist, "manifest.json"), "utf8"));
const atomic = manifest.games.atomic;
const build = process.argv[4] ?? "wasm";
const memory = 256;

// The package lists every public game, even those built without a network.
const uci = execFileSync(native, ["uci"], { input: "uci\nquit\n", encoding: "utf8" });
const variants = uci.split(/\r?\n/).find(line => line.startsWith("option name UCI_Variant "));
assert(variants, "native UCI_Variant missing");
const games = variants.split(" var ").slice(1).sort();
assert.deepEqual(Object.keys(manifest.games).sort(), games, "packaged games vs UCI_Variant");

// The worker's choice, with and without relaxed SIMD.
const worker = readFileSync(new URL("./worker.js", import.meta.url), "utf8");
const choice = (validates) => {
  const context = vm.createContext({ WebAssembly: { validate: () => validates }, TextDecoder, TextEncoder });
  vm.runInContext(worker, context);
  return context.chosen(manifest);
};
const choices = [choice(true), choice(false)];
const chooses = choices[0] === (manifest.relaxed ?? manifest.wasm) && choices[1] === manifest.wasm;
console.log(`the worker chooses ${choices.join(" with relaxed SIMD, ")} without: ${chooses ? "right" : "WRONG"}`);
// The worker's memory caps (4 GB for a search, 1 GB for browsing) and
// unsigned 32-bit pointers above 2 GB, which WebAssembly passes as signed i32.
const pointers = (() => {
  const high = 0x8000_0100;
  const signed = high | 0;
  const maxes = [];
  const offsets = [];
  const backing = {};
  function FakeUint8Array(arg, offset, len) {
    if (arg === backing) {
      offsets.push(offset);
      return { set() {}, slice: () => new Uint8Array(len) };
    }
    return new Uint8Array(arg, offset, len);
  }
  function FakeDataView(arg) {
    if (arg !== backing) return new DataView(arg);
    return {
      setUint32: (offset) => offsets.push(offset),
      setBigUint64: (offset) => offsets.push(offset),
      getUint32: (offset) => {
        offsets.push(offset);
        return offset === high ? high + 8 : 0;
      },
    };
  }
  const context = vm.createContext({
    crossOriginIsolated: true,
    TextDecoder,
    TextEncoder,
    Uint8Array: FakeUint8Array,
    DataView: FakeDataView,
    crypto,
    performance,
    console,
    WebAssembly: {
      Memory: function (desc) {
        maxes.push(desc.maximum / 16);
        return { buffer: backing };
      },
      Module: {
        imports: () =>
          ["environ_sizes_get", "random_get", "clock_time_get", "fd_write"].map((name) => ({
            module: "wasi_snapshot_preview1",
            name,
            kind: "function",
          })),
      },
      RuntimeError: WebAssembly.RuntimeError,
    },
  });
  vm.runInContext(worker, context);
  context.sharedMemory(1, true);
  context.sharedMemory(1, false);
  vm.runInContext(`memory = sharedMemory(1, true); provari = { alloc: () => ${signed}, release() {} };`, context);
  const [putPtr] = context.put(new Uint8Array(4));
  context.take(BigInt(high) | (4n << 32n));
  const imp = context.imports({}, {
    progress: () => {
      throw new RangeError("boom");
    },
    found: () => {},
  });
  imp.wasi_snapshot_preview1.environ_sizes_get(signed, signed);
  imp.wasi_snapshot_preview1.random_get(signed, 4);
  imp.wasi_snapshot_preview1.clock_time_get(0, 0, signed);
  imp.wasi_snapshot_preview1.fd_write(1, signed, 1, signed);
  let threw = false;
  try {
    imp.provari.progress(signed, 4);
  } catch {
    threw = true;
  }
  const unwound = vm.runInContext("unwound", context);
  return maxes[0] === 4096 && maxes[1] === 1024 && putPtr === high &&
    offsets.length > 0 && offsets.every((offset) => offset >= high) && threw && unwound;
})();
console.log(`the worker handles >2 GB pointers and caps: ${pointers ? "right" : "WRONG"}`);
const positions = [
  "rnbqkb1r/1pp1n1pp/p2p4/3P1pN1/4p2P/2N5/PPP1PPP1/R1BQKB1R w KQkq - 0 1",
  "r1b1kbnr/ppp3pp/n4q2/3pppN1/1P1PP3/8/P1P2PPP/RNBQKB1R w KQkq - 0 1",
  "rnbq1knr/p2pp2p/2p2ppb/1p2P1N1/3P4/2N5/PPP2PPP/R1BQKB1R w KQ - 0 1",
  "rnbqkbnr/pp1p4/2p2pp1/3Np2p/3PPB2/5N2/PPP2PPP/R2QKB1R w KQkq - 0 1",
  "rn1qkbnr/ppp3pp/3pb3/3P1pN1/4p3/2N5/PPP1PPPP/R1BQKB1R w KQkq - 0 1",
];

const decoder = new TextDecoder();
const encoder = new TextEncoder();

/** Asks a worker as a page does, each answer by its request's id, and passes what else it says to `heard`. */
function asker(worker, heard) {
  const pending = new Map();
  let next = 0;
  worker.onmessage = ({ data }) => {
    if (data.id === undefined) {
      heard(data);
      return;
    }
    const { resolve, reject } = pending.get(data.id);
    pending.delete(data.id);
    if (data.error === undefined) resolve(data.result);
    else reject(new Error(data.error));
  };
  return (type, payload = {}) =>
    new Promise((resolve, reject) => {
      const id = next++;
      pending.set(id, { resolve, reject });
      worker.postMessage({ id, type, ...payload });
    });
}

// The proofs a shortening search hands over, one for each shorter win.
const handed = [];
// The worker, as a page starts it, answering requests by id.
const page = new BrowserWorker(new URL("./worker.js", import.meta.url));
const request = asker(page, ({ found }) => found !== undefined && handed.push(found));
const must = (reply) => {
  if (reply.error) throw new Error(reply.error);
  return reply;
};

// Browsing without a proof takes its rules from the worker's game. The
// same castle is written differently in chess and Chess960.
const castle = "4k3/8/8/8/8/8/8/4K2R w K - 0 1";
const castled = "4k3/8/8/8/8/8/8/5RK1 b - - 1 1";
const examples = {
  atomic: ["rnbqkb1r/pppppppp/5n2/4N3/8/8/PPPPPPPP/RNBQKB1R w KQkq - 2 2", "e5d7",
    "rn3b1r/ppp1pppp/5n2/8/8/8/PPPPPPPP/RNBQKB1R b KQ - 0 2"],
  chess: [castle, "e1g1", castled],
  chess960: [castle, "e1h1", castled],
  "3check": ["4k3/8/8/8/8/8/q7/4K3 b - - 3+1 0 1", "a2a1", "4k3/8/8/8/8/8/8/q3K3 w - - 3+0 1 2"],
  crazyhouse: ["4k3/8/8/8/8/8/8/4K3[Pn] w - - 7 30", "P@e4", "4k3/8/8/8/4P3/8/8/4K3[n] b - - 0 30"],
  antichess: ["7k/P7/8/8/8/8/8/7r w - - 0 1", "a7a8k", "K6k/8/8/8/8/8/8/7r b - - 0 1"],
};

async function checkPosition(ask, game) {
  const [fen, uci, after] = examples[game];
  const here = await ask("position", { fen });
  assert.equal(here.value, null, `${game} without a proof`);
  assert.equal(here.moves.find((move) => move.uci === uci)?.fen, after, `${game} after ${uci}`);
}

// Ask every worker for the same build and check what it actually loaded.
const base = pathToFileURL(join(dist, "/")).href;
const selected = build === "relaxed" ? manifest : { ...manifest, relaxed: undefined };
async function loadGame(ask, game, stop) {
  const loaded = await ask("load", { base, manifest: selected, game, search: true, stop });
  if (loaded.build !== manifest[build]) {
    throw new Error(`${game} loaded ${loaded.build}, expected ${manifest[build]}`);
  }
  console.log(`checking ${loaded.build} for ${game}`);
  await checkPosition(ask, game);
  return loaded;
}

// The page's word that stops a search, 1 to stop it.
const stop = new Int32Array(new SharedArrayBuffer(4));
const loaded = await loadGame(request, "atomic", stop.buffer);
// A thread that fails leaves its search waiting.
const failures = new BroadcastChannel(loaded.channel);
failures.onmessage = ({ data }) => {
  console.log(`a thread failed: ${data}`);
  process.exit(1);
};
const tables = join(dist, atomic.tables_folder || "tables");

const moves = (proof) => zstdDecompressSync(proof.subarray(proof.indexOf(10) + 1));
const same = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
/** Whether two estimates agree but for the last digits of the builds' logarithms, or there is neither. */
const alike = (a, b) => {
  if (a === undefined || b === undefined) return a === b;
  const near = (x, y, off) => x === y || (x !== null && y !== null && Math.abs(x - y) <= off);
  return ["low", "left", "high", "horizon"].every((key) => near(a[key], b[key], 1 + 1e-6 * b[key])) &&
    near(a.won, b.won, 0.0011) && near(a.refuted, b.refuted, 0.0011) &&
    a.wins.length === b.wins.length && a.wins.every((chance, i) => near(chance, b.wins[i], 0.0011));
};
const chance = (estimate) => estimate === undefined ? "none" : estimate.won;
const scratch = mkdtempSync(join(tmpdir(), "provari-compare-"));
// A build without tables is checked against native searches without them.
const withTables = atomic.tables.length > 0 ? ["--tablebases", tables] : [];
const inputs = [...withTables, "--network", join(dist, atomic.network), "--model", join(dist, atomic.model)];
const run = (...args) => JSON.parse(execFileSync(native, args));

/** Walks a longest line of the open proof, asking the page's view and `provari line` at each step. */
async function lines(file, root, longest) {
  let fen = root;
  for (let ply = 0; ply <= longest.length; ply += 1) {
    const here = await request("position", { fen });
    if (here.outcome !== null) return here.value === 0;
    const theirs = run("line", file, longest.slice(0, ply).join(" "), ...withTables);
    if (theirs.error !== undefined || here.value !== theirs.moves) return false;
    if (here.proof_move !== undefined && here.proof_move !== longest[ply]) return false;
    if (here.tablebase) return ply === longest.length;
    const next = here.moves.find((move) => move.uci === longest[ply]);
    if (next === undefined) return false;
    fen = next.fen;
  }
  return false;
}

let ok = chooses && pointers;
const rates = [];
// The positions one thread proves, for the threads to prove again.
const proven = [];
for (const [i, fen] of positions.entries()) {
  // A search cut short gives the line it stopped on, which it keeps while it
  // reports: here every 1,000 seconds, so never. And what it still needs.
  const search = { fen, nodes, memory_mb: memory, progress: 1000, estimate: true };
  const ours = must(await request("prove", { request: search }));
  const proof = ours.proof;
  if (ours.found) proven.push(fen);
  const nativeProof = join(scratch, `native-${i}.pvr`);
  const theirs = run("prove", fen, "--json", "--progress", "1000", "--nodes", String(nodes), "--memory", String(memory),
    "--estimate", "final", ...inputs, "--proofs", nativeProof);
  const agree = ours.found === theirs.found && ours.nodes === theirs.nodes && (ours.mate ?? null) === (theirs.mate ?? null) &&
    same(ours.line ?? [], theirs.line ?? []) && alike(ours.estimate, theirs.estimate);
  let checks = "";
  if (proof) {
    const webProof = join(scratch, `web-${i}.pvr`);
    writeFileSync(webProof, proof);
    const nativeBytes = readFileSync(nativeProof);
    const sameMoves = same(moves(proof), moves(nativeBytes));
    const byNative = run("check", webProof, ...withTables);
    const byWeb = await request("check", { proof: nativeBytes });
    const opened = await request("open", { proof });
    const view = opened.mate === ours.mate && (await lines(webProof, opened.root, opened.longest));
    const tree = decoder.decode((await request("pgn")).pgn);
    const nativePgn = join(scratch, `native-${i}.pgn`);
    run("line", webProof, ...withTables, "--pgn", nativePgn);
    const samePgn = tree === readFileSync(nativePgn, "utf8");
    checks = `, same moves ${sameMoves}, checked ${byNative.valid}/${byWeb.valid}, ` +
      `page view ${view} along ${opened.longest.length} plies, same PGN ${samePgn}`;
    ok &&= sameMoves && byNative.valid && byWeb.valid && view && samePgn;
  }
  ok &&= agree;
  rates.push(ours.ms / theirs.ms);
  console.log(`${i}: found ${ours.found}/${theirs.found}, nodes ${ours.nodes}/${theirs.nodes}, ` +
    `mate ${ours.mate}/${theirs.mate}, estimate ${chance(ours.estimate)}/${chance(theirs.estimate)}, ` +
    `${ours.ms}/${theirs.ms} ms${checks}`);
}
// Searches limited to wins in at most so many attacker moves.
for (const [fen, most] of [[positions[1], 13], [positions[1], 9], [positions[2], 20]]) {
  const ours = must(await request("prove", { request: { fen, nodes, memory_mb: memory, most } }));
  const theirs = run("prove", fen, "--json", "--nodes", String(nodes), "--memory", String(memory), "--most", String(most),
    ...inputs);
  const agree = ours.found === theirs.found && ours.nodes === theirs.nodes &&
    (ours.mate ?? null) === (theirs.mate ?? null) && (ours.refuted ?? false) === (theirs.refuted ?? false);
  ok &&= agree && (!ours.found || ours.mate <= most);
  console.log(`most ${most}: found ${ours.found}/${theirs.found}, refuted ${ours.refuted ?? false}/${theirs.refuted ?? false}, ` +
    `nodes ${ours.nodes}/${theirs.nodes}, mate ${ours.mate}/${theirs.mate}`);
}
// Shortening a win: the same lengths, passes and nodes as natively, every
// proof handed over valid and each shorter than the one before, the later
// ones at progress lines.
const header = (bytes) => JSON.parse(decoder.decode(bytes.subarray(0, bytes.indexOf(10))));
// The page's search goes on from the first proof it handed over, the native one
// from the length it searched. Where that is longer the two search differently,
// and need only settle on the same shortest win.
const shortened = (ours, theirs) => ours.first_mate === theirs.first_mate
  ? ours.nodes === theirs.nodes && ours.passes === theirs.passes && ours.shortest === theirs.shortest &&
    (ours.mate ?? null) === (theirs.mate ?? null)
  : ours.first_mate < theirs.first_mate && (!ours.shortest || !theirs.shortest || ours.mate === theirs.mate);
for (const fen of [positions[0], positions[1]]) {
  handed.length = 0;
  const ours = must(await request("prove", { request: { fen, nodes, memory_mb: memory, shorten: true, progress: 0.05 } }));
  const theirs = run("prove", fen, "--json", "--nodes", String(nodes), "--memory", String(memory), "--shorten", ...inputs);
  const lengths = handed.map((proof) => header(proof).moves);
  let valid = true;
  for (const proof of handed) valid &&= (await request("check", { proof })).valid === true;
  const shrinking = lengths.every((length, i) => i === 0 || length < lengths[i - 1]);
  const agree = ours.found === theirs.found && shortened(ours, theirs) &&
    (!ours.found || (valid && shrinking && lengths[0] === ours.first_mate && lengths.at(-1) >= ours.mate));
  ok &&= agree;
  console.log(`shorten: found ${ours.found}/${theirs.found}, mate ${ours.first_mate}->${ours.mate}/` +
    `${theirs.first_mate}->${theirs.mate}, passes ${ours.passes}/${theirs.passes}, shortest ${ours.shortest}/` +
    `${theirs.shortest}, nodes ${ours.nodes}/${theirs.nodes}; handed over ${lengths.join(" ")}, valid ${valid}`);
}
// Qf7 forces either pawn reply into the tables. The first handoff and
// final proof must both respect the one-move bound, even with a mate in two.
if (atomic.tables.includes("KQvKP.atbw")) {
  const fen = "7k/p7/8/8/8/8/5Q2/K7 w - - 1 1";
  handed.length = 0;
  const ours = must(await request("prove", {
    request: { fen, nodes: 1000, memory_mb: memory, most: 1, shorten: true, tablebase_wins: true },
  }));
  let valid = ours.mate === 1 && handed.length === 1;
  for (const proof of [...handed, ours.proof]) {
    valid &&= header(proof).moves === 1 && (await request("check", { proof })).valid === true;
  }
  ok &&= valid;
  console.log(`tablebase win in one, handed and checked: ${valid}`);
}
// A win for the side not to move: White's, after its first move in the first
// position. The same search and moves as natively, each proof passing the
// other's checker, and the page's view naming White and following the proof.
{
  const fen = "rnbqkb1r/1pp1nNpp/p2p4/3P1p2/4p2P/2N5/PPP1PPP1/R1BQKB1R b KQkq - 1 1";
  const ours = must(await request("prove", { request: { fen, attacker: "white", nodes, memory_mb: memory } }));
  const proof = ours.proof;
  const nativeProof = join(scratch, "native-attacker.pvr");
  const theirs = run("prove", fen, "--json", "--attacker", "white", "--nodes", String(nodes), "--memory", String(memory),
    ...inputs, "--proofs", nativeProof);
  let agree = ours.found && theirs.found && ours.nodes === theirs.nodes && ours.mate === theirs.mate &&
    ours.attacker === "white" && theirs.attacker === "white";
  if (agree) {
    const webProof = join(scratch, "web-attacker.pvr");
    writeFileSync(webProof, proof);
    const nativeBytes = readFileSync(nativeProof);
    const opened = await request("open", { proof });
    agree = same(moves(proof), moves(nativeBytes)) &&
      run("check", webProof, ...withTables).valid === true &&
      (await request("check", { proof: nativeBytes })).valid === true &&
      opened.attacker === "white" && (await lines(webProof, opened.root, opened.longest));
  }
  ok &&= agree;
  console.log(`attacker: White to win with Black to move, found ${ours.found}/${theirs.found}, ` +
    `nodes ${ours.nodes}/${theirs.nodes}, mate ${ours.mate}/${theirs.mate}, ${agree ? "agree" : "DISAGREE"}`);
}
// Defender-root Atomic probe cut short by a node budget: native (262K eval
// cache) and WebAssembly (32K eval cache) must agree on nodes, root numbers,
// and stopped line.
{
  const fen = "rnb1kbnr/pp2p1pp/2pq1p2/3p2N1/4P3/2N5/PPPP1PPP/R1BQKB1R w KQkq - 0 1";
  const ours = must(await request("prove", {
    request: { fen, attacker: "black", nodes: 532, memory_mb: 32, progress: 1000 },
  }));
  const theirs = run("prove", fen, "--json", "--attacker", "black", "--nodes", "532",
    "--memory", "32", "--progress", "1000", ...inputs);
  const agree = ours.found === theirs.found && ours.nodes === theirs.nodes &&
    same(ours.root ?? [], theirs.root ?? []) && same(ours.line ?? [], theirs.line ?? []);
  ok &&= agree;
  console.log(`defender probe: found ${ours.found}/${theirs.found}, nodes ${ours.nodes}/${theirs.nodes}, ` +
    `root ${JSON.stringify(ours.root)}/${JSON.stringify(theirs.root)}, ${agree ? "agree" : "DISAGREE"}`);
}
// Games already over, a king exploded and a stalemate: not searched, both
// say how each ended.
for (const fen of ["rnbq1bnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQ - 0 1", "k7/8/1Q6/8/8/8/8/6K1 b - - 0 1"]) {
  const ours = must(await request("prove", { request: { fen, nodes, memory_mb: memory } }));
  const theirs = run("prove", fen, "--json", "--nodes", String(nodes), "--memory", String(memory), ...inputs);
  ok &&= !ours.found && ours.nodes === 0 && ours.over === theirs.over && ours.winner === theirs.winner;
  console.log(`over: ${ours.over}/${theirs.over}, winner ${ours.winner}/${theirs.winner}, nodes ${ours.nodes}`);
}
// Threads: what one thread proves, 2 and 4 threads prove again with twice
// its nodes, as their searches overlap, each proof passing both checkers.
for (const threads of [2, 4]) {
  for (const [i, fen] of proven.entries()) {
    const ours = must(await request("prove", { request: { fen, nodes: 2 * nodes, memory_mb: memory, threads } }));
    let valid = ours.found && ours.threads === threads;
    if (valid) {
      const webProof = join(scratch, `threads-${threads}-${i}.pvr`);
      writeFileSync(webProof, ours.proof);
      valid = run("check", webProof, ...withTables).valid === true &&
        (await request("check", { proof: ours.proof })).valid === true;
    }
    ok &&= valid;
    console.log(`${threads} threads, ${i}: found ${ours.found}, mate ${ours.mate}, nodes ${ours.nodes}, ` +
      `${ours.ms} ms, ${valid ? "valid" : "WRONG"}`);
  }
}
// Shortening with threads, spawned again for each pass, on the last win one
// thread proved: every proof handed over valid and each shorter than the one
// before.
if (proven.length > 0) {
  handed.length = 0;
  const ours = must(await request("prove", {
    request: { fen: proven.at(-1), nodes: 2 * nodes, memory_mb: memory, shorten: true, threads: 2, progress: 0.05 },
  }));
  const lengths = handed.map((proof) => header(proof).moves);
  let valid = ours.found && lengths[0] === ours.first_mate && lengths.at(-1) >= ours.mate &&
    lengths.every((length, i) => i === 0 || length < lengths[i - 1]);
  for (const proof of handed) valid &&= (await request("check", { proof })).valid === true;
  ok &&= valid;
  console.log(`shorten, 2 threads: mate ${ours.first_mate}->${ours.mate}, passes ${ours.passes}; ` +
    `handed over ${lengths.join(" ")}, ${valid ? "valid" : "WRONG"}`);
}
// Stops: a search stopped through the page's word replies at once, with one
// thread and with four, and the next, the word cleared, proves as before;
// one stopped as it starts spawns no threads. Each search's threads' workers
// close once it ends, where /proc lists this process's threads.
const tasks = () => {
  try {
    return readdirSync("/proc/self/task").length;
  } catch {
    return null;
  }
};
const settle = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
{
  const start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
  const alone = tasks();
  const ended = () => settle(1500).then(() => alone === null || tasks() === alone);
  for (const threads of [1, 4]) {
    Atomics.store(stop, 0, 0);
    const begun = performance.now();
    const searching = request("prove", { request: { fen: start, seconds: 60, memory_mb: memory, threads } });
    setTimeout(() => Atomics.store(stop, 0, 1), 1000);
    const ours = must(await searching);
    const ms = Math.round(performance.now() - begun);
    const closed = await ended();
    ok &&= !ours.found && ms < 2000 && closed;
    console.log(`stopped after 1 s, ${threads} thread${threads > 1 ? "s" : ""}: replied after ${ms} ms, ` +
      `${ours.nodes} nodes, threads' workers closed ${closed}`);
  }
  Atomics.store(stop, 0, 0);
  const next = must(await request("prove", { request: { fen: positions[1], nodes: 2 * nodes, memory_mb: memory, threads: 4 } }));
  const closed = await ended();
  ok &&= next.found && closed;
  console.log(`the word cleared, 4 threads: found ${next.found}, mate ${next.mate}, nodes ${next.nodes}, ` +
    `threads' workers closed ${closed}`);
  Atomics.store(stop, 0, 1);
  const begun = performance.now();
  const early = must(await request("prove", { request: { fen: start, seconds: 60, memory_mb: memory, threads: 8 } }));
  const ms = Math.round(performance.now() - begun);
  Atomics.store(stop, 0, 0);
  const none = await ended();
  ok &&= !early.found && early.nodes <= 4096 && none;
  console.log(`stopped as it starts, 8 threads: replied after ${ms} ms, ${early.nodes} nodes, ` +
    `threads' workers closed ${none}`);
  if (alone === null) console.log("(no /proc: the threads' workers not counted)");
}
// A thread that traps says why on the channel that `load` names, as its
// search waits for it in vain: a thread's worker given a module whose
// thread does nothing else, and a thread as thread-spawn hands it over.
{
  const TRAPS = new Uint8Array([
    0, 97, 115, 109, 1, 0, 0, 0, // the header
    1, 6, 1, 96, 2, 127, 127, 0, // a type: two i32 parameters, no results
    2, 16, 1, 3, ...encoder.encode("env"), 6, ...encoder.encode("memory"), 2, 3, 1, 1, // a shared page
    3, 2, 1, 0, // a function of that type
    7, 21, 1, 17, ...encoder.encode("wasi_thread_start"), 0, 0, // exported
    10, 5, 1, 3, 0, 0, 11, // its code, without locals: unreachable
  ]);
  const slots = new Int32Array(new SharedArrayBuffer(4 * (4 * 256 + 2)));
  const channel = `provari-compare-${process.pid}`;
  const listening = new BroadcastChannel(channel);
  const failure = new Promise((resolve) => {
    listening.onmessage = ({ data }) => resolve(data);
    setTimeout(() => resolve(null), 10_000);
  });
  const thread = new BrowserWorker(new URL("./worker.js", import.meta.url), { name: "provari thread" });
  const ready = new Promise((resolve) => {
    thread.onmessage = ({ data }) => data.ready !== undefined && resolve();
  });
  const shared = new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true });
  const module = await WebAssembly.compile(TRAPS);
  thread.postMessage({ thread: { module, memory: shared, slots: slots.buffer, slot: 0, channel } });
  await ready;
  Atomics.store(slots, 1, 1);
  Atomics.store(slots, 0, 3);
  Atomics.notify(slots, 0);
  const said = await failure;
  listening.close();
  await thread.terminate();
  ok &&= typeof said === "string" && said.includes("unreachable");
  console.log(`a thread that traps: ${said === null ? "SAID NOTHING" : `said "${said}"`}`);
  // A thread's worker waiting in its slot closes itself when told to, or
  // once its search stops, and otherwise waits on: terminating one that has
  // closed finds nothing to end.
  const waiting = async (told) => {
    const slots = new Int32Array(new SharedArrayBuffer(4 * (4 * 256 + 2)));
    const word = new Int32Array(new SharedArrayBuffer(4));
    const worker = new BrowserWorker(new URL("./worker.js", import.meta.url), { name: "provari thread" });
    const ready = new Promise((resolve) => {
      worker.onmessage = ({ data }) => data.ready !== undefined && resolve();
    });
    worker.postMessage({ thread: { module, memory: shared, slots: slots.buffer, slot: 0, channel, stop: word.buffer, at: 0 } });
    await ready;
    told(slots, word);
    await settle(1500);
    return (await worker.terminate()) === undefined;
  };
  const closing = await waiting((slots) => {
    Atomics.store(slots, 0, 4);
    Atomics.notify(slots, 0);
  });
  const stopped = await waiting((_, word) => Atomics.store(word, 0, 1));
  const untold = await waiting(() => {});
  ok &&= closing && stopped && !untold;
  console.log(`a thread's worker waiting: closes when told ${closing}, when its search stops ${stopped}, ` +
    `otherwise ${untold ? "CLOSES" : "waits on"}`);
}
// The other games, each in a worker of its own as its page starts it, with
// the game's network where the build has one: the same searches as
// natively with `--variant` and that network, node for node, each proof
// passing the other build's checker, the page's view of it agreeing with
// `provari line` along a longest line and its PGN tree with `provari line
// --pgn`, a shortened win's proofs each valid and shorter than the one
// before, and a search with two threads proving again what one proves.
const GAMES = {
  chess: [
    "2b5/p1pk4/7B/3r4/8/P5P1/P1n1K3/3Q1BN1 w - - 0 24",
    "1n1qkb1r/2pp1ppp/1p6/r3p3/Q1bP2n1/5K2/P5BP/RNB3NR b k - 1 11",
    "1B1R4/5pk1/7p/4p3/BP2N3/5b2/PP3P2/4K3 w - - 0 23",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  ],
  // Wins with Chess960's castling rights, the attacker's or the defender's,
  // read by its rule, one with kings on the e-file and rooks in the corners,
  // whose castling the page writes as the king taking its rook, and a start
  // with all four rights.
  chess960: [
    "r3nr2/1kppb3/8/4Bp1q/7P/5P2/1P1Pb3/R1K2R2 b KQ - 0 14",
    "r3k2r/1pn2p1p/5p2/p7/4N3/2P1B2P/P1P1B3/R2QK2R w KQkq - 0 15",
    "4r1k1/pb1p1p1n/2p5/8/2P1P1p1/4q1N1/P6P/4RK1R b q - 3 16",
    "qbbnrnkr/pppppppp/8/8/8/8/PPPPPPPP/QBBNRNKR w KQkq - 0 1",
  ],
  "3check": [
    "r1b1k1n1/2qpp3/2p2pp1/p1P1N3/2P3r1/P3P3/6PP/RNB1K2R w KQq - 1+3 4 17",
    "r1b1kbn1/p2pp1p1/p1p2pr1/q6Q/4PP1P/P7/1PPP2P1/RNB1K1NR b KQq - 2+3 0 9",
    "rnbqk1nr/1ppp4/5p2/Q3p2p/3P4/4PK2/PPP2PPP/RNb2B1R b kq - 3+2 0 9",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 3+3 0 1",
  ],
  crazyhouse: [
    "1nb1kb1r/rppppp1p/p1p4p/P4Q2/8/1Pn3P1/P2QPP2/RNB1KBNR[p] w KQk - 0 12",
    "r4b1r/1q2p2p/1pk2p2/R1n5/3P1PP1/2K1PqP1/2PB4/1N2R2B[BPPPPPnnp] b - - 0 25",
    "rnb1k2r/1p1pnppp/p7/8/6p1/P1p3P1/P1PNPK1P/R1B2BNR[QQBPP] w kq - 1 12",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] w KQkq - 0 1",
  ],
  antichess: [
    "rn2kB1r/pp1b1p2/5np1/8/8/5P1N/PqP3PP/RN2KB1R b - - 0 11",
    "r4bn1/ppp1p1p1/2np4/8/R7/8/1P1P1PPR/1NB1K1N1 w - - 1 11",
    "r2qkbr1/p1ppp2p/2p3p1/6P1/8/8/PP1PB1PP/RNBQK2R w - - 0 11",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
  ],
};
assert.deepEqual(["atomic", ...Object.keys(GAMES)].sort(), games, "search cases vs UCI_Variant");
for (const [game, fens] of Object.entries(GAMES)) {
  const files = manifest.games[game];
  const worker = new BrowserWorker(new URL("./worker.js", import.meta.url));
  const shorter = [];
  const ask = asker(worker, ({ found }) => found !== undefined && shorter.push(found));
  await loadGame(ask, game);
  const guide = ["network", "model"]
    .filter((file) => files[file] !== undefined)
    .flatMap((file) => [`--${file}`, new URL(files[file], base).pathname]);
  const budget = ["--nodes", String(nodes), "--memory", String(memory)];
  const theirs = (fen, ...more) => run("prove", fen, "--variant", game, "--json", ...budget, ...guide, ...more);
  /** Walks a longest line of the open proof, asking the page's view and `provari line` at each step. */
  const walk = async (file, root, longest) => {
    let fen = root;
    for (let ply = 0; ply <= longest.length; ply += 1) {
      const here = await ask("position", { fen });
      if (here.outcome !== null) return here.value === 0;
      const line = run("line", file, longest.slice(0, ply).join(" "));
      if (line.error !== undefined || here.value !== line.moves) return false;
      if (here.proof_move !== undefined && here.proof_move !== longest[ply]) return false;
      const next = here.moves.find((move) => move.uci === longest[ply]);
      if (next === undefined) return false;
      fen = next.fen;
    }
    return false;
  };
  const won = [];
  for (const [i, fen] of fens.entries()) {
    // The page can ask for an estimate in any game. The program refuses it
    // where there is none.
    const search = { fen, nodes, memory_mb: memory, progress: 1000, estimate: true };
    const ours = must(await ask("prove", { request: search }));
    const nativeProof = join(scratch, `native-${game}-${i}.pvr`);
    const estimate = ["chess", "antichess"].includes(game) ? ["--estimate", "final"] : [];
    const native = theirs(fen, "--progress", "1000", "--proofs", nativeProof, ...estimate);
    const agree = ours.found === native.found && ours.nodes === native.nodes &&
      (ours.mate ?? null) === (native.mate ?? null) && same(ours.line ?? [], native.line ?? []) &&
      alike(ours.estimate, native.estimate);
    let checks = "";
    if (ours.proof) {
      won.push(fen);
      const webProof = join(scratch, `web-${game}-${i}.pvr`);
      writeFileSync(webProof, ours.proof);
      const nativeBytes = readFileSync(nativeProof);
      const sameMoves = same(moves(ours.proof), moves(nativeBytes));
      const byNative = run("check", webProof);
      const byWeb = await ask("check", { proof: nativeBytes });
      const opened = await ask("open", { proof: ours.proof });
      // Open the same proof in the Atomic worker. The proof's game must
      // take precedence until close, then Atomic must be back.
      if (won.length === 1) {
        assert.deepEqual(await request("open", { proof: ours.proof }), opened);
        const root = { fen: opened.root };
        assert.deepEqual(await request("position", root), await ask("position", root));
        await request("close");
        await checkPosition(request, "atomic");
      }
      const view = opened.variant === game && opened.mate === ours.mate &&
        (await walk(webProof, opened.root, opened.longest));
      const tree = decoder.decode((await ask("pgn")).pgn);
      const nativePgn = join(scratch, `native-${game}-${i}.pgn`);
      run("line", webProof, "--pgn", nativePgn);
      const samePgn = tree === readFileSync(nativePgn, "utf8");
      await ask("close");
      checks = `, same moves ${sameMoves}, checked ${byNative.valid}/${byWeb.valid}, ` +
        `page view ${view} along ${opened.longest.length} plies, same PGN ${samePgn}`;
      ok &&= sameMoves && byNative.valid && byWeb.valid && view && samePgn;
    }
    ok &&= agree;
    console.log(`${game} ${i}: found ${ours.found}/${native.found}, nodes ${ours.nodes}/${native.nodes}, ` +
      `mate ${ours.mate}/${native.mate}, estimate ${chance(ours.estimate)}/${chance(native.estimate)}${checks}`);
  }
  if (won.length === 0) {
    ok = false;
    console.log(`${game}: NOTHING PROVEN`);
    await worker.terminate();
    continue;
  }
  shorter.length = 0;
  const fen = won[0];
  const ours = must(await ask("prove", { request: { fen, nodes, memory_mb: memory, shorten: true, progress: 0.05 } }));
  const native = theirs(fen, "--shorten");
  const lengths = shorter.map((proof) => header(proof).moves);
  let valid = true;
  for (const proof of shorter) valid &&= (await ask("check", { proof })).valid === true;
  const shrinking = lengths.every((length, i) => i === 0 || length < lengths[i - 1]);
  const agree = ours.found && shortened(ours, native) &&
    valid && shrinking && lengths[0] === ours.first_mate && lengths.at(-1) >= ours.mate;
  ok &&= agree;
  console.log(`${game} shorten: mate ${ours.first_mate}->${ours.mate}/${native.first_mate}->${native.mate}, ` +
    `passes ${ours.passes}/${native.passes}, nodes ${ours.nodes}/${native.nodes}; handed over ${lengths.join(" ")}, ` +
    `${agree ? "agree" : "DISAGREE"}`);
  const together = must(await ask("prove", { request: { fen, nodes: 2 * nodes, memory_mb: memory, threads: 2 } }));
  let proven = together.found && together.threads === 2;
  if (proven) {
    const file = join(scratch, `threads-${game}.pvr`);
    writeFileSync(file, together.proof);
    proven = run("check", file).valid === true;
  }
  ok &&= proven;
  console.log(`${game} 2 threads: found ${together.found}, mate ${together.mate}, ${proven ? "valid" : "WRONG"}`);
  await worker.terminate();
}
// The largest search a page asks for on a computer with eight cores, without a
// limit, as there: it must fit within WebAssembly's 4 GB in every game, beside
// its network, its threads and a proof's writing. In a browser with less to
// give it takes what there is. Each has a worker of its own, as on a page.
const less = join(scratch, "worker.js");
writeFileSync(less, `{
  const { Memory } = WebAssembly;
  WebAssembly.Memory = function (size) {
    return new Memory({ ...size, maximum: Math.min(size.maximum, 1024 * 16) });
  };
}
${worker}`);
for (const [game, fens] of Object.entries({ atomic: ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"], ...GAMES })) {
  for (const [most, script] of [[4096, new URL("./worker.js", import.meta.url)], [1024, pathToFileURL(less)]]) {
    const word = new Int32Array(new SharedArrayBuffer(4));
    const worker = new BrowserWorker(script);
    let said = null;
    // Stopped at its first progress line.
    const ask = asker(worker, ({ progress }) => {
      if (progress === undefined) return;
      said = progress.memory_mb;
      Atomics.store(word, 0, 1);
    });
    await ask("load", { base, manifest: selected, game, search: true, stop: word.buffer });
    const largest = { fen: fens.at(-1), seconds: 3.2e7, memory_mb: 3060, threads: 7, progress: 0.25 };
    const ours = must(await ask("prove", { request: largest }));
    const fits = most === 4096
      ? ours.memory_mb === 3060 && ours.threads === 7
      : ours.memory_mb >= 128 && ours.memory_mb < most && ours.threads > 1;
    const right = fits && ours.nodes > 0 && said === ours.memory_mb;
    ok &&= right;
    console.log(`${game} asks for 3060 MB and 7 threads of at most ${most} MB: got ${ours.memory_mb} MB and ` +
      `${ours.threads ?? 1}, ${right ? "right" : "WRONG"}`);
    await worker.terminate();
  }
}
const mean = Math.exp(rates.reduce((sum, r) => sum + Math.log(r), 0) / rates.length);
console.log(`${ok ? "all agree" : "DISAGREEMENT"}; the browser build takes x${mean.toFixed(2)} the native time`);
process.exit(ok ? 0 : 1);
