#!/bin/sh
# Builds provari for the browser: the WebAssembly module, for WASI's threads,
# which proves every game, the worker that runs it and its threads' workers on
# one shared memory, which a page has only when cross-origin isolated (served
# with `Cross-Origin-Opener-Policy: same-origin` and
# `Cross-Origin-Embedder-Policy: require-corp`), and the data the worker
# loads for its game: Atomic's network and model and the 3-4 piece tables of
# wins and losses from the tablebases given, if any (1.2 MB, where the
# 5-piece ones take 0.4 GB), and varifish's network for each other game
# given. Into web/dist, or into the directory given.
#
# --network GAME=FILE gives a game's network: provari's own for `atomic`, or
# varifish's for `chess`, `3check`, `crazyhouse` or `antichess`, as its
# releases carry it, and chess's for `chess960`; --model FILE gives Atomic's
# provability model, which belongs to its network. A game without a network is
# searched without one.
#
# With --share DIR, a folder served beside the one built (another engine's
# build, as varifish's for a game), a file whose bytes that folder already
# holds is named there rather than copied, so that a browser fetches it once
# for both pages; one that differs is copied. --share may be given more than
# once, and the build says which files it shares.
#
# The module, the worker and the files copied are named after their
# contents, so that browsers never mix two builds, each with a gzipped copy
# beside it, and the tables are in a folder named after theirs, so that
# browsers may keep them all; manifest.json names them, each game's under
# `games`, and a page fetches it fresh.
# Usage: web/build.sh [--network GAME=FILE]... [--model FILE] [--tablebases DIR]
#   [--share DIR]... [OUT]
set -e
usage() {
  echo "usage: web/build.sh [--network GAME=FILE]... [--model FILE] [--tablebases DIR] [--share DIR]... [OUT]" >&2
  exit 2
}
# Paths given are taken from where the script is called.
absolute() {
  case $1 in
    /*) echo "$1" ;;
    *) echo "$PWD/$1" ;;
  esac
}
# The games the module proves, as `--variant` names them.
games="atomic chess chess960 3check crazyhouse antichess"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
model=
tablebases=
shares=
out=
while [ $# -gt 0 ]; do
  case $1 in
    --network)
      [ $# -gt 1 ] || usage
      game=${2%%=*}
      file=${2#*=}
      case " $games " in
        *" $game "*) ;;
        *)
          echo "--network is for one of: $games" >&2
          exit 2
          ;;
      esac
      [ "$file" != "$2" ] && [ -n "$file" ] || usage
      absolute "$file" > "$work/network-$game"
      shift
      ;;
    --model | --tablebases | --share)
      [ $# -gt 1 ] || usage
      path=$(absolute "$2")
      case $1 in
        --model) model=$path ;;
        --tablebases) tablebases=$path ;;
        --share) shares="$shares ${path%/}" ;;
      esac
      shift
      ;;
    -*) usage ;;
    *) out=$(absolute "$1") ;;
  esac
  shift
done
cd "$(dirname "$0")/.."
out=${out:-$PWD/web/dist}
out=${out%/}
for game in $games; do
  if [ -f "$work/network-$game" ] && [ ! -f "$(cat "$work/network-$game")" ]; then
    echo "no such file: $(cat "$work/network-$game")" >&2
    exit 1
  fi
done
if [ -n "$model" ] && { [ ! -f "$model" ] || [ ! -f "$work/network-atomic" ]; }; then
  echo "--model needs its file and Atomic's network (--network atomic=FILE)" >&2
  exit 1
fi
if [ -n "$tablebases" ] && [ ! -d "$tablebases" ]; then
  echo "no such directory: $tablebases" >&2
  exit 1
fi
# A shared folder's files are named from the build's folder, as its siblings.
for share in $shares; do
  if [ ! -d "$share" ] || [ "$(dirname "$share")" != "$(dirname "$out")" ]; then
    echo "--share names a folder beside $out: $share" >&2
    exit 1
  fi
done
if command -v sha256sum >/dev/null 2>&1; then
  sha256() { sha256sum "$1" | cut -d' ' -f1; }
elif command -v shasum >/dev/null 2>&1; then
  sha256() { shasum -a 256 "$1" | cut -d' ' -f1; }
else
  echo "needs sha256sum or shasum" >&2
  exit 1
fi
# A model that names its network's SHA-256 belongs to that one alone. The page
# loads the two without comparing them.
if [ -n "$model" ]; then
  own=$(sed -n 's/.*"network_sha256": *"\([0-9a-f]*\)".*/\1/p' "$model")
  if [ -n "$own" ] && [ "$own" != "$(sha256 "$(cat "$work/network-atomic")")" ]; then
    echo "$model belongs to another network than $(cat "$work/network-atomic")" >&2
    exit 1
  fi
fi
target=wasm32-wasip1-threads
sysroot=$(rustc --print sysroot)
# WASI's start for a library, which Rust links into it: the worker calls its
# `_initialize` once, so that the C library under Rust's threads knows its
# first thread.
if [ ! -f "$sysroot/lib/rustlib/$target/lib/self-contained/crt1-reactor.o" ]; then
  echo "needs the target: rustup target add $target" >&2
  exit 1
fi
# clang builds zstd's C code for WebAssembly, with zstd-sys's headers and its
# own rather than the system's, and LLVM's archiver indexes it.
host=$(rustc -vV | sed -n 's/host: //p')
AR_wasm32_wasip1_threads="$sysroot/lib/rustlib/$host/bin/llvm-ar"
if [ ! -x "$AR_wasm32_wasip1_threads" ]; then
  echo "needs LLVM's archiver: rustup component add llvm-tools" >&2
  exit 1
fi
CFLAGS_wasm32_wasip1_threads=-nostdlibinc
export AR_wasm32_wasip1_threads CFLAGS_wasm32_wasip1_threads
# A 64 MB stack for the first thread, as deep lines recurse deeply (the others
# take as much, crate::STACK); a memory of up to 4 GB, as large as the worker
# gives; and WebAssembly's SIMD. A second build adds relaxed SIMD's dot product
# of bytes, for browsers that have it.
link="-C link-arg=-zstack-size=67108864 -C link-arg=--max-memory=4294967296"
RUSTFLAGS="$link -C target-feature=+simd128" \
  cargo rustc --lib --release --target $target --crate-type cdylib
RUSTFLAGS="$link -C target-feature=+simd128,+relaxed-simd" \
  cargo rustc --lib --release --target $target --crate-type cdylib \
  --target-dir target/relaxed

mkdir -p "$out"
rm -f "$out"/provari-*.wasm* "$out"/relaxed-*.wasm* "$out"/worker-*.js* "$out"/network-*.nnue* \
  "$out"/model-*.json* "$out"/manifest.json
rm -rf "$out"/tables "$out"/tables-*
# The shared folders' files by their SHA-256, with their paths from the
# build's folder.
: > "$work/shared"
for share in $shares; do
  find "$share" -type f ! -name '*.gz' | while read -r file; do
    echo "$(sha256 "$file") ../$(basename "$share")/${file#"$share"/}"
  done >> "$work/shared"
done
# Copies a file under its name with a digest of its contents, with a gzipped
# copy beside it for servers that send it compressed, and prints the name. A
# file already copied, as one network given for two games (chess's for
# Chess960), is named again without a second copy.
named() {
  digest=$(sha256 "$1" | cut -c1-12)
  if [ ! -f "$out/$2-$digest.$3" ]; then
    cp "$1" "$out/$2-$digest.$3"
    gzip -9 -k -n "$out/$2-$digest.$3"
  fi
  echo "$2-$digest.$3"
}
# Prints the name that the manifest gives a file by, from the build's folder:
# a shared folder's file of the same bytes, if any, or else its copy, as
# `named` makes it.
placed() {
  found=$(grep -m 1 "^$(sha256 "$1") " "$work/shared" | cut -d' ' -f2-)
  if [ -n "$found" ]; then
    echo "shares $found" >&2
    echo "$found"
  else
    named "$@"
  fi
}
wasm=$(named target/$target/release/provari.wasm provari wasm)
relaxed=$(named target/relaxed/$target/release/provari.wasm relaxed wasm)
worker=$(named web/worker.js worker js)
tables=
folder=
if [ -n "$tablebases" ]; then
  mkdir "$out/tables"
  for table in "$tablebases"/*.atbw; do
    name=$(basename "$table")
    pieces=$(printf %s "${name%.*}" | tr -d v | wc -c)
    if [ -f "$table" ] && [ "$pieces" -le 4 ]; then
      cp "$table" "$out/tables/"
      tables="$tables${tables:+, }\"$name\""
    fi
  done
  if [ -z "$tables" ]; then
    echo "no tables of 3 or 4 pieces (.atbw) in $tablebases" >&2
    exit 1
  fi
  # The folder's name: a digest of its tables' digests and names, sorted, so
  # that it changes only with them.
  folder=tables-$(cd "$out/tables" && for table in *.atbw; do echo "$(sha256 "$table") $table"; done |
    LC_ALL=C sort | sha256 - | cut -c1-12)
  mv "$out/tables" "$out/$folder"
fi
# Each game's files: its network, with its size as a page receives it,
# decompressed, for its progress, and Atomic's model and tables.
entries=
for game in $games; do
  entry=
  if [ -f "$work/network-$game" ]; then
    file=$(cat "$work/network-$game")
    network=$(placed "$file" network nnue)
    bytes=$(wc -c < "$file" | tr -d ' ')
    entry="\"network\": \"$network\", \"network_bytes\": $bytes"
  fi
  if [ "$game" = atomic ]; then
    if [ -n "$model" ]; then
      entry="$entry${entry:+, }\"model\": \"$(placed "$model" model json)\""
    fi
    entry="$entry${entry:+, }\"tables_folder\": \"$folder\", \"tables\": [$tables]"
  fi
  entries="$entries${entries:+, }\"$game\": {$entry}"
done
cat > "$out/manifest.json" <<JSON
{"wasm": "$wasm", "relaxed": "$relaxed", "worker": "$worker", "games": {$entries}}
JSON
ls -la "$out/$wasm"
