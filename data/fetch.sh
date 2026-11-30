#!/bin/sh
# Fetches the networks and the model that provari's searches take by default,
# as networks.txt beside it lists them, into DIR (its own folder by default)
# under their own names, each checked against its SHA-256: all of them, or
# those for each WHAT given (atomic, atomic-model, chess, 3check,
# crazyhouse, antichess). Files already in place and right are kept. PROVARI_NETWORKS
# names another place to fetch them from, where each file has its own name.
# Usage: data/fetch.sh [DIR [WHAT...]]
set -e
list=$(cd "$(dirname "$0")" && pwd)/networks.txt
dir=${1:-$(dirname "$0")}
[ $# -gt 0 ] && shift
wanted=" $* "
mkdir -p "$dir"
cd "$dir"
if command -v sha256sum >/dev/null 2>&1; then
  sha256() { sha256sum "$1" | cut -d' ' -f1; }
elif command -v shasum >/dev/null 2>&1; then
  sha256() { shasum -a 256 "$1" | cut -d' ' -f1; }
else
  echo "needs sha256sum or shasum" >&2
  exit 1
fi
# Fetches a file unless it is in place with the digest given.
fetch() {
  if [ -f "$1" ] && [ "$(sha256 "$1")" = "$2" ]; then
    echo "$1 is in place"
    return
  fi
  url=$3
  if [ -n "$PROVARI_NETWORKS" ]; then
    url=$PROVARI_NETWORKS/$1
  fi
  if ! curl -fsSL -o "$1.part" "$url"; then
    rm -f "$1.part"
    echo "cannot fetch $url" >&2
    exit 1
  fi
  if [ "$(sha256 "$1.part")" != "$2" ]; then
    rm -f "$1.part"
    echo "$url has the wrong SHA-256" >&2
    exit 1
  fi
  mv "$1.part" "$1"
  echo "fetched $1"
}
grep -v '^#' "$list" | while read -r what name digest url; do
  if [ -n "$name" ] && { [ "$wanted" = "  " ] || [ "${wanted#* "$what" }" != "$wanted" ]; }; then
    fetch "$name" "$digest" "$url"
  fi
done
