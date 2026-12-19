#!/bin/sh
# Fetch all files in the adjacent networks.txt, or just the given entries.
# PROVARI_NETWORKS overrides the download directory, keeping the same filenames.
# Usage: sh fetch.sh [DIR [WHAT...]]
set -e
list=$(cd "$(dirname "$0")" && pwd)/networks.txt
dir=${1:-$(dirname "$0")}
[ $# -gt 0 ] && shift
base=${PROVARI_NETWORKS:-}

# Check the selection before fetching anything. A missing manifest or a
# misspelled game must not look like an up-to-date cache.
files=$(awk -v wanted="$*" '
  BEGIN { n = split(wanted, keys); for (i = 1; i <= n; i++) want[keys[i]] = 1 }
  !NF || /^#/ { next }
  NF != 4 || seen[$1]++ || names[$2]++ || $2 !~ /^[a-zA-Z0-9][a-zA-Z0-9._-]*$/ ||
    length($3) != 64 || $3 ~ /[^0-9a-f]/ { exit 1 }
  !n || $1 in want { print $2, $3, $4; found++ }
  END {
    for (key in want) if (!(key in seen)) exit 1
    if (!found) exit 1
  }
' "$list") || { echo "invalid $list or unknown selection: $*" >&2; exit 1; }

if command -v sha256sum >/dev/null 2>&1; then
  sha256() { sha256sum "$1" | cut -d' ' -f1; }
elif command -v shasum >/dev/null 2>&1; then
  sha256() { shasum -a 256 "$1" | cut -d' ' -f1; }
else
  echo "needs sha256sum or shasum" >&2
  exit 1
fi
mkdir -p "$dir"
cd "$dir"
while read -r name digest url; do
  if [ -d "$name" ]; then
    echo "$name is a directory" >&2
    exit 1
  fi
  if [ -f "$name" ] && [ "$(sha256 "$name")" = "$digest" ]; then
    echo "$name is in place"
    continue
  fi
  if [ -n "$base" ]; then url=${base%/}/$name; fi
  part=$(mktemp "$name.part.XXXXXX")
  trap 'rm -f "$part"' EXIT
  trap 'exit 1' HUP INT TERM
  if ! curl -fsSL -o "$part" "$url"; then
    echo "cannot fetch $url" >&2
    exit 1
  fi
  if [ "$(sha256 "$part")" != "$digest" ]; then
    echo "$url has the wrong SHA-256" >&2
    exit 1
  fi
  # mktemp starts at 0600. Restore normal read access subject to the umask.
  chmod +r "$part"
  mv -f "$part" "$name"
  trap - EXIT HUP INT TERM
  echo "fetched $name"
done <<EOF
$files
EOF
