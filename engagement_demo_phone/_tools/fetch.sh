#!/usr/bin/env bash
# Download a large file in pieces, each over a fresh connection, several at a time:
#     bash _tools/fetch.sh <url> <file> [piece MB = 8] [at a time = 6]
# (This network slows a long download down more and more - a few hundred KB/s after some minutes - while a new connection
#  starts fast; pieces of a few MB keep to the fast part.) A file <file>.part, the beginning of the file already
# downloaded in one piece, is kept and only the rest is fetched.
set -uo pipefail
url="$1"; out="$2"; piece=$(( ${3:-8} * 1024 * 1024 )); many="${4:-6}"
[ -f "$out" ] && { echo "have $(basename "$out")"; exit 0; }
size="$(curl -sSL -A curl -r 0-0 -D - -o /dev/null "$url" | tr -d '\r' | awk 'tolower($1)=="content-range:" {split($3, a, "/"); n=a[2]} END {print n}')"
[ -n "$size" ] || { echo "the size of $url is not told"; exit 1; }
from=0
[ -f "$out.part" ] && from="$(stat -c %s "$out.part")"
[ "$from" -gt "$size" ] && { rm -f "$out.part"; from=0; }
parts="$out.parts"; mkdir -p "$parts"
count=$(( (size - from + piece - 1) / piece ))
one() {
    local i="$1" a b want file
    a=$(( from + i * piece )); b=$(( a + piece - 1 )); [ "$b" -ge "$size" ] && b=$(( size - 1 ))
    want=$(( b - a + 1 )); file="$parts/$i"
    for _ in 1 2 3 4 5 6 7 8; do
        [ -f "$file" ] && [ "$(stat -c %s "$file")" = "$want" ] && return 0
        curl -sSL -A curl --max-time 180 -r "$a-$b" -o "$file" "$url" 2>/dev/null || true
    done
    echo "piece $i of $(basename "$out") did not come"; return 1
}
echo "$(basename "$out"): $(( size / 1048576 )) MB, $(( from / 1048576 )) MB there, $count pieces to fetch"
i=0
while [ "$i" -lt "$count" ]; do
    while [ "$(jobs -rp | wc -l)" -ge "$many" ]; do wait -n; done
    one "$i" &
    i=$(( i + 1 ))
done
wait
[ -f "$out.part" ] || : > "$out.part"
i=0
while [ "$i" -lt "$count" ]; do
    [ -f "$parts/$i" ] || { echo "incomplete: $(basename "$out")"; exit 1; }
    cat "$parts/$i" >> "$out.part"
    i=$(( i + 1 ))
done
got="$(stat -c %s "$out.part")"
[ "$got" = "$size" ] || { echo "$(basename "$out"): $got bytes of $size"; exit 1; }
mv "$out.part" "$out"; rm -rf "$parts"
echo "done $(basename "$out")"
