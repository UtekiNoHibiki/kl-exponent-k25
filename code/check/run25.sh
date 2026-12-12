#!/bin/bash
# run25.sh full (8 Dec 2026, Claude): the second check of k25.z12a on a Colab CPU machine: sck4 (Claude's) and Neon's judge in parts. Integers only, not Raindrop.
# It only reads k25.z12a on Drive; it writes to KL25/second/ there. Stopped halfway, start it again: what is finished is kept on Drive.
cd "$(dirname "$0")"; DR=${DR:-/content/drive/MyDrive}; K=${K:-25}; F=${F:-$DR/KL25/k25.z12a}; D=${D:-$DR/KL25/second}; N=${N:-"300257015784 839885579686 1607213072284"}
SZ=${SZ:-95692864979}; SHA=${SHA:-ad5cb36d6f223864ea973ca97976a07de359313c3f5fa718691aeea802d234a4}; S=${S:-7}; NW=${NW:-508}; IDX=${IDX:-3000000017}; NEED=${NEED:-97}; CH=${CH:-32}; EX=${EX:-}; PY=${PY:-python3}
stop() { echo "STOP: $1"; exit 1; }
avail() { df -BG --output=avail . | tail -1 | tr -dc 0-9; }
sha() { sha256sum "$1" | cut -c1-64; }
now() { date -u +%T; }
echo "SECOND $1 start $(now) UTC"; nproc; free -g 2>/dev/null | head -2; df -h . | tail -1; node -v || stop "no node"; [ "$(ulimit -n)" -ge 1600 ] || ulimit -n 4096 || stop "too few open files allowed"
[ -x ./sck4$EX ] || stop "sck4 is not compiled"
echo "== smoke: both checkers on a good and a damaged k 14 file $(now)"
C14="$(cat p14.txt)"; for z in p14.z12a p14_doctored.z12a; do rm -rf gs s.jsonl; mkdir gs; ./sck4$EX split $z gs 2 > /dev/null && ./sck4$EX check $z gs 2 $C14 | tee s1.txt; node rounds12.js $z $C14 s.jsonl 5 2 > /dev/null; node rounds12.js sum s.jsonl 14 $C14 | tee s2.txt; rm -rf gs s.jsonl
  w=PROVEN; [ $z = p14_doctored.z12a ] && w=REFUSED; grep -q "$w" s1.txt && grep -q "$w" s2.txt || stop "the smoke test on $z"; done
[ "$1" = full ] || stop "only full"; [ "$(stat -c %s "$F")" = "$SZ" ] || stop "no k25.z12a of the right size (is Drive mounted?)"; mkdir -p "$D"
if grep -q PROVEN "$D/sck.txt" 2>/dev/null; then echo "sck4 is done already:"; cat "$D/sck.txt"; else
  echo "== sha256 of the file on Drive $(now)"; [ "$(sha "$F")" = "$SHA" ] || stop "another sha256"; echo "sha256 as recorded"; [ "$(avail)" -ge "$NEED" ] || stop "only $(avail) GB of disk free"
  echo "== sck4, split $(now)"; rm -rf g; mkdir g; ./sck4$EX split "$F" g $S || stop "split"
  echo "== sck4, check $(now)"; ./sck4$EX check "$F" g $S $N > sck.txt; cat sck.txt; cp sck.txt "$D/sck.txt"; rm -rf g; grep -q PROVEN sck.txt || stop "sck4 did not prove it"; fi
echo "== the file to the local disk $(now)"; if [ "$(stat -c %s loc.z12a 2>/dev/null)" != "$SZ" ]; then [ "$(avail)" -ge "$NEED" ] || stop "only $(avail) GB of disk free"; cp "$F" loc.z12a || stop "copy"; fi
[ "$(sha loc.z12a)" = "$SHA" ] || stop "the local copy has another sha256"; echo "local copy, sha256 as recorded"
M=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo 2>/dev/null); P=${P:-$(( (${M:-6} - 5) * 10 / 21 ))}; [ $P -lt 1 ] && P=1
echo "== Neon's judge, $NW windows, $P at a time $(now)"; [ -s w.jsonl ] || cp "$D/w.jsonl" w.jsonl 2>/dev/null; COPYTO="$D/w.jsonl" node rounds12.js loc.z12a $N w.jsonl $NW $P $CH || stop "the rounds"
node rounds12.js sum w.jsonl $K $N | tee neon.txt; cp neon.txt w.jsonl "$D/"; grep -q '"PROVEN"' neon.txt || stop "Neon's judge did not prove it"
echo "== one value raised in the local copy: Neon's judge must refuse $(now)"; W=$(node where12.js $K $IDX $NW) || stop "where"; echo "its classes are in window(s) $W"
cat > doc.py <<'Q'
import struct, sys
z, i = sys.argv[1], int(sys.argv[2])
with open(z, 'r+b') as f:
    h = struct.unpack('<12q', f.read(96)); p = 96 + (4 << h[5]) + (h[8] * 2 + 7) // 8 * 8 + i // 2 * 3; f.seek(p); b = f.read(3)
    if len(sys.argv) > 3: n = bytes.fromhex(sys.argv[3])
    else:
        w = int.from_bytes(b, 'little'); c = [w & 4095, w >> 12]; e = i % 2; o = c[e]; c[e] = min(4095, o + 100); assert c[e] > o, 'no room to raise it'; n = (c[0] | c[1] << 12).to_bytes(3, 'little')
    f.seek(p); f.write(n); print(b.hex(), n.hex())
Q
O=$($PY -I doc.py loc.z12a $IDX | tr -d "") || stop "the damage"; echo "entry $IDX, bytes $O"; O=${O%% *}; rm -f v.jsonl; node rounds12.js loc.z12a $N v.jsonl $NW $P $CH only=$W; $PY -I doc.py loc.z12a $IDX $O
node -e 'let s=0n;for(const l of require("fs").readFileSync("v.jsonl","utf8").trim().split("\n"))s+=BigInt(JSON.parse(l).fail);console.log("damaged copy: failing classes "+s+(s>0n?" REFUSED":" NOT REFUSED"))' | tee doctored.txt
cp v.jsonl doctored.txt "$D/"; grep -q " REFUSED" doctored.txt && ! grep -q NOT doctored.txt || stop "the damaged copy was not refused"
echo "SECOND DONE $(now) UTC: sck4 PROVEN, Neon's judge PROVEN, the damaged copy REFUSED"
