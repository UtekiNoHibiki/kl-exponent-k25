#!/bin/bash
# run_k25.sh (7 Dec 2026, Claude): the k = 25 certificate on a Colab G4: klz3h (12-bit store anchored on k21.z, started from k23.z), judged twice by gjp.
# A GPU tool on Colab, not Raindrop. The runtime must NOT be ended until KL25/k25.z12a is seen at its full size from outside Colab.
cd "$(dirname "$0")"; DR=${DR:-/content/drive/MyDrive}; AZ=$DR/KL23/k21.z; W=$DR/KL23/k23.z; D=$DR/KL25; PY=${PY:-python3}
K=${K:-25}; G=${G:-0.9366965}; SZ=${SZ:-95692864979}; Z=k$K.z12a
stop() { echo "STOP: $1"; exit 1; }
sha() { sha256sum "$1" | cut -c1-64; }
room() { df -B1000000000 --output=avail . | tail -1 | tr -d ' '; }
echo "K25 start $(date -u +%T) UTC"
[ -s "$W" ] || stop "no $W (is Drive mounted?)"; [ -d "$D" ] || stop "no $D"; [ -e "$D/$Z" ] && stop "$D/$Z exists already"
[ "$(stat -c %s "$AZ")" = "${ASIZE:-3099363960}" ] || stop "k21.z has another size"; [ "$(stat -c %s "$W")" = "${WSIZE:-27894275256}" ] || stop "k23.z has another size"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$FREE" -ge "${NEEDMB:-93000}" ] || stop "only $FREE MiB free; this needs a G4"
echo "disk free $(room) GB"; [ "$(room)" -ge "${NEEDGB:-200}" ] || stop "not enough disk for the certificate and Drive's copy of it"
A=compute_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .); echo "arch $A"
echo "== smoke: k 18 built and judged on this GPU $(date -u +%T)"
KLZBIG=1 timeout 15m ./klz3h 18 16 0.9032889590 s18.z12a 1e-3 0.9022889590 - $A 1e-7 1 a14.z12a 10 -3 - 40 - 0 > s18.json 2> s18.err; tail -1 s18.err
grep -q 992077202034 s18.json || stop "no k 18 certificate on this GPU"; sha s18.z12a | cut -c1-16
./gjp s18.z12a 314751453066 848142808425 1585203510334 12288 $A 2>/dev/null | tail -1 | tee g18.txt; grep -q "failing 0 .*PROVEN" g18.txt || stop "gjp did not prove k 18"; rm -f s18.z12a
t=$(date +%s); cp "$AZ" a21.z || stop "the anchor did not copy"; echo "anchor copied in $(( $(date +%s) - t )) s"
t=$(date +%s); cp "$W" w.z || stop "k23.z did not copy"; echo "k23.z copied in $(( $(date +%s) - t )) s (the start reads it nine times)"
echo "== build $Z at gamma $G $(date -u +%T)"
KLZBIG=1 KLZLIM=${LIM:-90} timeout ${CAP:-11h} ./klz3h $K 16 $G $Z 1e-3 $G w.z $A 1e-7 1 a21.z 10 -3 - 40 - 0 2>&1 > k.json | grep --line-buffered -v "^NVRTC" | tee k.err
[ -s k.json ] || stop "klz3h made no certificate"; cat k.json; rm -f a21.z w.z
[ "$(stat -c %s $Z)" = "$SZ" ] || stop "$Z has the wrong size: $(stat -c %s $Z)"
P=$(sed 's/.*"p40":\([0-9]*\).*/\1/' k.json); N=$(grep "^$P " coefs.txt | cut -d' ' -f2-4); [ -n "$N" ] || stop "no coefficients for p40 $P"; echo "p40 $P coefficients $N"
echo "== gjp, first time $(date -u +%T)"; ./gjp $Z $N ${CH1:-262144} $A 2>&1 | tail -2 | tee g1.txt; grep -q "failing 0 .*PROVEN" g1.txt || stop "gjp did not prove $Z"
echo "== gjp, second time, other chains and chunks $(date -u +%T)"; ./gjp $Z $N ${CH2:-131072} $A 1440 2>&1 | tail -1 | tee g2.txt; grep -q "failing 0 .*PROVEN" g2.txt || stop "gjp's second run did not prove $Z"
S1=$(sha $Z); echo "$Z sha256 $S1"; echo "$S1  $Z" > $Z.sha256
$PY -I doc12.py $Z doctor || stop "the doctoring failed"; echo "== gjp on the doctored file $(date -u +%T)"; ./gjp $Z $N ${CH1:-262144} $A 2>&1 | tail -1 | tee g3.txt
$PY -I doc12.py $Z restore; [ "$(sha $Z)" = "$S1" ] || stop "the restored file differs"; echo "restored, sha256 equal"
grep -q "REFUSED" g3.txt || stop "gjp did not refuse the doctored file"
echo "== to Drive $(date -u +%T), disk free $(room) GB"; mkdir -p $D/final; cp k.json k.err $Z.sha256 g1.txt g2.txt g3.txt klz3h.c klz3g.cu gjp.c gjp.cu coef2.py coefs.txt doc12.py run_k25.sh $D/final/
t=$(date +%s); cp $Z $D/$Z || stop "the copy to Drive failed"; echo "copied into Drive's cache in $(( $(date +%s) - t )) s: NOT yet proof that Drive has it"
echo "K25 DONE $(date -u +%T) UTC"
