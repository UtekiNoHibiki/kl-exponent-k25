# verify25.py - 8 Dec 2026 (Claude): the k = 25 numbers of the write-up, recomputed apart from the run (as verify.py does for k = 23).
# Run: python -I verify25.py   (needs mpmath).
import mpmath
mpmath.mp.dps = 80
alpha = mpmath.log(3, 2)
S = mpmath.mpf(2) ** 40
bad = 0
def check(name, got, want):
    global bad
    ok = got == want
    if not ok: bad += 1
    print(('OK       ' if ok else 'MISMATCH ') + name + ': ' + str(got) + (' == ' if ok else ' != ') + str(want))

P = 1029468888796                      # p40 in k25/final/k.json (G4 run, 7-8 Dec)
g = mpmath.mpf(P) / S
a2, b1, b3 = [int(mpmath.floor(v * S)) - 1 for v in (mpmath.power(2, -2 * g), mpmath.power(2, g * (alpha - 2)), mpmath.power(2, g * (alpha - 1)))]
check('k25 gamma (13 dp)', mpmath.nstr(g, 13), '0.9362965')
check('k25 Na (coefs.txt, gjp)', a2, 300257015784); check('k25 N1', b1, 839885579686); check('k25 N3', b3, 1607213072284)
check('k25 Na < a2*2^40', a2 < mpmath.power(2, -2 * g) * S, True)
check('k25 N1 < b1*2^40', b1 < mpmath.power(2, g * (alpha - 2)) * S, True)
check('k25 N3 < b3*2^40', b3 < mpmath.power(2, g * (alpha - 1)) * S, True)
A = [2 ** 40]
for t in range(1, 16): A.append((A[-1] * a2) >> 40)
check('k25 A[t] <= 2^40 a2^t for t < 16', all(A[t] <= S * mpmath.power(2, -2 * g) ** t for t in range(16)), True)
minCp, maxCp = 1043973699, 24198133055488   # gjp on k25.z12a, 8 Dec 01:40 UTC
check('k25 every stored value < 2^45', maxCp < 2 ** 45, True)
low = min((A[0] * b1 * minCp) >> 80, (A[0] * b3 * minCp) >> 80, (A[1] * b1 * minCp) >> 80)
print('         k25 smallest one-term lower bound on any c: ' + str(low))
check('k25 every c > 0', low > 0, True)
worst = 0
for r0 in range(3):
    s, r = 0, r0
    for t in range(16):
        if r == 0: s += A[t] * b1 * 2 ** 45
        elif r == 2: s += A[t] * b3 * 2 ** 45
        r = 2 if r == 0 else r - 1
    worst = max(worst, s)
check('k25 chain sum < 2^128', worst < 2 ** 128, True)
print('bits of the largest possible chain sum: %.2f' % float(mpmath.log(worst, 2)))
check('k25 classes 3^24', 3 ** 24, 282429536481)
check('k25 stored entries 2*3^23/3', 2 * 3 ** 23 // 3, 62762119218)
check('k25 file bytes (header, 1024 mantissas, anchor, 12-bit words)', 96 + 4096 + (2 * 774840978 + 7) // 8 * 8 + 62762119218 // 2 * 3, 95692864979)
check('k25 weakest class is 5/64 mod 3^25', (64 * 119149960703 - 5) % 3 ** 25, 0)
print('ALL OK' if bad == 0 else str(bad) + ' MISMATCHES')
