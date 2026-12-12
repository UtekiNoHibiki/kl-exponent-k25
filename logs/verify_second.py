# verify_second.py - 8 Dec 2026 (Claude): the second checks of k = 24 and 25, recomputed from their logs (logs_second/, copies of Drive KL24/second, KL25/second).
# Run: python -I verify_second.py   (needs mpmath).
import json, os, re, mpmath
mpmath.mp.dps = 80
os.chdir(os.path.dirname(os.path.abspath(__file__)))
alpha = mpmath.log(3, 2); S = mpmath.mpf(2) ** 40; bad = 0
def check(name, got, want):
    global bad
    ok = got == want
    if not ok: bad += 1
    print(('OK       ' if ok else 'MISMATCH ') + name + ': ' + str(got) + (' == ' if ok else ' != ') + str(want))
for k, P, nw, size in ((24, 1026694673923, 169, 83682825672), (25, 1029468888796, 508, 95692864979)):
    t = 'k%d ' % k; g = mpmath.mpf(P) / S
    co = [str(int(mpmath.floor(v * S)) - 1) for v in (mpmath.power(2, -2 * g), mpmath.power(2, g * (alpha - 2)), mpmath.power(2, g * (alpha - 1)))]
    w = sorted((json.loads(l) for l in open('logs_second/k%d_w.jsonl' % k)), key=lambda r: r['win'])
    check(t + 'windows', len(w), nw)
    check(t + 'window numbers 0, 1, ...', [r['win'] for r in w] == list(range(nw)), True)
    check(t + 'windows join without gap or overlap', w[0]['from'] == 0 and all(a['to'] == b['from'] for a, b in zip(w, w[1:])), True)
    check(t + 'the windows cover all Q places', (w[-1]['to'], {r['Q'] for r in w} == {w[0]['Q']}), (w[0]['Q'], True))
    check(t + 'each window checked all its classes', all(int(r['checked']) == (r['to'] - r['from']) * (3 ** (k - 1) // r['Q']) for r in w), True)
    check(t + 'classes', sum(int(r['checked']) for r in w), 3 ** (k - 1))
    check(t + 'failing + invalid', sum(int(r['fail']) + int(r['badFloat']) for r in w), 0)
    check(t + 'every window minimum > 0 and equal to BigInt', all(int(r['minS8']) > 0 and r['minS8'] == r['spotS8'] for r in w), True)
    check(t + 'coefficients from gamma in every window', all([r['Na'], r['N1'], r['N3']] == co for r in w), True)
    check(t + 'file size in every window', all(r['size'] == size for r in w), True)
    s = open('logs_second/k%d_sck.txt' % k).read(); m = re.search(r'classes (\d+) .*failing (\d+) zero or too large (\d+) least margin (\S+) at i (\d+) (\w+)', s)
    check(t + 'sck', (int(m[1]), m[2], m[3], m[6]), (3 ** (k - 1), '0', '0', 'PROVEN'))
    rel = min(r['minRel'] for r in w); print('         ' + t + 'least relative margin: sck %s at class %s, Neon %.10e' % (m[4], m[5], rel)); check(t + 'the two agree as printed', '%+.4e' % rel, m[4])
v = [json.loads(l) for l in open('logs_second/k25_v.jsonl')]
check('k25 damaged copy failing', sum(int(r['fail']) for r in v), 3); print('         k25 damaged copy worst relative margin %.4f' % min(r['minRel'] for r in v))
g = mpmath.mpf(1026694673923) / S; a2, b1, b3 = [int(mpmath.floor(x * S)) - 1 for x in (mpmath.power(2, -2 * g), mpmath.power(2, g * (alpha - 2)), mpmath.power(2, g * (alpha - 1)))]
minCp = 2241380293   # gj on the rebuilt k24.z, 2026-12-07/k24r/k24r.log line 40
print('         k24 (rebuilt file) smallest one-term lower bound on any c: ' + str(min((b1 * minCp) >> 40, (b3 * minCp) >> 40, (a2 * b1 * minCp) >> 80)))
print('ALL OK' if bad == 0 else str(bad) + ' MISMATCHES')
