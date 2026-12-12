// gjp.cu - 6 Dec 2026 (Claude): gj.cu with a second Z (under Z12, defined by gjp.c with FB) that reads a z12a certificate: stored
// entry i is L in its pair's 3 bytes, T = L + b16[2 ((i>>1) mod nA3) + (i&1)] 2^(FB-8) + R0q, bits = (127 + (T >> FB) - E0) << 23 | mantissa
// of M[T & (2^FB-1)] (0 if the exponent leaves [1, 254]: bitsToCp then gives 0, a range failure). Everything else is gj.cu's.
// gj.cu - 1 Dec 2026 (Claude): a CUDA port of Neon's Test 24 judge (run31 gcheck.mjs, md5 375a9be48b29), 64-bit indices and native
// 64-bit words (a two-word U for 128 bits: NVRTC on Windows has no __int128) instead of its 16-bit limbs, as its own k = 23 plan says.
// The same design: backward T^-1 chains of length L, three threads per triple (the cosets j, j + nj, j + 2nj) exchanging c through
// shared memory, every r = 1 class judged exactly, every j checked by Neon's single-pass rule cmin(j) - c'[j] >= c'[j] / 2^tau (else an
// exception, whose two inverse classes pass3 judges exactly), and K = max ceil(c(i) / c'[J(i)]) for the host's certification.
// The host (gj.c) prepends the constants: W1_t, W3_t (t = 0..15) as mkU(lo, hi), KA, NA, N1, N3 as u64.
typedef unsigned long long u64; typedef unsigned int u32;
struct U { u64 lo, hi; };
struct P { u64 n, nj, off, count, maxExc; u32 L, tau; };
struct Rec { u64 fails, firstFail, bestI, bestNeg, numLo, numHi, bestC, k0, k2, r1count; };
// 1 Dec: the stored words, the first `split` in GPU memory and the rest in mapped pinned host memory (read over PCIe), so a
// certificate larger than the GPU still fits (a 24 GB L4 for k = 23's 26 GB). split = ns: all on the GPU, as before.
#ifndef Z12
struct Z { const u32 *d; const u32 *h; u64 split;
  __device__ __forceinline__ u32 operator[](u64 i) const { return i < split ? __ldg(d + i) : h[i - split]; } };
#else
struct Z { const unsigned char *d; const unsigned char *h; u64 split; const short *hb; const u32 *M; u64 nA3; long long R0q, E0;   // split: entries on the GPU (even)
  __device__ __forceinline__ u32 operator[](u64 i) const {
    u64 u = i >> 1; unsigned w;
    if (i < split) { const unsigned char *p = d + 3 * u; w = (unsigned)__ldg(p) | ((unsigned)__ldg(p + 1) << 8) | ((unsigned)__ldg(p + 2) << 16); }
    else { const unsigned char *p = h + 3 * (u - split / 2); w = (unsigned)p[0] | ((unsigned)p[1] << 8) | ((unsigned)p[2] << 16); }
    unsigned L = (i & 1) ? w >> 12 : w & 4095u;
    long long T = (long long)L + (long long)__ldg(hb + 2 * (u % nA3) + (i & 1)) * (1LL << (FB - 8)) + R0q, fld = 127 + (T >> FB) - E0;
    if (fld < 1 || fld > 254) return 0u;
    return ((u32)fld << 23) | (__ldg(M + (T & ((1LL << FB) - 1))) & 0x7fffffu); } };
#endif

__device__ __forceinline__ U mkU(u64 lo, u64 hi) { U r; r.lo = lo; r.hi = hi; return r; }
__device__ __forceinline__ U mul64(u64 a, u64 b) { return mkU(a * b, __umul64hi(a, b)); }
__device__ __forceinline__ U addU(U a, U b) { U r; r.lo = a.lo + b.lo; r.hi = a.hi + b.hi + (r.lo < a.lo); return r; }
__device__ __forceinline__ U subU(U a, U b) { U r; r.lo = a.lo - b.lo; r.hi = a.hi - b.hi - (a.lo < b.lo); return r; }
__device__ __forceinline__ bool geU(U a, U b) { return a.hi != b.hi ? a.hi > b.hi : a.lo >= b.lo; }
__device__ __forceinline__ U mulW(U w, u64 x) { U r; r.lo = w.lo * x; r.hi = __umul64hi(w.lo, x) + w.hi * x; return r; }   // < 2^128 by the host's check
__device__ __forceinline__ U shlU(u64 c, u32 s) { return s == 0 ? mkU(c, 0) : mkU(c << s, c >> (64 - s)); }   // 0 <= s < 64
__device__ __forceinline__ double dblU(U a) { return (double)a.hi * 18446744073709551616.0 + (double)a.lo; }

__device__ __forceinline__ u64 nextMod(u64 x, u64 m) { u64 d = x + x; if (d >= m) d -= m; u64 y = d + d + 2; if (y >= m) y -= m; if (y >= m) y -= m; return y; }
__device__ __forceinline__ u64 stepBack(u64 i, u64 m) { u64 x = i >= 2 ? i - 2 : i + m - 2; if (x & 1) x += m; x >>= 1; if (x & 1) x += m; return x >> 1; }
__device__ __forceinline__ u64 J0(u64 i, u64 n) { return (nextMod(i, n) - 2) / 3; }
__device__ __forceinline__ u64 J2(u64 i, u64 n) { u64 d = i + i; if (d >= n) d -= n; u64 q = d + 1; if (q >= n) q -= n; return (q - 2) / 3; }
__device__ __forceinline__ u64 bitsToCp(u32 b) {
  if (b < 0x29000000u || b > 0x3f800000u) return 0;
  u64 mant = (b & 0x7fffffu) | 0x800000u; int sh = (int)((b >> 23) & 0xff) - 105;
  return sh <= 0 ? (mant >> (-sh)) : (mant << sh);
}
__device__ __forceinline__ u64 derived(u32 b) { U p = mul64(KA, bitsToCp(b)); return (p.lo >> 40) | (p.hi << 24); }   // floor(Ka c / 2^40) < 2^64
__device__ __forceinline__ u64 getCp(Z z, u64 j, u64 nj) {
  u64 t = j / 3, s = j - 3 * t;
  if (s == 0) return bitsToCp(z[2 * t]);
  if (s == 2) return bitsToCp(z[2 * t + 1]);
  u64 p = nextMod(j, nj); return derived(z[(p / 3) * 2]);
}
#define T(w, v) s = addU(s, mulW(w, v))
__device__ __forceinline__ u64 c_r0(u64 x0, u64 y0, u64 x1, u64 y1, u64 x2, u64 y2, u64 x3, u64 y3, u64 x4, u64 y4, u64 x5) {
  U s = mulW(W1_0, x0); T(W3_1, y0); T(W1_3, x1); T(W3_4, y1); T(W1_6, x2); T(W3_7, y2); T(W1_9, x3); T(W3_10, y3); T(W1_12, x4); T(W3_13, y4); T(W1_15, x5);
  return s.hi >> 16;
}
__device__ __forceinline__ u64 c_r1(u64 x0, u64 y0, u64 x1, u64 y1, u64 x2, u64 y2, u64 x3, u64 y3, u64 x4, u64 y4) {
  U s = mulW(W1_1, x0); T(W3_2, y0); T(W1_4, x1); T(W3_5, y1); T(W1_7, x2); T(W3_8, y2); T(W1_10, x3); T(W3_11, y3); T(W1_13, x4); T(W3_14, y4);
  return s.hi >> 16;
}
__device__ __forceinline__ u64 c_r2(u64 yn, u64 x0, u64 y0, u64 x1, u64 y1, u64 x2, u64 y2, u64 x3, u64 y3, u64 x4, u64 y4) {
  U s = mulW(W3_0, yn); T(W1_2, x0); T(W3_3, y0); T(W1_5, x1); T(W3_6, y1); T(W1_8, x2); T(W3_9, y2); T(W1_11, x3); T(W3_12, y3); T(W1_14, x4); T(W3_15, y4);
  return s.hi >> 16;
}
// num1 / c1 against num2 / c2, exactly (192-bit products): -1, 0, 1
__device__ __forceinline__ int cmpFrac(U n1, u64 c1, U n2, u64 c2) {
  U a0 = mul64(n1.lo, c2), a1 = mul64(n1.hi, c2), b0 = mul64(n2.lo, c1), b1 = mul64(n2.hi, c1);
  U am = addU(mkU(a0.hi, 0), mkU(a1.lo, 0)), bm = addU(mkU(b0.hi, 0), mkU(b1.lo, 0));
  u64 a2 = a1.hi + am.hi, b2 = b1.hi + bm.hi;
  if (a2 != b2) return a2 < b2 ? -1 : 1;
  if (am.lo != bm.lo) return am.lo < bm.lo ? -1 : 1;
  if (a0.lo != b0.lo) return a0.lo < b0.lo ? -1 : 1;
  return 0;
}
__device__ __forceinline__ bool better(u64 g1, U n1, u64 c1, u64 i1, u64 g2, U n2, u64 c2, u64 i2) {
  if (i1 == ~0ull) return false;
  if (i2 == ~0ull) return true;
  if (g1 != g2) return g1 > g2;
  int c = cmpFrac(n1, c1, n2, c2); if (c == 0) return i1 < i2;
  return g1 ? c > 0 : c < 0;
}
__device__ __forceinline__ bool passCert(u64 cm, u64 cp, u32 tau) { return cm > cp && geU(shlU(cm - cp, tau), mkU(cp, 0)); }
__device__ __forceinline__ u64 kOf(u64 c, u64 cp) { return cp ? (c + cp - 1) / cp : ~0ull; }

__device__ void storeRec(Rec *out, Rec r) {   // block reduction by thread 0 (serial, exact)
  __shared__ Rec sh[192]; sh[threadIdx.x] = r; __syncthreads();
  if (threadIdx.x == 0) {
    Rec a = sh[0];
    for (int t = 1; t < 192; t++) { Rec b = sh[t];
      a.fails += b.fails; if (b.firstFail < a.firstFail) a.firstFail = b.firstFail; if (b.k0 > a.k0) a.k0 = b.k0; if (b.k2 > a.k2) a.k2 = b.k2; a.r1count += b.r1count;
      if (better(b.bestNeg, mkU(b.numLo, b.numHi), b.bestC, b.bestI, a.bestNeg, mkU(a.numLo, a.numHi), a.bestC, a.bestI)) {
        a.bestI = b.bestI; a.bestNeg = b.bestNeg; a.numLo = b.numLo; a.numHi = b.numHi; a.bestC = b.bestC; } }
    out[blockIdx.x] = a;
  }
}
__device__ __forceinline__ void pushExc(u64 *cnt, u64 *exc, u64 maxExc, u64 j) { u64 ix = atomicAdd(cnt, 1ull); if (ix < maxExc) exc[ix] = j; }

extern "C" __global__ void __launch_bounds__(192) pass1(Z z, const u64 *__restrict__ starts, P p, Rec *out, u64 *excCnt, u64 *exc) {
  __shared__ u64 shA[192], shB[192], shC[192];
  const u32 lid = threadIdx.x, grp = lid / 3, lane = lid - grp * 3;
  const u64 localCh = (u64)blockIdx.x * 64 + grp; const bool act = localCh < p.count;
  const u64 n = p.n, nj = p.nj, L = p.L, ch = p.off + localCh;
  u64 steps = 0; if (act) { u64 e = (ch + 1) * L; if (e > nj) e = nj; steps = e - ch * L; }
  const u64 blocks = steps / 3, maxBlocks = L / 3;
  Rec r; r.fails = 0; r.firstFail = ~0ull; r.bestI = ~0ull; r.bestNeg = 0; r.numLo = 0; r.numHi = 0; r.bestC = 1; r.k0 = 1; r.k2 = 1; r.r1count = 0;
  U bestNum = mkU(0, 0); double bestF = 1e300;
  u64 cur = 0, y0 = 0, x1 = 0, y1 = 0, x2 = 0, y2 = 0, x3 = 0, y3 = 0, x4 = 0, y4 = 0, x5 = 0;
  if (act && blocks > 0) {
    cur = starts[localCh] + lane * nj;
    u64 q = nextMod(cur, n);
    y0 = getCp(z, J2(q, n), nj); q = nextMod(nextMod(q, n), n);
    x1 = getCp(z, J0(q, n), nj); q = nextMod(q, n);
    y1 = getCp(z, J2(q, n), nj); q = nextMod(nextMod(q, n), n);
    x2 = getCp(z, J0(q, n), nj); q = nextMod(q, n);
    y2 = getCp(z, J2(q, n), nj); q = nextMod(nextMod(q, n), n);
    x3 = getCp(z, J0(q, n), nj); q = nextMod(q, n);
    y3 = getCp(z, J2(q, n), nj); q = nextMod(nextMod(q, n), n);
    x4 = getCp(z, J0(q, n), nj); q = nextMod(q, n);
    y4 = getCp(z, J2(q, n), nj); q = nextMod(nextMod(q, n), n);
    x5 = getCp(z, J0(q, n), nj);
  }
  for (u64 blk = 0; blk < maxBlocks; blk++) {
    const bool in = act && blk < blocks;
    u64 x0 = 0, cA = 0;
    if (in) { x0 = getCp(z, J0(cur, n), nj); cA = c_r0(x0, y0, x1, y1, x2, y2, x3, y3, x4, y4, x5); u64 kk = kOf(cA, x0); if (kk > r.k0) r.k0 = kk; }
    shA[lid] = cA; __syncthreads();
    u32 bitsA = 0;
    if (in && lane == 0) {
      u32 b = grp * 3; u64 cm = min(shA[b], min(shA[b + 1], shA[b + 2]));
      u64 j = cur; if (j >= nj) j -= nj; if (j >= nj) j -= nj;
      bitsA = z[(j / 3) * 2];
      if (!passCert(cm, bitsToCp(bitsA), p.tau)) pushExc(excCnt, exc, p.maxExc, j);
    }
    u64 cB = 0;
    if (in) {
      cur = stepBack(cur, n);
      cB = c_r1(x0, y0, x1, y1, x2, y2, x3, y3, x4, y4);
      U lhs = shlU(cB, 40), rhs = mul64(NA, cA), num; u64 neg = 0;
      if (geU(rhs, lhs)) num = subU(rhs, lhs); else { neg = 1; num = subU(lhs, rhs); r.fails++; if (cur < r.firstFail) r.firstFail = cur; }
      r.r1count++;
      double f = (neg ? -1.0 : 1.0) * (dblU(num) / ((double)cB * 1099511627776.0 + 1.0));
      if (r.bestI == ~0ull || neg > r.bestNeg || (neg == r.bestNeg && f <= bestF + fabs(bestF) * 1e-3 + 1e-13)) {
        if (better(neg, num, cB, cur, r.bestNeg, bestNum, r.bestC, r.bestI)) { r.bestI = cur; r.bestNeg = neg; bestNum = num; r.bestC = cB; bestF = f; }
      }
    }
    shB[lid] = cB; __syncthreads();
    if (in && lane == 0) {
      u32 b = grp * 3; u64 cm = min(shB[b], min(shB[b + 1], shB[b + 2]));
      u64 j = cur; if (j >= nj) j -= nj; if (j >= nj) j -= nj;
      if (!passCert(cm, derived(bitsA), p.tau)) pushExc(excCnt, exc, p.maxExc, j);
    }
    u64 yn = 0, cC = 0;
    if (in) { cur = stepBack(cur, n); yn = getCp(z, J2(cur, n), nj); cC = c_r2(yn, x0, y0, x1, y1, x2, y2, x3, y3, x4, y4); u64 kk = kOf(cC, yn); if (kk > r.k2) r.k2 = kk; }
    shC[lid] = cC; __syncthreads();
    if (in && lane == 0) {
      u32 b = grp * 3; u64 cm = min(shC[b], min(shC[b + 1], shC[b + 2]));
      u64 j = cur; if (j >= nj) j -= nj; if (j >= nj) j -= nj;
      if (!passCert(cm, bitsToCp(z[(j / 3) * 2 + 1]), p.tau)) pushExc(excCnt, exc, p.maxExc, j);
    }
    if (in && blk + 1 < blocks) {
      cur = stepBack(cur, n);
      x5 = x4; x4 = x3; x3 = x2; x2 = x1; x1 = x0;
      y4 = y3; y3 = y2; y2 = y1; y1 = y0; y0 = yn;
    }
  }
  r.numLo = bestNum.lo; r.numHi = bestNum.hi;
  storeRec(out, r);
}

// pass 3: the suspect classes, each judged exactly by the plain chain sum (Neon's evalC_exact128)
__device__ u64 cExact(Z z, u64 i, u64 n, u64 nj) {
  const U W1T[16] = { W1_0, W1_1, W1_2, W1_3, W1_4, W1_5, W1_6, W1_7, W1_8, W1_9, W1_10, W1_11, W1_12, W1_13, W1_14, W1_15 };
  const U W3T[16] = { W3_0, W3_1, W3_2, W3_3, W3_4, W3_5, W3_6, W3_7, W3_8, W3_9, W3_10, W3_11, W3_12, W3_13, W3_14, W3_15 };
  U s = mkU(0, 0); u64 r = i % 3;
  for (int t = 0; t < 16; t++) {
    if (r == 0) s = addU(s, mulW(W1T[t], getCp(z, J0(i, n), nj))); else if (r == 2) s = addU(s, mulW(W3T[t], getCp(z, J2(i, n), nj)));
    i = nextMod(i, n); r = r == 0 ? 2 : r - 1;
  }
  return s.hi >> 16;
}
extern "C" __global__ void __launch_bounds__(192) pass3(Z z, const u64 *__restrict__ cls, P p, Rec *out) {
  u64 t = (u64)blockIdx.x * 192 + threadIdx.x;
  Rec r; r.fails = 0; r.firstFail = ~0ull; r.bestI = ~0ull; r.bestNeg = 0; r.numLo = 0; r.numHi = 0; r.bestC = 1; r.k0 = 1; r.k2 = 1; r.r1count = 0;
  if (t < p.count) {
    u64 i = cls[t], n = p.n, nj = p.nj, rr = i % 3;
    u64 ci = cExact(z, i, n, nj), cn = cExact(z, nextMod(i, n), n, nj);
    U lhs = shlU(ci, 40), rhs = mul64(NA, cn);
    if (rr != 1) { u64 j = rr == 0 ? J0(i, n) : J2(i, n);
      u64 cm = min(cExact(z, j, n, nj), min(cExact(z, j + nj, n, nj), cExact(z, j + 2 * nj, n, nj)));
      rhs = addU(rhs, mul64(rr == 0 ? N1 : N3, cm)); }
    U num; if (geU(rhs, lhs)) num = subU(rhs, lhs); else { num = subU(lhs, rhs); r.bestNeg = 1; r.fails = 1; r.firstFail = i; }
    r.bestI = i; r.numLo = num.lo; r.numHi = num.hi; r.bestC = ci;
  }
  storeRec(out, r);
}
