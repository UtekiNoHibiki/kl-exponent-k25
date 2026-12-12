// klz3g.cu - 7 Dec 2026 (Claude): klz3d.cu with a buffer for the new words (make_klz3g.js)
// klz3d.cu — 6 Dec 2026 (Claude): klz3p.cu with a descending update (update = 2), see make_klz3d.js.
// klz3p.cu — 6 Dec 2026 (Claude): klz3a.cu (3 Dec) with the packed 12-bit anchored store of the k = 25 design
// (2026-12-05\k25\DESIGN.md, build 1 and 2). Two stored entries s = 2u, 2u + 1 (that is j = 3u and 3u + 2) share 3 bytes: L0 in bits
// 0-11, L1 in bits 12-23. In the update sweep one thread owns a pair and writes its 3 bytes, so no two threads ever write the same byte.
// Decoding is exact and the same everywhere: T = L + base(s), x = M[T mod 2^FB] * 2^(T >> FB), where M is a 2^FB-entry f32 table the
// host makes once and writes into the certificate (z12a), so the builder, zcheck3 and gjp all read the same bits.
// base(s) = b16[sA] * 2^(FB - 8) + R0q, as in klz3a.cu (b16 = round(256 log2 x) of a lower level's certificate).
typedef unsigned long long u64;
typedef unsigned char u8;
#ifndef FB
#define FB 10
#endif
#define FM ((1 << FB) - 1)
#define SC ((float)(1 << FB))
struct P { u64 M1, nj, off, cnt; int H, update, all; float a, b1, b3, rho; u64 nA3; int R0q, pad; };
__device__ __forceinline__ int baseq(const short *__restrict__ bs, u64 s, const P &p) {
  u64 h = s >> 1;
#ifdef SMALL
  u64 m = (u64)((unsigned)h % (unsigned)p.nA3);
#else
  u64 m = h % p.nA3;
#endif
  return (int)__ldg(bs + 2 * m + (s & 1)) * (1 << (FB - 8)) + p.R0q;
}
__device__ __forceinline__ float dec(const u8 *__restrict__ v, const short *__restrict__ bs, const float *__restrict__ M, u64 s, const P &p) {
  u64 b = 3 * (s >> 1); unsigned w = (unsigned)__ldg(v + b) | ((unsigned)__ldg(v + b + 1) << 8) | ((unsigned)__ldg(v + b + 2) << 16);
  int T = (int)((s & 1) ? (w >> 12) : (w & 4095u)) + baseq(bs, s, p);
  return ldexpf(__ldg(M + (T & FM)), T >> FB);                  // exact: M[f] in [1, 2) scaled by a power of two
}
__device__ __forceinline__ unsigned enc(float x, const short *__restrict__ bs, u64 s, const P &p, unsigned long long *lohi) {
  int e; float m = frexpf(x, &e); m *= 2.f; e -= 1;          // x = m * 2^e, m in [1, 2)
  int L = e * (1 << FB) + __float2int_rn(log2f(m) * SC) - baseq(bs, s, p);
  if (L < 0 || L > 4095 || !(x > 0.f)) { atomicAdd(&lohi[2], 1ull); L = L < 0 || !(x > 0.f) ? 0 : 4095; }
  return (unsigned)L;
}
// the largest word whose value is <= x, but never above the old value vj (update = 2)
__device__ __forceinline__ unsigned encDown(float x, float vj, const short *__restrict__ bs, const float *__restrict__ M, u64 s, const P &p, unsigned long long *lohi) {
  if (vj < x) x = vj;
  int e; float m = frexpf(x, &e); m *= 2.f; e -= 1; int T = e * (1 << FB) + __float2int_rn(log2f(m) * SC);
  if (ldexpf(__ldg(M + (T & FM)), T >> FB) > x) T--;
  int L = T - baseq(bs, s, p);
  if (L < 0 || L > 4095 || !(x > 0.f)) { atomicAdd(&lohi[2], 1ull); L = L < 0 || !(x > 0.f) ? 0 : 4095; }
  return (unsigned)L;
}
__device__ __forceinline__ float getc(const u8 *__restrict__ v, const short *__restrict__ bs, const float *__restrict__ M, u64 j, const P &p) {
  unsigned r = (unsigned)(j % 3);
  if (r == 1) { u64 q = (4 * j + 2) % p.nj; return p.a * dec(v, bs, M, 2 * (q / 3), p); }
  return dec(v, bs, M, 2 * (j / 3) + (r == 2), p);
}
__device__ float cval(const u8 *__restrict__ v, const short *__restrict__ bs, const float *__restrict__ M, u64 i, const P &p) {   // klz3a.cu's chain sum
  const u64 n = p.M1; float s = 0.f, w = 1.f; unsigned r = (unsigned)(i % 3);
  for (int t = 0; t < p.H; t++) {
    u64 nx = 4 * i + 2; while (nx >= n) nx -= n;
    if (r == 0) s = fmaf(w * p.b1, getc(v, bs, M, (nx - 2) / 3, p), s);
    else if (r == 2) { u64 q = 2 * i + 1; if (q >= n) q -= n; s = fmaf(w * p.b3, getc(v, bs, M, (q - 2) / 3, p), s); }
    w *= p.a; i = nx; r = r == 0 ? 2 : r - 1;
  }
  return s;
}
// all = 1: one thread a class j (0 <= j < nj), no writes. all = 0: one thread a PAIR u (j = 3u, 3u + 2), both updated, 3 bytes written.
extern "C" __global__ void ksweep(u8 *v, const short *bs, const float *M, P p, unsigned long long *lohi, unsigned *tmp) {
  u64 t = p.off + (u64)blockIdx.x * blockDim.x + threadIdx.x;
  double lo = 1e300, hi = 0;
  if (t < p.off + p.cnt) {
    if (p.all) {
      u64 j = t; float x = cval(v, bs, M, j, p), y = cval(v, bs, M, j + p.nj, p), z = cval(v, bs, M, j + 2 * p.nj, p);
      float f = fminf(x, fminf(y, z)), vj = getc(v, bs, M, j, p); double r = (double)f / (double)vj; lo = r; hi = r;
    } else {
      unsigned Lw[2] = { 0, 0 };
      for (int q = 0; q < 2; q++) {
        u64 j = 3 * t + 2 * q; float x = cval(v, bs, M, j, p), y = cval(v, bs, M, j + p.nj, p), z = cval(v, bs, M, j + 2 * p.nj, p);
        float f = fminf(x, fminf(y, z)), vj = getc(v, bs, M, j, p); double r = (double)f / (double)vj; lo = r < lo ? r : lo; hi = r > hi ? r : hi;
        if (p.update == 1) Lw[q] = enc(0.5f * (vj + f / p.rho), bs, 2 * t + q, p, lohi);
        else if (p.update == 2) Lw[q] = encDown(f / 1.000001f, vj, bs, M, 2 * t + q, p, lohi);
      }
      if (p.update) tmp[t - p.off] = Lw[0] | (Lw[1] << 12);
    }
  }
  for (int o = 16; o; o >>= 1) { double a = __shfl_down_sync(0xffffffffu, lo, o), b = __shfl_down_sync(0xffffffffu, hi, o); lo = a < lo ? a : lo; hi = b > hi ? b : hi; }
  if ((threadIdx.x & 31) == 0) { atomicMin(&lohi[0], (unsigned long long)__double_as_longlong(lo)); atomicMax(&lohi[1], (unsigned long long)__double_as_longlong(hi)); }
}
extern "C" __global__ void kput(u8 *v, P p, const unsigned *tmp) {   // 7 Dec: the chunk's new pairs into the store, after the chunk has read it
  u64 t = p.off + (u64)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < p.off + p.cnt) { unsigned w = tmp[t - p.off]; v[3 * t] = (u8)w; v[3 * t + 1] = (u8)(w >> 8); v[3 * t + 2] = (u8)(w >> 16); }
}
