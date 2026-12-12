// sck4.c: sck3.c with 12-bit groups on disk for z12a files (mk4.py).
// sck3.c: sck2.c with progress lines (mk3.py).
// sck2.c - 8 Dec 2026 (Claude): sck.c with 2-byte groups for z12a files (mk2.py).
// sck.c - 8 Dec 2026 (Claude): an exact Krasikov-Lagarias check on the CPU that never holds the whole certificate.
// Claim checked: c'(i mod N) <= S(i) for every class i < n = 3^(k-1), N = n/3, where S(i) = w(i) + a S(4i+2) is cut off somewhere at or after 16 steps.
//   w(3u) = b1 c'(4u mod N), w(3u+1) = 0, w(3u+2) = b3 c'(2u+1 mod N); c'(j) for j = 1 mod 3 is floor(Ka c'(4j+2 mod N) / 2^40).
// Then c := S satisfies every inequality: the walk gives H(next) >= H(i) - 1 everywhere (the seam included), and c' <= the min over the three lifts.
// The walk: i = lo + Q hi, Q = 3^(s+1). i -> 4i+2 maps lo to (4 lo + 2) mod Q, one cycle through all Q residues. We go round it backwards; R[hi] is S for the current lo.
// All integers; every rounding lowers S. Units: c' = floor(x 2^45), S in 2^-16 of that.
// pass 1 (sck split k-file dir s): entries grouped by j mod 3^s into dir/g<r> (f32 bits; z12a is decoded). pass 2 (sck check k-file dir s Na N1 N3).
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>
typedef uint64_t u64; typedef unsigned __int128 u128; typedef uint32_t u32;
static int k, s; static u64 n, N, q3, Q, m, ns, Ka; static const char *dir; static long long gr = 0, rd = 0; static int wd = 4; static u64 *LT = 0; static short *an = 0; static u64 na3 = 1; static int FB = 0; static long long R0 = 0, E0 = 0; static unsigned char *tp = 0;
static u64 ival(u32 bb) { int f = (bb >> 23) & 255; if (!f || bb >> 31) return 0; int e = f - 127; u64 x = (bb & 0x7fffff) | 0x800000; if (e + 22 < -63) return 0; return e + 22 >= 0 ? (e > 0 ? 0 : x << (e + 22)) : x >> (-(e + 22)); }
#define NC 5
static struct { long long r; void *v; long long t; } C[NC]; static long long tick = 0;
static void *grp(u64 r) { int b = 0; for (int i = 0; i < NC; i++) { if (C[i].r == (long long)r) { C[i].t = ++tick; return C[i].v; } if (C[i].t < C[b].t) b = i; }
  char fn[600]; snprintf(fn, 600, "%s/g%llu", dir, (unsigned long long)r); FILE *f = fopen(fn, "rb"); u64 pb = (3 * m + 1) / 2; if (!f || (wd == 2 ? fread(tp, 1, pb, f) != pb : fread(C[b].v, wd, m, f) != m) || fgetc(f) != EOF) { printf("group %llu missing or short REFUSED\n", (unsigned long long)r); exit(1); } fclose(f); gr++; rd += wd == 2 ? pb : wd * m;
  if (wd == 2) { u64 pr = q3 / 3, u0 = r / 3, bad = 0; int e = r % 3 / 2; uint16_t *v = C[b].v;
#pragma omp parallel for reduction(+:bad)
    for (long long y = 0; y < (long long)m; y++) { const unsigned char *p = tp + y / 2 * 3; int w = y & 1 ? p[1] >> 4 | p[2] << 4 : p[0] | (p[1] & 15) << 8; long long T = w + (long long)an[2 * ((y * pr + u0) % na3) + e] * (1LL << (FB - 8)) + R0; if (T < -32768 || T > 32767) bad++; v[y] = (uint16_t)(T + 32768); }
    if (bad) { printf("T out of 16 bits in group %llu REFUSED\n", (unsigned long long)r); exit(1); } }
  C[b].r = r; C[b].t = ++tick; return C[b].v; }
// c' on the progression j = (A + B h) mod N with A mod 3^s fixed and B a multiple of 3^s: a group and an affine map of the high part
typedef struct { void *v; u64 a, b; int der; } V;
static V view(u64 A, u64 B) { V x; x.der = 0; A %= N; if (A % 3 == 1) { A = (4 * A + 2) % N; B = 4 * B; x.der = 1; } x.v = grp(A % q3); x.a = A / q3; x.b = (B / q3) % m; return x; }
static inline u64 get(const V *x, u64 p) { u64 c = LT ? LT[((uint16_t *)x->v)[p]] : ival(((u32 *)x->v)[p]); return x->der ? (u64)(((u128)Ka * c) >> 40) : c; }
int main(int c, char **A) { if (c < 5) return 2; FILE *f = fopen(A[2], "rb"); u64 h[12]; if (!f || fread(h, 8, 6, f) != 6) return 2; dir = A[3]; s = atoi(A[4]); k = h[1]; ns = h[4]; Ka = h[3]; N = 1; for (int i = 0; i < k - 2; i++) N *= 3; n = 3 * N; q3 = 1; for (int i = 0; i < s; i++) q3 *= 3; Q = 3 * q3; m = N / q3;
  if (ns != N / 3 * 2 || s < 2 || m < 81) { printf("header REFUSED\n"); return 1; } double t0 = omp_get_wtime();
  int z = h[2] == 12; float *M = 0; if (z) wd = 2; else if (h[2] != 32) return 2;
  if (!strcmp(A[1], "split")) {
    if (z) { if (fread(h + 6, 8, 6, f) != 6) return 2; FB = h[5]; R0 = h[6]; E0 = h[7]; na3 = h[8] / 2; M = malloc(4 << FB); u64 hp = (h[8] * 2 + 7) / 8 * 8; an = malloc(hp); if (fread(M, 4, 1 << FB, f) != (size_t)1 << FB || fread(an, 1, hp, f) != hp) return 2; }
    u64 bad = 0; FILE **o = calloc(q3, sizeof *o); u32 *lost = 0; (void)lost; char fn[600]; 
#ifdef _WIN32
    _setmaxstdio(4096);
#endif

    for (u64 r = 0; r < q3; r++) if (r % 3 != 1) { snprintf(fn, 600, "%s/g%llu", dir, (unsigned long long)r); if (!(o[r] = fopen(fn, "wb"))) return 3; }
    u64 rows = 1; while (rows * 2 * q3 < (1u << 26) && rows * 2 <= m) rows *= 2; u64 pr = q3 / 3; unsigned char *in = malloc(rows * pr * 8); u32 *ou = malloc(rows * 4);   // a row: q3 consecutive j, pr pairs
    for (u64 g = 0; g < m; g += rows) { u64 R = m - g < rows ? m - g : rows, bytes = R * pr * (z ? 3 : 8); if (fread(in, 1, bytes, f) != bytes) { printf("file short REFUSED\n"); return 1; }
      for (u64 u = 0; u < pr; u++) for (int e = 0; e < 2; e++) { u64 r = 3 * u + 2 * e;
#pragma omp parallel for reduction(+:bad)
        for (long long y = 0; y < (long long)R; y++) { u32 bb; if (!z) memcpy(&bb, in + 8 * (y * pr + u) + 4 * e, 4); else { unsigned char *b = in + 3 * (y * pr + u); unsigned w = b[0] | b[1] << 8 | (unsigned)b[2] << 16; 
            ((uint16_t *)ou)[y] = (uint16_t)(e ? w >> 12 : w & 4095); continue; } ou[y] = bb; }
        u64 L = R; if (z) { uint16_t *c = (uint16_t *)ou; unsigned char *q = (unsigned char *)ou; if (R & 1) c[R] = 0; for (u64 y = 0; y < R; y += 2) { unsigned a = c[y], d = c[y + 1]; u64 t = y / 2 * 3; q[t] = a; q[t + 1] = a >> 8 | (d & 15) << 4; q[t + 2] = d >> 4; } L = (3 * R + 1) / 2; }
        if (fwrite(ou, z ? 1 : wd, L, o[r]) != L) { puts("disk full"); return 3; } }
      if (omp_get_wtime() - t0 > 20 && g / rows % 20 == 0) { fprintf(stderr, "split %.1f %%, %.0f s\n", 100.0 * g / m, omp_get_wtime() - t0); fflush(stderr); } }
    if (bad) { puts("T out of 16 bits REFUSED"); return 1; } if (fgetc(f) != EOF) { printf("file long REFUSED\n"); return 1; } for (u64 r = 0; r < q3; r++) if (o[r] && fclose(o[r])) return 3; printf("split k %d into %llu groups of %llu, %.1f s\n", k, (unsigned long long)(q3 / 3 * 2), (unsigned long long)m, omp_get_wtime() - t0); return 0; }
  u64 Na = strtoull(A[5], 0, 10), N1 = strtoull(A[6], 0, 10), N3 = strtoull(A[7], 0, 10); for (int i = 0; i < NC; i++) { C[i].r = -1; C[i].t = 0; C[i].v = malloc(m * wd); }
  if (z) { if (fread(h + 6, 8, 6, f) != 6) return 2; FB = h[5]; R0 = h[6]; E0 = h[7]; na3 = h[8] / 2; M = malloc(4 << FB); u64 hp = (h[8] * 2 + 7) / 8 * 8; an = malloc(hp); tp = malloc(3 * m / 2 + 8); if (fread(M, 4, 1 << FB, f) != (size_t)1 << FB || fread(an, 1, hp, f) != hp) return 2; LT = calloc(65536, 8);
    for (long long T = -32768; T < 32768; T++) { long long fl = 127 + (T >> FB) - E0; u32 mb; memcpy(&mb, &M[T & ((1LL << FB) - 1)], 4); if (fl >= 1 && fl <= 254 && (mb >> 23) == 127) LT[T + 32768] = ival((u32)fl << 23 | (mb & 0x7fffff)); } }
  u64 *R = calloc(m, 8), *R2 = malloc(m * 8); if (!R2) return 2; u64 inv4 = 1; while (4 * inv4 % Q != 1) inv4++; u64 lo = 0, fails = 0, zeros = 0, done = 0, wc = 0; double worst = 1e300; const int WARM = 24;
  for (u64 st = 0; st < Q + WARM; st++) { // S at i = lo + Q x from S at 4i + 2 = (4 lo + 2 + 4 Q x) mod n, high part (cy + 4x) mod m
    u64 cy = (4 * lo + 2) / Q; int r = lo % 3; V w = { 0 }, cj = view(lo, Q); if (r == 0) w = view(4 * (lo / 3), 4 * q3); else if (r == 2) w = view(2 * (lo / 3) + 1, 2 * q3);
    if (r == 0 && cj.v == 0) return 9; int chk = st >= WARM; u64 nb = r == 0 ? N1 : N3; double W = 1e300; u64 Wi = 0;
#pragma omp parallel reduction(+:fails,zeros)
    { double lw = 1e300; u64 li = 0; int T = omp_get_num_threads(), me = omp_get_thread_num(); u64 x0 = m * me / T, x1 = m * (me + 1) / T, p4 = (cy + 4 * x0) % m, pw = r == 1 ? 0 : (u64)((w.a + (u128)w.b * x0) % m), pc = (u64)((cj.a + (u128)cj.b * x0) % m);
      for (u64 x = x0; x < x1; x++) { u64 S = (u64)(((u128)Na * R[p4]) >> 40); if (r != 1) { S += (u64)(((u128)nb * get(&w, pw)) >> 24); pw += w.b; if (pw >= m) pw -= m; } R2[x] = S; p4 += 4; if (p4 >= m) p4 -= m;
        if (chk) { u64 cc = get(&cj, pc); if (!cc || cc > 1ull << 45) zeros++; else { u64 t = cc << 16; if (S < t) fails++; double d = ((double)S - (double)t) / (double)t; if (d < lw) { lw = d; li = lo + Q * x; } } } pc += cj.b; if (pc >= m) pc -= m; }
#pragma omp critical
      if (lw < W) { W = lw; Wi = li; } }
    if (chk) { done += m; if (W < worst) { worst = W; wc = Wi; } } u64 *t = R; R = R2; R2 = t; if (st % (Q / 100 + 1) == 0 && omp_get_wtime() - t0 > 20) { fprintf(stderr, "check %llu of %llu steps, %.0f s, failing %llu, read %.1f GB\n", (unsigned long long)st, (unsigned long long)(Q + WARM), omp_get_wtime() - t0, (unsigned long long)fails, rd / 1e9); fflush(stderr); } lo = (lo + Q - 2 % Q) % Q * inv4 % Q; }
  printf("sck k %d s %d classes %llu (want %llu) failing %llu zero or too large %llu least margin %+.4e at i %llu %s %.1f s, %lld group reads (%.2f GB), memory %.0f MB (file %.0f MB as f32)\n", k, s, (unsigned long long)done, (unsigned long long)n, (unsigned long long)fails, (unsigned long long)zeros, worst, (unsigned long long)wc,
    !fails && !zeros && done == n ? "PROVEN" : "REFUSED", omp_get_wtime() - t0, gr, rd / 1e9, (NC * 1.0 * wd + 16) * m / 1e6, ns * 4.0 / 1e6); return fails || zeros; }
