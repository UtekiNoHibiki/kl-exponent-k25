// gjp.c - 6 Dec 2026 (Claude): gj.c that also judges a z12a certificate (klz3p.c, the k = 25 design's packed 12-bit anchored store),
// with gjp.cu beside it. The z12a words are decoded to f32 bits (on the host for the range checks and the CPU re-computation, on the GPU
// by gjp.cu's Z) exactly as zcheck3 does; the judging itself is gj's. A b = 32 file is judged as before.
// gj.c - 1 Dec 2026 (Claude): host of gj.cu, the CUDA port of Neon's Test 24 judge (gcheck.mjs, run31). Judges one z-certificate
// (b = 32) exactly: header and range checks while streaming the file to the GPU, pass1 over every class, Neon's single-pass
// certification of the r = 0 / r = 2 classes (exact, on the host in 256-bit integers), pass3 on the exception classes, and a CPU
// re-computation of the reported least-slack class (and the first failing class) straight from the file.
// Portable like klz.c: Windows (MSYS2 gcc, nvcuda.dll + NVRTC) and Linux (Colab: libcuda.so.1 + libnvrtc.so), no nvcc.
// Build: gcc -O2 gj.c -o gj.exe   (Linux: gcc -O2 gj.c -o gj -ldl -lm)
// Run:   gj z-file Na N1 N3 [chunkChains=12288] [arch=compute_61] [L=720] [tau=20] [maxExc=4194304] [devMB: GPU room for the certificate, MB; 0 = all free but 1.5 GB]   (gj.cu beside it; H = 16)
// Pass 2 of gcheck.mjs (the fallback when the exceptions overflow or the certification fails) is NOT ported: then it says INCONCLUSIVE.
#define _FILE_OFFSET_BITS 64
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#ifdef _WIN32
#include <windows.h>
#define API __stdcall
typedef HMODULE LIB; static LIB openlib(const char *n) { return LoadLibraryA(n); } static void *sym(LIB l, const char *n) { return (void *)GetProcAddress(l, n); }
static double now(void) { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart / f.QuadPart; }
#define fseek64 _fseeki64
#else
#include <dlfcn.h>
#include <time.h>
#define API
typedef void *LIB; static LIB openlib(const char *n) { return dlopen(n, RTLD_NOW); } static void *sym(LIB l, const char *n) { return dlsym(l, n); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
#define fseek64 fseeko
#endif
typedef uint64_t u64; typedef uint32_t u32; typedef unsigned __int128 u128; typedef unsigned long long CUdp; typedef int CUr; typedef void *CUh;
#define D(name, ...) typedef CUr (API *t_##name)(__VA_ARGS__); static t_##name name;
D(cuInit, unsigned) D(cuDeviceGet, int *, int) D(cuDeviceGetName, char *, int, int) D(cuCtxCreate_v2, CUh *, unsigned, int)
D(cuModuleLoadData, CUh *, const void *) D(cuModuleGetFunction, CUh *, CUh, const char *) D(cuMemAlloc_v2, CUdp *, size_t)
D(cuMemcpyHtoD_v2, CUdp, const void *, size_t) D(cuMemcpyDtoH_v2, void *, CUdp, size_t) D(cuCtxSynchronize, void) D(cuMemGetInfo_v2, size_t *, size_t *)
D(cuMemHostAlloc, void **, size_t, unsigned) D(cuMemHostGetDevicePointer_v2, CUdp *, void *, unsigned)
D(cuLaunchKernel, CUh, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUh, void **, void **)
typedef int (*t_nC)(CUh *, const char *, const char *, int, const char **, const char **); typedef int (*t_nK)(CUh, int, const char **);
typedef int (*t_nS)(CUh, size_t *); typedef int (*t_nG)(CUh, char *);
#define CK(x) do { CUr e_ = (x); if (e_) { fprintf(stderr, "CUDA error %d at line %d\n", e_, __LINE__); exit(3); } } while (0)
typedef struct { u64 n, nj, off, count, maxExc; u32 L, tau; } P;
typedef struct { u64 fails, firstFail, bestI, bestNeg, numLo, numHi, bestC, k0, k2, r1count; } Rec;

static int cmpFrac(u128 n1, u64 c1, u128 n2, u64 c2) {   // n1 / c1 against n2 / c2 exactly
  u128 a0 = (u128)(u64)n1 * c2, a1 = (u128)(u64)(n1 >> 64) * c2, b0 = (u128)(u64)n2 * c1, b1 = (u128)(u64)(n2 >> 64) * c1;
  u128 am = (a0 >> 64) + (u64)a1, bm = (b0 >> 64) + (u64)b1;
  u64 a2 = (u64)(a1 >> 64) + (u64)(am >> 64), b2 = (u64)(b1 >> 64) + (u64)(bm >> 64);
  if (a2 != b2) return a2 < b2 ? -1 : 1;
  if ((u64)am != (u64)bm) return (u64)am < (u64)bm ? -1 : 1;
  if ((u64)a0 != (u64)b0) return (u64)a0 < (u64)b0 ? -1 : 1;
  return 0;
}
static int better(u64 g1, u128 n1, u64 c1, u64 i1, u64 g2, u128 n2, u64 c2, u64 i2) {
  if (i1 == ~0ull) return 0; if (i2 == ~0ull) return 1; if (g1 != g2) return g1 > g2;
  int c = cmpFrac(n1, c1, n2, c2); if (c == 0) return i1 < i2; return g1 ? c > 0 : c < 0;
}
static void fold(Rec *a, const Rec *b) {
  a->fails += b->fails; if (b->firstFail < a->firstFail) a->firstFail = b->firstFail; if (b->k0 > a->k0) a->k0 = b->k0; if (b->k2 > a->k2) a->k2 = b->k2;
  a->r1count += b->r1count;
  if (better(b->bestNeg, ((u128)b->numHi << 64) | b->numLo, b->bestC, b->bestI, a->bestNeg, ((u128)a->numHi << 64) | a->numLo, a->bestC, a->bestI)) {
    a->bestI = b->bestI; a->bestNeg = b->bestNeg; a->numLo = b->numLo; a->numHi = b->numHi; a->bestC = b->bestC; }
}
static void mul256(u128 a, u128 b, u64 r[4]) {   // full 128 x 128 -> 256
  u64 a0 = (u64)a, a1 = (u64)(a >> 64), b0 = (u64)b, b1 = (u64)(b >> 64);
  u128 p00 = (u128)a0 * b0, p01 = (u128)a0 * b1, p10 = (u128)a1 * b0, p11 = (u128)a1 * b1;
  u128 mid = (p00 >> 64) + (u64)p01 + (u64)p10;
  r[0] = (u64)p00; r[1] = (u64)mid;
  u128 hi = (mid >> 64) + (p01 >> 64) + (p10 >> 64) + (u64)p11;
  r[2] = (u64)hi; r[3] = (u64)(hi >> 64) + (u64)(p11 >> 64);
}
static int gt256(const u64 a[4], const u64 b[4]) { for (int t = 3; t >= 0; t--) if (a[t] != b[t]) return a[t] > b[t]; return 0; }
static u64 cpOfBits(u32 b) { if (b < 0x29000000u || b > 0x3f800000u) return ~0ull; u64 m = (b & 0x7fffffu) | 0x800000u; int sh = (int)((b >> 23) & 0xff) - 105; return sh <= 0 ? m >> (-sh) : m << sh; }

// the CPU re-computation straight from the file (gcheck.mjs evalSingleClassFromFileCPU)
static FILE *gf; static u64 gn, gnj, gKa; static u128 gW1[16], gW3[16];
static int z12 = 0, zFB = 0; static long long zR0q = 0, zE0 = 0; static u64 zA3 = 1, zOff = 48; static int16_t *zhb = 0; static u32 *zM = 0;   // 6 Dec: z12a
static u32 z12bits(const unsigned char *p, u64 s) {   // p: the 3 bytes of entry s's pair; as zcheck3.c's z12bits()
  unsigned w = p[0] | (p[1] << 8) | ((unsigned)p[2] << 16), L = (s & 1) ? w >> 12 : w & 4095u;
  long long T = (long long)L + (long long)zhb[2 * ((s >> 1) % zA3) + (s & 1)] * (1LL << (zFB - 8)) + zR0q, fld = 127 + (T >> zFB) - zE0;
  if (fld < 1 || fld > 254) return 0; return ((u32)fld << 23) | (zM[T & ((1LL << zFB) - 1)] & 0x7fffffu); }
static u32 rdBits(u64 idx) { u32 b;
  if (z12) { unsigned char p[3]; fseek64(gf, zOff + (idx >> 1) * 3, SEEK_SET); if (fread(p, 1, 3, gf) != 3) { fprintf(stderr, "read error\n"); exit(4); } return z12bits(p, idx); }
  fseek64(gf, 48 + idx * 4, SEEK_SET); if (fread(&b, 4, 1, gf) != 1) { fprintf(stderr, "read error\n"); exit(4); } return b; }
static u64 cpCPU(u64 j) { u64 t = j / 3, s = j % 3; if (s == 0) return cpOfBits(rdBits(2 * t)); if (s == 2) return cpOfBits(rdBits(2 * t + 1));
  u64 p = (4 * j + 2) % gnj; return (u64)(((u128)gKa * cpOfBits(rdBits(2 * (p / 3)))) >> 40); }
static u64 cCPU(u64 i) { u128 s = 0; for (int t = 0; t < 16; t++) { u64 r = i % 3;
    if (r == 0) s += gW1[t] * cpCPU(((4 * i + 2) % gn - 2) / 3); else if (r == 2) s += gW3[t] * cpCPU(((2 * i + 1) % gn - 2) / 3);
    i = (4 * i + 2) % gn; } return (u64)(s >> 80); }
static void classCPU(u64 i, u64 Na, u64 N1, u64 N3, u64 *neg, u128 *num, u64 *c) {
  u64 ci = cCPU(i), r = i % 3; u128 lhs = (u128)ci << 40, rhs = (u128)Na * cCPU((4 * i + 2) % gn);
  if (r != 1) { u64 j = r == 0 ? ((4 * i + 2) % gn - 2) / 3 : ((2 * i + 1) % gn - 2) / 3, a = cCPU(j), b = cCPU(j + gnj), d = cCPU(j + 2 * gnj);
    u64 m = a < b ? a : b; if (d < m) m = d; rhs += (u128)(r == 0 ? N1 : N3) * m; }
  if (rhs >= lhs) { *neg = 0; *num = rhs - lhs; } else { *neg = 1; *num = lhs - rhs; } *c = ci;
}
static u64 invJ0(u64 j, u64 nj) { u64 x = j; if (x & 1) x += nj; x /= 2; if (x & 1) x += nj; return 3 * (x / 2); }
static u64 invJ2(u64 j, u64 nj) { u64 x = j == 0 ? nj - 1 : j - 1; if (x & 1) x += nj; return 3 * (x / 2) + 2; }
static u64 mulmod(u64 a, u64 b, u64 m) { return (u64)(((u128)a * b) % m); }
static u64 powmod(u64 b, u64 e, u64 m) { u64 r = 1 % m; b %= m; while (e) { if (e & 1) r = mulmod(r, b, m); b = mulmod(b, b, m); e >>= 1; } return r; }
static void fmtSlack(char *o, u64 neg, u128 num, u64 c) {
  double v = (double)num / ((double)c * 1099511627776.0);
  if (v == 0) { strcpy(o, "+0.000"); return; }
  if (v >= 1e-4 && v < 1e4) sprintf(o, "%c%.4g", neg ? '-' : '+', v); else sprintf(o, "%c%.3e", neg ? '-' : '+', v);
}

int main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "usage: gj z-file Na N1 N3 [chunkChains] [arch] [L] [tau] [maxExc]\n"); return 2; }
  const char *zp = argv[1]; u64 Na = strtoull(argv[2], 0, 10), N1 = strtoull(argv[3], 0, 10), N3 = strtoull(argv[4], 0, 10);
  u64 CH = argc > 5 ? strtoull(argv[5], 0, 10) : 12288; const char *arch = argc > 6 ? argv[6] : "compute_61";
  u32 L = argc > 7 ? (u32)atoi(argv[7]) : 720, tau = argc > 8 ? (u32)atoi(argv[8]) : 20; u64 maxExc = argc > 9 ? strtoull(argv[9], 0, 10) : 4194304; double devMB = argc > 10 ? atof(argv[10]) : 0;
  double t0 = now();
  FILE *f = fopen(zp, "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", zp); return 2; }
  u64 h[12]; if (fread(h, 8, 6, f) != 6) return 2;
  int k = (int)h[1]; u64 Ka = h[3], ns = h[4], M = 1; for (int t = 0; t < k; t++) M *= 3;
  u64 n = M / 3, nj = n / 3; int hbad = 0;
  if (h[0] == 0x6132314c4b5aull) {   // 6 Dec: z12a: the rest of the header, the table (entries in [1, 2)), the anchor; zOff = the packed pairs
    if (fread(h + 6, 8, 6, f) != 6 || h[2] != 12 || h[5] < 8 || h[5] > 11 || h[10] != (1ull << h[5]) || h[8] < 2 || (h[8] & 1) || (ns & 1)) hbad = 1;
    else { z12 = 1; zFB = (int)h[5]; zR0q = (long long)h[6]; zE0 = (long long)h[7]; zA3 = h[8] / 2; u64 nT = 1ull << zFB, hpad = (h[8] * 2 + 7) / 8 * 8;
      zM = malloc(nT * 4); zhb = malloc(hpad); if (fread(zM, 4, nT, f) != nT || fread(zhb, 1, hpad, f) != hpad) hbad = 1;
      for (u64 i = 0; !hbad && i < nT; i++) if ((zM[i] >> 23) != 127) hbad = 1;
      zOff = 96 + nT * 4 + hpad; } }
  fseek64(f, 0, SEEK_END); u64 fsz = (u64)ftello(f); fseek64(f, zOff, SEEK_SET);
  if (hbad || (h[0] != 0x5a4b4c3233ull && !z12) || (!z12 && (h[2] != 32 || h[5] != 0)) || ns != 2 * nj / 3 || fsz != (z12 ? zOff + ns / 2 * 3 : 48 + 4 * ns)) {
    printf("%s k %d H 16 classes %llu header failure REFUSED %.2f s\n", zp, k, (unsigned long long)n, now() - t0); return 1; }
  if (L % 3) { fprintf(stderr, "L must be a multiple of 3\n"); return 2; }
  // weights W1[t] = A[t] N1, W3[t] = A[t] N3, A[0] = 2^40, A[t] = floor(A[t-1] Na / 2^40); the largest chain sum must fit 128 bits
  u128 A = (u128)1 << 40; double worst = 0;
  for (int t = 0; t < 16; t++) { if (t) A = (A * Na) >> 40; gW1[t] = A * N1; gW3[t] = A * N3; }
  for (int r0 = 0; r0 < 3; r0++) { double s = 0; int r = r0; for (int t = 0; t < 16; t++) { if (r == 0) s += (double)gW1[t]; else if (r == 2) s += (double)gW3[t]; r = r == 0 ? 2 : r - 1; }
    s *= 35184372088832.0; if (s > worst) worst = s; }
  if (worst >= 1.7e38 * 0.99) { fprintf(stderr, "chain sum may pass 128 bits (%.3e)\n", worst); return 2; }
  // the kernel source: constants, then gj.cu
  FILE *ks = fopen("gjp.cu", "rb"); if (!ks) { fprintf(stderr, "no gjp.cu beside me\n"); return 2; } fseek(ks, 0, SEEK_END); long ksz = ftell(ks); rewind(ks);
  char *src = calloc(ksz + 8192, 1), *w = src;
  w += sprintf(w, "#define KA %lluull\n#define NA %lluull\n#define N1 %lluull\n#define N3 %lluull\n",
    (unsigned long long)Ka, (unsigned long long)Na, (unsigned long long)N1, (unsigned long long)N3);
  if (z12) w += sprintf(w, "#define Z12 1\n#define FB %d\n", zFB);   // 6 Dec
  for (int t = 0; t < 16; t++) {
    w += sprintf(w, "#define W1_%d mkU(0x%llxull, 0x%llxull)\n", t, (unsigned long long)(u64)gW1[t], (unsigned long long)(u64)(gW1[t] >> 64));
    w += sprintf(w, "#define W3_%d mkU(0x%llxull, 0x%llxull)\n", t, (unsigned long long)(u64)gW3[t], (unsigned long long)(u64)(gW3[t] >> 64));
  }
  if (fread(w, 1, ksz, ks) != (size_t)ksz) return 2; fclose(ks);
#ifdef _WIN32
  LIB hc = openlib("nvcuda.dll"), hn = openlib("nvrtc64_120_0.dll");
#else
  LIB hc = openlib("libcuda.so.1"), hn = openlib("libnvrtc.so"); if (!hn) hn = openlib("libnvrtc.so.12"); if (!hn) hn = openlib("/usr/local/cuda/lib64/libnvrtc.so");
#endif
  if (!hc || !hn) { fprintf(stderr, "no CUDA driver or NVRTC library\n"); return 2; }
#define G(name) name = (t_##name)sym(hc, #name); if (!name) { fprintf(stderr, "missing %s\n", #name); return 2; }
  G(cuInit) G(cuDeviceGet) G(cuDeviceGetName) G(cuCtxCreate_v2) G(cuModuleLoadData) G(cuModuleGetFunction) G(cuMemAlloc_v2) G(cuMemcpyHtoD_v2) G(cuMemcpyDtoH_v2)
  G(cuCtxSynchronize) G(cuMemGetInfo_v2) G(cuLaunchKernel) G(cuMemHostAlloc) G(cuMemHostGetDevicePointer_v2)
  t_nC nC = (t_nC)sym(hn, "nvrtcCreateProgram"); t_nK nK = (t_nK)sym(hn, "nvrtcCompileProgram"); t_nS nLS = (t_nS)sym(hn, "nvrtcGetProgramLogSize"), nPS = (t_nS)sym(hn, "nvrtcGetPTXSize");
  t_nG nL = (t_nG)sym(hn, "nvrtcGetProgramLog"), nP = (t_nG)sym(hn, "nvrtcGetPTX");
  char ao[64]; snprintf(ao, sizeof ao, "--gpu-architecture=%s", arch); const char *opts[] = { ao, "-std=c++17", "-default-device" };
  CUh prog; nC(&prog, src, "gjp.cu", 0, 0, 0); int cr = nK(prog, 3, opts); size_t ls; nLS(prog, &ls); if (ls > 1) { char *lg = malloc(ls); nL(prog, lg); fprintf(stderr, "NVRTC: %s\n", lg); }
  if (cr) { fprintf(stderr, "NVRTC compile failed %d\n", cr); return 2; }
  size_t ps; nPS(prog, &ps); char *ptx = malloc(ps); nP(prog, ptx);
  CK(cuInit(0)); int dev; CK(cuDeviceGet(&dev, 0)); char name[128]; CK(cuDeviceGetName(name, 128, dev)); CUh ctx; CK(cuCtxCreate_v2(&ctx, 0, dev));
  CUh mod, fp1, fp3; CK(cuModuleLoadData(&mod, ptx)); CK(cuModuleGetFunction(&fp1, mod, "pass1")); CK(cuModuleGetFunction(&fp3, mod, "pass3"));
  // stream the file: range checks (stored entries in [2^-45, 1]; Type-1 entries floor(Ka c'[partner] / 2^40) in [1, 2^45]) and upload
  CUdp dz = 0, dh = 0, dst, drec, dcnt, dexc; u32 *hp = 0;
  u64 totalCh = (nj + L - 1) / L, nbMax = (CH + 63) / 64; u64 *st = malloc(CH * 8); Rec *rec = malloc(nbMax * sizeof(Rec));
  CK(cuMemAlloc_v2(&dst, CH * 8)); CK(cuMemAlloc_v2(&drec, nbMax * sizeof(Rec) > 192 * sizeof(Rec) ? nbMax * sizeof(Rec) : 192 * sizeof(Rec)));
  CK(cuMemAlloc_v2(&dcnt, 8)); CK(cuMemAlloc_v2(&dexc, maxExc * 8)); u64 zero = 0; CK(cuMemcpyHtoD_v2(dcnt, &zero, 8));
  // 1 Dec: as much of the certificate as fits on the GPU (leaving 1.5 GB, or devMB if given), the rest in mapped pinned host memory
  size_t fr0, tt0; CK(cuMemGetInfo_v2(&fr0, &tt0));
  double room = devMB > 0 ? devMB * 1048576.0 : (double)fr0 - 1.5e9; if (room < 0) room = 0;
  double eb = z12 ? 1.5 : 4.0;   // 6 Dec: bytes an entry (z12a: 3 bytes a pair); split stays even
  u64 split = (u64)(room / eb) < ns ? (u64)(room / eb) & ~1ull : ns;
  if (split) CK(cuMemAlloc_v2(&dz, (size_t)(split * eb)));
  if (split < ns) { CK(cuMemHostAlloc((void **)&hp, (size_t)((ns - split) * eb), 2 /* DEVICEMAP */)); CK(cuMemHostGetDevicePointer_v2(&dh, hp, 0)); }
  fprintf(stderr, "  certificate: %.3f GB on the GPU, %.3f GB in pinned host memory (GPU free %.2f of %.2f GB)%s\n", split * eb / 1e9, (ns - split) * eb / 1e9, fr0 / 1e9, tt0 / 1e9, z12 ? " [z12a]" : "");
  CUdp dhb = 0, dM = 0; if (z12) { u64 nT = 1ull << zFB; CK(cuMemAlloc_v2(&dhb, zA3 * 4)); CK(cuMemcpyHtoD_v2(dhb, zhb, zA3 * 4)); CK(cuMemAlloc_v2(&dM, nT * 4)); CK(cuMemcpyHtoD_v2(dM, zM, nT * 4)); }
  u64 RCH = 1ull << 24; u32 *buf = malloc(RCH * 4); u64 rangeFails = 0, minC0 = ~0ull, minC2 = ~0ull, minC1 = ~0ull, maxC = 0; unsigned char *pkb = malloc(RCH / 2 * 3);
  for (u64 o = 0; o < ns; o += RCH) { u64 c = ns - o < RCH ? ns - o : RCH;
    if (z12) { if (fread(pkb, 1, c / 2 * 3, f) != c / 2 * 3) { fprintf(stderr, "short read\n"); return 4; } for (u64 s = 0; s < c; s++) buf[s] = z12bits(pkb + 3 * (s >> 1), o + s); }   // 6 Dec
    else if (fread(buf, 4, c, f) != c) { fprintf(stderr, "short read\n"); return 4; }
    for (u64 s = 0; s < c; s++) { u64 v = cpOfBits(buf[s]); if (v == ~0ull || v == 0 || v > (1ull << 45)) { rangeFails++; continue; }
      if (v > maxC) maxC = v;
      if (((o + s) & 1) == 0) { if (v < minC0) minC0 = v; u64 d = (u64)(((u128)Ka * v) >> 40); if (d < 1 || d > (1ull << 45)) rangeFails++; else if (d < minC1) minC1 = d; }
      else if (v < minC2) minC2 = v; }
    u64 cd = o >= split ? 0 : (split - o < c ? split - o : c);
    if (z12) { if (cd) CK(cuMemcpyHtoD_v2(dz + o / 2 * 3, pkb, cd / 2 * 3)); if (cd < c) memcpy((unsigned char *)hp + (o + cd - split) / 2 * 3, pkb + cd / 2 * 3, (c - cd) / 2 * 3); }   // 6 Dec: the packed bytes go up
    else { if (cd) CK(cuMemcpyHtoD_v2(dz + o * 4, buf, cd * 4));
    if (cd < c) memcpy(hp + (o + cd - split), buf + cd, (c - cd) * 4); } }
  fclose(f); double tIo = now() - t0;
  if (rangeFails) { printf("%s k %d H 16 classes %llu range failures %llu REFUSED %.2f s\n", zp, k, (unsigned long long)n, (unsigned long long)rangeFails, now() - t0); return 1; }
  u64 minCp = minC0 < minC1 ? minC0 : minC1; if (minC2 < minCp) minCp = minC2;
  // pass1 over all chains
  struct { CUdp d, h; u64 split; CUdp hb, M; u64 nA3; long long R0q, E0; } zv = { dz, dh, split, dhb, dM, zA3, zR0q, zE0 };   // 6 Dec: = gjp.cu's Z (the first three for b = 32)
  Rec acc = { 0, ~0ull, ~0ull, 0, 0, 0, 1, 1, 1, 0 };
  u64 inv4L = powmod(4, nj - (L % nj), n), curM = 2; double t1 = now();
  for (u64 off = 0; off < totalCh; off += CH) {
    u64 cnt = totalCh - off < CH ? totalCh - off : CH, nb = (cnt + 63) / 64;
    for (u64 c = 0; c < cnt; c++) { st[c] = (curM - 2) / 3; curM = mulmod(curM, inv4L, n); }
    CK(cuMemcpyHtoD_v2(dst, st, cnt * 8));
    P pp = { n, nj, off, cnt, maxExc, L, tau }; void *args[] = { &zv, &dst, &pp, &drec, &dcnt, &dexc };
    CK(cuLaunchKernel(fp1, (unsigned)nb, 1, 1, 192, 1, 1, 0, 0, args, 0)); CK(cuCtxSynchronize());
    CK(cuMemcpyDtoH_v2(rec, drec, nb * sizeof(Rec))); for (u64 b = 0; b < nb; b++) fold(&acc, &rec[b]);
  }
  double tP1 = now() - t1; u64 excN; CK(cuMemcpyDtoH_v2(&excN, dcnt, 8));
  if (acc.r1count != nj) { fprintf(stderr, "coverage: %llu r = 1 classes judged, expected %llu\n", (unsigned long long)acc.r1count, (unsigned long long)nj); return 5; }
  // Neon's single-pass certification, exactly: every r = 0 / r = 2 class off the exception list has slack > 0 and > the r = 1 least
  int cert = excN <= maxExc && acc.bestI != ~0ull;
  for (int q = 0; q < 2 && cert; q++) {
    u64 Nr = q ? N3 : N1, K = q ? acc.k2 : acc.k0; u128 lhsA = (u128)Nr * minCp, nt = (u128)Na << tau;
    if (lhsA <= nt) { cert = 0; break; }
    if (!acc.bestNeg) { u64 x[4], y[4]; mul256(lhsA - nt, (u128)acc.bestC, x); mul256(((u128)K << tau) * minCp, ((u128)acc.numHi << 64) | acc.numLo, y); if (!gt256(x, y)) cert = 0; }
  }
  if (!cert) { printf("%s k %d H 16 classes %llu INCONCLUSIVE (exceptions %llu, K %llu/%llu; Pass 2 not ported) %.2f s\n", zp, k, (unsigned long long)n,
    (unsigned long long)excN, (unsigned long long)acc.k0, (unsigned long long)acc.k2, now() - t0); return 6; }
  // pass3 on the two inverse classes of each exception
  double t3 = now(); u64 nsus = 2 * excN;
  if (excN) { u64 *jl = malloc(excN * 8), *sus = malloc(nsus * 8); CK(cuMemcpyDtoH_v2(jl, dexc, excN * 8));
    for (u64 e = 0; e < excN; e++) { sus[2 * e] = invJ0(jl[e], nj); sus[2 * e + 1] = invJ2(jl[e], nj); }
    CK(cuMemcpyHtoD_v2(dexc, sus, nsus * 8));
    for (u64 o = 0; o < nsus; o += 192 * nbMax) { u64 cnt = nsus - o < 192 * nbMax ? nsus - o : 192 * nbMax, nb = (cnt + 191) / 192;
      CUdp dsub = dexc + o * 8; P pp = { n, nj, 0, cnt, maxExc, L, tau }; void *args[] = { &zv, &dsub, &pp, &drec };
      CK(cuLaunchKernel(fp3, (unsigned)nb, 1, 1, 192, 1, 1, 0, 0, args, 0)); CK(cuCtxSynchronize());
      CK(cuMemcpyDtoH_v2(rec, drec, nb * sizeof(Rec))); for (u64 b = 0; b < nb; b++) { rec[b].r1count = 0; rec[b].k0 = rec[b].k2 = 1; fold(&acc, &rec[b]); } }
    free(jl); free(sus); }
  double tP3 = now() - t3;
  // the CPU re-computation of the least-slack class and the first failing class, from the file
  gf = fopen(zp, "rb"); gn = n; gnj = nj; gKa = Ka; u64 cn, cc; u128 cnum;
  classCPU(acc.bestI, Na, N1, N3, &cn, &cnum, &cc);
  u128 bnum = ((u128)acc.numHi << 64) | acc.numLo;
  if (cn != acc.bestNeg || cnum != bnum || cc != acc.bestC) { fprintf(stderr, "CPU confirmation MISMATCH at class %llu\n", (unsigned long long)acc.bestI); return 7; }
  if (acc.fails) { classCPU(acc.firstFail, Na, N1, N3, &cn, &cnum, &cc); if (!cn) { fprintf(stderr, "CPU: first failing class passes?\n"); return 7; } }
  fclose(gf);
  char sl[64]; fmtSlack(sl, acc.bestNeg, bnum, acc.bestC);
  printf("%s k %d H 16 classes %llu failing %llu least slack %s at class %llu %s %.2f s", zp, k, (unsigned long long)n, (unsigned long long)acc.fails, sl,
    (unsigned long long)(3 * acc.bestI + 2), acc.fails ? "REFUSED" : "PROVEN", now() - t0);
  if (acc.fails) printf(" first failing class %llu", (unsigned long long)(3 * acc.firstFail + 2));
  printf("\n");
  fprintf(stderr, "  [%s] io %.2f s, pass1 %.2f s, exceptions %llu, pass3 %.2f s, K %llu/%llu, minCp %llu, maxCp %llu, r1 classes %llu, exact rational %s%llu:%llu / %llu*2^40\n",
    name, tIo, tP1, (unsigned long long)excN, tP3, (unsigned long long)acc.k0, (unsigned long long)acc.k2, (unsigned long long)minCp, (unsigned long long)maxC,
    (unsigned long long)acc.r1count, acc.bestNeg ? "-" : "+", (unsigned long long)acc.numHi, (unsigned long long)acc.numLo, (unsigned long long)acc.bestC);
  return 0;
}
