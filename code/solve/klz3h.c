// klz3h.c - 7 Dec 2026 (Claude): klz3g.c with an end to the certify loop and checked writes (make_klz3h.js); kernels klz3g.cu
// klz3g.c - 7 Dec 2026 (Claude): klz3f.c with a buffer for the new words, kernels klz3g.cu (make_klz3g.js)
// klz3f.c - 7 Dec 2026 (Claude): klz3e.c with make_klz3f.js (a z12a anchor, the start's range, the probe)
// klz3e.c — 7 Dec 2026 (Claude): klz3d.c with a streamed warm start, fewer "all" sweeps, checkpoint and resume, see make_klz3e.js.
// Build: gcc -O2 -fopenmp -static klz3e.c -o klz3e.exe (Linux: gcc -O2 -fopenmp klz3e.c -o klz3e -ldl -lm)
// klz3d.c — 6 Dec 2026 (Claude): klz3p.c whose certify loop descends on the grid after ND damped sweeps (arg [15]), see make_klz3d.js.
// klz3p.c — 6 Dec 2026 (Claude): klz3a.c with the packed 12-bit anchored store of klz3p.cu (k = 25 design, 2026-12-05\k25\DESIGN.md):
// two entries in 3 bytes owned by one thread, an exact decode table M carried in the certificate, the certificate written as z12a
// (read by zcheck3 and gjp), and with arg [14] also as its f32 expansion (b = 32), for the equivalence test.
// klz3a.c — 3 Dec 2026 (Claude): klz3b.c with the anchored log store of klz3a.cu (Neon's Test 26 idea): a stored value is its log2
// minus a lower level's certificate, so 24 bits cover a window of 2^(24-FB) instead of 32. Args [11] anchor.z [12] FB [13] R0.
// klz3.c — 1 Dec 2026 (Claude): klz.c with the 24-bit log2 store of klz3.cu (3 bytes an entry); the rest unchanged.
// klz.c — 27 Nov 2026 (Claude): host of klz.cu. klgpu.cu's search (damped power iteration, Collatz-Wielandt bounds, a secant on gamma,
// then a certificate at a dyadic gamma = p/2^40) on Neon's Test 22 layout (two thirds of c' stored in f32, the rest by Neon's identity).
// Writes the certificate as a packed z-file (b = 32: each stored entry the f32 bits of x = v/max, c'_int = floor(x * 2^45) exactly;
// Type-1 c'_int = floor(Ka * c'_int[partner] / 2^40)), which zcheck.c judges exactly. Portable: Windows (MSYS2 gcc, nvcuda.dll + NVRTC
// dlls beside it) and Linux (Colab: libcuda.so.1 + libnvrtc.so), no nvcc needed.
// Build: gcc -O2 klz.c -o klz.exe (Linux: gcc -O2 klz.c -o klz -ldl -lm)
// Run:   klz k H gamma_guess out.z [tol=1e-6] [certg=0 | back] [warm.z] [arch=compute_61] [marg=1e-7]
//        certg > 0.5: certify at that gamma (KL22 lesson 4); else it is the back-off below the found gamma*.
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
#else
#include <dlfcn.h>
#include <time.h>
#define API
typedef void *LIB; static LIB openlib(const char *n) { return dlopen(n, RTLD_NOW); } static void *sym(LIB l, const char *n) { return dlsym(l, n); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
#endif
typedef uint64_t u64; typedef uint32_t u32; typedef unsigned long long CUdp; typedef int CUr; typedef void *CUh;
#define D(name, ...) typedef CUr (API *t_##name)(__VA_ARGS__); static t_##name name;
D(cuInit, unsigned) D(cuDeviceGet, int *, int) D(cuDeviceGetName, char *, int, int) D(cuCtxCreate_v2, CUh *, unsigned, int)
D(cuModuleLoadData, CUh *, const void *) D(cuModuleGetFunction, CUh *, CUh, const char *) D(cuMemAlloc_v2, CUdp *, size_t)
D(cuMemcpyHtoD_v2, CUdp, const void *, size_t) D(cuMemcpyDtoH_v2, void *, CUdp, size_t) D(cuCtxSynchronize, void) D(cuMemGetInfo_v2, size_t *, size_t *)
D(cuLaunchKernel, CUh, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUh, void **, void **)
typedef int (*t_nC)(CUh *, const char *, const char *, int, const char **, const char **); typedef int (*t_nK)(CUh, int, const char **);
typedef int (*t_nS)(CUh, size_t *); typedef int (*t_nG)(CUh, char *);
#define CK(x) do { CUr e_ = (x); if (e_) { fprintf(stderr, "CUDA error %d at line %d\n", e_, __LINE__); exit(3); } } while (0)
typedef struct { u64 M1, nj, off, cnt; int H, update, all; float a, b1, b3, rho; u64 nA3; int R0q, pad; } P;   // = struct P in klz3a.cu
static P pp; static short *hb = 0; static int FBh = 10; static float *hM = 0;   // 6 Dec: the anchor, the fraction bits, the decode table
static long long baseqH(u64 s) { u64 m = (s >> 1) % pp.nA3; return (long long)hb[2 * m + (s & 1)] * (1LL << (FBh - 8)) + pp.R0q; }
static long long encR(float x, u64 s) { if (!(x > 0)) return -(1LL << 40); int e; float m = frexpf(x, &e); m *= 2.f; e -= 1;   // 6 Dec: as enc() in klz3p.cu
  long long L = (long long)e * (1LL << FBh) + llrint(log2((double)m) * (double)(1LL << FBh)) - baseqH(s); return L; }   // 7 Dec: unclamped, so the start can report its range
static unsigned getL(const unsigned char *pk, u64 s) { const unsigned char *b = pk + 3 * (s >> 1); unsigned w = b[0] | (b[1] << 8) | ((unsigned)b[2] << 16); return (s & 1) ? w >> 12 : w & 4095u; }
static float decT(long long T) { return ldexpf(hM[T & ((1LL << FBh) - 1)], (int)(T >> FBh)); }   // exact, as dec() in klz3p.cu
static unsigned long long clamps = 0; static u64 hashB(u64 h, const unsigned char *b, size_t n);
static CUh fsw, fput; static CUdp dv, dlh, dbs, dM, dtmp; static u64 nj, ns; static double t0; static long long sweeps = 0;
static void setGamma(double g) { double lam = pow(2.0, g), al = log2(3.0); pp.a = (float)pow(lam, -2); pp.b1 = (float)pow(lam, al - 2); pp.b3 = (float)pow(lam, al - 1); }
static u64 part = 1;   // 7 Dec: the probe's full sweep does 1/part of the classes
static void sweep(double rho, int update, int all, double *lo, double *hi) {   // chunks of 2^22 threads (short kernels: no watchdog)
  unsigned long long init[3] = { 0x7fefffffffffffffull, 0, 0 }; CK(cuMemcpyHtoD_v2(dlh, init, 24));
  u64 tot = (all ? nj : ns / 2) / part, CH = 1ull << 22; /* 6 Dec: an update sweep runs one thread a pair */ pp.rho = (float)rho; pp.update = update; pp.all = all;
  for (u64 o = 0; o < tot; o += CH) {
    pp.off = o; pp.cnt = tot - o < CH ? tot - o : CH; void *args[] = { &dv, &dbs, &dM, &pp, &dlh, &dtmp };
    CK(cuLaunchKernel(fsw, (unsigned)((pp.cnt + 255) / 256), 1, 1, 256, 1, 1, 0, 0, args, 0));
    if (update && !all) { void *a2[] = { &dv, &pp, &dtmp }; CK(cuLaunchKernel(fput, (unsigned)((pp.cnt + 255) / 256), 1, 1, 256, 1, 1, 0, 0, a2, 0)); }
  }
  CK(cuCtxSynchronize()); unsigned long long r[3]; CK(cuMemcpyDtoH_v2(r, dlh, 24)); memcpy(lo, &r[0], 8); memcpy(hi, &r[1], 8); clamps += r[2]; sweeps++;
}
static double rhoAt(double g, double tol, double *lo, double *hi, int *it) {
  setGamma(g); double rho = 1; int i;
  for (i = 0; i < 20000; i++) { sweep(rho, 1, 0, lo, hi); rho = sqrt(*lo * *hi); if (*hi - *lo < tol * *lo) break;
    if (i % 50 == 49) { fprintf(stderr, "    gamma %.10f sweep %d [%.9f %.9f] %.1f s\n", g, i + 1, *lo, *hi, now() - t0); } }
  sweep(rho, 0, 1, lo, hi); *it = i; return sqrt(*lo * *hi);
}
#ifdef _WIN32
#define SEEK64(f, o) _fseeki64(f, (long long)(o), SEEK_SET)
static int mvover(const char *a, const char *b) { return MoveFileExA(a, b, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) ? 0 : 1; }
#else
#define SEEK64(f, o) fseeko(f, (off_t)(o), SEEK_SET)
static int mvover(const char *a, const char *b) { return rename(a, b); }
#endif
static u64 hashB(u64 h, const unsigned char *b, size_t n) { size_t i = 0; u64 w; for (; i + 8 <= n; i += 8) { memcpy(&w, b + i, 8); h = (h ^ w) * 0x9E3779B97F4A7C15ull; h ^= h >> 29; } for (; i < n; i++) { h = (h ^ b[i]) * 0x100000001b3ull; h ^= h >> 29; } return h; }
#define CKB (24ull << 20)
static u64 hashGpu(unsigned char *b, FILE *f, int *bad) { u64 tot = ns / 2 * 3, h = 1; for (u64 o = 0; o < tot; o += CKB) { size_t c = tot - o < CKB ? tot - o : CKB; CK(cuMemcpyDtoH_v2(b, dv + o, c)); h = hashB(h, b, c); if (f && fwrite(b, 1, c, f) != c) *bad = 1; } return h; }
// the checkpoint: 16 u64 (magic, k, H, p, FB, R0q, pairs of the anchor, anchor hash, ND, ns, it, rho bits, clamps, sweeps, payload hash, 0), then the store
static int ckSave(const char *fn, u64 *h, unsigned char *b) { char t[1100]; snprintf(t, sizeof t, "%s.tmp", fn); FILE *f = fopen(t, "wb"); if (!f) return 1; int bad = 0; h[14] = 0;
  if (fwrite(h, 8, 16, f) != 16) bad = 1; h[14] = hashGpu(b, f, &bad); if (SEEK64(f, 0) || fwrite(h, 8, 16, f) != 16) bad = 1; if (fclose(f)) bad = 1; return bad ? 1 : mvover(t, fn); }
static float f32of(u32 b) { float f; memcpy(&f, &b, 4); return f; }
int main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "usage: klz3p k H gamma_guess out.z12a [tol] [certg|back] [warm.z] [arch] [marg] [skip] [anchor.z] [FB] [R0] [f32 expansion.z]\n"); return 2; }
  int k = atoi(argv[1]), H = atoi(argv[2]); double g0 = atof(argv[3]); const char *out = argv[4];
  double tol = argc > 5 ? atof(argv[5]) : 1e-6, cb = argc > 6 ? atof(argv[6]) : 2e-6; const char *warm = argc > 7 && argv[7][0] && strcmp(argv[7], "-") ? argv[7] : 0;
  const char *arch = argc > 8 ? argv[8] : "compute_61"; double marg = argc > 9 ? atof(argv[9]) : 1e-7;
  const char *anc = argc > 11 && strcmp(argv[11], "-") ? argv[11] : 0; FBh = argc > 12 ? atoi(argv[12]) : 10; double R0 = argc > 13 ? atof(argv[13]) : -3; int ak = 0;
  const char *x32 = argc > 14 && strcmp(argv[14], "-") ? argv[14] : 0;
  if (FBh < 8 || FBh > 11) { fprintf(stderr, "FB must be 8..11 (12-bit words)\n"); return 2; }
  hM = malloc(sizeof(float) << FBh); for (int f = 0; f < (1 << FBh); f++) hM[f] = (float)exp2((double)f / (double)(1 << FBh));   // 6 Dec: the decode table, made once
  t0 = now(); u64 M = 1; for (int t = 0; t < k; t++) M *= 3; nj = M / 9; ns = 2 * (nj / 3); pp.M1 = M / 3; pp.nj = nj; pp.H = H;
#ifdef _WIN32
  LIB hc = openlib("nvcuda.dll"), hn = openlib("nvrtc64_120_0.dll");
#else
  LIB hc = openlib("libcuda.so.1"), hn = openlib("libnvrtc.so"); if (!hn) hn = openlib("libnvrtc.so.12"); if (!hn) hn = openlib("/usr/local/cuda/lib64/libnvrtc.so");
#endif
  if (!hc || !hn) { fprintf(stderr, "no CUDA driver or NVRTC library\n"); return 2; }
#define G(name) name = (t_##name)sym(hc, #name); if (!name) { fprintf(stderr, "missing %s\n", #name); return 2; }
  G(cuInit) G(cuDeviceGet) G(cuDeviceGetName) G(cuCtxCreate_v2) G(cuModuleLoadData) G(cuModuleGetFunction) G(cuMemAlloc_v2) G(cuMemcpyHtoD_v2) G(cuMemcpyDtoH_v2)
  G(cuCtxSynchronize) G(cuMemGetInfo_v2) G(cuLaunchKernel)
  t_nC nC = (t_nC)sym(hn, "nvrtcCreateProgram"); t_nK nK = (t_nK)sym(hn, "nvrtcCompileProgram"); t_nS nLS = (t_nS)sym(hn, "nvrtcGetProgramLogSize"), nPS = (t_nS)sym(hn, "nvrtcGetPTXSize");
  t_nG nL = (t_nG)sym(hn, "nvrtcGetProgramLog"), nP = (t_nG)sym(hn, "nvrtcGetPTX");
  FILE *ks = fopen("klz3g.cu", "rb"); if (!ks) { fprintf(stderr, "no klz3g.cu beside me\n"); return 2; } fseek(ks, 0, SEEK_END); long ksz = ftell(ks); rewind(ks);
  char *src = calloc(ksz + 1, 1); if (fread(src, 1, ksz, ks) != (size_t)ksz) return 2; fclose(ks);
  char ao[64]; snprintf(ao, sizeof ao, "--gpu-architecture=%s", arch); char dfb[32]; snprintf(dfb, sizeof dfb, "-DFB=%d", FBh);
  const char *opts[] = { ao, "-std=c++17", "-default-device", dfb, "-DSMALL" }; int nopt = (ns >> 1) < 4294967296ull && !getenv("KLZBIG") ? 5 : 4; fprintf(stderr, "kernels %s\n", nopt == 5 ? "SMALL" : "64-bit");
  CUh prog; nC(&prog, src, "klz3g.cu", 0, 0, 0); int cr = nK(prog, nopt, opts); size_t ls; nLS(prog, &ls); if (ls > 1) { char *lg = malloc(ls); nL(prog, lg); fprintf(stderr, "NVRTC: %s\n", lg); }
  if (cr) { fprintf(stderr, "NVRTC compile failed %d\n", cr); return 2; }
  size_t ps; nPS(prog, &ps); char *ptx = malloc(ps); nP(prog, ptx);
  CK(cuInit(0)); int dev; CK(cuDeviceGet(&dev, 0)); char name[128]; CK(cuDeviceGetName(name, 128, dev)); CUh ctx; CK(cuCtxCreate_v2(&ctx, 0, dev));
  CUh mod; CK(cuModuleLoadData(&mod, ptx)); CK(cuModuleGetFunction(&fsw, mod, "ksweep")); CK(cuModuleGetFunction(&fput, mod, "kput"));
  size_t fr, tt; CK(cuMemGetInfo_v2(&fr, &tt));
  fprintf(stderr, "klz3 k %d H %d on %s: nj %llu, stored %llu (%.3f GB as packed 12-bit logs; plain f32 %.3f GB); GPU free %.2f of %.2f GB\n", k, H, name,
    (unsigned long long)nj, (unsigned long long)ns, ns / 2 * 3 / 1e9, nj * 4 / 1e9, fr / 1e9, tt / 1e9);
  CK(cuMemAlloc_v2(&dv, ns / 2 * 3 + 4)); CK(cuMemAlloc_v2(&dlh, 24)); CK(cuMemAlloc_v2(&dtmp, (1ull << 22) * 4));
  CK(cuMemAlloc_v2(&dM, sizeof(float) << FBh)); CK(cuMemcpyHtoD_v2(dM, hM, sizeof(float) << FBh));
  { // 3 Dec: the anchor, a lower level's certificate as int16 log2 x (2^-8 a step); none: one zero pair, nA3 = 1
    u64 na = 2; hb = calloc(2, 2); pp.nA3 = 1;
    if (anc) { FILE *f = fopen(anc, "rb"); u64 h[6]; if (!f || fread(h, 8, 6, f) != 6 || (h[2] != 32 && !(h[2] == 12 && h[0] == 0x6132314c4b5aull)) || (int)h[1] >= k || (int)h[1] < 4) { fprintf(stderr, "bad anchor file\n"); return 2; }
      ak = (int)h[1]; na = h[4]; free(hb); hb = malloc(na * 2); int z = h[2] == 12; u64 hz[6] = { 0 }, zna3 = 1; float *zM = 0; short *zb = 0; int zF = 0; long long zR = 0, zE = 0;
      if (z) { if (fread(hz, 8, 6, f) != 6) return 2; zF = (int)h[5]; zR = (long long)hz[0]; zE = (long long)hz[1]; zna3 = hz[2] / 2; u64 hp = (hz[2] * 2 + 7) / 8 * 8; zM = malloc(4ull << zF); zb = malloc(hp);
        if (fread(zM, 4, 1ull << zF, f) != (1ull << zF) || fread(zb, 1, hp, f) != hp) return 2; }
      u64 AC = 1ull << 22; unsigned char *rb = malloc(AC * 4); if (!hb || !rb) { fprintf(stderr, "no host memory for the anchor\n"); return 2; }
      int bmn = 32767, bmx = -32768; for (u64 o = 0; o < na; o += AC) { u64 c = na - o < AC ? na - o : AC; size_t nb = z ? c / 2 * 3 : c * 4; if (fread(rb, 1, nb, f) != nb) { fprintf(stderr, "anchor file short\n"); return 2; }
#pragma omp parallel for reduction(min:bmn) reduction(max:bmx)
        for (long long i = 0; i < (long long)c; i++) { float x; if (!z) memcpy(&x, rb + 4 * i, 4);
          else { long long T = (long long)getL(rb, i) + (long long)zb[2 * (((o + i) >> 1) % zna3) + (i & 1)] * (1LL << (zF - 8)) + zR; x = ldexpf(zM[T & ((1LL << zF) - 1)], (int)((T >> zF) - zE)); }
          long q = lrint(log2((double)x) * 256.0); if (q < -32768) q = -32768; if (q > 32767) q = 32767; hb[o + i] = (short)q; if (q < bmn) bmn = q; if (q > bmx) bmx = q; } }
      fclose(f); free(rb); free(zM); free(zb); fprintf(stderr, "anchor raw hash %016llx\n", (unsigned long long)hashB(1, (unsigned char *)hb, na * 2));
      if (z && bmx) { for (u64 i = 0; i < na; i++) { int q = hb[i] - bmx; hb[i] = (short)(q < -32768 ? -32768 : q); } fprintf(stderr, "anchor shifted by %.4f so that its greatest is 0\n", -bmx / 256.0); bmn -= bmx; bmx = 0; }
      pp.nA3 = na / 2; fprintf(stderr, "anchor %s: k %d, %llu entries, log2 [%.3f, %.3f]\n", anc, ak, (unsigned long long)na, bmn / 256.0, bmx / 256.0); }
    pp.R0q = (int)llrint(R0 * (double)(1LL << FBh)); pp.pad = 0;
    fprintf(stderr, "store: FB %d, window log2 v - anchor in [%.4f, %.4f), step 2^-%d\n", FBh, R0, R0 + ldexp(1.0, 12 - FBh), FBh);
    CK(cuMemAlloc_v2(&dbs, na * 2)); CK(cuMemcpyHtoD_v2(dbs, hb, na * 2)); }
  CK(cuMemGetInfo_v2(&fr, &tt)); fprintf(stderr, "ALLOCATED store %.3f GB, anchor %.3f GB; GPU free now %.3f GB; %.1f s\n", ns / 2 * 3 / 1e9, pp.nA3 * 4 / 1e9, fr / 1e9, now() - t0);
  int probe = argc > 18 ? atoi(argv[18]) : 0; long long rmin = 1LL << 50, rmax = -(1LL << 50); u64 nout = 0;
  { // the start: all ones, or a warm z-file (b = 32) of level k - 1 lifted (j -> j mod nj', which keeps j mod 3)
    // 7 Dec: the warm file is streamed; its pair for our pair u is u mod wpn
    u64 CHs = 1ull << 24; unsigned char *buf = malloc(CHs / 2 * 3), *wb = 0; FILE *wf = 0; u64 wpn = 0, wpos = 0, w0 = 0; int wB = 0, wFB = 0; long long wR = 0; u64 wna3 = 1; float *wM = 0; short *wa = 0;
    if (warm) { u64 h[12]; wf = fopen(warm, "rb"); if (!wf || fread(h, 8, 6, wf) != 6 || (int)h[1] >= k || (int)h[1] < 4 || h[4] < 2 || ns % h[4]) { fprintf(stderr, "bad warm file\n"); return 2; }
      if (h[0] == 0x6132314c4b5aull) { if (fread(h + 6, 8, 6, wf) != 6 || h[2] != 12) { fprintf(stderr, "bad warm z12a\n"); return 2; } wB = 3; wFB = (int)h[5]; wR = (long long)h[6]; wna3 = h[8] / 2;
        wM = malloc(4ull << wFB); u64 hp = (h[8] * 2 + 7) / 8 * 8; wa = malloc(hp); if (fread(wM, 4, 1ull << wFB, wf) != (1ull << wFB) || fread(wa, 1, hp, wf) != hp) return 2; w0 = 96 + (4ull << wFB) + hp; }
      else if (h[2] == 32) { wB = 8; w0 = 48; } else { fprintf(stderr, "warm file of an unknown kind\n"); return 2; }
      wpn = h[4] / 2; wb = malloc(CHs / 2 * wB);
      if (probe) { // 7 Dec: only a sample of the warm file, 64 slices of up to 2^18 pairs spread over it
        u64 n = wpn < (1ull << 18) ? wpn : 1ull << 18, seen = 0; double ts = now();
        for (int q = 0; q < 64; q++) { u64 u0 = (wpn - n) / 63 * q; if (SEEK64(wf, w0 + u0 * wB) || fread(wb, wB, n, wf) != n) { fprintf(stderr, "warm file short\n"); return 2; }
#pragma omp parallel for reduction(min:rmin) reduction(max:rmax) reduction(+:nout)
          for (long long u = 0; u < (long long)n; u++) for (int e = 0; e < 2; e++) { float x;
            if (wB == 8) memcpy(&x, wb + 8 * u + 4 * e, 4);
            else { const unsigned char *b = wb + 3 * u; unsigned w = b[0] | (b[1] << 8) | ((unsigned)b[2] << 16); long long T = (long long)(e ? w >> 12 : w & 4095u) + (long long)wa[2 * ((u0 + u) % wna3) + e] * (1LL << (wFB - 8)) + wR; x = ldexpf(wM[T & ((1LL << wFB) - 1)], (int)(T >> wFB)); }
            long long L = encR(x, 2 * (u0 + u) + e); if (L < rmin) rmin = L; if (L > rmax) rmax = L; if (L < 0 || L > 4095) nout++; }
          seen += 2 * n; }
        fprintf(stderr, "SAMPLE of %s: %llu entries, residual log2 [%.4f, %.4f], window [%.4f, %.4f), outside %llu; %.1f s\n", warm, (unsigned long long)seen, (rmin + pp.R0q) / ldexp(1, FBh), (rmax + pp.R0q) / ldexp(1, FBh), R0, R0 + ldexp(1.0, 12 - FBh), (unsigned long long)nout, now() - ts);
        fclose(wf); wf = 0; warm = 0; wB = 0; }
      else fprintf(stderr, "warm %s: k %d, %s, %llu pairs\n", warm, (int)h[1], wB == 3 ? "z12a" : "f32", (unsigned long long)wpn); }
    for (u64 o = 0; o < ns; o += CHs) { u64 c = ns - o < CHs ? ns - o : CHs, np = c / 2, pz = o / 2;
      if (warm) for (u64 g = 0; g < np; ) { u64 n = np - g < wpn - wpos ? np - g : wpn - wpos; if (fread(wb + g * wB, wB, n, wf) != n) { fprintf(stderr, "warm file short\n"); return 2; }
        g += n; wpos += n; if (wpos == wpn) { wpos = 0; if (SEEK64(wf, w0)) return 2; } }
      if (!warm) { if (!o) { unsigned w = (unsigned)(-pp.R0q) | ((unsigned)(-pp.R0q) << 12); for (u64 u = 0; u < np; u++) { buf[3 * u] = (unsigned char)w; buf[3 * u + 1] = (unsigned char)(w >> 8); buf[3 * u + 2] = (unsigned char)(w >> 16); } } }
      else
#pragma omp parallel for reduction(min:rmin) reduction(max:rmax) reduction(+:nout)
      for (long long u = 0; u < (long long)np; u++) { unsigned L[2];
        for (int q = 0; q < 2; q++) { float x = 1.f; u64 S = 2 * (pz + u) + q;
          if (wB == 8) { u32 bb; memcpy(&bb, wb + 8 * u + 4 * q, 4); x = f32of(bb); }
          else if (wB == 3) { const unsigned char *b = wb + 3 * u; unsigned w = b[0] | (b[1] << 8) | ((unsigned)b[2] << 16); long long T = (long long)(q ? w >> 12 : w & 4095u) + (long long)wa[2 * (((pz + u) % wpn) % wna3) + q] * (1LL << (wFB - 8)) + wR; x = ldexpf(wM[T & ((1LL << wFB) - 1)], (int)(T >> wFB)); }
          long long r = encR(x, S); if (r < rmin) rmin = r; if (r > rmax) rmax = r; if (r < 0 || r > 4095) nout++; L[q] = r < 0 ? 0 : r > 4095 ? 4095 : (unsigned)r; }
        unsigned w = L[0] | (L[1] << 12); buf[3 * u] = (unsigned char)w; buf[3 * u + 1] = (unsigned char)(w >> 8); buf[3 * u + 2] = (unsigned char)(w >> 16); }
      CK(cuMemcpyHtoD_v2(dv + o / 2 * 3, buf, c / 2 * 3)); }
    free(buf); free(wb); free(wM); free(wa); if (wf) fclose(wf); if (warm) fprintf(stderr, "start residual log2 [%.4f, %.4f], window [%.4f, %.4f), outside %llu\n", (rmin + pp.R0q) / ldexp(1, FBh), (rmax + pp.R0q) / ldexp(1, FBh), R0, R0 + ldexp(1.0, 12 - FBh), (unsigned long long)nout);
    { unsigned char *q = malloc(CKB); fprintf(stderr, "start made %.1f s", now() - t0); if (!probe) fprintf(stderr, ", hash %016llx", (unsigned long long)hashGpu(q, 0, 0)); fprintf(stderr, "\n"); free(q); }
  }
  double ga = g0, gb = g0 + 2e-4, lo, hi; int it;
  if (argc > 10 && atoi(argv[10]) == 1) { gb = g0; goto cert; }   // 27 Nov: certify at certg without the search (gamma* already known)
  double ra = rhoAt(ga, tol, &lo, &hi, &it); fprintf(stderr, "k %d H %d gamma %.10f rho %.12f [%.12f %.12f] it %d %.1f s\n", k, H, ga, ra, lo, hi, it, now() - t0);
  double rb = rhoAt(gb, tol, &lo, &hi, &it); fprintf(stderr, "k %d H %d gamma %.10f rho %.12f [%.12f %.12f] it %d %.1f s\n", k, H, gb, rb, lo, hi, it, now() - t0);
  for (int s = 0; s < 8 && fabs(rb - 1) > 1e-9; s++) {
    if (rb == ra) break; double gc = gb - (rb - 1) * (gb - ga) / (rb - ra); if (!isfinite(gc) || fabs(gc - gb) < 1e-8) break; ga = gb; ra = rb; gb = gc;   /* 2026-12-01: stop at the noise floor */
    rb = rhoAt(gb, tol, &lo, &hi, &it); fprintf(stderr, "k %d H %d gamma %.10f rho %.12f [%.12f %.12f] it %d %.1f s\n", k, H, gb, rb, lo, hi, it, now() - t0);
  }
  cert:;
  double gstar = gb, tStar = now() - t0, gcert = cb > 0.5 ? cb : gstar - cb;
  u64 p = (u64)floor(gcert * 1099511627776.0); double gc = (double)p / 1099511627776.0;
  setGamma(gc); double rho = 1; int okIt = -1, ND = argc > 15 ? atoi(argv[15]) : 40;
  const char *ck = argc > 16 && strcmp(argv[16], "-") ? argv[16] : 0; double every = argc > 17 ? atof(argv[17]) : 1800, tck; unsigned char *cb2 = malloc(CKB); int it0 = 0, alls = 0;
  u64 ch[16] = { 0x65334b434c5aull, (u64)k, (u64)H, p, (u64)FBh, (u64)(long long)pp.R0q, pp.nA3, hashB(1, (unsigned char *)hb, pp.nA3 * 4), (u64)ND, ns };
  if (ck) { FILE *f = fopen(ck, "rb");
    if (f) { u64 h[16], tot = ns / 2 * 3, hh = 1; if (fread(h, 8, 16, f) != 16 || memcmp(h, ch, 80)) { fprintf(stderr, "REFUSED: the checkpoint is of another run\n"); return 4; }
      for (u64 o = 0; o < tot; o += CKB) { size_t c = tot - o < CKB ? tot - o : CKB; if (fread(cb2, 1, c, f) != c) { fprintf(stderr, "REFUSED: the checkpoint is short\n"); return 4; } hh = hashB(hh, cb2, c); CK(cuMemcpyHtoD_v2(dv + o, cb2, c)); }
      fclose(f); u64 back = hashGpu(cb2, 0, 0); if (hh != h[14] || back != h[14]) { fprintf(stderr, "REFUSED: the checkpoint's hash differs (%016llx file %016llx gpu %016llx)\n", (unsigned long long)h[14], (unsigned long long)hh, (unsigned long long)back); return 4; }
      it0 = (int)h[10]; memcpy(&rho, &h[11], 8); clamps = h[12]; sweeps = (long long)h[13]; fprintf(stderr, "RESUMED at it %d, hash %016llx (file and GPU) %.1f s\n", it0, (unsigned long long)h[14], now() - t0); } }
  if (probe) { { part = k < 20 ? 1 : 16; double ts = now(); sweep(1, 0, 1, &lo, &hi); fprintf(stderr, "PROBE read-only sweep over 1/%d of the classes: lo %.12f hi %.12f: %.2f s\n", (int)part, lo, hi, now() - ts); part = 1; }
    for (int n = 0; n < probe; n++) { double ts = now(); int dn = n == probe - 1; sweep(rho, dn ? 2 : 1, 0, &lo, &hi); rho = sqrt(lo * hi); fprintf(stderr, "PROBE sweep %d %s lo %.9f hi %.9f clamps %llu: %.2f s\n", n + 1, dn ? "down" : "damped", lo, hi, clamps, now() - ts); }
    CK(cuMemGetInfo_v2(&fr, &tt)); fprintf(stderr, "PROBE done, GPU free %.3f GB, %.1f s in all\n", fr / 1e9, now() - t0); return 0; }
  tck = now();
  int lim = getenv("KLZLIM") ? atoi(getenv("KLZLIM")) : 1 << 30, low = 0, wbad = 0;   // 7 Dec, klz3h
  for (it = it0; it < 20000; it++) { if (it == lim) { if (low == 2) { fprintf(stderr, "STOPPED at it %d after two lowerings\n", it); break; }
      low++; lim += 40; p -= 439804651ull; gc = (double)p / 1099511627776.0; setGamma(gc); fprintf(stderr, "LOWERED the target by 4e-4 to %.10f at it %d\n", gc, it); }
    if (it == ND) { fprintf(stderr, "    descending from it %d, clamps so far %llu\n", it, clamps); clamps = 0; }
    sweep(rho, it < ND ? 1 : 2, 0, &lo, &hi); rho = sqrt(lo * hi);
    if (it % 5 == 4 || it == it0) fprintf(stderr, "    cert gamma %.10f it %d %s lo %.9f hi %.9f clamps %llu %.0f s\n", gc, it + 1, it < ND ? "damped" : "down", lo, hi, clamps, now() - t0);
    if (it >= ND && lo >= 1 + marg) { double l2, h2; sweep(1, 0, 1, &l2, &h2); alls++; fprintf(stderr, "    all-lo %.9f at it %d\n", l2, it + 1);
      if (l2 >= 1 + marg) { okIt = it; lo = l2; hi = h2; break; }
      if (lo >= 1.0000011) { fprintf(stderr, "a fixed point that is no certificate (a derived class fails)\n"); break; } }
    if (ck && now() - tck >= every) { double tc = now(); ch[10] = it + 1; memcpy(&ch[11], &rho, 8); ch[12] = clamps; ch[13] = sweeps; int e = ckSave(ck, ch, cb2);
      fprintf(stderr, "    checkpoint at it %d %s, hash %016llx, %.1f s\n", it + 1, e ? "FAILED" : "saved", (unsigned long long)ch[14], now() - tc); tck = now(); } }
  if (okIt < 0) { fprintf(stderr, "no certificate at gamma %.10f\n", gc); return 1; }
  // 6 Dec: the certificate as z12a. x = M[T & FM] * 2^((T >> FB) - E0), E0 = (max T >> FB) + 1, so every x < 1: the same values the GPU
  // iterated, scaled by a power of two (exact). Ka = round(a * 2^40) for the Type-1 entries, as before.
  u64 CHs = 1ull << 24, PB = CHs / 2 * 3; unsigned char *pk = malloc(PB); u32 *buf = malloc(CHs * 4); long long Tmax = -(1LL << 62), Tmin = 1LL << 62;
  for (u64 o = 0; o < ns; o += CHs) { u64 c = ns - o < CHs ? ns - o : CHs; CK(cuMemcpyDtoH_v2(pk, dv + o / 2 * 3, c / 2 * 3));
#pragma omp parallel for reduction(max:Tmax) reduction(min:Tmin)
    for (u64 s = 0; s < c; s++) { long long T = (long long)getL(pk, s) + baseqH(o + s); if (T > Tmax) Tmax = T; if (T < Tmin) Tmin = T; } }
  long long E0 = (Tmax >> FBh) + 1; double a = pow(pow(2.0, gc), -2); u64 Ka = (u64)llround(a * 1099511627776.0), mn = ~0ull; u64 badBits = 0;
  FILE *fo = fopen(out, "wb"), *fx = x32 ? fopen(x32, "wb") : 0; if (!fo) { fprintf(stderr, "cannot write %s\n", out); return 5; } u64 na2 = 2 * pp.nA3, hpad = (na2 * 2 + 7) / 8 * 8;
  u64 hdr[12] = { 0x6132314c4b5aull, (u64)k, 12, Ka, ns, (u64)FBh, (u64)(long long)pp.R0q, (u64)E0, na2, (u64)ak, 1ull << FBh, 0 }; if (fwrite(hdr, 8, 12, fo) != 12) wbad = 1;
  { u32 *mb = malloc(4 << FBh); memcpy(mb, hM, 4 << FBh); if (fwrite(mb, 4, 1u << FBh, fo) != (1u << FBh)) wbad = 1; free(mb);
    unsigned char *ab = calloc(hpad, 1); memcpy(ab, hb, na2 * 2); if (fwrite(ab, 1, hpad, fo) != hpad) wbad = 1; free(ab); }
  if (fx) { u64 h6[6] = { 0x5a4b4c3233ull, (u64)k, 32, Ka, ns, 0 }; fwrite(h6, 8, 6, fx); }
  for (u64 o = 0; o < ns; o += CHs) { u64 c = ns - o < CHs ? ns - o : CHs; CK(cuMemcpyDtoH_v2(pk, dv + o / 2 * 3, c / 2 * 3)); if (fwrite(pk, 1, c / 2 * 3, fo) != c / 2 * 3) wbad = 1;
#pragma omp parallel for reduction(+:badBits) reduction(min:mn)
    for (u64 s = 0; s < c; s++) { long long T = (long long)getL(pk, s) + baseqH(o + s), fld = 127 + (T >> FBh) - E0; u32 mbits; memcpy(&mbits, &hM[T & ((1LL << FBh) - 1)], 4);
      u32 bb = (fld < 1 || fld > 254) ? 0 : ((u32)fld << 23) | (mbits & 0x7fffff); if (!bb) badBits++; buf[s] = bb;
      float xs = ldexpf(decT(T), (int)-E0); u32 xb; memcpy(&xb, &xs, 4); if (bb && xb != bb) badBits++;   // the table decode, scaled, must be these bits
      int e = (int)((bb >> 23) & 255) - 127; u64 m = (bb & 0x7fffff) | 0x800000; u64 ci = bb ? (e + 22 >= 0 ? m << (e + 22) : m >> (-(e + 22))) : 0; if (ci < mn) mn = ci; }
    if (fx) fwrite(buf, 4, c, fx); }
  if (fclose(fo) || wbad) { fprintf(stderr, "WRITE FAILED\n"); return 5; } if (fx) fclose(fx);
  fprintf(stderr, "z12a: E0 %lld, T in [%lld, %lld] (log2 x in [%.4f, %.4f] before the shift), %llu bad bit patterns\n", E0, Tmin, Tmax, Tmin / (double)(1 << FBh), Tmax / (double)(1 << FBh), (unsigned long long)badBits);
  printf("{\"gpu\":\"%s\",\"k\":%d,\"H\":%d,\"gammaStar\":%.10f,\"starS\":%.1f,\"sweeps\":%lld,\"p40\":%llu,\"gamma\":%.13f,\"lo\":%.12f,\"hi\":%.12f,\"certIters\":%d,\"Ka\":%llu,\"minStored\":%llu,\"warm\":%d,\"clamps\":%llu,\"resumedAt\":%d,\"allSweeps\":%d,\"ND\":%d,\"store\":\"pk12a\",\"FB\":%d,\"R0\":%.4f,\"anchorK\":%d,\"E0\":%lld,\"totalS\":%.1f,\"cert\":\"%s\"}\n",
    name, k, H, gstar, tStar, sweeps, (unsigned long long)p, gc, lo, hi, okIt, (unsigned long long)Ka, (unsigned long long)mn, warm ? 1 : 0, clamps, it0, alls, ND, FBh, R0, ak, E0, now() - t0, out);
  return 0;
}
