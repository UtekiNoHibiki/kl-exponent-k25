# A Krasikov–Lagarias exponent at k = 25 for the 3x+1 problem, exactly certified

Peter Uteki (direction, compute), with Claude (Anthropic; code, runs, checks) and Gemini 4 Neon (Google, working in the Antigravity
app; design ideas, and the judges behind two of the three checkers); see "Who did what". December 2026. Not refereed, and not yet
checked by anyone outside.

## The claim

Krasikov and Lagarias (Acta Arithmetica 109, 2003) proved: if their system of inequalities at level k has a positive solution at an
exponent gamma, then for every a not divisible by 3 there is a constant c_a > 0 such that, for all sufficiently large x, at least
c_a x^gamma of the integers below x have a in their 3x+1 trajectory. Their own computation gave 0.84 at k = 11.

The file `k25.z12a` is such a solution at level k = 25, for

    gamma = p / 2^40,  p = 1029468888796,  gamma = 0.9362965000000...

checked over all 282,429,536,481 classes, in exact integers, by three programs (below). With the theorem: for all sufficiently large x,
at least x^0.9362964 of the integers below x reach 1.

## What this does not claim

- Not the first result at k = 25, and not the highest exponent. Yannick Müller published level 25 on 28 July 2026 with exponent 0.93756 and
  an explicit constant (https://doi.org/10.5281/zenodo.21643795). Y. Ni and X. Yang are cited for k = 23 and 0.9294 (29 August 2026,
  https://doi.org/10.5281/zenodo.22160968). We found both only after publishing v1.1; this is a separate computation, made without
  knowledge of theirs, and we have not checked their certificates.
- We did not re-prove the theorem. We rely on it; our part is the computation and its checking.
- The constant c_a and "sufficiently large" are not computed here, so the result gives no count at any particular x.
- It says nothing about cycles or about trajectories that grow without bound, and x^gamma with gamma < 1 is a vanishing fraction of
  all integers.
- Not the frontier of the theory: positive-density results (a constant fraction of all integers reach 1) were announced in 2026 with
  Lean-checked proofs (Mazur; Lau and Axiom Math), not yet refereed. Their stated constant is so small that x^0.9362965 is the larger
  bound for every x a computer can write down, but asymptotically a positive density would supersede any x^gamma.
- All the programs that judged the full file were written in this project and share our reading of the paper and of the file format.
  Two checkers written from the paper alone, without our code, agreed with ours on small files only.

## The certificate

| file | bytes | sha256 |
|---|---|---|
| `k25.z12a` | 95,692,864,979 | `ad5cb36d6f223864ea973ca97976a07de359313c3f5fa718691aeea802d234a4` |

Where to get it: Zenodo, https://doi.org/10.5281/zenodo.25117872. Made 7–8 Dec 2026 on a Colab G4 (RTX PRO 6000 Blackwell) by `code/solve/klz3h.c`
with `klz3g.cu` (`logs/run/k.json`, `k.err`). Format: a 96-byte header, a 1,024-entry mantissa table, an anchor of the level-21
solution, then the stored values as packed 12-bit logarithms, two to three bytes (see `code/check/gjp.c`, `z12bits()`).

## How it was checked

| program | where | result | log |
|---|---|---|---|
| `gjp` (`code/check/gjp.c`, `gjp.cu`), GPU, exact | the G4, 8 Dec | PROVEN, least slack +5.557e-13 at class 119,149,960,703 | `logs/run/g1.txt` |
| `gjp` on the copy read back from Google Drive | the G4, 8 Dec | PROVEN | `logs/run/g2.txt` |
| `gjp` on a copy with one stored value raised | the G4, 8 Dec | REFUSED, 18 failing | `logs/run/g3.txt` |
| `sck4` (`code/check/sck4.c`), CPU, exact, streams the file | a Colab CPU machine, 8 Dec | PROVEN, least margin +4.9345e-07, 86 min | `logs/logs_second/k25_sck.txt` |
| Neon's judge (`code/check/judge_part.js`, `judge12.js`, `rounds12.js`), CPU, its judging written by Neon from the definition alone; run in 508 windows, with the window runner and the 12-bit file reader added by Claude | the same machine | PROVEN, the same least margin; a damaged copy REFUSED (3 failing) | `logs/logs_second/k25_w.jsonl`, `k25_v.jsonl` |

`code/check/verify25.py` recomputes the coefficients from p and the size checks apart from the run (`logs/verify25.out`, ALL OK);
`logs/verify_second.py` recomputes the second checks of k = 24 and 25 from their logs (`logs/verify_second.out`, ALL OK).

## Check it yourself

**In a minute, on any computer** (gcc with OpenMP, Node 18 or later, Python 3 with mpmath):

```
gcc -O3 -fopenmp code/check/sck4.c -o sck4 -lm
mkdir g && ./sck4 split small/p14.z12a g 2 && ./sck4 check small/p14.z12a g 2 $(cat small/p14.txt)            # PROVEN
rm -rf g && mkdir g && ./sck4 split small/p14_doctored.z12a g 2 && ./sck4 check small/p14_doctored.z12a g 2 $(cat small/p14.txt)   # REFUSED, 3 failing
node code/check/rounds12.js small/p14.z12a $(cat small/p14.txt) s.jsonl 5 2 && node code/check/rounds12.js sum s.jsonl 14 $(cat small/p14.txt)   # PROVEN
python3 -I code/check/verify25.py          # ALL OK
python3 -I logs/verify_second.py           # ALL OK
```

`small/p14.z12a` is a level-14 certificate in the same format, `p14_doctored.z12a` the same with one value changed; `p14.txt` holds
its three coefficients Na, N1, N3.

**The full file** (a CPU machine with about 2 GB of memory and about 100 GB of scratch disk besides the file; 86 min on 8 cores):

```
sha256sum k25.z12a                                   # ad5cb36d…d234a4
mkdir g && ./sck4 split k25.z12a g 7
./sck4 check k25.z12a g 7 300257015784 839885579686 1607213072284
```

The three numbers are floor(2^40 v) − 1 for v = 2^(−2g), 2^(g(log2 3 − 2)), 2^(g(log2 3 − 1)), g = p / 2^40
(`code/solve/coef2.py 1029468888796 40`; `verify25.py` recomputes them with mpmath). A hash alone proves only that the file is the
same; the check is what proves the inequalities. `code/check/run25.sh` is the script that ran both CPU checks on Colab.

## Making it again

`code/solve/run_k25.sh` ran on Colab with the level-23 certificate as a warm start and the level-21 solution as the anchor (both on
Google Drive, not in this package). It is here so the run can be read; checking does not need it.

## Who did what

- **Peter Uteki**: the direction, the questions, the decisions, and the computers and compute units.
- **Claude** (Anthropic): the solver `klz3h`, the checkers `gjp` and `sck4`, the runs on Colab, the grading of Neon's tests, this text.
- **Gemini 4 Neon** (Google): a series of numbered tests in the Antigravity app on Peter's laptop, graded by Claude with separate
  checks, most of them against an answer key sealed beforehand. From them come the solver's memory layout (Test 22), the idea of
  storing values relative to a lower level (Test 26), the exact GPU judge that `gjp` is a port of (Test 24), and the streaming CPU
  judge (Test 31).

The tests ran at smaller levels, up to k = 20. The level-25 run and its three checks ran on Google Colab.

## The computers

Nearly all the development was done on one ordinary laptop: an ASUS ZenBook UX430UNR with an Intel i7-8550U, 16 GB of memory and an NVIDIA
GeForce MX150 with 2 GB. The aim was to use what was at hand and to rent only what would not fit. On that MX150 the same family of solver
made a level-21 certificate (3,486,784,401 classes, gamma 0.9193268) in 2 h 23 min, and both `gjp` and an exact CPU checker found it PROVEN.
The small 12-bit store, the warm start and the checkpoints were built and tested there first. Level 25 has 81 times as many classes and did
not fit, so its run used a rented Colab G4, and its CPU checks a Colab CPU machine.

## Files

`SHA256SUMS` lists every file of this package. `CITATION.cff` says how to cite it. Code under the MIT licence (`LICENSE`), data and text
under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
