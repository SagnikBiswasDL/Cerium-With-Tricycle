# GELU, LayerNorm and tanh on Cerium (tricyclic layout)

Encrypted versions of the polynomials chosen in plaintext
(`calibration/README.md`, last section: degree 59, fitted intervals, 99.8%
of held-out SST-2 labels with everything approximated). Code:
`tricyclic/nonlinear_cerium.py` (one program on the simulator or on Cerium,
via `tricyclic/fhe.py`), and this folder.

| File | What |
| --- | --- |
| `case.py` | Seeded synthetic inputs for each module, the simulator build, error checks. `python cerium_nonlinear/case.py` prints counts |
| `program.py` | Cerium DSL compile of one module (`main_<module>` + `b33`) |
| `runner.py` | GPU run: constants and scales from the simulator build; errors vs simulator and exact; wall time |
| `run_aws.sh` | Compile/run in Cerium's container: `run_aws.sh all` (modules `micro tanh ln ln_newton gelu`) |

## Results, AWS L40S, 2026-12-06

All five modules compiled unchanged. Wall time of `program.run()` +
outputs (inputs on the GPU), median of 5; errors on synthetic inputs spanning
the layer-10 intervals (`case.py`).

| Module | Bootstraps | Time | GPU vs simulator | Error vs exact |
| --- | --- | --- | --- | --- |
| LayerNorm | 1 `b33` | 90 ms | 2.1e-4 | 0.0086 (polynomial, [0.2, 40]) |
| LayerNorm + Newton (L10/L11 output) | 2 `b33` | 159 ms | 8.8e-3 | 0.090 ([0.47, 2715]) |
| GELU, 16 ciphertexts | 0 | 67 ms | 2.6e-9 | 1.8e-8 common, 0.42 wide features |
| tanh | 0 | 4.6 ms | 1.1e-9 | 0.016 |

Per layer, non-linear stages with their own bootstraps:

| Stage | Ours | Cerium (1-layer profile, kernel time) |
| --- | --- | --- |
| Softmax | 0.64 s (12 `b35_2`) | 2.86 s (48 calls) |
| LayerNorm x 2 | 0.18 s (2 `b33`; +0.07 s in L10, L11) | 0.42 s (8 `b35`) |
| GELU incl. its bootstraps | 0.33 s (4 `b33` before FF1 = 0.26 s + 0.07 s) | 1.52 s (12 `b33`) |
| **Subtotal** | **1.15 s** | **4.80 s** |
| Matmul-side bootstraps (estimate: 10 `b35_2` vs measured) | ~0.50 s | 0.84 s |
| **Non-linear + bootstraps** | **~1.65 s** | **5.64 s** |

About 3.4x less on this GPU, roughly 48 s saved over 12 layers. Bootstrap
calls per layer: 28 vs 83. Different timers (our wall time vs Cerium's summed
kernel time), and the matmul-side bootstraps depend on the teammate's
matmuls; a whole-layer run is the same-timer check.

**Bootstrap divisor (found here).** `b33`'s error is absolute in the scaled
input, so it grows with the divisor D: LayerNorm GPU vs simulator was 0.016
at D = 2^14 (Cerium's choice for [-1, 1]), 0.008 at 2^13, 9e-4 at 2^10,
2.3e-4 at 2^8, 1.5e-5 at 2^4. The modules now use 2^8 for |t| <= 1
(`BOOT_HEADROOM` = 64 in `nonlinear_cerium.py`); with Newton the error
dropped from 0.14 to 0.009. The softmax gains too, but only up to a
point: headroom 8 cuts its error 3-8x, headroom 64 breaks long inputs
(`cerium_softmax/README.md`). 64 here is tested on the LayerNorm's sparse
packed input (132 data slots) only.

**Micro-tests.** Rotation at nominal 56 errs 0.038, conjugation 0.084; both
8e-11 at nominal 112 (before the rescale). x i by a complex constant: exact,
2 primes (Cerium's DSL has no free multiply-by-i).

## Level table, one layer (2026-12-06)

One prime per level; a multiply and doubleRescale costs 2. `b35_2` returns
level 16 for 2 ciphertexts; `b33` returns level 21 for 1.

| Stage | Levels | Bootstrap calls | Cerium's BERT |
| --- | --- | --- | --- |
| Scores into softmax (16 cts, 4 per call) | → 16 | 4 `b35_2` (assumed) | 6 `b35` |
| Softmax (ours, measured) | 16 → … | 12 `b35_2` | 48 |
| After attention + residual (4 cts) | → 16 | 2 `b35_2` | 3 `b33` |
| LayerNorm 1: mean 16→12, variance →8, `b33` →21, 1/√ degree 59 →7, unpack →5, output →3 | 16 → 3 | 1 `b33` (packed: 4 blocks of 33 rows in one ciphertext) | 4 `b35` |
| Before FF1: LayerNorm output (4 cts) | → 21 | 4 `b33` | — |
| FF1 → GELU degree 59 → FF2 | 21 → 19 → 5 → 3 | 0 | 12 `b33` (after FF1) |
| After FF2 + residual (4 cts) | → 16 | 2 `b35_2` | 3 `b33` |
| LayerNorm 2 (+1 `b33` and a Newton step in layers 10, 11) | 16 → 3 (8) | 1 `b33` (2) | 4 `b35` |
| End of layer (4 cts) | → 16 | 2 `b35_2` | 3 `b35` |
| **Total** | | **22 `b35_2` + 6 `b33` = 28** | **83** |

At the L40S prices measured inside Cerium's BERT (49.6 ms per `b35`/`b35_2`
call, 64.8 ms per `b33`): **1.48 s** of bootstrapping per layer vs Cerium's
**4.39 s**. Pooler tanh: 1 `b33` once per inference.

Assumptions to settle with the teammate (matmuls are theirs): matmuls cost 2
primes (their docstring says 1, which only adds slack); the four "matmul-side"
rows (scores, after attention, after FF2, end) depend on the levels their
matmuls need and deliver; FF1's per-feature affine map (GELU intervals) is
folded into FF1's weights and bias; FF1 delivers 16 real ciphertexts.

## Measurement plan

Per module, on the L40S (`run_aws.sh all`): bootstrap calls (from the
compiled graph and the runner), wall time of `program.run()`, error vs the
simulator and vs the exact function. Then, per layer:

- Ours = measured module times (LayerNorm x2, GELU) + softmax (0.64 s,
  measured) + matmul-side bootstraps at their measured prices.
- Cerium = its 1-layer profile (`benchmarks/results/2026-11-26_l40s/`):
  softmax 2.86 s, GELU 1.52 s, LayerNorm 0.42 s (two), other bootstraps 0.84 s.
- Caveat: Cerium's stage times are summed GPU kernel time from nsys; ours
  are wall time. Same GPU, different timer; a whole-layer run with the
  teammate's matmuls is the same-timer check.

Expected from the simulator (`case.py`): LayerNorm 24 ct x ct multiplies,
182 rotations, 1 `b33`; GELU 256 multiplies (16 ciphertexts x 16), 240
slot-wise coefficient plaintexts (4 column blocks x 60), no bootstrap;
tanh 16 multiplies.

`micro` measures, on the GPU: rotation and conjugation noise at nominal 56
vs 112, and x i (a complex scalar multiply, 2 primes; Cerium's DSL has no
free multiply-by-i, only `conjugate`). It decides how FF1's complex packing
is unpacked.
