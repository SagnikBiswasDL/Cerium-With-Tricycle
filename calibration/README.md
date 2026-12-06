# SST-2 plaintext calibration

Value ranges of every non-linear input of BERT-base on SST-2, and how
Cerium's and Lawrence's approximations behave on them. CPU only.

```
.venv/Scripts/python calibration/run_calibration.py --n 872                      # all styles, Cerium runs
.venv/Scripts/python calibration/run_calibration.py --styles masked132 --skip-cerium --lawrence-max-styles masked132 --name sst2_dev_masked132
```

- `bert_ref.py`: BERT forward written out layer by layer on the Hugging Face
  weights (`textattack/bert-base-uncased-SST-2` @ `95f0f6f`, as pinned by
  Lawrence's checkpoint). Matches the library's logits to 6e-15. Imports
  Cerium's `approximations.py` from the local clone; ports Lawrence's max
  estimate and normalization stages from the SST-2 checkpoint (`577411f`).
- Padding styles: `cerium` (128, PAD keys masked), `lawrence` (132, PAD
  unmasked, his setup), `masked132` (132, PAD masked: our design).
- `results/*.json`: per-layer min / p0.1% / median / p99.9% / max of each
  probe, the fraction outside each approximation's valid range, and per-run
  accuracy and logit error. Valid ranges are computed (1% relative error), not assumed.

## Results, SST-2 validation (872 sentences), 2026-11-20

Exact model: 92.43% (128 or 132 positions, PAD masked).

| Run | Accuracy | Agrees with exact | Median / max logit error | Notes |
| --- | --- | --- | --- | --- |
| PAD unmasked, 132 positions (Lawrence's setup) | 49.1% | — | — | Chance. Padding to the nearest 33 instead: 91% (100 sentences). PAD must be masked |
| Cerium softmax | 92.3% | 99.9% | 0.011 / 0.29 | PAD key is the row max in up to 20% of rows (L1); row sums then < 1, below 1/x's valid range in 0.4–4.7% of rows |
| Cerium LayerNorm | 92.4% | 99.8% | 0.05 / 0.76 | Variances span 0.024–1,920; attention-LN variances mostly below the 1%-accurate range [0.99, 6,672] |
| Cerium GELU | 51.6% | 50.7% | — | 828 sentences non-finite: inputs reach [-61.5, 139.4], sign test valid only on [-102.8, 100.8] |
| Cerium tanh | 92.3% | 99.9% | 1.87 / 2.49 | Crude 3-piece tanh; labels survive, logits do not |
| All Cerium approximations | 85.9% | 91.2% | — | 112 sentences non-finite (GELU) |
| Lawrence max estimate + k=8 exp, exact divide (masked132) | 92.4% | 100% | 0.006 / 0.12 | Estimate is up to 9.5 below the true max |

Lawrence's normalization bounds (`configs/bert_base_softmax_128`):
- On his own 128-token example every stage is inside its bounds, with about
  1.5x margin: the bounds are that one sentence's range plus margin.
- On SST-2 (masked132): later-stage `root_bounds` hold in every layer (0% out).
  Stage-1 lower bounds are too high for short masked sentences: rows below
  in L1 4%, L2 1%, L3 6%, L4 2%, L5 19%, L6 10%, L7 4%, L8 17%, L9 43%,
  L10 2%, L11 2%, L12 12%; almost none above. Stage-1 p0.1% is 0.09–0.54.

Lawrence's GELU ranges (`bert_base_gelu_ranges.txt`) cover all observed GELU
inputs in every layer (tight in L3, L5, L10, L11).

A wider sign divisor does not rescue Cerium's GELU: /200 with one extra g3
stays finite, but errors reach 65 for |x| >= 10, because the cubic and sextic
pieces multiply small sign errors at large |x|.

## Lawrence's normalization with his real polynomials (2026-11-20)

`lawrence_softmax.py` ports his degree-119 Chebyshev 1/x and 1/sqrt(x) and his
per-layer normalization flow; `fit_bounds.py` sets new bounds from the
even-numbered validation sentences and tests on the odd-numbered 436.
A row whose polynomial input is outside its bounds counts as a failure
(encrypted evaluation builds T_16..T_64, which overflow outside [-1, 1]).

| Variant (test half, 436 sentences) | Labels agree with exact | Median / max logit error | Sentences with an out-of-range row |
| --- | --- | --- | --- |
| Lawrence's bounds, unchanged | 48.6% | 0.29 / 0.29 | 436 |
| Bounds widened (1.5x margin), his modes | 99.8% | 0.050 / 0.73 | 3 |
| Widened, layers 1, 2, 10, 12 switched to two-stage (1.5x) | 100% | 0.006 / 0.12 | 3 |
| Same, 2x margin | 100% | 0.006 / 0.12 | 2 |
| Same, 3x margin | 100% | 0.006 / 0.12 | 1 |

- With his single-step 1/x, widened bounds get wide (layer 10: 0.002 to 112)
  and the polynomial errs by up to 62% (layer 2: 3%, layer 12: 1%). Two-stage
  normalization takes square roots first, so its ranges stay narrow and every
  polynomial is accurate to about 1e-7 (1e-5 at 3x margin).
- The remaining failure is one rare row: in layer 10 one held-out row has a
  stage-1 sum of 0.036, five times below anything in the tuning half (p0.1%
  is 0.84). Likely a row where the estimated max overshoots the true max by
  a lot (not yet checked for this row).
  Fixed bounds cannot rule them out; about 1 sentence in 400 is affected.
- Cost: a degree-119 polynomial uses 8 multiply levels
  (`chebyshev_heaan.cpp:722`), i.e. 16 primes on Cerium: more than `b35` /
  `b35_2` give (14), so each needs a `b33` (19). Two-stage adds one such
  polynomial and one 4-way bootstrap per layer in layers 1, 2, 10, 12.

## Softmax bootstrap counts on Cerium (2026-11-23)

`calibration/level_table.py`, `tricyclic/softmax_lawrence.py`. Lawrence's
softmax is built on Cerium's levels (2 primes per multiply; `b35_2` returns
level 16, `b33` level 21) and run through the simulator on real SST-2 scores.
The simulator refreshes the 16 score ciphertexts (4 per `b35_2` call) only
when the level rules force it, so the counts follow from levels. Its output
matches the plaintext version of the design to 4e-15. Cerium's native counts
come from source (max: 7 `b35_2`, exp: 1 `b35` per ct, row sum: 1 `b35_2`)
plus its 1/sqrt(x) loop run through the simulator (3 `b35` per ct).

Bootstrap calls per layer, softmax only:

| Design | `b35_2` | `b35` | `b33` | Total calls | Time if `b35`/`b35_2` cost p (b33 = 17.4 ms) | At p = 17 ms |
| --- | --- | --- | --- | --- | --- | --- |
| Cerium native | 24 | 24 | 0 | 48 | 48 p | ~820 ms |
| Lawrence, two-step, degree 119 | 10 | 0 | 4 | 14 | 10 p + 70 ms | ~240 ms |
| Lawrence, two-step, degree 59 | 12 | 0 | 0 | 12 | 12 p | ~200 ms |
| Lawrence, one-step, degree 119 | 9 | 0 | 2 | 11 | 9 p + 35 ms | ~190 ms |

- Only `b33` is measured; p is unknown. Cerium native loses unless a `b33`
  costs more than 9.5x a `b35_2` call, so "fewer bootstraps, faster" holds
  for the softmax under any plausible price.
- Two-step vs one-step: +2 `b33` and +1 `b35_2` per layer (~50 ms at
  p = 17 ms), ~0.2 s over the 4 switched layers.
- Degree 59 fits `b35_2` exactly (16 levels = 14 for the polynomial + 2 for
  the next bootstrap) and avoids `b33`; its output differs from degree 119
  by up to 2.6e-4 (end-to-end effect not yet tested).
- Both versions leave the scores at level 10 for the softmax x V matmul.
- Not counted: non-bootstrap work (Lawrence degree 119: ~300 ct*ct multiplies,
  ~25 ms at 0.085 ms each), Lawrence's layer 3 (three stages), and the scale
  of score ciphertexts at bootstrap input (max 1.05, slightly above 1).

## Polynomial degree end to end (2026-11-23)

`calibration/degree_test.py`: Lawrence's softmax (PAD masked, two-step in
all layers but 3, 2x-margin bounds from the even half), all other layers
exact, 436 held-out sentences. Exact model: 92.20%.

| Degree (levels) | Labels agree with exact | Logit error median / p99 / max |
| --- | --- | --- |
| 119 (8) | 100% | 0.0058 / 0.065 / 0.124 |
| 59 (7) | 100% | 0.0059 / 0.064 / 0.124 |
| 27 (6) | 100% | 0.0079 / 0.080 / 0.174 |

- Degree 59 is indistinguishable from 119; the remaining error comes from the
  estimated max and exp, not the polynomial. Degree 27 is slightly worse but
  still keeps every label.
- Lower degree also blows up less for the rare out-of-range rows (a degree-n
  Chebyshev polynomial grows like cosh(n * sqrt(2 * overshoot)) outside its
  range); not tested under encryption.
- Plaintext only: CKKS noise is not included.

### In milliseconds (2026-11-26, L40S, prices measured inside Cerium's BERT)

`b35`/`b35_2` call = 49.6 ms, `b33` call = 64.8 ms (`benchmarks/results/2026-11-26_l40s/`).
Softmax bootstraps per layer: Cerium native 48 x 49.6 = **2.38 s**; Lawrence
two-step degree 59: 12 x 49.6 = **0.60 s**; degree 119: 10 x 49.6 + 4 x 64.8 =
**0.76 s**; one-step degree 119: 9 x 49.6 + 2 x 64.8 = **0.58 s**. Saving about
1.6-1.8 s of a 10.3 s layer on this GPU. Not included: non-bootstrap work
(Cerium's softmax spends 0.48 s per layer on it; Lawrence's on 16 score
ciphertexts is unmeasured).

## GELU, LayerNorm and tanh polynomials end to end (2026-12-06)

`calibration/nonlinear_ranges.py` records input ranges on the even half;
`calibration/nonlinear_test.py` fits intervals there and tests on the 436
odd sentences, one function at a time (others exact), then all together with
our softmax (degree 59, two-step, 2x bounds), then with Gaussian noise added
to every non-linear output. PAD rows are zeroed at the embeddings and every
LayerNorm output (free in the encrypted version: a row mask folded into gamma
and beta; logits change by 1e-15), so only real rows must stay in range.
Polynomials: `calibration/lawrence_nonlinear.py` (Lawrence's Chebyshev
construction). Exact model: 92.20%.

Fitted intervals (margins: GELU half-width x1.2, LayerNorm variance /1.5 and
x1.5, tanh x1.25):
- **GELU**: two feature groups per layer (slot-wise coefficients). About 3,060
  common features within [-23.5, 13.2] (most layers about [-11, 10]); 10-14
  outlier features per layer, widest L10 [-60, 104] and L11 [-46, 156].
- **LayerNorm**: [min/1.5, max*1.5] of the row variance. Degree 59 is within
  2e-4 relative error on 22 of 24; L10 and L11 output ([0.47, 2715],
  [0.49, 2425]) err ~20% and get one Newton step y <- y(1.5 - 0.5 v y^2).
  Their extreme variances fall on ordinary tokens, so no per-row rescale.
- **tanh**: CLS row only (the last LayerNorm's row mask zeroes the rest of
  block 0), +-21.7.

| Variant (degree 59 unless noted) | Labels agree with exact | Logit error median / p99 / max |
| --- | --- | --- |
| GELU, Lawrence's intervals, degree 119 | 100% | 0.0011 / 0.012 / 0.023 |
| GELU, Lawrence's intervals | 98.6% (6 flipped) | 0.068 / 1.01 / 1.81 |
| GELU, fitted | 99.8% (1 flipped) | 0.024 / 0.193 / 0.263 |
| LayerNorm, Lawrence's intervals | 100% | 0.014 / 0.137 / 0.195 |
| LayerNorm, fitted | 100% | 0.018 / 0.169 / 0.229 |
| LayerNorm, fitted, 1 Newton step on L10/L11 out | 100% | 0.0031 / 0.027 / 0.038 |
| LayerNorm, fitted, 2 Newton steps | 100% | 0.0001 / 0.0007 / 0.001 |
| LayerNorm, fitted, degree 119 | 100% | 0.0050 / 0.028 / 0.035 |
| tanh, Lawrence's [-30, 30] | 100% | 0.025 / 0.063 / 0.107 |
| tanh, fitted | 100% | 0.017 / 0.036 / 0.041 |
| **All, with softmax (1 Newton step)** | **99.8% (1 flipped)** | 0.028 / 0.208 / 0.267 |
| All, noise sd 1e-3 | 99.8% (1 flipped) | 0.028 / 0.224 / 0.255 |
| All, noise sd 1e-2 | 99.5% (2 flipped) | 0.047 / 0.514 / 0.744 |

- The one flip in every all-together run is sentence 400 (odd half), whose
  exact logit margin is 0.10; the two flips at sd 1e-2 had margins 0.58 and 0.62.
- No GELU, LayerNorm or tanh input left its interval on the held-out half;
  2 sentences had softmax rows out of range (L2, L10), as before.
- GELU's outlier groups dominate the error (degree 59 on [-60, 104] errs up
  to 0.43); Lawrence's single [-30, 30] for common features costs 6 labels.
  More groups do not help: the error comes from the 1-3 widest single
  features (L11 feature 1046 alone spans [-29, 139]).
- One Newton step chosen for L10/L11 output LayerNorm: 2 multiply depths
  (4 primes). Degree 119 is as accurate for 1 depth (2 primes) but about twice
  the multiplies; the fallback if levels run short.
- Plaintext only: noise rows approximate CKKS error as independent Gaussian.
