# Lawrence's softmax on Cerium (tricyclic layout)

First Cerium code for the tricyclic layout: Lawrence's SST-2 softmax
(estimated max, k=8 exp, two-step 1/sqrt normalization, degree 59), compiled by
Cerium and run encrypted on a GPU. Code: `tricyclic/fhe.py` (one program on
the simulator or on Cerium, with exact numeric scales), `tricyclic/softmax_cerium.py`
(the softmax), and this folder.

| File | What |
| --- | --- |
| `make_inputs.py` | Saves SST-2 attention scores + references per case (local, needs torch) to `inputs/` (gitignored) |
| `case.py`, `check_all.py` | Build a case on the simulator and compare; check all cases share one graph |
| `program.py` | Cerium DSL compile (`main_tsm` + the `b35` bootstrap). `--probes` adds intermediate outputs |
| `runner.py` | GPU run: constants and scales from a simulator build of the same case, decrypt, compare, time |
| `run_aws.sh` | Compile/run in Cerium's container (on AWS we reused BERT's compiled bootstrap: identical generated code) |

## Results, AWS L40S, 2026-11-26

Degree 59, two-step normalization, PAD masked, 132 positions (4 x 4 score
ciphertexts, 12 heads). One compiled program serves every case.

| Case | Max error vs plaintext design | Max error vs exact softmax (simulator) | Row-max agrees with exact | Row sums off by |
| --- | --- | --- | --- | --- |
| sentence 104 (55 tokens), layer 1 | 0.0011 | 0.0117 (0.0109) | 99.7% | 0.0011 |
| sentence 104, layer 5 | 0.0018 | 0.0192 (0.0195) | 100% | 0.0035 |
| sentence 104, layer 10 | 0.0015 | 0.0139 (0.0134) | 100% | 0.0027 |
| sentence 1 (10 tokens), layer 5 | 0.0036 | 0.0108 (0.0116) | 100% | 0.0034 |

- Time per layer: 0.64 s by Cerium's own "Total Execution Time"; 0.66-0.70 s
  by our wall clock around `program.run()` + `get_program_outputs()` (5 runs
  per case; inputs already on the GPU). 12 `b35_2` calls (~0.6 s at 49.6 ms
  each) are almost all of it.
- Excluded from that time: per-sentence setup (simulator build of the
  constants 6 s, plaintext encoding ~1 s), because masks and n are plaintexts
  here (Cerium encrypts its attention mask). Keys and plaintexts 9 s on the
  first run, program load and encryption 11 s.
- Peak GPU memory 15.8 GB (process total, including bootstrap keys).
- Encryption noise (~0.001-0.004) is below the design's own approximation
  error vs exact softmax (0.01-0.02). Not yet pushed through 12 layers.
- Versus Cerium's own softmax: 12 vs 48 bootstrap calls per layer. Cerium's
  2.86 s is summed GPU kernel time from the 1-layer profile (kernels overlap;
  about 2.6 s of wall time), so "about 4x" is an estimate, not a same-timer
  measurement. Cerium also computes a true max; ours is an estimate
  calibrated on SST-2.

**Not covered by these 4 cases** (critic review, 2026-11-26): SST-2 sentences
have at most 55 tokens, so query/key blocks 2-3 were all padding. The second
(x i) input of every `b35_2` call was therefore zero. Covered by the long
cases below.

## Long inputs, AWS L40S, 2026-12-04

Consecutive SST-2 dev sentences joined to 121 and 130 tokens
(`make_inputs.py --concat 120`), so all 4 query/key blocks and the x i half
of every `b35_2` carry data (blocks 2-3 reach 0.98). Same compiled program
(recompiled from current code), 5 timed runs each.

| Case | Max error vs plaintext design | Max error vs exact softmax | Row-max agrees with exact | Row sums off by |
| --- | --- | --- | --- | --- |
| sentences 0-7, layer 1 | 0.0012 | 0.0119 | 99.5% | 0.0023 |
| sentences 0-7, layer 5 | 0.0036 | 0.0229 | 99.9% | 0.0098 |
| sentences 0-7, layer 10 | 0.0020 | 0.0166 | 99.9% | 0.0038 |
| sentences 200-204, layer 1 | 0.0014 | 0.0110 | 99.9% | 0.0032 |
| sentences 200-204, layer 5 | 0.0029 | 0.0238 | 99.9% | 0.0031 |
| sentences 200-204, layer 10 | 0.0018 | 0.0169 | 100% | 0.0024 |

- Errors are the same size as the short cases; simulator vs design 1e-14.
- Time unchanged: 0.64 s per layer (Cerium's timer, 641-646 ms), 0.66-0.70 s
  wall clock; peak GPU memory 15.8 GB; 12 `b35_2`.
- Keys + plaintexts on the first run: 49 s (main program recompiled).

## Bootstrap tolerance, AWS L40S, 2026-12-04

`bootstrap_tolerance.py`: one `b35_2` set up like the softmax's polynomial
bootstrap (divisor D = 2^13, stated bound 2); every slot uniform in [-1, 1]
except one slot set to v. Result `results/bootstrap_tolerance.json`.

| v (outlier) | Error at the outlier | Max error, other slots (a / x i half) |
| --- | --- | --- |
| 1-1024 | <= 1e-4 | 2-3e-4 (baseline) |
| 4096 | 1.4e-4 | 6.6e-4 / 5.4e-4 |
| 16384 | 4.2e-4 | 2.6e-3 / 2.2e-3 |
| 65536 | 0.022 | 0.011 / 0.009 |

So one oversized slot does not spoil the bootstrap until it is thousands of
times over the stated bound (v/D around 1): the bound 2 is very
conservative for this divisor. The largest real polynomial-bootstrap input
over 872 dev sentences is 1.48 (`calibration/outlier_check.py`), far below
where damage starts. Median error on other slots stays ~3e-5 throughout.

## What the first GPU run taught us

Rotations must happen at the doubled scale (before the rescale). Cerium's
rotation adds a fixed amount of noise (about 2^54 in raw units): negligible at
scale 2^112, but 0.4 absolute at 2^56, and fatal for the packing rotation
before a bootstrap (input scale 2^45). The first run decoded to ~1e23;
intermediate outputs (`--probes`) showed every step without a rotation exact
to 1e-10 and every rotation off by ~0.4. Cerium's BERT rotates only at nominal
scale 84-168. Now every row sum, pack and unpack rotates before its
doubleRescale (`E.mul_const_raw`, `unpack_upper`, `row_sum_of_squares`).

Not yet measured: layer 3 (three-stage mode, not ported), degree 119 (needs
`b33`), the bootstrap divisor (numerators use D = 2^10 for values up to 16;
real values stay below 1.1, so a larger D would cut noise).

## Bootstrap divisor headroom, AWS L40S, 2026-12-06

Each bootstrap input is divided by D = `bootstrap_divisor(bound * headroom)`
(`CeriumSoftmax(headroom=...)`, env `TSM_HEADROOM` for the runner). Before:
headroom 1 (D = 2^10 numerators, 2^13 denominators and polynomial). Same 10
cases, same compiled structure (`compare_results.py results results_h8`):

| Headroom | Max error vs design (10 cases) | Row sums off by | Row-max agrees with exact |
| --- | --- | --- | --- |
| 1 (before) | 0.0011-0.0036 | up to 0.0098 | 99.5-100% |
| **8 (now the default)** | **0.0002-0.0007** | up to 0.0020 | 99.8-100% |
| 64 | 0.0001-0.038 (long inputs worst) | up to 0.024 | 96.3-100% |

- Headroom 8 cuts the encrypted error 3-8x on every case at no cost (0.66 s
  per layer, unchanged). Error vs exact softmax is unchanged (~0.011-0.024):
  it is the design's own approximation.
- Headroom 64 breaks the long inputs (all 4 blocks and both halves of each
  `b35_2` carrying data): `b35_2` tolerates far less than the ~1000x margin
  seen for one oversized slot. Short inputs still improved.
- `b33` in the LayerNorm took headroom 64 without trouble, on a sparse input
  (132 data slots); see `cerium_nonlinear/README.md`.
