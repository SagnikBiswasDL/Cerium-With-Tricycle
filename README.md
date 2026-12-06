# Cerium-With-Tricycle
Integrating CMU's Cerium runtime with Tricycle.

`tricycle/` is a plaintext port of Lawrence's two trees, split the way the inference work is split:

- `tricycle/matmul.py` — tricyclic encoding and the ciphertext-plaintext, plaintext-ciphertext, and ciphertext-ciphertext products from [tricyclic-matmul](https://bitbucket.org/tricyclepaper/tricyclic-matmul/src/main/) (commit `6f9fa57`), including the BSGS schedule, plus the HEaaN right/left-BSGS ciphertext-ciphertext schedules and output masks from [tricycle](https://bitbucket.org/tricyclepaper/tricycle/src/main/).
- `tricycle/nonlinear.py` — softmax, GELU, and LayerNorm from [tricycle](https://bitbucket.org/tricyclepaper/tricycle/src/main/) (commit `83c4294`), exact and as the Chebyshev / power-of-two polynomials the encrypted layers evaluate.
- `tricycle/encoder.py` — one encoder block that calls both.
- `tricycle/kernels.py` — every matrix product of a Tricycle encoder layer as a CKKS program over block grids, written once and run on three backends: NumPy slot vectors, exact scale/level bookkeeping with Cerium's primes, and the Cerium DSL (`tricycle/cerium_backend.py`).

`python3 -m tricycle.test_tricycle` and `python3 -m tricycle.test_kernels` check everything against NumPy; neither needs HEaaN, OpenFHE, or Cerium.

## Tricycle's matmuls on Cerium

The seven products of `evaluate_layer` in Tricycle's `transformer.cpp`:

| Name | Product | Kind |
| --- | --- | --- |
| `qkv` | `X (1,T,D) @ [Wq\|Wk\|Wv] (H,D,K)` | ciphertext-plaintext, batch broadcast |
| `reshape` | `pad (1,T+2,T) @ [K\|V] (H,T,K)`; the padded K's slots are K^T | plaintext-ciphertext |
| `qk` | `Q (H,T,K) @ K^T (H,K,T+2)`, mask `1/sqrt(d_k)` | ciphertext-ciphertext, right BSGS |
| `pv` | `softmax (H,T,T+2) @ V (H,T+2,K)`, mask 1 | ciphertext-ciphertext, left BSGS |
| `attn_out` | `(H,T,K) @ Wo (H,K,D)` summed over heads | ciphertext-plaintext, concatenated |
| `ff1` | `(1,T,D) @ W1 (1,D,F)` | ciphertext-plaintext |
| `ff2` | `(1,T,F) @ W2 (1,F,D)` summed over FF blocks | ciphertext-plaintext |

`cerium_examples/tricycle_matmul/` compiles them into one Cerium program; `tricycle.sh` runs Cerium's Docker image with this whole repository mounted:

```bash
# Build the DSL graph only (checks scales and levels), then compile to CUDA.
bash cerium_examples/tricycle_matmul/tricycle.sh emit
bash cerium_examples/tricycle_matmul/tricycle.sh compile
# On a machine with an NVIDIA GPU: encrypt, run, decrypt, compare every slot.
bash cerium_examples/tricycle_matmul/tricycle.sh run
```

`TRICYCLE_SHAPE` picks the layer shape and `TRICYCLE_MATMULS` a subset (for example `qk,pv`). Compiler settings that worked here:

| Shape | Per block | Compile settings |
| --- | --- | --- |
| `mini` (default) | 5 tokens, d_model 7, 3 heads × 4, d_ff 11; 2 row blocks, 2 FF blocks | defaults (8192 vregs, 256 BCUs) |
| `tiny` (BERT-Tiny) | 89 tokens, 131, 2 × 33, 131; 2 row blocks, 2 FF blocks | `CERIUM_VREGS=16384 CERIUM_BCUS=1024` |
| `base` (BERT-Base) | 33 tokens, 769, 13 × 34, 769; 4 row blocks, 2 FF blocks | `CERIUM_VREGS=16384 CERIUM_BCUS=128 MAKE_JOBS=3`, one split program at a time (`run_base_split.sh`) |

`MAKE_JOBS` caps parallel nvcc jobs; without it BERT-Base's CUDA build is killed for memory in an 8 GB Docker VM.

`program.py` sets `CERIUM_BLOCK_SIZE=32` (Cerium's horizontal-fusion block size) unless it is already set. That is what Cerium's own BERT-Base uses for its weight matmuls, and it matters a lot here: with the default 1024, the plaintext multiply-accumulate kernels run about 10× slower (see below).

Ciphertexts are encrypted at 2^84. Cerium's key-switching noise is about 2^52, so at 2^56 every rotation costs about 0.06 of error; the first GPU run at 2^56 was off by about 1e-2.

### Results on one NVIDIA H100 80 GB

Random inputs, one Cerium program per row, each decrypted output compared slot by slot with the NumPy execution of the same program. GPU time is `program.run()` (it returns after `cudaDeviceSynchronize`): the median of 10 runs after 3 warmup runs; the first, cold run is within 1 ms of it in every row. Key generation and encryption are excluded. Logs: [`familiarization/logs/pod/tricycle/v3_blocksize/`](familiarization/logs/pod/tricycle/v3_blocksize/).

| Shape | Products | Plaintexts | vregs | GPU time | Max abs error | Outputs |
| --- | --- | --- | --- | --- | --- | --- |
| mini | all 7 | 78 | 8192 | 10.8 ms (block size 1024) | 1.3e-6 | 24 / 24 match |
| BERT-Tiny | all 7 | 1,084 | 16384 | 210.6 ms (block size 1024) | 6.6e-6 | 24 / 24 match |
| BERT-Base | reshape, Q·Kᵀ, softmax·V, attention output | 813 | 8192 | 52.7 ms | 1.2e-5 | 32 / 32 match |
| BERT-Base | QKV | 3,630 | 16384 | 97.6 ms (repeat: 97.4) | 1.5e-5 | 12 / 12 match |
| BERT-Base | FF1 | 3,074 | 8192 | 31.7 ms | 1.6e-5 | 8 / 8 match |
| BERT-Base | FF2 | 3,074 | 8192 | 21.6 ms | 2.4e-5 | 4 / 4 match |

The BERT-Base rows use Tricycle's baby-step/giant-step weights from `transformer.cpp` and start the attention output, FF1 and FF2 at level 5 (`TRICYCLE_LEVELS=attn_out=5,ff1=5,ff2=5`), the level Cerium's BERT-Base feeds its own versions of those matmuls; QKV, the reshape and both ciphertext-ciphertext products start at level 12. They take 204 ms in total per layer, all with `CERIUM_BLOCK_SIZE=32` and 128 BCUs.

How it got there, BERT-Base total per layer:

| Version | Total | QKV | FF1 | FF2 | Attention group | Logs |
| --- | --- | --- | --- | --- | --- | --- |
| Equal BSGS weights, every product at level 12, block size 1024 | 2.81 s | 890.8 ms | 739.6 ms | 748.6 ms | 426.3 ms | `tricycle/` |
| Tricycle's BSGS weights, attn_out/FF at level 5, block size 1024 | 1.82 s | 867.7 ms | 311.4 ms | 311.3 ms | 326.6 ms | `tricycle/v2_levels/` |
| Same, block size 32 | 0.20 s | 97.6 ms | 31.7 ms | 21.6 ms | 52.7 ms | `tricycle/v3_blocksize/bs32/` |

Why block size matters: with block size 1024, Nsight Systems puts 923 of QKV's 951 ms of kernel time in Cerium's fused element-wise kernels (the ciphertext-plaintext multiply-accumulates), and only 28 ms in key switching (NTT, base conversion, ModDown). Those kernels each take about 29 ms and reach about 3% of the H100's memory bandwidth. With block size 32 the element-wise time drops to 90 ms. FF1 shows the same pattern (398 → 31 ms element-wise). The block size is a Cerium compiler setting, not a change to the Tricycle algorithm. The 1024 runs are in `v3_blocksize/bs1024_default/`.

All seven BERT-Base products in one program compiled with block size 1024 and 32768 vregs, but ran out of device memory when the inputs were copied: the register file took about 66 GB and the weight diagonals about 32 GB. With block size 32 the split programs need 8192–16384 vregs; one program with all seven has not been tried again.

`TRICYCLE_FUSED` (for example `qkv,ff1,ff2` or `all`) emits the plaintext products with Cerium's `BsgsMultiplyAccumulate` over the row blocks instead, so each weight diagonal multiplies all row blocks in one operation. It matches NumPy on every shape (`python3 -m tricycle.test_kernels`) and on the GPU for `mini`, but at BERT-Base it has not compiled yet: "Called Evict Reg" at 16384 vregs and "Insufficient Base Conversion Units" at 128 BCUs. With block size 32 it is no longer needed to beat Cerium, so it has not been pursued further.

### Baseline: Cerium's own BERT-Base

Cerium's `benchmarks/bert_base` (encrypted BERT-Base fine-tuned on RTE: all 12 layers with its own packing, polynomial softmax/GELU/LayerNorm and bootstrapping, plus the classifier) on the same H100, one GPU, run with `familiarization/pod/run_bert_baseline.sh`:

| Samples | Time per sample | Accuracy | Compile (CUDA build) |
| --- | --- | --- | --- |
| 5 (the shipped `inputs/`) | 37.94 s (37.92–37.97) | 4 / 5 | 504 s |

That is about 3.2 s per layer for everything. `familiarization/pod/profile_bert.sh` splits one sample's GPU time by Cerium function with Nsight Systems (Cerium names every kernel `Cerium::<function>::...`): bootstrapping is 51%, and the matrix multiplications compare with the Tricycle ones like this, per layer:

| Product | Cerium BERT-Base | Tricycle on Cerium, wall time | Tricycle on Cerium, kernel time | Tricycle vs Cerium (kernel time) |
| --- | --- | --- | --- | --- |
| Q·Kᵀ + softmax·V + attention output | 637 ms | 52.7 ms | 77.3 ms (also includes the K/V reshape) | 8.2× faster |
| QKV | 229 ms | 97.6 ms | 105.9 ms | 2.2× faster |
| FF1 | 128 ms | 31.7 ms | 37.3 ms | 3.4× faster |
| FF2 | 131 ms | 21.6 ms | 24.9 ms | 5.3× faster |
| All matrix multiplications | 1,125 ms | 203.6 ms | 245.4 ms | 4.6× faster |

Cerium's numbers are kernel time summed over the 12 layers and divided by 12 (`familiarization/logs/pod/bert_baseline/`). The Tricycle kernel time is measured the same way (Nsight Systems, `--cuda-graph-trace=node`, per launch); it is higher than wall time because profiling each kernel inside the CUDA graph adds overhead. Comparing kernel time with kernel time is the fair comparison.

Caveats:

- Different packing, so not identical work: Cerium's weight matmuls use 256-periodic compressed plaintexts, which Tricycle's encoding cannot use (its slot vectors are built from pairwise-coprime dimensions and never repeat with a power-of-two period). Cerium's numbers also include the bias additions.
- About 128 tokens on both sides (Tricycle: 4 blocks of 33 = 132).
- Levels match for the attention output and FF products (5). Cerium's QKV starts at level 13, ours at 12.
- Both now use block size 32 for these products. Cerium's other settings for them are 8192 vregs and 128 BCUs; ours are the same except 16384 vregs for QKV.
- These are matrix multiplications only. Bootstrapping is 51% of Cerium's BERT time, and the Tricycle layer does not yet include nonlinear operations or bootstrapping.

### Toward a full layer: how many bootstraps Tricycle needs

Read from the source of `refs/tricycle-sst2-checkpoint` (128-token configuration from its README; not run, since it needs the HEaaN SDK). Every bootstrap is a full-slot HEaaN `Bootstrapper::bootstrap`, mostly complex-packed (two real ciphertexts per bootstrap), and the code's own counter (`GetBootstrapInvocationCount`, incremented before each call) would report the same numbers:

| Layers | Softmax normalization | Wide GELU features | Bootstraps per layer |
| --- | --- | --- | --- |
| 1, 2, 12 | direct reciprocal | no | 16 |
| 3 | reciprocal, then two inverse square roots | no | 20 |
| 4–9 | two inverse square roots | no | 18 |
| 10 | direct reciprocal | yes | 22 |
| 11 | two inverse square roots | yes | 24 |

That is 222 for the 12 layers, 18.5 per layer on average. Per layer: 4 for the softmax exponential (16 score ciphertexts, 4 per bootstrap), 2 to 6 for softmax normalization, 2 after softmax·V, 1 + 2 for each of the two LayerNorms (variance, then output), and 2 after FF2, or 8 after GELU instead in layers 10 and 11.

### Bootstrapping and the nonlinear layers on Cerium (H100), measured separately

Cerium's 32K-slot bootstrap (`benchmarks/bootstrap_32K`, run by `benchmarks/cerium_bench/run_bootstrap.sh`) returns at most 19 limbs: `bootstrap_values.py` caps the mod-raise at 52 limbs (19 + 33), and the stock benchmark uses 18. At 19 (`CERIUM_BOOT_REFRESH=19`) one bootstrap takes 21.3 ms wall (median of 30) and 22.3 ms of kernel time (Nsight), and adds at most 3.3e-6 of error (`benchmarks/results/2026-11-23_h100_nonlinear/bootstrap_h100_r19`). At 18 it is 19.9 ms wall and 20.8 ms kernel time.

Tricycle's GELU, LayerNorm and direct-reciprocal softmax (`tricycle/nonlinear_kernels.py`, BERT-Base shapes, layer-1 constants) are CKKS programs emitted through the same evaluator for NumPy and Cerium (`cerium_examples/tricycle_nonlinear`). They keep Tricycle's algorithms and degree-119 Chebyshev series and use 2 primes per level (2^55 scale), as Cerium's BERT does:

| Kernel | Levels (limbs) | Wall time | Kernel time | Error vs NumPy program | Error vs exact function |
| --- | --- | --- | --- | --- | --- |
| GELU, 16 FF1 blocks | 19 → 6 | 111.4 ms | 144.2 ms | 1.7e-8 | 5.6e-5 |
| LayerNorm, 4 blocks, incl. its variance bootstrap's input and output sides | 13 → 6; 19 → 3 | 39.4 ms | 69.9 ms | 3.7e-9 | 3.7e-9 |
| Softmax (direct reciprocal), 4 × 4 score blocks | 21 → 9; 19 → 7; 19 → 3 | 68.5 ms | 114.8 ms | 1.9e-8 | 1.2e-2 |

Wall time is the median of 10 warm runs. "Error vs NumPy program" is the CKKS error. The softmax's 1.2e-2 against exact softmax is Tricycle's own (1 + x/256)^256 exponential. Each multi-stage kernel takes its post-bootstrap inputs as fresh ciphertexts at 19 limbs, so the bootstraps themselves are not in these times.

Two Cerium constraints shaped the programs:

- A rotation adds about 2^52 of absolute key-switching noise: 0.1 at a 2^55 scale, 8e-10 at 2^83 (`probe` kernel). Every value that gets rotated is therefore kept one prime higher (~2^83): the multiply that produces it rescales one prime instead of two, and the multiply that consumes it rescales three, so no level is spent. With all rotations at 2^55, LayerNorm's error was 0.08 and the softmax's row sums were off by 0.09.
- 19 limbs are 9 levels at 2 primes per level, where Tricycle plans for HEaaN's 12. GELU's input map onto [-1, 1] is folded into FF1's weights and bias, as Tricycle itself does. Two exact changes make the rest fit: a series' last multiplies rescale one prime, so its output lands one prime higher, at the rotation scale; and LayerNorm's per-row masks are multiplied into the inverse square root's leaf coefficients instead of costing a level (Tricycle's decoalescing spends a level on them).

Adding up one layer with the direct softmax (layers 1, 2 and 12, 16 bootstraps), in kernel time per layer:

| Part | Cerium BERT-Base | Tricycle on Cerium |
| --- | --- | --- |
| Matrix multiplications | 1,125 ms | 245 ms |
| Bootstrapping | 1,747 ms | 357 ms (16 × 22.3 ms) |
| GELU | 276 ms | 144 ms |
| Softmax | 234 ms | 115 ms |
| LayerNorm (two) | 15 ms | 140 ms |
| Total | 3,403 ms | about 1,000 ms |

This is a sum of separately measured programs, not a run of a fused layer:

- One level gap remains. The softmax probabilities land at 3 limbs at 2^56, but softmax·V rotates both operands and was measured with inputs at 2^84. Closing it needs one more bootstrap round on the probabilities or normalizing after softmax·V; neither is in the total.
- The matmuls were timed at input level 5 (12 for QKV). In a fused layer, the attention-output and FF2 products must deliver LayerNorm's input at 13 limbs, which costs more than at level 5.
- Layers 3–9 and 11 normalize the softmax with inverse square roots (18–24 bootstraps per layer). That variant is not implemented yet.
- GELU uses layer 1's range. Layers 10 and 11 split wide features into 8 more bootstraps, which is not modelled.
- HEaaN multiplies by i for free (`multImagUnit`), and Tricycle uses that to pack and unpack complex ciphertexts around bootstraps and FF1/GELU. Cerium has no such operation: each one costs a level unless the i is folded into a neighbouring plaintext multiply. These packing steps are not in the kernels above.
- Cerium's LayerNorm costs 15 ms. Ours is mostly the four masked degree-119 inverse square roots plus 182 rotations per LayerNorm.

### LayerNorm and softmax with the bootstraps inside the program

With `fused=1` the kernels bootstrap inside the same Cerium program, using Cerium BERT's own real-valued 33-level bootstrap (`bootstrap_32K_33lvl_t1` from `benchmarks/bert_base`, called as a Cerium function, output at 19 limbs) instead of taking the post-bootstrap values as fresh inputs. Before each bootstrap the value is scaled down by 2^`headroom` and multiplied back afterwards; Cerium's BERT does the same, with up to 2^14.

| Kernel (fused) | Bootstraps | Headroom | Wall time | Kernel time | Error vs NumPy program | Error vs exact function |
| --- | --- | --- | --- | --- | --- | --- |
| LayerNorm, 4 blocks | 1 | 2^5 | 63.6 ms | 96 ms | 1.3e-5 | 1.3e-5 |
| LayerNorm | 1 | 2^9 | 63.7 ms | | 3.3e-4 | 3.3e-4 |
| Softmax, 4 × 4 score blocks | 20 | 2^5 | 543.2 ms | 627 ms | 3.2e-2 | 2.6e-2 |
| Softmax | 20 | 2^7 | 542.6 ms | | 2.0e-3 | 1.1e-2 |
| Softmax | 20 | 2^9 | 543.0 ms | 628 ms | 1.6e-4 | 1.2e-2 |
| Softmax | 20 | 2^10 | 542.5 ms | | 1.5e-4 | 1.2e-2 |
| Softmax | 20 | 2^12 | 542.4 ms | | 5.5e-4 | 1.2e-2 |

Wall time is the median of 10 warm runs on the H100; LayerNorm outputs reach about 6 in magnitude, softmax probabilities about 0.95. With too little headroom the bootstrap's input leaves its valid range (2^3 gave 0.32 for the softmax); with too much, its fixed noise becomes relatively larger. The best headroom depends on the input's range: 2^5 for LayerNorm's variance (mapped onto [-1, 1]) and 2^9–2^10 for the softmax. At 2^9 the fused softmax is as close to exact softmax as Tricycle's (1 + x/256)^256 exponential allows (1.2e-2, the same as staged). Bootstrapping after 5 of the 8 squarings instead of Tricycle's 3 changed nothing (3.1e-2 at 2^5), so the error was not amplification by the squarings that follow.

The fused times agree with the staged ones: LayerNorm 39.4 ms + one 21.3 ms bootstrap ≈ 61 ms; softmax 68.5 ms + 20 × 21.3 ms ≈ 495 ms, against 543 ms fused. The fused softmax bootstraps each of its 20 ciphertexts on its own. Tricycle packs them (4 score ciphertexts per complex bootstrap, so 4 + 2 bootstraps), which needs the multiply-by-i packing that Cerium lacks (see above); packing two real ciphertexts per bootstrap is the next step and would halve the softmax's bootstrap time.

Still not done: GELU's bootstrap before FF2, the matmuls, and the two residual LayerNorm inputs in one program; the level gap between softmax and softmax·V; and the inverse-square-root softmax of layers 3–9 and 11.

To reproduce on the pod: `bash cerium_examples/tricycle_nonlinear/stage2.sh "lnf|layernorm:fused=1|2|13" "smf|softmax:fused=1,headroom=9|2|21"`, and for the staged kernels `bash cerium_examples/tricycle_nonlinear/stage2.sh "gelu|gelu:vector=4|2|19" "ln|layernorm|2|13" "sm|softmax|2|21"` (logs in `/workspace/cerium_work/logs/nonlinear`; the ones above are in `benchmarks/results/2026-11-23_h100_nonlinear`), and `CERIUM_BOOT_REFRESH=19 bash benchmarks/cerium_bench/run_bootstrap.sh <dir>` for the bootstrap.

On a Runpod Pod (Ubuntu 24.04, x86_64), `cerium_examples/tricycle_matmul/bootstrap_pod.sh` builds Cerium at `6b48704` with `familiarization/pod/setup_pod.sh` and runs `run_pod.sh` for each shape; `run_base_split.sh` does BERT-Base.

### One full BERT-Base encoder layer, encrypted end to end (H100)

> Measured with the original layer-1 non-linear kernels (`tricycle/nonlinear_kernels.py`).
> The pipeline now uses the calibrated per-layer ones (next section); the export,
> commands and defaults below changed with it.

`tricycle/bert_layer.py` is layer 1 of the SST-2 BERT-Base checkpoint
(`refs/bert-base-sst2`, real weights, Tricycle's 128-token benchmark text padded
to 132 positions) as 8 CKKS stages: Q, K (+ reshape), V (+ reshape), softmax,
softmax @ V + attention output + LayerNorm 1, FF1 + GELU (two halves), FF2 +
LayerNorm 2. All plaintext weights do not fit in one 80 GB program, so each
stage is its own Cerium program (`cerium_examples/tricycle_layer`); the runner
encrypts the input once and hands each stage's ciphertext outputs to the next
without decrypting. The products use real (not complex-packed) blocks, so they
do the full work of the layer; the earlier matmul comparison above used
Tricycle's complex-packed shapes with real arithmetic, i.e. about half the work
for QKV, attention and FF. 46 bootstraps per layer (Cerium BERT's b33 function).

```
python -m tricycle.export_bert_layer refs/bert-base-sst2 TEXT data/bert_base_sst2_layer1.npz 1
python -m tricycle.bert_layer data/bert_base_sst2_layer1.npz data/bert_layer_meta.json  # NumPy run
bash cerium_examples/tricycle_layer/run_pod.sh compile q k v softmax pv ff1a ff1b ff2
bash cerium_examples/tricycle_layer/run_pod.sh run
```

Measured on one H100 80 GB (driver 595.112.07), warm median of 10 runs per
stage after 2 warmups; key and plaintext generation (86-207 s per stage) is
offline and not included. Log: `benchmarks/results/bert_layer/run_all.log`.

| Stage | ms | max error vs NumPy program |
| --- | --- | --- |
| Q | 60.0 | 2.9e-6 |
| K + reshape | 71.7 | 2.9e-5 |
| V + reshape | 39.3 | 1.2e-5 |
| softmax (24 bootstraps) | 664.5 | 1.1e-2 (values up to 7.7) |
| softmax @ V, attention output, LayerNorm 1 (13 bootstraps) | 411.7 | 4.5e-2 (values up to 6.1) |
| FF1 + GELU, columns 0-1 | 162.6 | 1.0e-1 |
| FF1 + GELU, columns 2-3 | 162.7 | 1.1e-1 |
| FF2, LayerNorm 2 (9 bootstraps) | 335.1 | 8.2e-2 (values up to 0.96) |
| **layer** | **1907.5** | |

For comparison, Cerium's own BERT-Base layer measured 3.2-3.4 s on the same
GPU type (above). Accuracy is not yet at the level of the timing: the NumPy
execution of the same program (no CKKS noise) matches PyTorch to 1.0e-2 max /
1.3e-3 mean, but the encrypted output differs from PyTorch by 0.82 max / 0.098
mean (|y| up to 9.6). The error is not yet attributed. A NumPy check
suggested the softmax exponentials (their bootstrap precedes the last
squarings of `(1 + x/256)^256`), but a run that bootstrapped the scores and
moved that bootstrap after 5 of the 8 squarings (62 bootstraps, 2288 ms,
`benchmarks/results/bert_layer/run_scores_bootstrapped.log`) left the error of
the softmax @ V / LayerNorm 1 stage unchanged (4.6e-2) and the layer output at
0.62 max / 0.097 mean, so the main source is inside that stage (its PV,
LayerNorm-variance and output bootstraps are the candidates). Measuring each
bootstrap site's error on the GPU is the next step.

### SST-2 with the calibrated non-linear layers: 12 layers and the classifier

The layer pipeline's non-linear functions are now the calibrated per-layer ones
(`tricycle/sst2.py`, configured by `tricycle/sst2_config.json` from
`calibration/export_sst2_config.py`; plaintext calibration: 99.8% of held-out
SST-2 labels with every non-linear function at degree 59). Per layer:

- **Softmax** (Lawrence's): max estimate `mean + K (a + b var)` per head,
  `(1 + (x - est)/256)^64`, then two normalizations by `1/sqrt` of row sums
  (`normalize_square`; layer 3 uses `reciprocal_two_roots`), output the
  probabilities themselves (≤ 1), so softmax @ V needs no reciprocal afterwards.
- **LayerNorm**: per-layer variance interval, degree 59, one Newton step on
  layers 10 and 11 (output LayerNorm).
- **GELU**: two feature groups per layer (common and outlier features), each
  on its own interval, sharing one Chebyshev basis.
- **Pooler tanh** and the classifier (`tricycle/sst2_e2e.py`, `Head`).
- **PAD tokens**: sentences are padded to 132 positions; PAD rows are zeroed
  (masked q/k/v biases, LayerNorm row masks), PAD keys and queries get no
  softmax weight, and only real rows ever reach a polynomial.

Bootstraps per layer: 48 (49 on layers 10 and 11, 58 on layer 3), vs 46 for
the layer-1-only kernels this replaces. Softmax 30: 16 for the exponentials, 8
for the normalized numerators and 6 for row sums and their inverse, packed two
blocks per bootstrap where the blocks fit in half the slots; softmax @ V 4
(packed); LayerNorms 1 + 1 (+1 Newton); hidden-state refreshes 12.

NumPy execution of the same programs (no CKKS noise), sentence 0 of the
SST-2 validation set (12 real tokens), each layer on PyTorch's input:

| Layer | Output vs PyTorch, max (mean) | Probabilities vs exact softmax | Bootstraps |
| --- | --- | --- | --- |
| 1 | 8.3e-3 (7.5e-5) | 5.6e-3 | 48 |
| 3 | 8.3e-2 (3.7e-4) | 2.4e-2 | 58 |
| 10 | 2.1e-1 (1.5e-3), \|y\| up to 58 | 8.0e-3 | 49 |

The softmax matches the plaintext algorithm to 1e-14; the error against exact
softmax is Lawrence's `(1 + x/256)^256` and degree-59 polynomials.

End to end in NumPy (`python -m tricycle.sst2_e2e DIR`): 12 chained layers,
each on the previous layer's output, then pooler, tanh and classifier; 588
bootstraps per sentence. SST-2 validation sentences 0-2:

| Sentence | Layer 12 vs PyTorch, max (mean) | Logits (PyTorch) | Prediction |
| --- | --- | --- | --- |
| 0 (label 1) | 0.12 (0.021) | -4.33, 4.06 (-4.32, 4.04) | 1, as PyTorch |
| 1 (label 0) | 0.21 (0.032) | 2.34, -1.94 (2.31, -1.92) | 0, as PyTorch |
| 2 (label 1) | 0.20 (0.028) | -3.86, 3.79 (-3.92, 3.84) | 1, as PyTorch |

This is the approximation error alone; the GPU adds CKKS and bootstrap noise.

#### Tests to run on the GPU

Data (any Python with `torch transformers datasets`; `data/` is not in git):

```
python -m tricycle.export_sst2 --sentence 0 data/sst2_s0      # also 1, 2, ...
python -m tricycle.export_sst2 --concat 0 data/sst2_cat0      # 132 tokens, no PAD (tests)
PYTHONPATH=Cerium python -m pytest tricycle tests             # 97 pass
python -m tricycle.sst2_e2e data/sst2_s0                      # NumPy, 12 layers + head
```

On the pod (`cerium_examples/tricycle_layer/run_pod.sh`; delete an old
`data/bert_layer_meta.json`, the stage boundaries changed):

1. **One layer, encrypted** (layer 1, sentence 0): `bash run_pod.sh compile q k v softmax pv ff1a ff1b ff2`, then `bash run_pod.sh run`. Expect the encrypted layer output within ~1e-2 of PyTorch (NumPy: 8.3e-3); the old kernels gave 0.82.
2. **The two other program variants**: `TRICYCLE_LAYER_WEIGHTS=$PWD/data/sst2_s0/layer3.npz bash run_pod.sh compile softmax_reciprocal_two_roots`, then `... run` with the same variable; likewise `layer10.npz` and `ff2_newton`.
3. **End to end**: `bash run_pod.sh compile-e2e` (11 programs: 8 stages, 2 variants, head), then `bash run_pod.sh e2e $PWD/data/sst2_s0,$PWD/data/sst2_s1`. It prints every stage's time and error against NumPy, every layer's error against PyTorch, the logits and the prediction. Key and plaintext generation (minutes per stage, 97 programs per sentence) is reported as setup and is most of the wall time.
4. If an encrypted stage's error is far above NumPy's: the bootstrap headrooms are `HEADROOM` in `tricycle/bert_layer.py` and the `*_headroom` arguments of `sst2.Softmax` and `sst2.LayerNorm` (input scaled by 2^-headroom; error grows with it, too little overflows).
