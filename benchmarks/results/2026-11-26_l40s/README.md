# Cerium BERT, 1 layer, AWS L40S (2026-11-26)

Machine: AWS `g6e.2xlarge` (1x NVIDIA L40S 46 GB, 8 vCPU, 61 GB RAM), driver
595.112.07, Cerium `6b48704` built for sm_89/sm_90 in its CUDA 13.3 container.
Cerium's BERT-base (RTE weights) with the layer count set to 1
(`BERT_NUM_BLOCKS=1`, an AWS-only patch; 12 layers run out of GPU memory).

- Wall time: 9.44 s per layer (2 samples, under the profiler; 9.41 s without).
- Peak GPU memory: 37.5 GB.
- Output vs Cerium's plaintext model (`model.py` layer 0): rel L2 1.1e-3 to 1.2e-3.

Profile: `nsys profile --cuda-graph-trace=node`, kernel summary
`bert1_cuda_gpu_kern_sum.csv`, grouped by Cerium function with
`benchmarks/cerium_bench/function_breakdown.py` (`bert1_function_breakdown.json`).
GPU kernel time sums to 10.27 s per layer, more than the 9.44 s wall time,
so some kernels overlap; shares below are of kernel time.

## Where a layer's GPU time goes

Bootstraps are attributed to the stage that calls them (call sites in
`bert_cerium.py`; the profile's 65 `b35_2` and 18 `b33` calls match them).

| Stage | Own kernels | Bootstraps | Total | Share |
| --- | --- | --- | --- | --- |
| Matrix multiplications (QK^T 2.15 s, QKV 0.71, FF1 0.61, FF2 0.61, softmax x V 0.40, output 0.16) | 4.64 s | — | 4.64 s | 45% |
| Softmax (3 calls) | 0.48 s | 48 `b35_2`-type, 2.38 s | 2.86 s | 28% |
| GELU (6 calls) | 0.74 s | 12 `b33`, 0.78 s | 1.52 s | 15% |
| LayerNorm (2) | 0.02 s | 8 `b35`, 0.40 s | 0.42 s | 4% |
| Other bootstraps (scores 6 `b35`, after attention 3 `b33`, after FFN 3 `b33`, end of layer 3 `b35`) | — | 0.84 s | 0.84 s | 8% |
| **Total** | | **4.39 s (83 calls)** | **10.27 s** | |

My half (softmax, GELU, LayerNorm) is about 47% of a layer; bootstraps alone 43%.

## Bootstrap prices on this GPU

| Program | Calls per layer | ms per call |
| --- | --- | --- |
| `bootstrap_32K_35lvl_t1_vec_1` (serves both `b35` and `b35_2`; `bootstrap.py:517`) | 65 | 49.6 |
| `bootstrap_32K_33lvl_t1` (`b33`) | 18 | 64.8 |
| Standalone `b33` benchmark (`bootstrap_32Kslots_33levels_1gpus`) | — | 49.3 (10-run average) |

`b33` costs 1.3x a `b35_2` call inside BERT. (The standalone `b33`
benchmark is a different compiled program and runs alone on the GPU.)
