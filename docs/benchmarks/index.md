# Benchmarks

**Partial nightly · 2026-11-11 (Asia/Shanghai) · 148/174 operators processed:** 138 passed, 10 failed, 26 not completed. The run reached its time limit. 1248 verified workloads from passing operators were refreshed. Failed and unfinished operators retain historical results, where available; those results do not establish a pass in this run. [Operator status](partial-nightly.md).

Baseline cache progress · Ascend 950DT · snapshot 2026-12-21T00:00:00+00:00

Latencies are measured results on Ascend 950DT with 32 AI Cores. Ratio is the fastest listed baseline time divided by TileOPs time. A ratio requires a matching baseline and a verified TileOPs time. Gray ratios use torch-eager as their fastest listed alternative.

Times are in milliseconds. Platform default clocks; 3 warmups, 15 samples and 1 GiB cache eviction. Only cache records with complete successful correctness and guard receipts are included. The most recent eligible measurement per baseline / case is shown.

[Download current benchmark results](current-results.json).

[Contribute an Ascend baseline / 提交性能对照](../adding-ascend-baseline.md).

[Download the measurement archive (includes historical names)](baseline-cache.json).

**Measurement update**

- 2026-11-07: publish 234 strictly accepted v0.1.0 torch measurements and 400 accepted native retests. Unchanged saved baselines retain their original protocol labels.
- The displayed inventory retains previously published workloads; it is not a claim of complete v0.1.0 coverage. Previous incompatible contracts are preserved in historical_rows for exact-contract CI matching.
- All new archive hashes, correctness and valid 32AIC/64AIV guard receipts verified. Fifteen-window raw replay is established by the campaign acceptance receipts.
- 2026-11-08: replace 14 torch-eager and 10 tilelang-ascend baselines with verified AICPU-free device measurements; workload contracts and existing TileOPs measurements retained.
- 2026-11-13: corrected and remeasured exactly 28 torch shared-expert baselines on physical Ascend950DT_9582 (32 AIC/64 AIV), official toolchain v1; complete device work including activation cast before down, original inputs/checkers, all outputs, 15 independently replayed raw windows per case, valid shared-lock receipts. Old measurements preserved in history. No other providers or the shared-none case changed.
- 2026-11-16: frozen2119 qualified device results imported; 2118 current definitions replaced and one changed CausalConv1dUpdate contract version retained separately. Actual protocols are preserved, including scoped experimental session measurements; this imports specific audited results, not a general timer rollout or final same-environment speedup claim.
- 34 cross-library alternatives are explicitly labelled requested-library (via actual-library); retired target-native IDs remain in history but are ineligible for comparison. No cross-environment fastest-route selection. Existing TileOPs measurements keep their original source/date/run.
- torch.compile: 1,052 independently verified contracts, 15 isolated device-time samples per case (mean in microseconds). Source host, variant, body and receipt identities accompany each row.
- 18 newly covered unified elementwise workloads use separately verified torch-eager device times (15 isolated samples per case).
- 2026-12-15: retired 12 defective MoEPermuteAlignFwdOp torch-eager baseline rows (only 2 PadV3 tasks / ~6 us recorded per window on device while routing ran on CPU). Original rows remain preserved in historical_rows; all 12 full-device torch.compile baselines for MoEPermuteAlignFwdOp remain active.
- 2026-12-21: Overlay H3-20261221-r1 baseline device results from the baseline-master handoff. Existing website TileOPs timings and provenance are retained unchanged. The H3 source is a composite catalog/cache release, not a single Git commit. Twelve retired torch-eager MoEPermuteAlign rows remain excluded.
- Labels containing (via ...) identify the actual complete API provider; they do not certify a native implementation of the requested library. Recorded protocols and source environments are retained in the download; these ratios are not a new paired same-environment closure.

**212 operators · 2375 / 2375 workloads with a baseline · 8825 baseline measurements.**

**Verified TileOPs results: 156 operators · 1382 workloads.**

Coverage is partial: a measured workload can still have other baselines pending. These are recorded results, not a claim that an operator is fully covered.

## Baseline coverage

| Baseline | Measurements |
| --- | ---: |
| DeepGEMM-Ascend | 58 |
| DeepSelect | 30 |
| TileKernels | 85 |
| atvc | 43 |
| catlass | 245 |
| flash-linear-attention-npu | 466 |
| flash-linear-attention-npu (via tilelang-ascend) | 2 |
| ops-fft | 2 |
| ops-math | 782 |
| ops-math (via flash-linear-attention-npu) | 1 |
| ops-math (via ops-nn) | 10 |
| ops-math (via ops-transformer) | 5 |
| ops-nn | 688 |
| ops-nn (via ops-math) | 1 |
| ops-tensor | 69 |
| ops-transformer | 573 |
| ops-transformer (via flash-linear-attention-npu) | 1 |
| ops-transformer (via ops-math) | 3 |
| sgl-kernel-npu | 867 |
| sgl-kernel-npu (via flash-linear-attention-npu) | 1 |
| tilelang | 163 |
| tilelang-ascend | 555 |
| tilelang-ascend (via ops-math) | 1 |
| tilelang-ascend (via torch-eager) | 1 |
| tilelang-ascend (via vllm-ascend) | 5 |
| torch-eager | 2363 |
| torch.compile | 1050 |
| vllm-ascend | 752 |
| vllm-ascend (via flash-linear-attention-npu) | 1 |
| vllm-ascend (via ops-math) | 2 |

## Data

| Page | Operators | Workloads | Baseline measurements |
| --- | ---: | ---: | ---: |
| [Elementwise](elementwise.md) | 66 | 545 | 2073 |
| [RoPE](rope.md) | 5 | 33 | 68 |
| [Reduction](reduction.md) | 19 | 178 | 701 |
| [Normalization](normalization.md) | 13 | 144 | 565 |
| [Conv & Pool](conv-pool.md) | 16 | 120 | 734 |
| [GEMM](gemm.md) | 8 | 235 | 854 |
| [Quantization & Dequantization](quantization.md) | 11 | 77 | 235 |
| [Attention](attention.md) | 23 | 296 | 948 |
| [MoE](moe.md) | 13 | 156 | 423 |
| [Sampling](sampling.md) | 6 | 48 | 107 |
| [Linear Attention](linear-attention.md) | 10 | 415 | 1923 |
| [SSM](ssm.md) | 10 | 54 | 107 |
| [Other](other.md) | 12 | 74 | 87 |
