# M4 实测结果 / Measured results

**结论：本次不启用任何候选。** 已实际编译并运行 Metal 算子、验证数值和梯度，
并完成模型端到端测试；自写归一化与 compact greedy 路径没有带来速度提升。
原生 fused AdamW 只达到 1.0395 倍速度，且未通过严格多步训练参数/梯度范数门槛。
因此保留原生训练和推理默认行为，没有修改正在运行的模型源代码或现有环境依赖。

**Decision: reject all candidates for integration in this experiment.** The Metal
kernels compile and run on this M4, but no candidate satisfies both the performance
and numerical gates. This is an implementation and measurement result, not an
unverified proposal or an adopted acceleration.

## Environment and isolation

2026-12-06, Apple M4 / 32 GiB / macOS 15.7.3, Python 3.12.13,
PyTorch 2.15.0, transformers 5.24.1. Real model input `[B,3,48,320]`,
classifier `[B,40,3635]`, 19,258,411 parameters. SIMD-group Metal kernels use
`torch.mps.compile_shader`; they do not require M5 cooperative tensors or a
TileLang installation.

The protected trainer completed normally at epoch 5, exited with code 0, and its
PID disappeared before any diagnostic MPS work. Numeric tests and the benchmark
held the diagnostic advisory lock. Root paused Parquet/gzip/full-restore heavy CPU
work during timing. HF upload PID 28083 could remain active with light CPU/network
load. This was not an absolute-idle-machine claim. Neither CPU fallback nor fast
math environment flags were enabled.

Raw samples, cold/warm measurements, transfer costs, source hashes, environment
and gates are in `reports/new3291-20261206/macos-acceleration/mps-experiment.json`.
The existing training/inference sources and their dependency environment were
not replaced. No TEST images or truth labels were used for kernel selection.

## Actual GPU verification

`test-mps.log`: **25 tests passed, zero skipped, zero failed**. This includes:

* Real-shape FP32 forward and first derivatives against native/CPU references.
* FP16 native fallback; noncontiguous inputs and contiguous views with storage offsets.
* Large-magnitude logits, NaN/infinity semantics and queued autograd buffer lifetime.
* Near-ties where distinct logits round into equal softmax probabilities, including
  blank/repeat CTC behavior. Ambiguous rows use native softmax→max. The flag check's
  host synchronization and selected-row fallback are included in timing.
* Native MPS fused AdamW parameters/moments/step state over 12 scheduled-LR steps.
* Full harness isolation: restore initial weights, modes, existing gradients and
  CPU/MPS RNG; a nonzero-dropout toy model confirms fair arm initialization.

A passing isolated derivative or optimizer test does not establish a matching
multi-step OCR training trajectory. The full-model gate below remains required.

## End-to-end inference

Median milliseconds, nine measured rounds; preprocessing, forward, CPU transfer
and greedy decode included. Variant order rotates/interleaves. Every measured
round checks every timestep's index/probability plus decoded strings/confidence.

| Batch | Original dense | Native compact | Metal compact | Metal decision |
|---:|---:|---:|---:|---|
| 1 | 11.258 | 11.453 | 11.626 | Reject: slower |
| 8 | 75.670 | 76.178 | 76.977 | Reject: slower |

Replacing only the existing dense head's softmax also did not help:
12.198→12.178 ms at batch 1, 76.273→76.593 ms at batch 8. These differences are
below the 5% screening margin. No full-distribution consumer was converted to
compact output; beam search, probability export and calibration remain out of scope.

Compact logical CPU payload is 1211.7 times smaller (`float32` score plus `int64`
index per timestep), but this did not improve complete inference on unified
memory. The ambiguity check adds synchronization, and dense output copies were
already small relative to model forward. Payload ratios are not speedup ratios.

The actual MPS real-image gate passed on **75 TRAIN/VAL images × five masks = 375
cases**, with a matching selection audit and zero TEST images. All/black/red/blue/
yellow modes preserved timestep indices, raw/uppercase strings and needs-review
status. Maximum winning-probability error: **3.5763e-7**; maximum confidence error:
**1.4901e-7**. No ambiguity fallback was needed in these 15,000 real timesteps.
This proves output equivalence for the sampled inputs, not OCR truth accuracy.

## Synthetic training-step screen

Batch 8, nine measured unsegmented steps per arm after cold and warm diagnostic
steps, same initial weights/RNG and fresh AdamW. Each step includes host indices,
cosine LR, host array gather and transfer, target/alignment checks, fresh target
and length tensors, raw-logit CTC with `zero_infinity=False`, finite-loss check,
backward, clipping with `error_if_nonfinite=True`, optimizer and both scalar copies.
Synthetic target lengths alternate 4/6. Epoch data preparation, actual dataset
cache behavior, validation and checkpoint I/O are excluded: these are not production
epoch throughput measurements.

| Arm | Median ms | Parameter / gradient-norm gate | Decision |
|---|---:|---|---|
| Original | 270.570 | Reference | Keep |
| Metal log_softmax | 272.220 | Failed / failed | Reject |
| Omit unused head softmax + native log_softmax | 270.938 | Passed / passed | Reject: no speedup |
| Omit unused head softmax + Metal log_softmax | 270.884 | Failed / failed | Reject |
| Native fused AdamW | 260.278 | Failed / failed | Reject |
| Omit unused head softmax + fused AdamW | 260.274 | Failed / failed | Reject |

Loss comparisons passed, but that alone was insufficient. Metal normalization
arms exceeded parameter tolerances in 57 tensors (maximum absolute difference
3.0138e-5); fused optimizer arms did so in 50 tensors (3.5692e-5). The declared
parameter tolerance stayed `rtol=2e-4, atol=2e-6`; gradient-norm/loss tolerances were
not widened after seeing these results. Omitting only the unused probability
head preserved parameters exactly but offered no throughput gain.

Fused AdamW reduced optimizer segment time (about 22→10 ms), but overall latency
fell only about 3.8%, and the multi-step numerical gate failed. No candidate met
the first screen's numerical + sample + 5% requirements. Consequently the bounded
reverse-order confirmation was **not triggered**, and there is no integration
recommendation. No repeated tuning or looser threshold was used to manufacture a win.

## What the profile actually shows

One warmed diagnostic step measured approximately 168 ms backward, 74 ms forward,
22 ms optimizer, 7.6 ms clipping/nonfinite checks, 1.1 ms CTC and 0.34 ms log_softmax.
These segments synchronize boundaries and change scheduling; they are diagnostic
samples, not additive throughput attribution. They show why replacing a small
normalization operation could not materially accelerate this model. A bounded follow-up therefore tested native NCHW versus channels_last and
inference batches 1/8/16/32. It also rejected channels_last and retained native
batch 8; see [NATIVE_LAYOUT_RESULTS.md](NATIVE_LAYOUT_RESULTS.md). This closes the
acceleration exploration. A normalization microbenchmark claim would be misleading.

Actual `[8,40,3635]` log_softmax microbenchmark: native 0.705 ms, custom 0.776 ms;
softmax: native 0.317 ms, custom 0.334 ms. Synchronized host transfer medians were
about 0.41 ms in each direction for the dense batch-8 tensor. These measurements
include dispatch/synchronization and are separate from complete model timings.

Process-cold custom library compilation+sync measured 0.871 ms and its first
kernel dispatch+sync 0.962 ms. Native first log_softmax dispatch was 55.803 ms;
its warmed median was about 0.3 ms at batch 1. OS Metal caches could already be
warm from numeric tests, and MPS context/input initialization occurred earlier.
These first-call figures must not be reported as steady-state speedups.

Official references, interfaces, reproduction commands and compatibility limits
are in [README.md](README.md). The optional code remains available for inspection
and future experiments; current project defaults retain native MPS behavior.
