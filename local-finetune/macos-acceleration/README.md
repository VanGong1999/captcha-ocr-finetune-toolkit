# macOS OCR kernel experiment / macOS OCR 算子实验

Status (2026-12-06): actual MPS shader compilation and all 25 numeric/gradient
and isolation tests passed (zero skips). Real TRAIN/VAL parity passed across 375
masked cases. The formal end-to-end screen rejected every acceleration candidate:
no custom kernel improved inference; fused AdamW missed both the 5% performance
margin and strict multi-step numerical gate. Native project defaults remain in
place. A final convolution-oriented native layout/batch probe also rejected
channels_last at batches 1/8/16/32; native batch 8 had the highest measured
throughput in that fixed sweep. See [RESULTS.md](RESULTS.md) and
[NATIVE_LAYOUT_RESULTS.md](NATIVE_LAYOUT_RESULTS.md) for measured timings and limits.

本目录把 TileLang 的分块、线程组归约与融合思路用于本机 M4 的 Metal。
当前通过已安装 PyTorch 2.15.0 的 `torch.mps.compile_shader` 接入，不替换
现有环境依赖。M4/macOS 15.7.3 不使用 M5/Metal 4 cooperative tensor 路径。
GPU 测量必须等现有训练进程退出并有明确 exit record，超时不等于退出。

## Actual project shapes and scope

CPU shape hooks on the existing local model, using a zero image and no dataset,
found 19,258,411 parameters, input `[B,3,48,320]`, classifier logits
`[B,40,3635]`, and five LayerNorm inputs `[B,40,120]` that are noncontiguous.
Consequently the first experiment targets the real 3635-class CTC normalization
and greedy decode instead of adding contiguous copies around LayerNorm.
These shape facts do not establish which GPU operation is the bottleneck.

* `row_norm.metal`: FP32 stable last-axis softmax/log_softmax, first-order
  backward, and fused greedy softmax+argmax+winning probability. One row per
  256-thread group; SIMD reductions and threadgroup memory; no atomics, no M5
  tensor instructions, no CUDA-specific assumptions about tensor cores.
* `metal_row_norm.py`: optional APIs `row_log_softmax(x)` and `row_softmax(x)`.
  CPU, float16/float64, empty and noncontiguous tensors use the native PyTorch
  operation, preserving autograd. The custom path is contiguous FP32 MPS only.
  It supports first derivatives; higher-order differentiation requires native
  PyTorch. Shader errors are visible; they never silently select a different
  implementation. No model is patched merely by importing this module.
* `compact_ctc.py`: inference-only `compact_softmax(logits)` returns the winning
  probabilities and int64 indices. `decode_compact` preserves blank/repeat
  collapse, raw characters, ASCII uppercase conversion and mean confidence.
  It rejects `requires_grad=True`. Native softmax can round distinct logits
  into equal probabilities, so the raw-logit argmax alone is insufficient. Rows
  with a distinct logit within 1e-4 of the maximum, or nonfinite normalization,
  use native softmax→max to preserve first-index ties. This conservative guard
  adds a scalar host synchronization to every custom call; benchmarks include
  that check and all selected-row fallback costs and report fallback counts.
  It is for **greedy CTC only**. Beam search,
  probability export, multi-view combination and calibration consumers must
  retain the full distribution unless separately proven equivalent.
* `experiment.py`: CPU shape inspection; cold custom compilation and dispatch;
  warm synchronized microbenchmarks with input/output-copy costs; original vs
  custom dense head; original vs native-compact vs Metal-compact greedy inference;
  and six full training-step arms with CTC, backward, clipping and AdamW.
* `accelerator_guard.py` / `run_after_training.py`: fail closed while the protected
  trainer is alive, require a terminal record, reject another active MPS trainer,
  and serialize these diagnostic tools with an advisory lock. Other software
  must honor this lock too; it cannot reserve the GPU against unrelated apps.

The existing Hugging Face head always computes softmax, even when the trainer
uses a hook to capture raw logits and applies log_softmax for CTC. The isolated
training harness measures eliminating that unused probability output separately
from replacing log_softmax. Two additional arms measure native fused AdamW,
independently and combined with eliminating the unused probability head. Local
PyTorch supports MPS in its fused-optimizer device list, while MPS is absent from
its automatic foreach-optimizer selection list; this makes explicit fused AdamW
a relevant candidate, still requiring actual MPS and full-step validation. All arms restore the same model state, fresh AdamW,
CPU and MPS RNG states, keep BatchNorm statistics frozen, use `zero_infinity=False`,
retain finite-loss checks and `error_if_nonfinite=True` clipping, and retain scalar
CPU copies. Each timed step also includes synthetic-pool indices, the same cosine
learning-rate formula, host gathering, Python target/alignment checks, and fresh
target/length tensor construction and target transfer. This is a synthetic cached
pool: it does not measure real dataset cache locality, epoch validation or
checkpoint I/O, and is not production epoch throughput. It records actual dropout modules and their probabilities. It never
publishes its synthetic optimizer updates as model checkpoints.

## Commands

Run from `local-finetune` with the existing environment (no dependency changes):

```sh
.venv-mps-full-data/bin/python -m unittest discover -s macos-acceleration/tests -v
.venv-mps-full-data/bin/python macos-acceleration/experiment.py --device cpu --mode shapes --output reports/new3291-20261206/macos-acceleration/cpu-shapes-reproduced.json
```

After the protected trainer exits successfully, run numeric tests before timing:

```sh
.venv-mps-full-data/bin/python macos-acceleration/run_after_training.py --repeats 9 --batch 8 --image-list reports/new3291-20261206/macos-acceleration/train-val-images.LOCAL.txt
```

`--wait` optionally polls every 10 seconds and never kills/restarts training.
Without it, a live trainer yields state `waiting_for_protected_training`, exit 75,
and no GPU work. A failed training terminal record stops for diagnosis.
The runner writes `test-mps.log`, `mps-experiment.json`, `mps-experiment.log` and
`gpu-experiment-state.json`. A failed numeric test stops before benchmarks.

CPU-only real-image parity check:

```sh
.venv-mps-full-data/bin/python macos-acceleration/experiment.py --device cpu --mode real-validation --image-list reports/new3291-20261206/macos-acceleration/train-val-images.LOCAL.txt --output reports/new3291-20261206/macos-acceleration/cpu-real-parity.json
```

The image-only list contains 40 TRAIN and 35 VAL paths, zero TEST images, and no
text/answer fields. Every image is processed in all/black/red/blue/yellow mode.
Reports compare timestep tokens, raw/case-converted strings, winning probabilities,
confidence and needs-review status; they contain digests and aggregate differences,
not OCR accuracy. **Do not publish `*.LOCAL.*` lists or local CPU sample reports.**

## Measurement and acceptance

End-to-end timings include preprocessing, model forward, normalization/reduction,
copy to CPU and greedy decoding. Microbenchmarks use the actual class dimension
and batches 1 and 8. Kernel warm-up and cold first dispatch are separate; system
Metal caches can still persist between processes. Dense output is `B*40*3635*4`
bytes; compact output is `B*40*(4+8)` bytes (int64 indices), a 1211.7x smaller
logical host payload. This byte ratio is not a speedup prediction on unified memory.

The synthetic training-step experiment times indices/LR/host gathering, target
construction and transfer, zeroing, forward, log_softmax,
CTC, finite-loss synchronization, backward, clipping/nonfinite check, AdamW and
both scalar copies. Cold and warm segmented-step timings synchronize each boundary and
therefore change scheduling; they diagnose stages and are not throughput. The
unsegmented step is the training throughput measure. Synthetic target lengths alternate
4/6, so the result must not be generalized to other CTC target distributions.

A benchmark candidate requires at least seven end-to-end samples, numerical
parity and at least 5% median improvement. Compact greedy adoption additionally
requires the real image-only TRAIN/VAL parity gate, verified against the sibling
selection audit (nonempty TRAIN and VAL, zero TEST, matching list digest).
Every timed round checks every timestep index and winning probability, as well
as decoded output and confidence. Omitting `--image-list` leaves `adopt=false`.
Dense normalization and synthetic training remain benchmark candidates pending
separate relevant real-data validation. Inference order rotates/interleaves
candidates. Training arms restore identical optimizer state and run sequentially;
thermal/order uncertainty is explicitly reported. The leading first-screen
candidate is repeated in reverse order (candidate then baseline), with restored
initial weights/RNG and the same step count. Both rounds must pass the margin
and numerical criteria before even recommending an isolated integration.
If the first screen has no qualifying candidate, reject it without further tuning.
A positive synthetic result
is only a candidate for a separately versioned real-data experiment. Existing
production paths remain native unless their own full behavior is validated.
No microbenchmark result alone authorizes adoption. If native MPS/native compact
wins, reject the custom kernel for that use case.

## Official references and pinned local facts

Accessed 2026-12-06:

* [TileLang official repository](https://github.com/tile-ai/tilelang): Apple Metal
  is supported; NVIDIA backends provide design inspiration, not portable CUDA code.
* [TileLang Metal internals](https://tilelang.com/compiler_internals/metal_tilelang_development.html):
  distinguish M5 cooperative tensors from the older SIMD-group compatibility path.
  The rolling documentation is not proof of this M4's supported instruction set.
* [PyTorch MPS API](https://docs.pytorch.org/docs/main/mps.html): custom Metal shader
  compilation and MPS profiler interfaces. Local installed `torch/mps/__init__.py`
  was inspected and contains `compile_shader`; local runtime is **torch 2.15.0**.
* [PyTorch's official Metal kernel guidance](https://github.com/pytorch/pytorch/blob/main/.agents/skills/metal-kernel/SKILL.md):
  `threads` means the full grid, `group_size` means threads per group; use complete
  groups for kernels with threadgroup barriers.
* [Apple custom PyTorch operation guide](https://developer.apple.com/documentation/Metal/customizing-a-pytorch-operation).
* [PyTorch 2.15 AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html):
  native optimizer flags and prototype MPS support; installed optimizer sources
  were inspected rather than assuming CUDA defaults apply on MPS.
* [PyTorch 2.15 MPS environment variables](https://docs.pytorch.org/docs/2.15/mps_environment_variables.html):
  preserve the project's policy against silent CPU fallback. No environment flags
  enabling approximate math or modifying memory watermarks are set here.

Local model implementation: **transformers 5.24.1**. Local OS/hardware: **macOS
15.7.3, Apple M4, 32 GiB unified memory**, as inspected by the parent task. No
TileLang package was installed into the training environment. `xcrun metal` was
not available; runtime `compile_shader` compilation succeeded in the guarded test.
