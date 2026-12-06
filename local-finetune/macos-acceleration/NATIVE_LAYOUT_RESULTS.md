# Native layout/batch probe / 原生布局与推理 batch 补充

**结论：保留 native NCHW 与当前推理 batch 8，结束本次算子加速探索。**
前一个 profile 指向模型 forward/backward，而不是小归一化算子，因此本次只做一次
有界的原生布局和 batch 资源利用验证。channels_last 在四个相同 batch 对照中均较慢，
batch 16/32 也未提高 NCHW 吞吐量。没有候选满足首轮 5% 门槛，因此不触发反序复验，
不建议可选接入 channels_last，也没有改动现有 core、训练 batch、LR 或训练数学。

**Keep native NCHW and the current inference batch of 8.** This bounded follow-up
targeted the convolution-heavy model forward path identified by the earlier
profile. Native channels_last did not improve the complete inference pipeline;
larger native batches did not improve throughput. No further tuning is planned.

## Measured complete pipeline

M4, macOS 15.7.3, torch 2.15.0, transformers 5.24.1. Measurement ran on
2026-12-06 06:20:53–06:21:21 UTC after root confirmed Parquet/gzip/full-restore/hash
heavy CPU work finished. Canonical GPU evaluation and other heavy CPU work were
paused; HF uploader PID 28083 could remain active with light CPU/network load.
The diagnostic GPU lock was held and released on completion. This is not an
absolute-idle-machine claim.

Each batch/layout used 3 warm-ups and 9 measured rounds, alternating which layout
ran first. Timing includes original preprocessing, CPU memory-format conversion,
MPS transfer, the unchanged model and softmax, full-distribution CPU copy, greedy
decoding and synchronization. Actual TRAIN/VAL images were preloaded outside
timing; disk-read time is excluded. Model format/device setup is a one-time cost
recorded separately, outside steady-state pipeline timing.

| Batch | NCHW batch ms | channels_last batch ms | NCHW images/s | channels_last images/s |
|---:|---:|---:|---:|---:|
| 1 | 14.740 | 15.492 | 67.84 | 64.55 |
| 8 | 81.851 | 86.422 | 97.74 | 92.57 |
| 16 | 168.391 | 175.836 | 95.02 | 90.99 |
| 32 | 338.560 | 358.467 | 94.52 | 89.27 |

channels_last added about 4.4–5.9% latency in these paired comparisons. No same-batch
candidate reached a 1.05 speed ratio, so the declared bounded policy rejected all
four without reverse-order retries. This does not establish a general rule about
channels_last on all Apple hardware/models. It establishes the result for this
model, installed software and complete pipeline.

The existing native batch 8 had the highest measured images/s in the fixed sweep.
Batch 1 remains an explicit latency/throughput tradeoff; batches 16/32 increased
latency and did not improve throughput here. No production or training batch was
changed, and the sweep was not extended beyond 32.

## Actual format and output checks

Inputs kept logical shape `[B,3,48,320]`. Recorded host and MPS input strides were:

* NCHW: `[46080,15360,320,1]`.
* channels_last: `[46080,1,960,3]`, with both host and device channels-last checks true.

Every measured round compared **the complete 3635-class probability distribution**,
every timestep's argmax index, raw/case-converted strings and confidence. All
batches passed; those benchmark inputs had zero probability/index differences.
The 75-image TRAIN/VAL audit matched exact image hashes, nonempty TRAIN and VAL,
and zero TEST images. No truth text/answer fields were read.

An additional **75 × all/black/red/blue/yellow = 375** real-image cases at the
already-tested batch 8 passed full probability/index/string/confidence/status
checks. Maximum full-probability absolute error was **3.1293e-6**, winning-probability
error **2.5034e-6**, and confidence error **1.3486e-6**. Timestep index mismatches
were zero. These equivalence checks do not measure OCR truth accuracy.

The fixed tolerances were `rtol=3e-5, atol=3e-6` for all probabilities, identical
indices/case strings/status, and confidence absolute error at most `3e-5`. No
threshold was widened after seeing results. Separate 375-case gates for batches
1/16/32 were not needed because none passed the performance screen; they are
reported as not run rather than passed.

## Memory boundary

The probe read MPS allocated, driver and recommended memory after synchronized
calls. It would stop the current/larger batches if either allocated or driver
usage exceeded 60% of recommended memory, and would stop on allocation failure.
No memory watermark/environment override was used.

Recommended memory was **22,906,503,168 bytes** (21.333 GiB). Maximum observed
post-call allocated memory was **154,589,184 bytes**; both isolated model instances
were resident. Maximum driver snapshots by batch were:

| Batch | Driver bytes | Fraction of recommended |
|---:|---:|---:|
| 1 | 1,185,857,536 | 5.18% |
| 8 | 1,187,135,488 | 5.18% |
| 16 | 1,187,364,864 | 5.18% |
| 32 | 2,278,113,280 | 9.95% |

The 60% stop was not reached. These are synchronized post-call snapshots, not a
precise live-allocation peak trace. Driver memory includes retained allocator
pools; the probe does not infer that more memory use would imply more GPU speed.

## Reproduction and evidence

Independent source: `macos-acceleration/native_layout_probe.py`.
Raw samples, warm-up/round parity, actual strides, memory snapshots, selection
hashes and decisions: `reports/new3291-20261206/macos-acceleration/native-layout-mps.json`.
The source SHA-256 embedded in that report matches the current script.

CPU regression: 4 new layout tests passed; the complete new-directory suite ran
29 tests with 19 passes and 10 existing explicitly gated GPU skips. The prior
Metal numeric suite had independently passed all 25 tests on MPS. This native
follow-up itself executed on MPS and checked the full-model outputs above.

From `local-finetune`, after receiving the known-heavy-work transport-complete
signal and holding off other GPU evaluation:

```sh
.venv-mps-full-data/bin/python macos-acceleration/native_layout_probe.py --device mps --transport-complete --batches 1 8 16 32 --warmup 3 --repeats 9 --image-list reports/new3291-20261206/macos-acceleration/train-val-images.LOCAL.txt --background-note 'Record actual background CPU/network work here' --output reports/new3291-20261206/macos-acceleration/native-layout-mps.json
```

Official API references, accessed 2026-12-06: [Tensor.contiguous](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.contiguous.html),
[Module.to and memory_format](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html),
[MPS synchronization and memory metrics](https://docs.pytorch.org/docs/2.15/mps.html).
The APIs provide the mechanisms; the measurements above determine the decision.
