# Final-model speed on real VAL and synthetic workloads

[中文](SPEED.zh-CN.md) · [Main guide](../README.en.md) · [Aggregate receipt](benchmarks/real-val-v1/receipt.json)

The additional workload uses all 594 frozen real VAL originals: 282 ALL, 180 blue, 129 red and 3 yellow questions. Each batch configuration measures 1,782 predictions across three repetitions after three warm-up batches. Hardware/software: M4, 32 GB RAM, MPS, FP32, two CPU threads. The selected model and pipeline are unchanged. No training, threshold fitting or TEST evaluation was performed.

| Batch | Mean / p95 summed stages per image | Mean / p95 whole-batch latency | Measured wall throughput |
|---|---:|---:|---:|
| 1 |48.181 /98.891 ms|48.231 /98.926 ms|20.732 images/s|
| 8 |31.956 /38.511 ms, amortized|253.302 /306.502 ms|31.267 images/s|

Separate process cold starts were 3,242 and 2,769 ms. Batch 8 per-image numbers amortize batch work; they are not independent real-time request latency. The final partial batch is retained. Percentiles follow the existing benchmark protocol and cannot be inferred by taking the reciprocal of throughput.

Timing includes PNG decoding, preprocessing, model inference, CTC decoding and color postprocessing. Image-file reads, website interaction, PDF reading and network waits are excluded. Historical-model upload I/O may run concurrently; the machine is not claimed to be absolutely idle. No model training ran concurrently. An exclusive GPU diagnostic lock covered the two sequential measurements and was then released. There were no additional attempts to select more flattering speed numbers.

The earlier synthetic black-digit/ALL workload measured 35.715 images/s for batch 1 and 51.193 for batch 8. Real color questions generally need both original and masked views plus color localization and branch postprocessing. These are different workloads, not a model-to-model speedup comparison or a recommended official-site request rate. Accuracy is reported separately by the locked evaluation; this page measures no accuracy.

Aggregate JSON: [B1](benchmarks/real-val-v1/b1.json), [B8](benchmarks/real-val-v1/b8.json), and [receipt/sample distribution](benchmarks/real-val-v1/receipt.json). They contain statistics and source/model/pipeline digests, not images, per-example transcription or private paths. The frozen learning report is preserved; this is a supplemental real-color workload measurement.
