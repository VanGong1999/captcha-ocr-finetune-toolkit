# Tax invoice CAPTCHA OCR fine-tuning toolkit

[中文](README.md) · [Detailed learning report](docs/LEARNING_REPORT.en.md) · [Model](https://huggingface.co/gong0907/tax-invoice-captcha-ocr) · [Dataset](https://huggingface.co/datasets/gong0907/tax-invoice-captcha-datasets)

Train, review and deploy Chinese/digit/uppercase-letter CAPTCHA OCR on an Apple Silicon Mac. The business pipeline distinguishes “enter all characters” from “enter only characters of this color.” This is character-image OCR, not QR decoding. An OCR answer is not an invoice-authenticity decision; that decision must come from the official verification service.

GitHub contains source, tests, documentation and synthetic demonstration screenshots. Hugging Face contains model weights and image datasets, including historical versions. Private invoice documents and fields, credentials and server connection details are excluded.

## Model and measured results

Of the 3,291 newly reviewed official-site images, 3,279 were readable. Combined with historical labels, the frozen original-image splits contain 3,501 TRAIN, 594 VAL and 655 TEST examples. Training uses 6,998 views: original TRAIN images plus eligible color-filtered views. Validation uses 594 original images. All 23 unreadable original images remain in the historical data archive and are excluded from correct training labels.

| Evaluation under the same business rules | Result |
|---|---:|
| Previous model, current VAL business-answer exact match | 557/594, 93.77% |
| Selected model, VAL business-answer exact match | 572/594, 96.30% |
| Selected model, one final TEST business-answer exact match | 620/655, 94.66% |
| Final TEST complete-transcription exact match | 592/655, 90.38% |
| Newly added TEST subset business-answer exact match | 460/483, 95.24% |

The selected model averages epoch 2 and epoch 3 weights. It ties epoch 2 on business and complete-transcription correct counts, then wins the predeclared lower full-transcription CER tie-break. Five epochs showed overfitting: falling training loss did not produce better validation results, so training stopped. TEST was evaluated once after selection was locked. Suspected label errors were not edited to improve scores.

**Limits:** New examples were reviewed with model suggestions visible; they are model-assisted human labels, not an independent blind benchmark. Historical TEST has prior exposure records. Only seven yellow TEST examples exist, so yellow-mode reliability is uncertain. Validation accuracy is not a deployment guarantee.

## Install and download the selected model

Actually used environment: Apple M4, 32 GB RAM, macOS 15.7.3, Python 3.12, PyTorch 2.15.0 and Transformers 5.24.1. [requirements-mps.lock.txt](local-finetune/requirements-mps.lock.txt) is the installed MPS environment snapshot. Keep Paddle and dataset/Arrow environments separate. This records the working installed versions; a clean installation on every platform has not been certified.

```bash
git clone https://github.com/VanGong1999/captcha-ocr-finetune-toolkit.git
cd captcha-ocr-finetune-toolkit
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r local-finetune/requirements-mps.lock.txt
```

Download only the approximately 77 MB selected model, excluding `history/`:

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    'gong0907/tax-invoice-captcha-ocr',
    revision='0bedb76d98eac48504414002fb915a8f0c8e0707',
    local_dir='models/best',
    allow_patterns=['config.json', 'preprocessor_config.json',
                    'pipeline-config.json', 'model*.safetensors',
                    'model.safetensors.index.json', 'MANIFEST.json', 'LICENSES/*'])
PY
```

Recognize a local image, supplying its exact original question:

```bash
python local-finetune/scripts/full_data_predict.py \
  --model models/best \
  --pipeline-config models/best/pipeline-config.json \
  --image your-captcha.png \
  --prompt '请输入验证码图片中红色文字' \
  --device mps
```

Use `--device cpu` without Apple GPU support. CUDA requires a suitable PyTorch wheel for the target machine before choosing `--device cuda`; do not copy Mac wheels to Linux. The certified business preprocessing uses **OpenCV BGR, 48×320, aspect-ratio-preserving resize and padding**. A generic RGB `AutoProcessor` call does not reproduce this pipeline.

## Review, save and resume pending examples

These are screenshots of the actual review UI using synthetic documentation examples. The prefilled values demonstrate the workflow, are not measured model predictions and do not use final TEST images.

![Synthetic example awaiting human confirmation](docs/assets/review-draft.png)

Enter the **complete left-to-right transcription**, check each character's color, and derive the answer from the original prompt. ASCII letters are normalized to uppercase. Unspecified color means `all`; it must not be interpreted as “black characters only.” Model drafts remain `suggested` until a person confirms them.

![Saved human review with remaining examples](docs/assets/review-saved.png)

Only “逐字核实，保存并下一张” saves a human record. Typing, navigation and refresh do not save. Mark unreadable examples explicitly. For appended images, use “刷新新增图片 / 草稿” and “继续未审核.” Human records take priority over drafts; corrections append history.

```bash
python local-finetune/scripts/annotate_assisted_test.py \
  --data /path/to/review-dataset --dict /path/to/character-dictionary.txt --port 8767
```

Open `http://127.0.0.1:8767/`. The service requires valid manifest/policy/append-only annotation files, rather than an arbitrary image directory. TEST review collections are not automatically trainable. This run created a separately authorized frozen training split while preserving the source review collection.

## Restore public data and continue training

The default HF dataset contains only the 4,750 current reviewed originals. Historical archives are excluded from default training. Restore in a separate data environment:

```bash
python3 -m venv .venv-data
source .venv-data/bin/activate
python -m pip install -r local-finetune/requirements-data.txt
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download('gong0907/tax-invoice-captcha-datasets', repo_type='dataset',
    revision='c92e31204d758c6ad213cbef20b019f04cbf51b7',
    allow_patterns=['current/*.parquet', 'TRANSPORT_MANIFEST.json'],
    local_dir='downloaded-dataset')
PY
python local-finetune/scripts/restore_current_captcha_dataset.py \
  --parquet-dir downloaded-dataset/current --output data/current-native
```

The restorer checks original PNG bytes/SHA, character colors, answers and fixed roles, ignores embedded image paths, and refuses to overwrite a directory. Full restoration and mask regeneration were checked: all 6,998 TRAIN and 594 VAL view IDs, transcriptions, colors, effective question modes, answers and roles match the original training inputs. Forty-eight historical VAL `target_color=black` aliases become canonical `all`; raw historical metadata remains archived. Semantic restoration is not a byte-identical restoration of a private resume contract.

The [full report](docs/LEARNING_REPORT.en.md) explains mask generation, the correct initialization model, weight averaging and locked final evaluation. Other hardware or library versions may produce numerical differences; step-by-step bitwise training reproduction is not promised.

## Local interface, launchers and speed

The [local CLI/API guide](local-finetune/invoice-verifier/README.zh-CN.md) covers image recognition, JSON HTTP calls, invoice-field dry runs, CSV entry points and Mac/Linux/Windows launchers. Copy `config.example.json` to private `config.local.json` and set downloaded model and source directories. Local configuration is ignored by Git.

```bash
INVOICE_VERIFIER_PYTHON="$PWD/.venv/bin/python" \
  local-finetune/invoice-verifier/run.sh doctor
```

Official submission requires a reviewed exact-URL profile; the example is disabled. The current adapter has not passed live end-to-end official verification and must not be advertised as a production-ready one-click authenticity service. Unknown official responses remain unclassified for manual review. Offline OCR and the local API can be used independently.

Final-model synthetic local benchmark on M4 MPS, two CPU threads, 32 unique images, ten repetitions and three warm-up batches; includes image decoding, preprocessing, inference and postprocessing, excludes file I/O and network:

| Batch | Mean per-image time | Throughput |
|---|---:|---:|
| 1 | 27.96 ms | 35.71 images/s |
| 8 | 19.52 ms, batch amortized | 51.19 images/s |

Separate process cold starts were approximately 2.01–3.46 seconds. These numbers are not official-site request-rate recommendations or end-to-end verification timings. Custom Metal kernels, optimizer fusion and channels-last layouts were tested for correctness and speed; none met the deployment criteria, so the selected path remains native FP32 NCHW/MPS. See [kernel results](local-finetune/macos-acceleration/RESULTS.md).

## Layout, preservation and licenses

- `local-finetune/scripts/`: review, data processing, training, evaluation, export and publication tools.
- `local-finetune/tests/`: native and Torch/MPS-specific tests with separate dependency requirements.
- `local-finetune/invoice-verifier/`: local CLI/API and configuration-gated official adapter.
- `local-finetune/macos-acceleration/`: Metal candidates, tests and measured negative results.
- `local-finetune/reports/`: historical Python operational snapshots and compile-status index; reference material, not scripts to run indiscriminately.
- `captcha-workspace/`, `研究与实测记录/`: retained original and research source with different dependencies and licenses.
- `docs/`: detailed Chinese/English reports and synthetic screenshots.

HF model history uses content-addressed blobs and version indexes under `history/`; dataset history uses a chunked archive. Follow each card's restoration instructions. All original local models, optimizer/RNG/resume checkpoints and intermediate data remain preserved. Public weight-only serialization is not a complete resumable training checkpoint.

No blanket license overrides this mixed-source repository. Original PaddleOCR Apache-2.0, ticket-captcha MIT and APTed notices remain with the relevant code. Check upstream terms for other historical components. Dataset source records do not imply official endorsement or independently establish redistribution rights.

Historical models are being uploaded incrementally. The selected deployment model and complete dataset transport are verified. See [PUBLICATION.json](PUBLICATION.json) for this publication snapshot.

[Restore selected historical models and reproduce training](docs/MODEL_HISTORY.en.md). Historical document-builder source is retained as reference; generated PDFs and older HTML reports containing data are excluded from GitHub. Use the current bilingual report.

See [public source and artifact scope](docs/SOURCE_SCOPE.md) for source coverage and private/generated-file exclusions.

[Supplemental benchmark of 594 real validation images](docs/SPEED.en.md): 20.73 images/s at batch 1 and 31.27 at batch 8. This differs from the black-digit synthetic workload above; neither measures official-site request throughput.
