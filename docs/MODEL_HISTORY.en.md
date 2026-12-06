# Restore a historical model and reproduce the training workflow

[中文](MODEL_HISTORY.zh-CN.md) · [Main guide](../README.en.md)

For everyday recognition, download the selected approximately 77 MB model from the main guide. The roughly 14.5 GB history preserves 50 logical versions: initializations, epoch weights, averages, official starting points and configuration-only entries. Read their roles; they are not 50 interchangeable production models. You normally do not need the entire archive.

## 1. Use the verified fixed revision

The complete archive has passed anonymous verification: 50 logical versions and 538 files, pinned to HF revision `4d1f3ae0ebac61f20625c8b56ad43bbd74f6306e`. The root `PUBLICATION.json` records `historical_models.status: public-and-verified` and its verified `revision`. The example checks that status before downloading and hashing the manifest and selected version; it exits if the gate does not pass.

## 2. Download only this run's initialization

Run the following from the repository root in an environment with `huggingface_hub`. It verifies the frozen archive manifest, selected index, restorer and required files against SHA256, then restores a standard HF model directory. Other model versions are not downloaded. Choose a new `models/expanded-initial` output directory.

This initialization retains previously trained parameters and expands the head to 3,635 classes using TRAIN characters. It is not the selected final averaged model and does not contain complete Adam/RNG resume state.

```python
from pathlib import Path
import hashlib, json, subprocess, sys
from huggingface_hub import hf_hub_download

state = json.loads(Path("PUBLICATION.json").read_text())
history = state["historical_models"]
if history["status"] != "public-and-verified":
    raise SystemExit("History publication is not yet verified. Update the repository later.")
revision = history["revision"]
repo = "gong0907/tax-invoice-captcha-ocr"
version = "asset--hf-v5-average-train-expanded-v1"
cache = Path("downloads/model-history")

def fetch(name, expected):
    path = Path(hf_hub_download(repo, "history/" + name,
                revision=revision, local_dir=cache, token=False))
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError("History file SHA256 mismatch")
    return path

manifest_path = fetch("PUBLIC_FILE_MANIFEST.json",
    "fd80348671f35b8a837d79bc2e582422092528afbe615c835be58db6463c2404")
files = {row["path"]: row for row in json.loads(manifest_path.read_text())["files"]}
index_name = "versions/" + version + "/artifacts.json"
index_path = fetch(index_name, files[index_name]["sha256"])
for artifact in json.loads(index_path.read_text())["artifacts"]:
    row = files[artifact["public_path"]]
    if row["sha256"] != artifact["sha256"]:
        raise ValueError("History index and manifest disagree")
    fetch(artifact["public_path"], row["sha256"])
restore = fetch("archive_model.py", files["archive_model.py"]["sha256"])
subprocess.run([sys.executable, str(restore), "restore",
    "--root", str(cache / "history"), "--version", version,
    "--output", "models/expanded-initial"], check=True)
```

Useful version IDs:

| ID | Role |
|---|---|
| `asset--hf-reviewed3291-average-e02-e03-v1` | Selected averaged network weights; prefer the HF root for inference because it also contains the final pipeline config |
| `asset--hf-reviewed3291-average-e01-e02-v1` | Retained comparison average that did not win |
| `run--v5-average-expanded-real-mask-lr1e5-v1` | Safe epochs 000–005 weights and matching loader configs, without complete optimizer/RNG state |

A restored run places weights at `epoch-NNN.safetensors` and HF configs under `loader/`. To load one epoch, copy `loader/config.json`, `loader/preprocessor_config.json` and that epoch's weights into a **new directory**, naming the copied weights `model.safetensors`. Do not rename a safetensors file to `.pt` and pass it to `--resume`.

## 3. Restore current data, then generate training views

Follow the [main guide](../README.en.md) to download the pinned dataset and restore `data/current-native`. Switch to the working Torch/MPS environment containing OpenCV. These commands generate data and do not train:

```bash
source .venv/bin/activate
python - <<'PYCODE'
from pathlib import Path
import hashlib, json
out = Path("work/no-unconfirmed-corrections.json")
out.parent.mkdir(parents=True, exist_ok=True)
source = Path("data/current-native/annotations-snapshot.jsonl")
out.write_text(json.dumps({"source_annotations_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "proposals": []}))
PYCODE
python local-finetune/scripts/build_full_data_masked.py \
  --data data/current-native --output data/current-masked \
  --report-dir work/mask-audit --proposals work/no-unconfirmed-corrections.json
```

Expect 6,998 TRAIN and 594 VAL views, with zero TEST supervision rows. The 655 original TEST images remain in the separate original-image dataset. All 7,592 train/validation view IDs, texts, colors, effective modes and answers were actually compared with the original training inputs. Forty-eight historical VAL BLACK aliases become canonical ALL, so this semantic restoration is not a byte-identical private resume contract. Use fresh output names rather than overwriting old experiments.

## 4. Example command for a new reproduction run

```bash
python local-finetune/scripts/mps_train.py \
  --model models/expanded-initial --data data/current-masked \
  --run work/runs/reproduction-v1 --data-kind reviewed \
  --device mps --epochs 8 --batch 8 --lr 0.00001 --patience 3 \
  --channel-order bgr
```

This is an instructional command; the maintainer did not restart training to write this guide. The completed run stopped after epoch 5 and selected the epoch 2/3 mean. Lower training loss did not produce a higher validation score, so repeatedly continuing on the same data is not recommended. Public data identity, library or hardware differences preclude a promise of stepwise bitwise-identical training.

See [sections 11–14 of the detailed report](LEARNING_REPORT.en.md) for TRAIN-only calibration, VAL selection, averaging and the single locked TEST. Do not tune on TEST or treat automatic drafts as human truth.

The download and restoration command above was actually executed in a separate directory. Anonymous downloads, the frozen manifest and all four restored file hashes passed verification; no training or TEST evaluation was started. [Command verification receipt](verification/history-guide.json).
