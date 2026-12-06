# 按需恢复历史模型与复现训练流程

[English](MODEL_HISTORY.en.md) · [主说明](../README.md)

日常识别直接下载主说明里的最佳模型，约77 MB。历史归档保存50个逻辑版本，包括训练起点、逐轮权重、平均权重、官方模型和只含配置的实验条目；它们的作用不同。完整归档约14.5 GB，通常不需要全部下载。

## 1. 使用已验收的固定版本

当前完整归档已通过匿名验收：50个逻辑版本、538个文件，固定HF revision为 `4d1f3ae0ebac61f20625c8b56ad43bbd74f6306e`。以仓库根目录 `PUBLICATION.json` 为准；其中 `historical_models.status` 应为 `public-and-verified`，`revision` 与验收记录一致。下面代码先检查该状态，再下载并核验清单和所选版本；未通过时会主动退出。

## 2. 只下载本轮的训练初始化

在仓库根目录、已安装 `huggingface_hub` 的Python环境执行以下代码。它核验冻结归档清单、选定版本索引、恢复器和全部所需文件的SHA256，再恢复成标准HF模型目录；不会下载其他历史模型。`models/expanded-initial` 应为新的输出目录。

此版本已经保留旧训练权重并使用TRAIN字符扩展到3635类，属于训练初始化，并非最终选中的平均模型。没有Adam/RNG完整状态，不可当作严格resume检查点。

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

其他常用版本ID：

| ID | 用途 |
|---|---|
| `asset--hf-reviewed3291-average-e02-e03-v1` | 选中的平均网络权重；日常推理仍优先下载HF根目录，那里还含最终pipeline配置 |
| `asset--hf-reviewed3291-average-e01-e02-v1` | 对照平均候选，没有胜出 |
| `run--v5-average-expanded-real-mask-lr1e5-v1` | epoch000—005的安全权重及匹配loader配置；不是完整optimizer/RNG断点 |

run版本恢复后，各轮位于 `epoch-NNN.safetensors`，匹配的HF配置在 `loader/`。如需单独加载某一轮，应在**新的目录**复制 `loader/config.json`、`loader/preprocessor_config.json` 与该轮权重，并把权重副本命名为 `model.safetensors`。不要把 `.safetensors` 冒充 `.pt` 传给 `--resume`。

## 3. 公开数据还原后，生成训练视图

先按[主说明](../README.md)下载固定数据集并恢复到 `data/current-native`，再切换到已配置好的Torch/MPS环境（含OpenCV）。以下操作仅生成数据，不训练模型：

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

预期6998 TRAIN、594 VAL、0 TEST监督视图；原始655 TEST仍保留在独立原图目录。已实际核对全部7592个训练/验证视图的身份、文字、颜色、有效题意与答案。48条旧VAL黑色代理字段规范化为ALL，故公开语义还原不是私人resume合同的逐字节重建。输出目录已存在时应换新名字，不能覆盖旧实验。

## 4. 学习用的新run命令

```bash
python local-finetune/scripts/mps_train.py \
  --model models/expanded-initial --data data/current-masked \
  --run work/runs/reproduction-v1 --data-kind reviewed \
  --device mps --epochs 8 --batch 8 --lr 0.00001 --patience 3 \
  --channel-order bgr
```

这是供你复现流程的命令，维护者没有因此重复启动本轮训练。本轮已经在第5轮早停，最终选择e2/e3平均；继续降低训练loss未带来更高验证准确率，不建议直接反复续训同一数据。公开数据身份、环境或硬件变化后不承诺逐步权重逐位相同。

下一步的TRAIN校准、VAL候选比较、平均权重与最终一次TEST锁定，详见[完整经验报告第11—14节](LEARNING_REPORT.zh-CN.md)。不要用TEST调参，也不要把生成草稿当作人工真值。

上述下载与恢复命令已在独立目录实际执行：匿名下载、冻结清单及全部4个恢复文件的SHA256均通过核验，没有启动训练或TEST评估。[命令验收记录](verification/history-guide.json)。
