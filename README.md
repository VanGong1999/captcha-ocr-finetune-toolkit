# 税务发票查验验证码 OCR 微调工具集

[实验可视化面板](https://VanGong1999.github.io/captcha-ocr-finetune-toolkit/) · [实验数据与方法说明](https://VanGong1999.github.io/captcha-ocr-finetune-toolkit/#method) · [English](README.en.md) · [完整微调经验报告](docs/LEARNING_REPORT.zh-CN.md) · [模型](https://huggingface.co/gong0907/tax-invoice-captcha-ocr) · [数据集](https://huggingface.co/datasets/gong0907/tax-invoice-captcha-datasets)

Apple Silicon Mac 上训练、审核和部署中文/数字/大写字母验证码识别模型。支持“全部文字”及指定颜色题意。这里是字符图片 OCR，不是二维码解码器。OCR 输出是验证码答案；发票真伪结论仍须来自官方查验结果。

代码、测试、文档和合成演示截图放 GitHub；图片数据、历史数据集和所有模型权重放 Hugging Face。真实发票文件、发票字段、账号密钥和服务器连接信息不属于公开包。

## 当前模型与结果

本轮新增 3,291 张人工处理的官网验证码，其中 3,279 张可辨认；与历史数据合并后共 4,750 张可用原图，固定为 TRAIN 3,501 / VAL 594 / TEST 655。训练实际使用 6,998 个 TRAIN 视图（原图与合法颜色掩膜），验证仍使用 594 张原图。23 张无法辨认原图在历史归档保留，未当作正确训练标签。 新增数据的标签由模型预填后，已逐字人工核对并修正错误。

| 同一套评估规则 | 结果 |
|---|---:|
| 旧模型在本轮 VAL 上的业务答案准确率 | 557/594，93.77% |
| 最终模型在 VAL 上的业务答案准确率 | 572/594，96.30% |
| 最终模型一次性 TEST 业务答案准确率 | 620/655，94.66% |
| TEST 完整文字完全匹配 | 592/655，90.38% |
| 新增 TEST 子集业务答案准确率 | 460/483，95.24% |

最终模型是第 2、3 轮权重平均。它与第 2 轮业务/全文正确数相同，但验证集全文字符错误率更低。5 轮训练后已出现过拟合，继续降低训练 loss 没有提高验证成绩，因此停止。没有用 TEST 调模型或更改疑似错误标签来抬高成绩。

## 安装与下载最佳模型

已实际运行的环境：Apple M4、32 GB 内存、macOS 15.7.3、Python 3.12、PyTorch 2.15.0、Transformers 5.24.1。MPS 完整环境快照见 [requirements-mps.lock.txt](local-finetune/requirements-mps.lock.txt)；Paddle 环境与数据发布环境分开使用。此快照记录已安装版本，尚未声称在所有系统干净安装通过。

```bash
git clone https://github.com/VanGong1999/captcha-ocr-finetune-toolkit.git
cd captcha-ocr-finetune-toolkit
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r local-finetune/requirements-mps.lock.txt
```

只下载约 77 MB 的最佳模型，不下载 `history/`：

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

单图识别（替换 `your-captcha.png` 与原始题目提示）：

```bash
python local-finetune/scripts/full_data_predict.py \
  --model models/best \
  --pipeline-config models/best/pipeline-config.json \
  --image your-captcha.png \
  --prompt '请输入验证码图片中红色文字' \
  --device mps
```

无 Apple GPU 时使用 `--device cpu`；CUDA 环境需匹配显卡的 PyTorch wheel，再使用 `--device cuda`。不能照搬 Mac 的 wheel 到 Linux。业务输入采用 **OpenCV BGR、48×320、保持宽高比并补齐**；不要把普通 RGB `AutoProcessor` 的结果直接当作同一条业务管线。

## 审核、保存与继续未审核

下面两张是真实运行的审核界面截图，内容为合成文档示例，预填值不代表模型推理成绩，也没有使用最终 TEST 样本。

![待人工核对的合成示例](docs/assets/review-draft.png)

从左到右输入**完整文字**，逐字核对颜色，按官网原始提示得到目标答案。字母统一为 ASCII 大写；不指定颜色时为 `all`，不能把它误当“只输入黑字”。模型草稿始终是 `suggested`，需要你确认。

![已保存并可继续审核](docs/assets/review-saved.png)

只有点击“逐字核实，保存并下一张”才写入人工记录。输入、翻页和刷新不会自动保存。看不清可点“无法辨认”。新增图片后点击“刷新新增图片 / 草稿”，再点“继续未审核”；已保存记录优先于模型草稿，修改会追加历史。

模型辅助 TEST 审核入口：

```bash
python local-finetune/scripts/annotate_assisted_test.py \
  --data /path/to/review-dataset --dict /path/to/character-dictionary.txt --port 8767
```

浏览器打开 `http://127.0.0.1:8767/`。这里要求合法 manifest、policy 和 append-only annotations 文件，不能直接把任意图片文件夹当审核集合。角色为 TEST 的集合不能直接用于训练；本轮另建经授权的冻结划分，保留源审核集合不变。

## 公开数据还原与继续训练

默认 HF 数据集仅加载当前 4,750 张原图，历史归档不会混进默认训练。可在独立环境中下载与还原：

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

还原器核验 PNG 原字节、SHA、逐字颜色、答案和固定划分，忽略图片内嵌路径，拒绝覆盖已有目录。实际全量还原及颜色掩膜再生成已核对：6,998 TRAIN + 594 VAL 的视图 ID、完整文字、逐字颜色、有效题意、答案与原训练输入一致。48 条旧验证记录的 `black` 代理字段规范为 `all`；原始元数据在历史归档，不能将该语义还原称为私人运行合同的逐字节恢复。

训练前准备颜色掩膜、加载正确的训练初始化、恢复权重平均与锁定最终评估，均见 [中文完整报告](docs/LEARNING_REPORT.zh-CN.md) 和 [英文完整报告](docs/LEARNING_REPORT.en.md)。更换机器或环境可能带来数值差异，不承诺逐步权重逐位重现。

## 本地接口、一键入口与速度

[本地调用说明](local-finetune/invoice-verifier/README.zh-CN.md) 包含单图、JSON HTTP、发票字段 dry-run、CSV 批量入口和 Mac/Linux/Windows 启动脚本。先复制 `config.example.json` 为本机 `config.local.json`，填写本地下载模型与脚本目录。配置文件已加入忽略规则。

```bash
INVOICE_VERIFIER_PYTHON="$PWD/.venv/bin/python" \
  local-finetune/invoice-verifier/run.sh doctor
```

最终模型 M4 MPS、CPU 线程 2 的本地合成测试（32 张图、10 次重复、3 批预热，包含解码/预处理/推理/后处理，不含文件 I/O/网络）：

| 批大小 | 每图平均耗时 | 吞吐 |
|---|---:|---:|
| 1 | 27.96 ms | 35.71 图/秒 |
| 8 | 19.52 ms（批均摊） | 51.19 图/秒 |

不同批次单进程冷启动约 2.01–3.46 秒。这不是官网访问频率建议或端到端查验速度。自写 Metal 算子、fused optimizer、channels-last 都做了正确性与速度实验；没有满足部署条件的收益，最终保留原生 FP32 NCHW/MPS 路径，详见 [算子实验](local-finetune/macos-acceleration/RESULTS.md)。

## 仓库布局与历史保留

- `local-finetune/scripts/`：审核、数据处理、训练、评估、导出与发布工具。
- `local-finetune/tests/`：原生环境及 Torch/MPS 专项测试，依赖边界分别说明。
- `local-finetune/invoice-verifier/`：本地 CLI/API 与受配置约束的官网适配器。
- `local-finetune/macos-acceleration/`：Metal 候选、测试与实测负结果。
- `local-finetune/reports/`：保留的历史 Python 操作快照及编译状态索引，属于研究参考，不应批量执行。
- `captcha-workspace/`、`研究与实测记录/`：保留的原项目源码和研究工具，含不同依赖与许可证。
- `docs/`：中英经验报告与合成示例截图。

模型历史使用 HF `history/` 的内容寻址 blob 与版本索引；数据集历史使用分块归档，恢复方法分别见模型卡、数据集卡。原始本地模型、optimizer/RNG/resume 检查点及所有中间数据继续保留；公开模型采用安全权重格式，不能把它等同于完整训练断点。

没有为整个混合来源仓库强行覆盖统一许可证。PaddleOCR Apache-2.0、ticket-captcha MIT 与 APTed 的原始声明随相应源码保留；其他历史代码应按各自上游说明核对。公开验证码数据的采集来源记录不等于官方背书，使用者需自行确认其使用条件。

全部50个历史模型逻辑版本已公开并完成匿名哈希验收，共538个文件、约14.5 GB。[固定版本的历史模型目录](https://huggingface.co/gong0907/tax-invoice-captcha-ocr/tree/4d1f3ae0ebac61f20625c8b56ad43bbd74f6306e/history)。最佳部署模型、完整数据包及发布版本见 [PUBLICATION.json](PUBLICATION.json)。

[历史模型按需恢复与训练复现步骤](docs/MODEL_HISTORY.zh-CN.md)。历史文档生成源码也保留，生成的PDF与含数据的旧HTML报告不进入GitHub；以当前双语报告为准。

源码、私密资料与历史生成文件的边界见 [公开范围说明](docs/SOURCE_SCOPE.md)。

[真实594张VAL的补充测速](docs/SPEED.zh-CN.md)：B1约20.73图/秒、B8约31.27图/秒；与上文全黑合成负载分开报告，均不是官网访问速度。


## 实验过程与结果可视化

仓库根目录提供交互式实验面板，汇总验证码 OCR 引擎比较、印刷体/手写体/公式/表格 OCR 对照、训练过程、数据划分与指标解释。网页数据只含经过筛选的聚合指标；部署工作流仅打包 `index.html` 和 `experiment-data.json`，不会把整个仓库目录发布到 Pages。工作流会尝试自动启用 Pages 并部署；若仓库策略阻止自动启用，再到 **Settings → Pages → Build and deployment → Source** 选择 **GitHub Actions**，然后在 Actions 页面重跑部署。之后改动面板或汇总数据会自动部署。
