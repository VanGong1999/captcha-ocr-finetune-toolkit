"""Build public Markdown documentation from verified private catalogs."""
import json
import re
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT.parent / 'huggingface-publish-docs'
models = json.loads((ROOT/'models/model-catalog.json').read_text())
datasets = json.loads((ROOT/'datasets/dataset-catalog.json').read_text())

DESCRIPTIONS = {
 'real-v1': ('1482 张真实父图；当前 328 reviewed、7 unreadable', '1,482 real parent images; currently 328 reviewed and 7 unreadable'),
 'real-reviewed-20261201-v1': ('328 个有效监督样本，247/22/59；保留 1482 张父图', '328 supervised examples, 247/22/59; all 1,482 parent images retained'),
 'real-export-initial': ('初始导出快照；监督标签 0；父图 1482', 'Initial export snapshot; zero supervised labels; 1,482 parent images'),
 'synthetic-v1': ('512 train / 64 val；576 个生成样本', '512 train / 64 val; 576 generated examples'),
 'synthetic-color-v1': ('2314 个衍生视图；含 1 组跨划分重复，保留作历史版本', '2,314 derived views; one cross-split duplicate group, retained as history'),
 'synthetic-color-v2': ('清单 2314，实际 included 2313=2054/259', '2,314 manifest rows; 2,313 included examples, 2,054/259'),
 'proposal-runs-20261130-v1': ('1433 条自动草稿，供人工审核', '1,433 automatic drafts for human review'),
 'original-style-v1': ('2400 train / 128 val；覆盖 3564 个汉字', '2,400 train / 128 val; covers 3,564 Chinese characters'),
 'captcha-evaluation-20261130': ('57 张旧评测图：31 legacy、22 real、4 control', '57 historical examples: 31 legacy, 22 real, 4 controls'),
 'public-ocr-study-20261130': ('16 张公开文档裁剪评测区域', '16 public-document evaluation crops'),
 'legacy-fpyzm-test': ('完整的 644 条旧测试数组记录', '644 complete legacy test-array records'),
 'legacy-fpyzm-train-partial': ('截断的训练临时文件；不构成完整训练集', 'Truncated temporary training file; not a complete training set'),
 'public-ocr-study-P02D-diagnostic': ('1 张已有区域的后验变换；新增独立样本 0', 'One post-hoc transform of an existing crop; zero new independent examples'),
}

def model_table(english=False):
    header = '| Version | Role | Weight paths, including aliases | Cards |\n|---|---|---:|---|\n' if english else '| 版本 | 类型 | 权重路径数，含副本 | 说明 |\n|---|---|---:|---|\n'
    return header + ''.join(f"| {v['id']} | {v['kind']} | {len(v.get('groups', []))} | [中文](models/{v['id']}/README.zh-CN.md) · [English](models/{v['id']}/README.en.md) |\n" for v in models['versions'])

def dataset_table(english=False):
    header = '| Version | Population and role | Cards |\n|---|---|---|\n' if english else '| 版本 | 数量与用途 | 说明 |\n|---|---|---|\n'
    return header + ''.join(f"| {v['id']} | {DESCRIPTIONS[v['id']][int(english)]} | [中文](datasets/{v['id']}/README.zh-CN.md) · [English](datasets/{v['id']}/README.en.md) |\n" for v in datasets['datasets'])

zh = f"""# OCR 模型与数据集发布说明总目录

这套说明覆盖此前实际保留的本地模型、训练检查点、推理导出、诊断工件、数据版本和旧评测记录。每个条目提供中文、英文与双语 README。本文档目录不包含权重或数据文件；实际文件位置另列于本地私有清单，发布布局见 [上传布局](PUBLISH_LAYOUT.zh-CN.md)。

当前盘点包含 **24 个本地逻辑条目、120 个权重文件路径**，按完整文件 SHA256 对应 97 种已记录工件内容与 23 个相同文件别名（并不代表 97 套不同参数）；其中有 3 个仅配置条目。另覆盖 **13 个数据条目**和 **9 种旧服务器评测配置**。最终推荐卡是已有 selected-inference-v2 的发布视图，不额外增加模型数。

## 最终推荐

[最终模型中文说明](models/final-recommended/README.zh-CN.md) · [English model card](models/final-recommended/README.en.md) · [双语模型卡](models/final-recommended/README.md)

推荐使用推理包 v2。其完整文字验证成绩为 18/22，指定颜色流水线为 19/22；已见历史参考集的指定颜色成绩为 43/59。22 张验证图参与过开发，59 张以前已被查看，这些分数不代表新盲测或线上成功率。颜色成绩需要配套脚本和颜色配置。

## 全部本地模型与运行版本

类型列保留 pretrained、diagnostic、probe、config-only 等角色。配置条目没有训练权重；恢复证明和诊断输出不按已完成的业务模型宣传。相同 SHA 的别名与各轮独立检查点在对应卡内逐项列出。

{model_table()}

## 旧服务器评测记录

[九种历史配置的中英文记录](models/historical-evaluation-records/README.md)包括 Tesseract、ddddocr 默认与 beta、Muggle OCR 与 Captcha、fpyzm、PP-OCRv5 检测与识别、GLM-OCR、早期 PaddleOCR-VL。其历史 Linux 文件记录不等于当前 Mac 已拥有可上传权重；远端当前状态未重新检查。未运行或被排除的方案只列作提及。

## 全部数据版本

不同版本包含父集、子集、派生视图和自动草稿，不能将数量相加当成新增独立样本。真实审核快照以最后一次审核事件结合导出列表取监督样本；父 manifest 的 1482 行不等于 1482 条人工真值。

{dataset_table()}

## 发布前填写

将最终模型卡中的 YOUR_USERNAME/YOUR_MODEL_NAME 换为实际 Hub 仓库 ID。发布许可尚未代为指定：上游模型的 Apache-2.0 信息不自动涵盖其它权重、脚本、真实图片或字体。各条目保留已知来源与许可缺口，发布者应填写实际许可及声明。

文档适用于作为说明随对应模型或数据仓库发布。完整检查点、模型格式、ImageFolder 适配约定及训练恢复边界见各条目和上传布局；本次只准备并验证说明，没有向 Hub 上传文件。
"""

en = f"""# OCR Model and Dataset Publication Directory

This documentation covers retained local models, training checkpoints, inference exports, diagnostic artifacts, dataset versions, and historical evaluation records. Entries provide Chinese, English, and bilingual README files. Weights and data files are referenced separately in the private local inventory; see the [publication layout](PUBLISH_LAYOUT.en.md).

The inventory contains **24 local logical entries and 120 weight-file paths**, representing 97 recorded serialized-file contents and 23 same-file aliases; hashes cover whole checkpoint files, not only model tensors. Three entries are configuration-only. It also covers **13 dataset entries** and **9 historical server evaluation configurations**. The recommended model card is a publication view of selected-inference-v2, not an additional trained model.

## Recommended release

[English model card](models/final-recommended/README.en.md) · [中文说明](models/final-recommended/README.zh-CN.md) · [Bilingual card](models/final-recommended/README.md)

Use inference package v2. Validation exact match is 18/22 for full text and 19/22 for the target-color pipeline. Target-answer exact match on the previously seen historical reference set is 43/59. Validation was used during development, and the historical examples had already been inspected; these are not new blind-test results or production success rates. Color results require the paired scripts and configuration.

## All local model and run versions

Roles such as pretrained, diagnostic, probe, and config-only are retained. Configuration-only entries contain no trained weights. Diagnostic or resume-proof outputs are not presented as completed application models. Per-epoch checkpoints and same-weight aliases are listed in their own cards.

{model_table(True)}

## Historical server evaluation records

[The nine-configuration bilingual record](models/historical-evaluation-records/README.md) covers Tesseract, ddddocr default/beta, Muggle OCR/Captcha, fpyzm, PP-OCRv5 detection and recognition, GLM-OCR, and an early PaddleOCR-VL release. Historical Linux file records do not establish that those weights are present on the current Mac. Current remote availability was not checked. Unexecuted or excluded approaches are identified only as mentions.

## All dataset versions

Versions include parent sets, subsets, derived views, and automatic drafts. Their counts must not be added as independent new examples. Reviewed real supervision is reconstructed from the last annotation event and export lists; 1,482 parent-manifest rows do not mean 1,482 human-labeled examples.

{dataset_table(True)}

## Fields to fill before publication

Replace YOUR_USERNAME/YOUR_MODEL_NAME in the recommended card with the actual Hub repository ID. A release license has not been chosen on the publisher's behalf. The upstream model's Apache-2.0 declaration does not automatically cover other weights, scripts, real images, or fonts. Entries preserve known provenance and unresolved license information so the publisher can supply the applicable license and notices.

These documents are intended to accompany their corresponding model or dataset repositories. Checkpoint groups, model formats, proposed ImageFolder adaptation, and training-resume boundaries are described in the individual entries and publication layout. This task prepares and validates documentation; no files were uploaded to the Hub.
"""

layout_zh = """# Hugging Face 上传布局与文件选择

## 最终推理模型仓库

使用最终模型卡的三份 README，并从推理包 v2 选择以下文件。把原 model 子目录的三个 HF 文件放到仓库根，示例中的 from_pretrained(repo_id) 才能直接找到配置；配套加载器也以下载的仓库根为 model 目录。

~~~text
README.md                 双语首页，或选中文/英文版改名
README.zh-CN.md
README.en.md
config.json
preprocessor_config.json
model.safetensors
color-config.json
scripts/
  mps_predict.py
  mps_resume.py
  mps_ocr.py
  ctc_tokens.py
  proposals.py
  colors.py
  color_experiments_generic.py
  color_experiments_localize.py
  real_metrics.py
  evaluation_data.py
~~~

完整脚本目录共 10 个模块。mps_resume.py 是可选 --checkpoint 入口的依赖；仅使用 HF 权重时不需要训练 PT。保留 BGR、48×320、归一化及模型专属 color-config.json。不要将通用 RGB 图片处理器的输出当作已测流水线的等价结果。

## 所有历史训练检查点仓库

建议另建模型归档仓库，以 versions/逻辑条目/原检查点相对路径 保存，随附该条目三份模型说明和已有校验文件。保持 epoch、history revision、best、latest 及 alias 的关系，不将不同阶段互相覆盖。

| 文件形式 | 应保留的文件与含义 |
|---|---|
| Paddle 训练检查点 | 同前缀 .pdparams、.pdopt、.states；缺 .states 的 best_model 副本只作权重别名 |
| PyTorch 训练检查点 | 每轮 .pt 与 .pt.sha256；模型、Adam、配置等字段以原 schema 为准 |
| 旧 Torch v1 | 保留原状态；缺完整 RNG/合同/早停信息，不宣称精确恢复 |
| 新 Torch v2 | 配套实际数据身份、训练合同、RNG、源码及最佳模型引用；变更训练阶段使用显式权重初始化 |
| Paddle 静态推理导出 | 保留 .json/.pdiparams 等实际导出文件，不当作完整训练检查点 |
| HF 推理导出 | config、preprocessor、safetensors；训练 Adam 在原 .pt 中另存 |
| 官方基座 | 保留上游 ID、revision、SHA 与许可来源，标注未修改或作为基座 |
| 配置/无权重记录 | 随文档归档，清楚标记无训练权重 |

原模型私有清单列出 120 个实际权重路径及所有配套文件。文档目录本身不复制这 30GB 级别的实验工件。

## 数据集仓库

真实数据、合成数据、自动草稿和评测材料使用各自的数据卡。源目录中的全部图片、有效监督子集、排除项、后验变换和相同父图的颜色视图分别保留身份。

ImageFolder 的 metadata.jsonl 只是各数据卡给出的待执行适配约定。本次没有生成 Arrow/Parquet 或可直接 load_dataset 的远程仓库。转换前以实际 manifest、最后人工审核事件和 train/val/test 列表选择行；val 可映射为 validation。原始 1482 张父图不能全部标成已审核，1433 条草稿不能当真值，截断的 legacy 训练文件不能冒充完整数据。

旧评测 57 张中 22 张与当前真实父集重复，31 张来自 644 条 legacy 测试集；P02D 是已有区域的后验变换。它们不能与父集拼接成独立测试规模。颜色 v1 的跨划分重复已在 v2 excluded 标记中处理，原文件仍保留作历史记录。

## 本地文件定位与发布目录

可发布目录只包含 README 文档。完整绝对源路径、字节数及已有 SHA 位于本地工作目录的 models/model-catalog.json、models/private-file-inventory.jsonl、datasets/dataset-catalog.json 和 audit/scope-audit.json；这些私有清单单独保留，用来找到要上传的文件。

旧远端模型只有历史记录，须取得实际文件并核对相应来源后才能作为权重上传。训练日志、原始 provenance 和环境快照可能包含本机目录信息；选入公开实验材料时使用已整理的说明与相对路径索引。

仓库名与发布许可由发布者填写。模型基座许可、附带代码、字体与数据来源分别说明；本次不替它们指定统一许可，也没有执行上传。
"""

layout_en = """# Hugging Face Publication Layout and File Selection

## Recommended inference model repository

Use the three recommended model cards. From inference package v2, place the HF files originally inside model/ at the repository root, together with the color configuration and complete scripts directory. This is the layout assumed by the documented repository-root loader.

~~~text
README.md
README.zh-CN.md
README.en.md
config.json
preprocessor_config.json
model.safetensors
color-config.json
scripts/
  mps_predict.py
  mps_resume.py
  mps_ocr.py
  ctc_tokens.py
  proposals.py
  colors.py
  color_experiments_generic.py
  color_experiments_localize.py
  real_metrics.py
  evaluation_data.py
~~~

There are ten script modules. mps_resume.py supports the optional --checkpoint entry point; default HF inference does not need a training PT file. Preserve BGR input, 48×320 preprocessing, normalization, and the checkpoint-specific color configuration. Generic RGB processing is not the evaluated pipeline.

## Complete training-checkpoint archive

A separate model archive can preserve versions/logical-entry/original-relative-path with the corresponding cards and checksum files. Keep epoch, history revision, best/latest, and alias relationships; retain each stage separately.

| Format | Files and meaning |
|---|---|
| Paddle training checkpoint | Matching .pdparams, .pdopt, and .states; best_model copies without .states are weight aliases |
| PyTorch training checkpoint | Each .pt and its .pt.sha256; preserve the original model/Adam/config schema |
| Legacy Torch v1 | Retain original state; incomplete RNG/contract/early-stop fields do not support an exact-resume claim |
| Torch v2 | Pair actual-data identity, contract, RNG, source snapshot, and best reference; use explicit weight initialization for a new stage |
| Paddle static export | Retain its actual .json/.pdiparams files; these are not full training checkpoints |
| HF inference export | Config, preprocessor, and safetensors; Adam is retained separately in training PT files |
| Official base model | Retain upstream ID, revision, SHA, and attribution; identify unmodified/base artifacts |
| Config-only or weightless record | Archive the documentation with its explicit status |

The private inventory identifies 120 actual weight paths and their companion files. The documentation-only directory does not duplicate the roughly 30GB experiment archive.

## Dataset repositories

Real data, synthetic data, automatic drafts, and evaluation materials have their own cards. Preserve the distinctions between all physical images, eligible supervision, excluded rows, post-hoc transforms, and color views of the same parent.

ImageFolder metadata.jsonl is a proposed adaptation described by the cards. No Arrow/Parquet export or directly loadable remote dataset was created in this task. Select rows using actual manifests, last human-review events, and split lists; val can be mapped to validation. Do not treat all 1,482 parent images as reviewed, automatic drafts as ground truth, or a truncated legacy file as complete training data.

The historical 57-image evaluation includes 22 images shared with the real parent set and 31 examples derived from the 644-example legacy test set. P02D is a post-hoc transform of an existing crop. These relationships do not create additional independent test examples. Color-view v2 marks the v1 cross-split duplicate as excluded while preserving the original history.

## Local inventory and public documentation

The publication directory contains README documents only. Absolute source paths, sizes, and recorded hashes remain in the private working catalogs: models/model-catalog.json, models/private-file-inventory.jsonl, datasets/dataset-catalog.json, and audit/scope-audit.json. Use these local files to locate the actual artifacts for upload.

Historical remote models have records only; actual files and provenance must be obtained before publishing them as weights. Raw training logs, provenance, and environment snapshots can contain local directory information. Use curated documentation and relative-path indexes when selecting public experiment material.

Fill in the repository ID and release license. Base-model licensing, accompanying code, fonts, and dataset provenance are documented separately; this task chooses no blanket license and performs no upload.
"""

for name, text in [('README.zh-CN.md', zh), ('README.en.md', en),
                   ('PUBLISH_LAYOUT.zh-CN.md', layout_zh), ('PUBLISH_LAYOUT.en.md', layout_en)]:
    (ROOT/name).write_text(text)
(ROOT/'README.md').write_text('# OCR 模型与数据集 / Models and datasets\n\n[中文](README.zh-CN.md) · [English](README.en.md)\n\n## 中文\n\n'+ '\n'.join(zh.splitlines()[2:])+'\n\n## English\n\n'+'\n'.join(en.splitlines()[2:])+'\n')
(ROOT/'PUBLISH_LAYOUT.md').write_text('# Hugging Face 发布布局 / Publication layout\n\n[中文](PUBLISH_LAYOUT.zh-CN.md) · [English](PUBLISH_LAYOUT.en.md)\n\n'+layout_zh+'\n\n'+layout_en)

if PUBLIC.exists():
    raise FileExistsError('Preserve the previous public documentation; use a new output version')
PUBLIC.mkdir()
for name in ['README.md','README.zh-CN.md','README.en.md','PUBLISH_LAYOUT.md','PUBLISH_LAYOUT.zh-CN.md','PUBLISH_LAYOUT.en.md']:
    shutil.copy2(ROOT/name,PUBLIC/name)
copied=[]
for group in ['models','datasets']:
    for directory in sorted((ROOT/group).iterdir()):
        if not directory.is_dir() or not (directory/'README.md').is_file():
            continue
        for filename in ['README.md','README.zh-CN.md','README.en.md']:
            source=directory/filename
            if not source.is_file():
                raise RuntimeError('Missing translated card: '+str(source))
            text=source.read_text()
            if not text.startswith('---\n'):
                metadata=dict(language=['zh','en'],tags=['ocr','experiment-archive'])
                if group=='datasets':
                    metadata['task_categories']=['image-to-text']
                    metadata['pretty_name']=directory.name
                text='---\n'+yaml.safe_dump(metadata,sort_keys=False,allow_unicode=True)+'---\n\n'+text
            target=PUBLIC/group/directory.name/filename
            target.parent.mkdir(parents=True,exist_ok=True);target.write_text(text)
            copied.append(target.relative_to(PUBLIC).as_posix())
    entries=[d for d in sorted((PUBLIC/group).iterdir()) if d.is_dir()]
    index='# '+('模型与版本 / Models and versions' if group=='models' else '数据版本 / Dataset versions')+'\n\n'
    index+='[总目录 / Main index](../README.md)\n\n'
    index+='\n'.join('- ['+d.name+']('+d.name+'/README.md) · [中文]('+d.name+'/README.zh-CN.md) · [English]('+d.name+'/README.en.md)' for d in entries)+'\n'
    (PUBLIC/group/'README.md').write_text(index)

summary=dict(public_directory=str(PUBLIC),local_logical_versions=models['counts']['logical_versions'],
             actual_weight_paths=models['counts']['checkpoint_weight_paths'],
             unique_weight_blobs=models['counts']['unique_recorded_weight_blobs'],
             dataset_entries=len(datasets['datasets']),card_markdown_files=len(copied),
             source_files_modified=False,weights_or_data_copied=False,uploaded=False)
(ROOT/'public-build-result.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps(summary,ensure_ascii=False,indent=2))
