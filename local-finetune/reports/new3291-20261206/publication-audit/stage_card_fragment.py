def write_cards(output,summary,versions):
    output=Path(output)
    yaml='''---
language:
- zh
- en
task_categories:
- image-to-text
tags:
- captcha
- optical-character-recognition
- character-color
- model-assisted-annotation
configs:
- config_name: current
  default: true
  data_files:
  - split: train
    path: data/train/**
  - split: validation
    path: data/val/**
  - split: test
    path: data/test/**
---
'''
    zh='''# 发票查验验证码数据：全部新旧标注与历史档案

[English](README.en.md) · [数据schema](SCHEMA.md) · [来源与许可](DATA_PROVENANCE.md)

本仓库保存本项目此前爬取并标注的全部验证码及新3291批次，包含真实原图、完整文字、逐字颜色、题目模式、目标答案、必要审核事件与历史划分。当前唯一原图4773张：4750条reviewed监督样本（旧1471、新3279），23张不可读（旧11、新12）。旧新原图无交集。原图内容完整保留，私有原响应、票据字段和会话内容未进入此包。

## 当前训练与评测划分

|划分|旧图|新图|合计|
|---|---:|---:|---:|
|train|1188|2313|3501|
|validation|111|483|594|
|test|172|483|655|

23张不可读原图独立保存在unreadable/，不混入监督split；文字和答案为null、颜色为空，并保留原划分及审核状态。当前有效监督空答案为{empty}条；不可读的null不是有效空字符串答案。完整文字/逐字颜色对齐计数：{alignment}。

新3291最初以采集测试角色取得，在明确授权新训练后按父图像素分组、固定seed 20261206分成新train/val/test；原有旧图划分不改。已经用于辅助模型校准的61张全部进入train，不是留出测试。新483张test仅供模型/管线锁定后的最终一次评估；这份数据包不报告模型准确率，也不将数据公开等同于实际测试已完成。

整个新批次经过模型预填加人工审核，属于模型辅助审核数据，不能称独立盲测。旧172 test包含已参与过开发/检查的历史数据，尤其旧59张已曝光；旧172与新483应单独报告，不把它们合称655张全新盲测。历史版本中同一图片可能曾被称test或用于审核；当前分割不会抹去这种接触史。

## 读取当前ImageFolder

仅data/下的current配置是默认监督集，archive/与unreadable/均不是默认训练输入。数据卡的current配置只指向data/train、data/val、data/test。远端发布状态由实际仓库访问与commit核对，不由本卡预先宣称。

```python
from huggingface_hub import snapshot_download
from datasets import load_dataset
local = snapshot_download(
    "gong0907/tax-invoice-captcha-datasets", repo_type="dataset",
    allow_patterns=["data/**", "README.md", "SCHEMA.md"],
    # 可填入已发布commit作为revision，固定数据版本。
)
data = load_dataset("imagefolder", data_files={
    "train": local + "/data/train/**",
    "validation": local + "/data/val/**",
    "test": local + "/data/test/**",
})
```

每个split的metadata.jsonl以file_name对应同目录PNG。请同时下载metadata与图片。公开文件清单见files.json与SHA256SUMS.txt；清单不自包含其自身hash。

## 全部历史数据与版本

archive/versions.json逐项列出{versions}个逻辑版本/记录。包含旧父集、早期328监督快照、旧空监督导出、全文审核与颜色修订、模型辅助31/61快照、采集片段、完整新3291冻结源、当前合并和掩膜派生版本，以及所有本地已有合成训练/压力/补充测试版本。没有覆盖旧标签或用新split冒充历史split。

每版本metadata.jsonl保存当时记录及split，review-history.jsonl按原事件顺序保留有意义的标注字段与event_index；model-drafts.jsonl明确为suggested，不是真值。图像以archive/images/<hash前缀>/<sha256>.<ext>跨版本共享。file_name在archive metadata中相对仓库根目录；它不是可直接混入ImageFolder的当前样本行。父图、掩膜、不同颜色视图、重放采样行与不同版本不能相加当新增照片。加权real5保留重复采样行。

合成原图、黑色汉字、颜色均衡、6000/18000训练集、supplemental3000等单列synthetic-captcha域；合成标签并非人工真实站点标签，合成test不证明线上成功率。每版本index.json列生成器/字体名称和已有hash，字体文件没有随包再分发。

旧fpyzm测试644条由完整numeric数组使用原字符/颜色表解码；uint8图按round((x+1)*127.5)还原。原始数组保留在archive/legacy-arrays，状态为bundled_label_not_independently_relabelled，不能称新人工审核。31张与历史57图基准重合；与旧模型训练的独立性未知。截断旧train数组仅作incomplete-truncated-array档案保留，不构成完整训练集。metadata-only外部标签记录没有图片，不宣传100000可用图像。

历史16个公开文档裁剪及P02D后验变换使用独立public-document-benchmark域，只作OCR研究档案，不计入4773验证码；P02D不是新独立样本。所有来源与权利边界见DATA_PROVENANCE.md。

## 字段与题目语义

text保留图片从左到右完整文字和原大小写；colors逐字符对齐。target_mode/requested_modes取all、black、red、blue、yellow或unknown；all=全部文字，black=真正黑字，未知提示不以black兜底。source_prompt有原始提示文字时保留；历史图没有可核实提示时为null，不伪造题目。

保留id、image_sha256、parent_id、data_version、split/source_original_split、status/included、label_source、reviewed_at、captured_at、view及exposure等必要字段。labels和完整provenance没有原封复制；绝对路径、proposal_provenance、完整网址查询、HTTP/session、私人票据字段、密钥及概率cache均已从公开字段投影中排除。完整私有来源仍保留本地，公共index只记录元数据SHA或版本ID。

本仓库不报告新模型成绩。权重与所有历史模型档案：[HF模型](https://huggingface.co/gong0907/tax-invoice-captcha-ocr)。代码：[GitHub](https://github.com/VanGong1999/tax-invoice-captcha-ocr)。各链接的实际创建/公开状态需以Hub/GitHub为准。
'''.format(empty=summary['empty_reviewed_answers'],alignment=json.dumps(summary['label_alignment_counts'],ensure_ascii=False),versions=len(versions))
    en='''# Invoice-verification CAPTCHA datasets: all old/new annotations and historical versions

[中文](README.zh-CN.md) · [Schema](SCHEMA.md) · [Provenance and terms](DATA_PROVENANCE.md)

This archive retains every previously crawled and annotated CAPTCHA in this project together with the new3291 batch: original images, complete text, character colors, prompt modes, answers, meaningful review events and historical split lineage. There are 4,773 unique current originals: 4,750 reviewed examples (1,471 historical + 3,279 new) and 23 unreadable examples (11 historical + 12 new). The old/new image sets do not overlap. Private invoice fields, HTTP responses and session material are excluded.

## Current splits and exposure

|Split|Historical|New|Total|
|---|---:|---:|---:|
|train|1188|2313|3501|
|validation|111|483|594|
|test|172|483|655|

Unreadables remain in unreadable/ outside supervision, with null text/answer and empty colors, retaining their original split and review status. There are {empty} reviewed empty-string answers; null unreadable labels are a separate concept. Text/color alignment counts: {alignment}.

The new batch was originally collected under a test/review role and was subsequently authorized for training. Its parent pixel groups were split using seed 20261206, while historical image splits were preserved. The 61 examples previously used for assisted calibration are forced into train. The new 483 test examples are reserved for a single final evaluation after model and pipeline locking. This dataset package publishes no model scores and does not claim that evaluation has happened.

New annotations are model-assisted human review, not independent blind labels. Historical172 includes previously examined/development-exposed material, particularly the old59 set. Report historical172 and new483 separately; do not describe all655 as a new blind test. Historical roles and prior exposure remain visible in archived versions.

## Load current ImageFolder

Only data/ is the default supervised dataset. The current dataset-card configuration restricts files to data/train, data/val and data/test; archive/ and unreadable/ must not be automatically mixed into training.

```python
from huggingface_hub import snapshot_download
from datasets import load_dataset
local = snapshot_download(
    "gong0907/tax-invoice-captcha-datasets", repo_type="dataset",
    allow_patterns=["data/**", "README.md", "SCHEMA.md"],
    # Set revision to an actually published commit for reproducibility.
)
data = load_dataset("imagefolder", data_files={
    "train": local + "/data/train/**",
    "validation": local + "/data/val/**",
    "test": local + "/data/test/**",
})
```

Each split's metadata.jsonl file_name points to a PNG in the same directory. Download images and metadata together. files.json and SHA256SUMS.txt cover public file bytes; the checksum lists do not hash themselves. Publication availability is verified by the publisher against actual commits, not asserted by this prepared card.

## Historical archive

archive/versions.json indexes {versions} logical versions or records: the real parent set, initial328-reviewed snapshot, empty-supervision export, full reviewed and color-corrected versions, assisted31/61 snapshots, collection fragments, the frozen full new3291 source, current merged/masked versions, and all retained synthetic training/stress/supplemental-test versions. Historical labels and split assignments remain intact instead of being overwritten with the latest split.

Each version has metadata.jsonl and review-history.jsonl, the latter retaining meaningful fields in original event order with event_index. model-drafts.jsonl is explicitly suggested, never human truth. Shared image content lives under archive/images/<hash-prefix>/<sha256>.<ext>; archived file_name is relative to the repository root. Parent images, masks, color views, repeated weighted sampling rows and snapshots are not additional independent photographs. The real5 archive retains repeated sampling rows.

Synthetic original-style, black-Chinese, balanced-color, 6000/18000 and supplemental3000 sets use a separate synthetic-captcha domain. Synthetic labels are not real-site human annotations, and synthetic test scores would not establish online success. Per-version indexes provide generator/font names and recorded hashes; font binaries are not redistributed.

The complete legacy fpyzm test644 arrays are decoded with the original character/color tables; PNG pixels are reconstructed with round((x+1)*127.5). Original arrays are retained under archive/legacy-arrays. Labels are bundled_label_not_independently_relabelled, not new human review; 31 rows overlap the historical57 benchmark and independence from legacy model training is unknown. The truncated legacy train array is retained only as incomplete material, not a usable complete training set. External metadata-only material has no image archive and is not described as100000 available images.

The 16 public-document OCR crops and post-hoc P02D transform are separately marked public-document-benchmark and are excluded from the4,773 CAPTCHA count; P02D creates no new independent sample. See provenance and rights notes before reuse.

## Semantics, privacy and model links

text retains complete left-to-right text and original case. colors aligns one-to-one with characters where available. target_mode/requested_modes use all, black, red, blue, yellow or unknown: all selects every character, black selects genuinely black characters. Unknown prompts never silently become black. source_prompt is retained when verified; missing historical prompts remain null.

Public records include IDs/hashes, parent/version, current/original split, review/inclusion status, label source, dates, view and exposure. Source dictionaries are rebuilt from a positive field allowlist. Absolute local paths, nested proposal provenance, URL queries, HTTP/session material, private invoice values, keys and probability caches are excluded. Full private provenance remains local; public indexes retain metadata hashes or version identifiers only.

This dataset card contains no new model results. [Model and historical checkpoint archive](https://huggingface.co/gong0907/tax-invoice-captcha-ocr) · [Code](https://github.com/VanGong1999/tax-invoice-captcha-ocr). Verify actual repository availability and release commits when using the links.
'''.format(empty=summary['empty_reviewed_answers'],alignment=json.dumps(summary['label_alignment_counts']),versions=len(versions))
    schema='''# Public record schema / 公开记录结构

Current ImageFolder: file_name is split-local; archive metadata: file_name is relative to repository root. image_sha256 is a SHA256 over exact image-file bytes, not decoded pixels. No private source path is needed to resolve a public image.

|Field|Type / meaning|
|---|---|
|id, data_version|String sample/version identifiers; duplicate IDs can occur as deliberate replay rows|
|file_name, image_sha256|Image location and exact file hash; null for record-only metadata|
|text|Complete original-case text; null for unreadable or unavailable truth|
|colors|Ordered character colors: black/red/blue/yellow/unknown; empty when unavailable|
|answer|Answer for target_mode; empty string is a known empty answer, null means unknown|
|target_mode, requested_modes|Explicit all/black/red/blue/yellow/unknown semantics|
|source_prompt|Verified displayed prompt, or null where unavailable|
|split, source_original_split|Version-specific assignment and known previous/source role|
|status, included|Review/generation/exclusion status and original inclusion flag; inclusion alone does not establish supervision eligibility|
|parent_id, view|Parent/derived-view lineage when recorded|
|label_source|Human, model-assisted, generated, legacy bundled, or explicitly unspecified source|
|reviewed_at, captured_at|Source review/capture date when present|
|evaluation_label, exposure|Model-assisted/development/seen/held-out limitations|
|label_alignment|aligned, not_available, or historical_mismatch; never silently repairs history|
|event_index, source_index|Original review-event order or legacy array row, where applicable|
|source_domain|real-captcha, synthetic-captcha, legacy-captcha-bundled, historical-captcha-evaluation, public-document-benchmark|

Archived incomplete/suggestion metadata must be filtered by status and validated for the intended task. History is not automatically a train set. Source SHA256 values identify the complete private source metadata while exposing none of its private fields. They are not signatures or proof of a license.
'''
    provenance='''# Data provenance, fonts and redistribution notes / 来源、字体与权利说明

Real CAPTCHA source: inv-veri.chinatax.gov.cn, collected for the owner's OCR project. Public fields contain a known source category and prompt, never full request/response/session data. The publisher authorized public distribution; this package does not claim that this authorization establishes third-party copyright ownership or a statutory license. No blanket MIT license is assigned to real images or labels.

真实验证码来自上述官方域。公开授权不被解释为自动取得第三方版权；真实图片和标注不默认MIT。原始来源JSON、私有票据、会话及绝对路径保留在本地，本包仅发布验证码内容及必要字段。

Synthetic generators derive from the ticket-captcha project and local reproducible wrappers. The upstream ticket-captcha code has an MIT notice (copyright2021 yczha); that code license does not automatically cover captured images, model weights or fonts. Each synthetic version's index.json records generator/font names and hashes when existing provenance provides them. Font binaries are intentionally not copied. No unverified font license is invented; consult the font's own distribution terms before regenerating/reusing assets.

合成器代码许可与生成图片、字体的权利分别列明。index中的hash用于定位既存来源，不是许可证。部分版本来源信息未在旧metadata中完整保留，缺失不补造。

Legacy fpyzm numeric arrays originate from the bundled historical project; collection dates, original relabeling and independence from legacy training are unverified. The package retains them as historical bundled data with unspecified redistribution terms, and marks the truncated training file explicitly incomplete. Small legacy numeric tables required to interpret original labels are included with their own hashes.

Public-document benchmark material:16 crops were obtained from publicly available raw.githubusercontent.com-hosted OCR examples (printed, handwriting, table, formula). They are a separate historical research domain, not private invoice PDFs and not additional real CAPTCHAs. The image-level original source metadata is retained locally; public metadata exposes only the known domain and hashes. This package does not assert MIT rights for those examples. P02D is a post-hoc transform of an existing crop.

No invoice PDFs, private invoice identifiers, private HTTP payloads, credentials, model weights or probability caches are included. This card intentionally omits a blanket repository-level license tag. Component rights and known gaps remain explicit; users must apply applicable source terms.
'''
    (output/'README.zh-CN.md').write_text(zh)
    (output/'README.en.md').write_text(en)
    (output/'README.md').write_text(yaml+zh+'\n---\n\n'+en)
    (output/'SCHEMA.md').write_text(schema)
    (output/'DATA_PROVENANCE.md').write_text(provenance)
    (output/'.gitattributes').write_text('*.png filter=lfs diff=lfs merge=lfs -text\n*.jpg filter=lfs diff=lfs merge=lfs -text\n*.npy filter=lfs diff=lfs merge=lfs -text\n')
