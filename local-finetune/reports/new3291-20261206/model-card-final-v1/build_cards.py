from pathlib import Path
import json
OUT=Path(__file__).parent
ROOT=OUT.parent
result=json.loads((ROOT/'selected-release-v1/local-model-result.json').read_text())
assert result['candidate']=='reviewed3291-average-e02-e03-v1' and result['val']['accepted_exact']==572 and result['final_test']['all_test']['accepted_exact']==620
ZH=r'''# 验证码OCR：e2/e3平均模型与固定颜色业务管线

[English](README.en.md) · [代码](https://github.com/VanGong1999/captcha-ocr-finetune-toolkit) · [数据](https://huggingface.co/datasets/gong0907/tax-invoice-captcha-datasets)

**最佳标准HF根模型已公开并完成匿名文件验收。** 固定部署权重版本为`0bedb76d98eac48504414002fb915a8f0c8e0707`；当次验收覆盖根目录14个部署文件，含8个safetensors分片、标准index、config、字表/预处理配置、pipeline配置与许可说明。历史模型档案仍在分批上传，不能把根模型验收理解成全部history已完成远端验收。本模型卡会在后续文档commit中加入；固定权重revision不因卡片更新而改变。

## 模型、任务与选择

当前模型ID为`reviewed3291-average-e02-e03-v1`：同一训练轨迹epoch002与epoch003的可训练参数等权平均。它是PP-OCRv5文字识别架构的PyTorch/Transformers模型，不是聊天模型或LoRA。参数数量19,258,411（约19.26M）；state含544个张量，主要为FP32权重，另含整数/运行统计buffer。8个标准safetensors分片合计77,315,132字节，约77.3MB。字表3635类**包含CTC blank id0**。

输入是原始验证码图及真实题目。输出包括完整文字、逐字颜色、按题目组装的答案、状态与所选视图。`all`取全部字；显式`black`只取真正黑字；旧`requested_colors=['black']`是ALL通道别名。公开数据保留raw字段与规范派生字段；当前真实题目中没有literal-black分母，不能由合成/等价性测试宣称真实BLACK题目准确率。

候选选择只使用同一3501TRAIN做各候选自己的校准，并在冻结594VAL比较：业务accepted exact优先，其次full exact，再比更低full CER。e2与e2/e3平均均为572/594业务、544/594全文；平均模型CER为0.0162939297，低于e2的0.0166134185，按既定tie-break选中。e1/e2平均为566/594业务、536/594全文。五轮训练与两个预先限定平均候选均保留，没有根据最终TEST再选择参数。

## 评测结果：全文与业务答案分开

| 数据角色 | n | 全文exact | 全文CER | accepted业务exact | 比率 |
|---|---:|---:|---:|---:|---:|
| 旧保留基线，同一开发VAL | 594 | 520 | 0.027157 | 557 | 93.77% |
| 最终平均模型，开发VAL | 594 | 544 | 0.016294 | 572 | 96.30% |
| 锁后全部TEST | 655 | 592 | 0.021159 | 620 | 94.66% |
| 历史来源TEST | 172 | 150 | 0.024892 | 160 | 93.02% |
| 新留出TEST | 483 | 442 | 0.019794 | 460 | 95.24% |

开发VAL多15个正确业务答案，相当于+2.53个百分点；这不是官网成功率。最终TEST全体coverage为654/655=99.85%，新483为482/483=99.79%；拒答/错误仍保留在分母。严格计分对ASCII做大写规范化，汉字保留；全文exact和字符编辑率不能替代完整业务答案exact。1条VAL空truth没有删除；两条疑似VAL标注问题仅记录为未确认，truth改动0，未用删除分母或改色来提高成绩。

| 题目模式 | VAL n | 全文 / 业务命中 | TEST n | 全文 / 业务命中 |
|---|---:|---:|---:|---:|
| all | 282 | 270 / 270 | 295 | 284 / 284 |
| blue | 180 | 163 / 175 | 206 | 176 / 190 |
| red | 129 | 108 / 124 | 147 | 127 / 140 |
| yellow | 3 | 3 / 3 | 7 | 5 / 6 |

完整TEST业务Wilson95区间约92.66%—96.13%；新483约92.96%—96.81%。这些是基于近似独立样本的描述性区间，没有消除模型辅助审核、同站点相关性或重复开发选择的偏差。黄色样本很少，不能由3/3宣称该模式已解决。

## 数据、曝光与一次性锁定

真实原图4773张=旧1482+新3291；4750 reviewed=旧1471+新3279，另23 unreadable。固定TRAIN/VAL/TEST为3501/594/655；TRAIN派生为3501完整视图+3497掩膜=6998记录，VAL仍594原图，派生训练数据没有TEST监督行。新旧像素父组不交叉，派生视图不跨split。

新标签是模型预填加人工审核，**不是独立盲测**。此前辅助校准的61张全部TRAIN-only。历史172含已曝光/参与开发材料，特别是旧59；历史172与新483分别报告，不将655称为全新盲测。新483也保留模型辅助标注偏差。

先锁定唯一模型、字表、BGR预处理、decoder、颜色配置、源码及数据，再执行一次最终TEST。锁SHA256为`8bbfdd189755494e0e70155d52e90f674e05f4ef24b613d40689f1377421ca06`，TEST receipt记录`test_evaluations=1`、`parameters_fitted_on_test=false`。此后没有以TEST成绩调参。数据集已匿名验收的固定revision为`c92e31204d758c6ad213cbef20b019f04cbf51b7`，默认current为3个Parquet；完整历史与不可读在4个连续gzip分片内。图像bytes和所有raw/派生metadata均保留。

## 正确使用：标准HF加载与统一业务脚本

根目录采用标准HF sharded布局，`AutoModelForTextRecognition.from_pretrained`会读取index与分片。它加载识别网络；按题目输出业务答案还需本代码仓库中的固定解码/颜色管线。HF根14文件不包含运行脚本，下面从代码仓库调用。

```bash
git clone https://github.com/VanGong1999/captcha-ocr-finetune-toolkit.git
cd captcha-ocr-finetune-toolkit
python3.12 -m venv .venv-mps
source .venv-mps/bin/activate
python -m pip install -r local-finetune/requirements-mps.lock.txt
```

`requirements-mps.lock.txt`是实际成功环境的完整freeze；独立fresh环境重装的验收尚待单独receipt，不能把freeze文件存在说成fresh安装已测试。它与含Arrow的数据准备环境分开；按实际平台选择可用wheel，不把环境目录跨平台复制。

```python
from huggingface_hub import snapshot_download
from transformers import AutoModelForTextRecognition
model_dir = snapshot_download(
    'gong0907/tax-invoice-captcha-ocr',
    revision='0bedb76d98eac48504414002fb915a8f0c8e0707',
    allow_patterns=['config.json', 'preprocessor_config.json',
                    'pipeline-config.json', 'model*.safetensors',
                    'model.safetensors.index.json', 'MANIFEST.json', 'LICENSES/**'],
    local_dir='downloads/selected-model',
)
model = AutoModelForTextRecognition.from_pretrained(model_dir, local_files_only=True)
```

只需日常推理时，不下载全部历史blob。然后使用自己的本地图片与题目：

```bash
python local-finetune/scripts/full_data_predict.py \
  --model downloads/selected-model \
  --pipeline-config downloads/selected-model/pipeline-config.json \
  --image "$IMAGE_PATH" --prompt "请输入蓝色文字" --device cpu
```

有已验证的Apple Silicon环境可显式用`--device mps`。不要让未知题目静默变BLACK；不认识的prompt会报错，须人工核对。未经核验，不把通用processor的RGB/resize默认值套到本模型。

**锁定预处理契约：** OpenCV原始uint8 BGR；固定高48，按比例宽`min(320, ceil(48*w/h))`，OpenCV resize；float32、CHW、`x/127.5-1`；在规范化空间右侧补0至`[3,48,320]`。保留实际resize宽供字符跨度定位。颜色定位使用原图BGR与HSV，不能把RGB数组误当BGR。统一脚本保留full/masked概率与CTC对齐、TRAIN颜色配置和拒答策略；单独网络前向不是完整业务结果。

## 实际训练与部署验证

本轮从已训练父模型出发，仅依据TRAIN新增字符“抉”，扩展3634→3635输出类，旧训练行及非head状态逐张量保留。全参数AdamW，FP32 MPS、batch8、base LR1e-5、weight_decay1e-4、clip5、冻结BN运行统计；计划8轮，patience3，实际5轮正常早停。平均只处理同轨迹286个可训练参数张量；258个一致buffer继承，不平均Adam/RNG。

导出器逐项比较全部冻结594VAL的`full_text/full_colors/answer/status/selected_view`。它按冻结VAL身份工作，也保留原111样本回归，不再把111写死成所有数据集的大小。独立CLI在checkout以外、移除PYTHONPATH后通过同例比对；本地captcha API同样五字段一致。标准HF分片的544个张量字节与所选权重完全相同，CPU严格重载与零输入bitwise检查通过；这些证明序列化/调用契约，不能替代准确率测试。

M4 MPS、threads2、32个唯一合成图×10=320次业务样本，warmup3后的完整管线测得：

| batch | 阶段累计每图mean / p95 | batch mean | wall吞吐 |
|---:|---:|---:|---:|
| 1 | 27.962 / 31.359ms | 27.997ms | 35.715图/秒 |
| 8 | 19.519 / 20.795ms（均摊） | 156.267ms | 51.193图/秒 |

冷调用分别约3461ms、2008ms。计时含图像解码、预处理、前向、CTC与颜色业务后处理，不含文件读取、网络或官网交互；不是准确率测试，更不是官网吞吐承诺。batch8均摊时间不是单个独立请求延迟。

全部Metal/native-layout候选均已完成有界实测并结束：没有自写算子/fused优化器通过速度与完整训练一致性门槛；channels_last也没有端到端收益。保留native NCHW与推理batch8。旧dense/compact/layout速度与上述完整业务管线的计时口径不同，不混为一项“加速”。

## 历史档案、恢复与许可边界

根目录只代表当前部署模型。全部保留模型版本、逐轮参数、官方起点、平均权重、静态导出、探针和仅配置条目必须按各自role阅读；配置或恢复证明不冒充已训练业务模型。history远端上传仍在进行，使用已验收的版本索引与revision再按需恢复，不假设所有历史文件已经可下载。

此平均模型是weights-only，不含Adam、完整RNG或原训练resume合同；不能直接用于严格resume。完整原训练检查点及所有中间原件已在本地保留；公开归档使用经过校验的tensor-only格式和源SHA追踪，私人pickle/路径/优化器状态不直接暴露。公开数据做过保真语义投影，重建后是新的数据身份；新run可以warm-start，不承诺复现私人合同的逐位续训。

上游许可说明见[LICENSES/PaddleOCR-Apache-2.0.txt](LICENSES/PaddleOCR-Apache-2.0.txt)。代码仓库的MIT范围、真实图片/标注、字体与其他第三方素材应分别确认；不把代码许可证自动套到数据或所有上游权重。root数据与模型分开发布，GH不含真实数据/权重。

**实际边界：官网真实业务driver尚未对新模型完成端到端验收。** 本地captcha建议/API或dry-run通过不表示真实票据验真成立。本卡不提供票据字段、会话、密钥或服务器地址，也不把本地OCR准确率写成官网成功率。
'''
EN=r'''# CAPTCHA OCR: epoch02/03 mean with a fixed color-answer pipeline

[中文](README.zh-CN.md) · [Code](https://github.com/VanGong1999/captcha-ocr-finetune-toolkit) · [Dataset](https://huggingface.co/datasets/gong0907/tax-invoice-captcha-datasets)

**The standard HF deployment root is public and has passed anonymous file verification.** Pin weights to`0bedb76d98eac48504414002fb915a8f0c8e0707`. That check covers14 root deployment files: eight safetensors shards, the standard index, model and vocabulary/preprocessing configs, the pipeline config and a license notice. Historical model archives are still being uploaded in batches. Verification of the deployment root does not establish completion of every history upload. This card is prepared for a later documentation commit; its revision may differ from the fixed weight revision.

## Model, task and selection

The selected candidate is`reviewed3291-average-e02-e03-v1`, an equal mean of trainable parameters from epoch002 and epoch003 of one verified training trajectory. It is a PP-OCRv5 recognition architecture implemented through PyTorch/Transformers, rather than a conversational model or LoRA adapter. There are19,258,411 trainable scalar parameters, approximately19.26M. The state contains544 tensors: primarily FP32 weights plus running-statistic/integer buffers. The eight standard safetensors shards total77,315,132 bytes, approximately77.3MB. The3,635 output classes **include CTC blank id0**.

Inputs are an original CAPTCHA image and its actual displayed question. The complete pipeline returns full text, character colors, the requested answer, review/acceptance status and the selected view. ALL selects every character; explicit BLACK selects genuinely black characters. In the legacy collector,`requested_colors=['black']` encoded ALL. Public data retains original raw fields separately from canonical derived fields. There are no literal-BLACK questions in the current real evaluation population, so synthetic or parity tests do not establish a real BLACK-question accuracy.

Selection used the same3,501 TRAIN originals for each candidate's own calibration and the frozen594 VAL originals for comparison. Accepted complete business-answer exact match came first, then full-text exact match, then lower full-text CER. Epoch2 and the epoch2/3 mean both achieve572/594 business and544/594 full-text exact. The mean's CER,0.0162939297, is lower than epoch2's0.0166134185, so the predeclared tie-break selects it. The epoch1/2 mean reaches566/594 business and536/594 full text. All five trained epochs and both bounded mean candidates are retained. Final TEST performance did not determine another parameter choice.

## Results: full OCR and complete requested answers are distinct

|Population/role|n|Full exact|Full CER|Accepted business exact|Business rate|
|---|---:|---:|---:|---:|---:|
|Retained baseline, same development VAL|594|520|0.027157|557|93.77%|
|Selected mean, development VAL|594|544|0.016294|572|96.30%|
|All post-lock TEST|655|592|0.021159|620|94.66%|
|Historical-source TEST|172|150|0.024892|160|93.02%|
|New held-out TEST|483|442|0.019794|460|95.24%|

The development improvement is15 additional correct business answers, or2.53 percentage points. It is not a website success-rate measurement. Overall TEST coverage is654/655,99.85%; new483 coverage is482/483,99.79%. Rejections and errors remain in the denominator. Scoring canonicalizes ASCII case to uppercase while retaining Chinese characters. Full-text exact match and character edit rate do not replace complete-answer exact match. One empty VAL truth remains included. Two suspected VAL annotation issues were recorded as unconfirmed; zero truths were changed and no rows/colors were removed to improve the score.

|Requested mode|VAL n|Full / business correct|TEST n|Full / business correct|
|---|---:|---:|---:|---:|
|all|282|270 /270|295|284 /284|
|blue|180|163 /175|206|176 /190|
|red|129|108 /124|147|127 /140|
|yellow|3|3 /3|7|5 /6|

The descriptive95% Wilson interval is approximately92.66%–96.13% for all TEST and92.96%–96.81% for new483. Such intervals assume approximately independent observations. They do not remove model-assisted annotation bias, same-site correlation or repeated development selection. Yellow has very few examples;3/3 VAL is insufficient to establish that the mode is solved.

## Data, exposure and the single locked test

There are4,773 original real images:1,482 historical and3,291 new. Of these,4,750 are reviewed/readable (1,471 historical plus3,279 new), and23 are unreadable. Frozen TRAIN/VAL/TEST sizes are3,501/594/655. Training uses3,501 original full views plus3,497 admitted masks, producing6,998 training records. VAL remains594 original images; the derived training package has no TEST supervision rows. Old/new pixel-parent groups do not overlap and derived views do not cross split boundaries.

New labels are model-assisted human review, **not independent blind annotation**. The61 examples previously used for assisted calibration are TRAIN-only. Historical172 includes development-exposed material, especially old59. Report historical172 and new483 separately; do not describe all655 as a fresh blind test. New483 also retains the limitations of assisted labels.

One model/vocabulary/preprocessing/decoder/color/source/data closure was locked before one final TEST evaluation. Its SHA256 is`8bbfdd189755494e0e70155d52e90f674e05f4ef24b613d40689f1377421ca06`. The receipt records`test_evaluations=1` and`parameters_fitted_on_test=false`. TEST results did not trigger subsequent tuning. The dataset's anonymously verified fixed revision is`c92e31204d758c6ad213cbef20b019f04cbf51b7`. The default current configuration is three Parquet files; complete history and unreadables reside in four contiguous gzip shards. Original PNG bytes and all raw/derived metadata are retained.

## Use the standard HF loader and the unified business runtime

The repository root follows standard HF sharded conventions. `AutoModelForTextRecognition.from_pretrained` reads the index and shard set. It loads the recognition network. Complete question-conditioned answers additionally require the fixed decoder/color code from the code repository. The14-file HF root does not ship runtime scripts, so the CLI below is called from the code checkout.

```bash
git clone https://github.com/VanGong1999/captcha-ocr-finetune-toolkit.git
cd captcha-ocr-finetune-toolkit
python3.12 -m venv .venv-mps
source .venv-mps/bin/activate
python -m pip install -r local-finetune/requirements-mps.lock.txt
```

The lock records the complete environment actually used successfully. Fresh-environment installation has not yet received its separate verification receipt; an existing freeze is not evidence of a tested clean installation. Keep the Arrow/data-preparation environment separate. Select wheels for the actual platform instead of copying environment directories between platforms.

```python
from huggingface_hub import snapshot_download
from transformers import AutoModelForTextRecognition
model_dir = snapshot_download(
    'gong0907/tax-invoice-captcha-ocr',
    revision='0bedb76d98eac48504414002fb915a8f0c8e0707',
    allow_patterns=['config.json', 'preprocessor_config.json',
                    'pipeline-config.json', 'model*.safetensors',
                    'model.safetensors.index.json', 'MANIFEST.json', 'LICENSES/**'],
    local_dir='downloads/selected-model',
)
model = AutoModelForTextRecognition.from_pretrained(model_dir, local_files_only=True)
```

Routine inference need not download every historical blob. Apply the complete pipeline to your own local image and its actual question:

```bash
python local-finetune/scripts/full_data_predict.py \
  --model downloads/selected-model \
  --pipeline-config downloads/selected-model/pipeline-config.json \
  --image "$IMAGE_PATH" --prompt "请输入蓝色文字" --device cpu
```

Use`--device mps` explicitly in an already validated Apple Silicon environment. Unknown questions fail for human review instead of silently becoming BLACK. Preserve the validated input contract rather than applying a generic processor's RGB/resize defaults.

**Preprocessing:** original OpenCV uint8 BGR; height48; proportional width`min(320, ceil(48*w/h))`; OpenCV resize; float32 CHW with`x/127.5-1`; normalized-space zero padding on the right to`[3,48,320]`. Retain the actual resized width for character-span localization. Color localization uses the original BGR image and HSV, so an RGB array cannot be substituted as BGR. The unified script retains full/masked probabilities, CTC alignment, the TRAIN-fitted color configuration and rejection policy. A raw network forward pass is not the complete business answer.

## Training and actual deployment checks

The stage starts from a trained parent. Only TRAIN introduced the unsupported character 抉, expanding3,634 to3,635 classes while preserving previously trained classifier rows and all non-head tensors. Full-parameter AdamW used FP32 MPS, batch8, base LR1e-5, weight decay1e-4, clip5 and frozen BN running statistics. Eight epochs were planned, patience was3, and normal early stopping ended after five. The mean combines286 trainable parameter tensors from the same trajectory and inherits258 identical buffers; it does not average or export Adam/RNG.

The exporter compared`full_text/full_colors/answer/status/selected_view` across every frozen594 VAL image. Its count comes from the frozen VAL identities, with the historical111-image regression retained. An outside-checkout CLI run with PYTHONPATH removed matched the same example. The local captcha API matched all five fields too. All544 tensors in the standard HF shards are byte-identical to selected weights; strict CPU reload and a bitwise zero-input probe passed. These checks establish serialization/calling compatibility, not another accuracy measurement.

A complete-pipeline synthetic benchmark used M4 MPS, two threads,32 unique images repeated10 times (320 business samples) and three warm-up batches:

|Batch|Summed phase mean /p95 per image|Mean batch latency|Wall throughput|
|---:|---:|---:|---:|
|1|27.962 /31.359ms|27.997ms|35.715 images/s|
|8|19.519 /20.795ms, amortized|156.267ms|51.193 images/s|

Cold calls were approximately3,461ms and2,008ms. Timing includes image decoding, preprocessing, network inference, CTC and color-answer postprocessing, excluding file reading, networking and website interaction. It is not an accuracy test or website throughput claim. Batch8 amortized time is not the latency of an independent single request.

All bounded Metal/native-layout experiments are closed. No custom kernel or fused optimizer passed both speed and complete-step consistency gates; channels_last had no end-to-end benefit. Native NCHW and inference batch8 remain selected. Earlier dense/compact/layout measurements have different scopes and must not be mixed with complete business-pipeline timing.

## History, recovery and rights

The root represents the selected deployment model. Retained versions, per-epoch parameters, official bases, means, static exports, probes and configuration-only records must retain their distinct roles. A configuration or resume proof is not a completed application model. History uploads remain in progress; use a verified version index/revision when available, without assuming every archived artifact is already downloadable.

This mean is weights-only: no Adam, full RNG or original resume contract. It cannot directly perform strict training resume. Complete original training checkpoints and intermediates remain preserved locally. Public archives use verified tensor-only formats and source-SHA lineage rather than exposing private pickle metadata, paths or optimizer state. Projected public data also has a new identity; warm-start a new run rather than promising bitwise continuation of a private contract.

The upstream notice is [LICENSES/PaddleOCR-Apache-2.0.txt](LICENSES/PaddleOCR-Apache-2.0.txt). Treat code MIT scope, real images/labels, fonts and other third-party assets separately. A code license does not automatically license data or all upstream weights. Models/data are distributed through HF; GitHub holds code, not real datasets or weights.

**The actual official-site business driver has not completed a new end-to-end acceptance with this model.** A local captcha suggestion/API or dry run does not authenticate a real invoice. No private business fields, sessions, credentials or infrastructure addresses are documented here; local OCR accuracy is not relabeled as website success.
'''
front='''---
language:
- zh
- en
library_name: transformers
pipeline_tag: image-to-text
tags:
- pp-ocrv5
- ctc
- captcha
- character-color
- pytorch
- mps
---
'''
(OUT/'README.zh-CN.md').write_text(ZH)
(OUT/'README.en.md').write_text(EN)
(OUT/'README.md').write_text(front+ZH+'\n---\n\n'+EN)
print(json.dumps({'written':['README.md','README.zh-CN.md','README.en.md'],'zh_chars':len(ZH),'en_words':len(EN.split()),'model_revision':'0bedb76d98eac48504414002fb915a8f0c8e0707'},ensure_ascii=False))
