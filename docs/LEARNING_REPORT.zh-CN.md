# 新3291微调工作与学习报告
## 从完整原图、CTC训练到颜色答案：最终结果与可复现经验

最终选择为 **epoch002与epoch003参数等权平均**。同一594张开发VAL上，业务正确从保留基线557提升到572（93.77%→96.30%）；锁定后一次655张TEST业务正确620（94.66%），其中历史172为160（93.02%），新483为460（95.24%）。模型辅助审核不是盲测，历史曝光与新来源分开报告。全文区分完整OCR、颜色答案、本地接口与官网真实验真。[E18,E19]

模型标准HF根目录已匿名逐文件验收，revision `0bedb76d98eac48504414002fb915a8f0c8e0707`；数据集revision `c92e31204d758c6ad213cbef20b019f04cbf51b7`的15个传输文件也全部验收。历史模型档案仍分批上传；代码仓库完整source/docs提交由维护者单独核验。官网真实driver尚未完成新模型端到端验收。正文是完成的学习报告，不把这些剩余边界写成已经通过。[E23]

代码：[VanGong1999/captcha-ocr-finetune-toolkit](https://github.com/VanGong1999/captcha-ocr-finetune-toolkit)；模型：[gong0907/tax-invoice-captcha-ocr](https://huggingface.co/gong0907/tax-invoice-captcha-ocr)；数据：[gong0907/tax-invoice-captcha-datasets](https://huggingface.co/datasets/gong0907/tax-invoice-captcha-datasets)。英文全文见 [LEARNING_REPORT.en.md](LEARNING_REPORT.en.md)。原draft保留，不用事后结果改写实验当时状态。

先读1—8节理解训练，9—12节准备复现，13—17节判断结果与失败，18—20节判断下一步。命令是给复现者的模板，本报告编写期间没有重新训练或读取TEST推理。`[E01]`等对应同目录的正向投影证据注册表；不复制私人日志、票据或会话。

---

## 1. 这次究竟在微调什么

本项目是**文字识别OCR + CTC + 颜色业务后处理**。输入是一张验证码图片和网站显示的题目，例如“请输入验证码文字”或“请输入蓝色文字”。OCR网络负责把图像变成沿水平方向的字符分布；CTC解码把它变成文字；业务管线再结合题目、字符位置、颜色和必要的掩膜视图产生答案。[E07,E08]

这里没有把验证码作为一段聊天交给语言模型，也没有训练LoRA或其他低秩适配器。实际训练入口使用`AdamW(model.parameters(), ...)`，从已有PP-OCRv5识别权重继续更新可学习参数；它不是只修改提示词，也不是把模型猜测直接写入真值。冻结BatchNorm运行统计也不等于冻结全部网络。[E04]

当前实验模型的实测输入形状是`[B,3,48,320]`，分类输出为`[B,40,3635]`，参数数量为19,258,411。`B`是批量；40是时序位置数，不是“只能识别40个字”；3635是包含CTC blank的输出类别数。这个模型的结构和输出接口，与大型语言模型的词表、上下文长度和对话训练不是同一套问题。[E10]

整条链可以写成：

~~~text
原图 + 真实题目
   ↓
人工审核：完整文字 + 每个字符的颜色 + 状态
   ↓
冻结原图组与TRAIN/VAL/TEST角色
   ↓
TRAIN原图/派生视图 → OCR logits → log_softmax → CTC loss → 参数更新
   ↓
TRAIN拟合颜色/置信门限，VAL比较候选
   ↓
锁定模型 + 字表 + 预处理 + 解码器 + 颜色配置 + 源码
   ↓
最后才对冻结TEST验收
   ↓
本地OCR与官网真实验真分别验收
~~~

“识字正确”“按颜色取字正确”和“官网返回真实验真结果”是三个不同结论。前两项再高，也不能代替第三项。

## 2. 一张标签应该保存什么

先用一条**完全虚构的教学样本**说明。假设图片从左到右是`林A8河`，颜色依次为`black, blue, blue, red`。

| 字段 | 教学值 | 为什么需要 |
|---|---|---|
| `text` | `林A8河` | 原图完整文字；审核UI/当前训练评估统一ASCII大写，raw历史字段保留原值 |
| `colors` | `["black","blue","blue","red"]` | 与文字逐字符对应，长度必须相等 |
| `requested_modes` | `["blue"]` | 题目要求；不是每个字符的颜色 |
| `answer` | `A8` | 按题目从完整标签计算的业务答案 |
| `status` | `reviewed` | 说明是已审核真值，还是建议、不可读、未审核 |
| `parent_id / image_sha256` | 内容身份 | 识别相同原图、追踪派生视图和防泄漏 |
| `split / exposure` | TRAIN等角色 | 说明允许参与什么，以及是否曾曝光 |

模型建议只是草稿。人工要看完整图片、逐个核对字符和颜色，再确认。不能只确认最终答案而遗漏未被题目要求的其他字符：原图CTC训练仍然需要完整文字；定位颜色也需要知道每一个字符。[E01,E07]

`unreadable`不是“模型不认识”，而是人工不能可靠确认。它应保留原图、状态与原因，未知文字保持`null`。**已知的空答案`""`也不等于不可读**：一张已读清楚的图可能确实没有题目要求的颜色。空目标不能直接喂给当前非空CTC监督训练，但它仍应保留在业务覆盖与评估分母中。[E02,E03,E07]

## 3. ALL与BLACK：最容易把高分做假的语义错误

`all`表示取全部字符；`black`表示只取真正黑色的字符。字符颜色标签中的black从来不应被改成all。前一节的教学样本在ALL模式回答`林A8河`，在BLACK模式只回答`林`，在BLUE模式回答`A8`。[E07]

本项目还必须兼容历史采集格式：旧`requested_colors=["black"]`用black通道代表“全部文字”。这个历史字段是**题目通道的旧编码**，不表示文字真的全是黑色。新的`requested_modes=["black"]`才是显式字面黑色题目。规范解析应优先尊重真实prompt，其次显式模式，最后兼容legacy通道；未知prompt必须报错或人工复核，不能偷偷退回black。[E02,E07]

因此公开数据同时保存：

- `target_mode/requested_modes/answer`：规范化的当前题意和按完整文字、颜色计算的答案。
- `raw_target_color/raw_requested_colors/raw_requested_modes/raw_answer`：未经改写的历史原字段。
- `target_resolution/target_answer_status`：说明采用哪一项证据解析，以及答案是否已知。

这次公开数据语义复核修正了506条错误派生的black模式；另171条原先target已为all、requested_modes仍残留black，一共修正677条派生requested_modes。**原始字段未覆盖，答案改动为0**。当前4750条审核原图的规范题目分布为ALL2192、蓝1495、红1036、黄27，字面BLACK题目为0。[E02]

这不表示图片里没有黑字，更不表示没有训练黑字掩膜。它只表示这批真实题目中没有可据此声称“真实BLACK问法准确率”的独立分母。BLACK的实现测试、掩膜等价性检查与真实题目准确率应分开写。

## 4. 4773张、4750条、6998个视图：三个数字不要混用

| 层次 | 新批次 | 旧批次 | 合计 |
|---|---:|---:|---:|
| 原始真实图片 | 3291 | 1482 | 4773 |
| 最新人工审核可读 | 3279 | 1471 | 4750 |
| 最新不可读 | 12 | 11 | 23 |

新旧批次按文件身份和解码像素检查均没有交集，审核合并后没有跨split像素组。注意审计字段`unique_original_count=4750`指纳入可读监督集合的唯一原图；4773才是加上23张不可读后的真实原图总量。不要把两个字段名近似的数字解释成相互矛盾。[E01]

冻结划分为：

| 来源 | TRAIN | VAL | TEST |
|---|---:|---:|---:|
| 旧1471条 | 1188 | 111 | 172 |
| 新3279条 | 2313 | 483 | 483 |
| 合计 | 3501 | 594 | 655 |

旧角色保留，新图按像素父组、题目模式和是否含汉字分层，使用固定seed20261206安排约70/15/15；分层舍入后得到上述实际计数。不能用随机拆分每一张派生图片的方法替代按原图分组。[E01,E03]

### 为什么一张照片可以出现多个训练视图

训练派生集合包含3501张TRAIN原图完整视图，以及3497个获准的颜色掩膜视图，共6998条TRAIN记录。每个TRAIN父图至多增加一个掩膜；ALL题目的辅助掩膜可使用字面黑字子集，但它只是一个训练任务，**没有把ALL业务题改成BLACK**。4个空掩膜目标未进入非空CTC监督，原图完整视图仍保留。[E03]

VAL仍是594张原图，没有把掩膜副本加成更大的独立验证集；该训练派生版本没有TEST监督行。构建器只用TEST原图像素做跨组重复保护，不解析TEST注释真值。掩膜是从已审核文字、颜色和固定过滤规则派生的，没有经过另一轮独立人工确认；源标签可靠不代表生成视图永远没有遮挡或残留问题。[E03]

6998不是6998张独立照片，也不是监督信息翻倍的统计样本量。完整档案中的合成图、重放行、历史版本、重复引用、legacy数组和共享blob也不能与4773直接相加。

## 5. “模型辅助人工审核”为什么不是盲测

本次新真值是模型预填后由人核对，证据明确标为`model-assisted human reviewed`。这能减少录入，但人可能被建议影响。即使最后手工修正，也不应改名为完全独立盲测。[E01,E09]

此前61张模型辅助审核材料全部安排到TRAIN，不能再拿“曾经60/61”等一致性描述作为新的独立泛化成绩。历史172张TEST里有59张曾经曝光或参与开发；余113张有其历史未见角色，但仍应保留整个历史版本的来源限制。新的483张TEST与旧172张必须分别报告，不能把合计655统称“655张全新盲测”。新483的标签也有模型辅助审核偏差。[E01,E09]

正确的测试封锁是：模型、字表、阈值、解码方法和选择规则在看最终TEST表现之前固定。看过TEST错例再修模型没有什么神秘之处，但那批图从此应标为开发曝光；下一次需要新的验收材料。不是把文件重命名成test，测试就自动独立。

## 6. CTC到底怎样学会读整串文字

网络输出每个时序位置各字符的原始分数`logits`。它们不是概率。对最后一个类别维度做`log_softmax`，得到数值稳定的对数发射概率，再交给CTC loss。[E04,E07]

假设目标是两个相邻的A：

~~~text
时序路径：A, A, blank, A
先合并连续相同类别：A, blank, A
再去掉blank：A, A
最终文字：AA
~~~

如果先去blank再合并，就会错误地得到一个A。blank是类别0，不是空格，也不是无法辨认标签。CTC不要求人为画出每个字符的横坐标，而是对能够折叠成目标串的多种时序路径计算支持程度。[E07]

当前训练还检查最少可对齐长度：

~~~text
目标所需最少时序数
= 字符数 + 相邻相同字符对的数量
~~~

如果目标无法在模型输出时序内对齐，应停止修复输入或标签，不应靠`zero_infinity=True`把问题静默吞掉。本次保持`zero_infinity=False`，loss非有限立即失败。[E04]

### 为什么不能对softmax后的概率再当logits训练

现有HF识别头即使训练时也会输出softmax。项目用hook捕获最终线性分类层的**原始logits**，另外计算log_softmax和CTC；没有把`log_softmax(softmax(logits))`当成等价损失。概率、logits与对数概率的接口接错，会让你看到loss变化，却在优化错误的数学问题。[E04]

Greedy逐时刻取最大类别再折叠。Beam保留多条候选路径，但更复杂不保证业务答案更准。改变最终文字后，还需要重新对齐字符位置，不能沿用旧文字的颜色跨度。[E07,E09]

## 7. 字表扩展：只改一个文本文件为什么不够

分类头的每一行对应字表中的一个类别。类别顺序也是模型契约的一部分：同样的权重配上不同顺序的字表，会把输出解释成别的字符。[E05,E07]

TRAIN审计发现一个原头不支持的字`抉`。本次把3634类扩展到3635类：已训练的旧分类行全部保留；新增行从官方模型里该字符对应的权重与bias复制；非head状态逐张量相同；save_pretrained后重新加载也逐张量相同。**没有用VAL/TEST文字决定新增类别**。字表扩展使用3501条TRAIN原图记录。[E05]

扩展不是从零训练新网络。已有3634类是历史训练及公开字表的一部分，不能因为当前TRAIN只出现656个不同字符，就把所有其他输出行删掉。VAL/TEST中出现未在这批TRAIN出现的字符，也不必然等于模型无对应输出类别。[E01,E05]

新的head形状改变后，不应直接续用旧优化器动量。本次从已经训练过的父模型加上新增官方行启动，下一训练阶段使用新AdamW。这与严格恢复同一条训练轨迹不同。

## 8. 一次真正的训练step，以及本次超参数

本次训练配置来自实际run，不是计划推测：[E04]

| 参数 | 实际设置 | 初学者应怎样理解 |
|---|---|---|
| 起点 | 已训练V5平均父模型 + TRAIN-only新增行 | 继承旧能力，不是随机初始化 |
| 数据 | 6998 TRAIN视图；594 VAL原图 | 655 TEST没有用于梯度更新或候选选择 |
| 设备/精度 | MPS；FP32路径 | 不等于CPU训练；未把AMP或half接入生产训练 |
| batch | 8 | 每批视图数，不是每批独立父图数 |
| 计划epochs | 8 | 上限；实际5轮正常早停 |
| 基础lr | 0.00001 | 每步实际值还经过调度 |
| patience | 3 | 按训练入口的full-VAL规则连续3轮未提升即停 |
| 优化器 | AdamW，weight_decay=0.0001 | 权重、动量状态与学习率要一起理解 |
| 梯度 | clip_norm=5，error_if_nonfinite=True | 记录的是裁剪前总范数，不是裁剪失效 |
| seed | 训练20261201；数据划分20261206 | 两个不同作用的seed |
| 预处理 | BGR；高48；宽最多320；归一化并补零 | 通道顺序、宽度与padding必须随模型一起固定 |
| BN | 每轮train之后冻结运行统计 | BN仿射参数仍可学习，其他参数继续更新 |

一批数据的顺序是：按本轮随机顺序取视图 → 设置该步lr → 传输入 → 清梯度 → 前向 → 取raw logits → 构造目标与长度并检查CTC对齐 → log_softmax → CTC → finite check → backward → 梯度裁剪 → AdamW更新 → 取回标量日志。清梯度不会抹掉已学权重；loss下降也不保证新图表现变好。[E04]

### 本项目实际学习率公式

令总计划轮数`E=8`，当前从1开始的轮数为`e`，当前batch在本轮起点索引为`b`，TRAIN视图数`N=6998`：

~~~text
progress = (e - 1 + b / N) / E
lr = base_lr × [0.2 + 0.8 × 0.5 × (1 + cos(pi × progress))]
             × min(1, e / 2)
~~~

第一轮乘0.5，第二轮及以后乘1；余弦部分随全计划进度变化。因此“warm-up”在这段具体代码里有按轮的升温因子，不应想象成每batch线性升温。计划总轮数参与公式，改变`--epochs`也改变整条学习率轨迹。[E04]

### 为什么冻结BN

小批量、验证码域与预训练通用文字域的统计可能不同。每个小batch都更新BN running_mean/variance可能造成状态漂移；当前`freeze_bn`把BN模块设为eval，控制运行统计。它不是关闭反向传播，更不是“只训head”。这是一项已经采用的稳定策略，不是证明任何未来数据上冻结BN都最佳的对照结论。[E04,E09]

## 9. Warm-start、resume和公开safetensors的边界

| 操作 | 模型权重 | 优化器/RNG | 数据与计划 | 合适场景 |
|---|---|---|---|---|
| 新阶段初始化 / warm-start | 继承 | 新建/重设 | 可以是明确的新版本 | 加数据、改字表、开新的实验 |
| 严格resume | 恢复 | 必须恢复且匹配 | 同一份实际记录、源码和训练合同 | 中断后继续原计划 |
| 公开tensor-only safetensors | 只含张量 | 没有完整训练状态 | 新run自行冻结 | 初始化/推理；不能冒充完整续训 |

本次没有`--resume`：HF模型目录本来已经是训练过的父模型加新增行，AdamW全新。将这个事实说清，比机械地在命令里加一个`--warm-start`更重要。[E04,E05]

项目v2 resume检查实际消耗的记录、顺序、图片字节/像素、字表、结构、源码快照、库版本、batch、lr、计划epochs、patience、best/stale及CPU/NumPy/Python/设备RNG。目录名相同不代表内容没变。已经早停或已经完成计划总轮数的checkpoint会拒绝“继续原实验”；需要新的weights-only阶段，而不是偷偷改大epochs。[E12]

公开历史Torch检查点转换成纯张量safetensors，逐项验证名称、shape、dtype、字节摘要；原source SHA保留，含私密路径、RNG、optimizer及lineage的pickle原件留在本地。公开数据又做了必要隐私字段投影，因此从公开包重建的manifest会有**新的数据身份**。这支持公开的语义复现和新的训练run，不能承诺匹配原私人resume合同或跨设备逐位一致。[E12,E15]

## 10. 从公开资料复现：先固定版本、环境和数据角色

标准部署模型与数据已固定到上述真实验收revision。完整代码发布应再记录自己所用的code commit；目前已知根README bootstrap commit为`05555d557ae6fde4d05be39feeff70a5fec73ebc`，它不是完整source/docs验收证明。[E23]

### 10.1 建立独立环境

~~~bash
git clone https://github.com/VanGong1999/captcha-ocr-finetune-toolkit.git
cd captcha-ocr-finetune-toolkit
python3.12 -m venv .venv-mps
source .venv-mps/bin/activate
python -m pip install -r local-finetune/requirements-mps.lock.txt
~~~

`requirements-mps.lock.txt`记录实际成功运行环境的完整freeze；尚未完成fresh-venv重装验证，不能把freeze说成跨平台一键安装保证。Paddle/native工具和Arrow发布环境各有依赖，不能在一个环境硬跑全部框架测试，也不要修改正在训练的venv。框架wheel应匹配平台；没有验证CUDA就不写成已验证4090路线。[E16]

### 10.2 只下载当前部署模型

~~~python
from huggingface_hub import snapshot_download
model_dir = snapshot_download(
    'gong0907/tax-invoice-captcha-ocr',
    revision='0bedb76d98eac48504414002fb915a8f0c8e0707',
    allow_patterns=['config.json','preprocessor_config.json',
                    'pipeline-config.json','model*.safetensors',
                    'model.safetensors.index.json','MANIFEST.json','LICENSES/**'],
    local_dir='downloads/selected-model')
~~~

根目录是普通HF sharded结构，可用`AutoModelForTextRecognition.from_pretrained(model_dir, local_files_only=True)`加载。八个shards共77,315,132 bytes，544个state tensors已逐张量验证；不需要为一次推理先下载全部历史模型。网络权重加载并不等于完整业务答案，还需代码仓库的统一pipeline。根14文件没有运行脚本。[E22]

~~~bash
python local-finetune/scripts/full_data_predict.py \
  --model downloads/selected-model \
  --pipeline-config downloads/selected-model/pipeline-config.json \
  --image "$IMAGE_PATH" --prompt "请输入蓝色文字" --device cpu
~~~

精确输入是OpenCV uint8 **BGR**，高48、宽`min(320,ceil(48*w/h))`、float32 CHW、`x/127.5-1`、归一化空间右侧补零到3×48×320，保留有效宽度定位字符跨度。不要示范默认RGB的AutoProcessor替代这条经过验收的链。[E08,E20]

### 10.3 下载Parquet、恢复原图并生成native manifest

~~~python
from huggingface_hub import hf_hub_download
from datasets import load_dataset
files = {}
for split in ['train','validation','test']:
    files[split] = hf_hub_download(
        'gong0907/tax-invoice-captcha-datasets', f'current/{split}.parquet',
        repo_type='dataset', revision='c92e31204d758c6ad213cbef20b019f04cbf51b7',
        local_dir='downloaded-dataset')
# 开发阶段只加载TRAIN/VAL；保存的TEST交给锁定验收器。
development = load_dataset('parquet', data_files={k:files[k] for k in ['train','validation']})
assert len(development['train']) == 3501
assert len(development['validation']) == 594
~~~

在装有pyarrow/Pillow的独立环境恢复：

~~~bash
python local-finetune/scripts/restore_current_captcha_dataset.py \
  --parquet-dir ./downloaded-dataset/current --output ./data/current-native
python local-finetune/scripts/build_full_data_masked.py --help
~~~

桥接已实际恢复4750张PNG，逐图SHA、逐字truth、颜色和模式全量校验；输出3501/594/655。随后用`build_full_data_masked.py`按该版本`--help`选择输入/新输出构建训练视图，实际得到6998 TRAIN+594 VAL+0 TEST监督；全部7592行ID/text/colors/canonical requested_mode/answer/角色与原训练输入一致。[E25]

48条legacy VAL的旧`target_color=black`代理公开后规范化为all；effective模式与答案一致。原raw字段仍在档案，但不能因此声称旧target-proxy日志或私人resume合同逐字一致。公开复现会产生新的数据身份、新run和新receipt。

### 10.4 历史档案与许可

完整历史快照53,337个逻辑文件、878,120,062 bytes，作为一个gzip字节流的4个连续分片保存；不能单独解压一个分片。下载同revision的`TRANSPORT_MANIFEST.json`、恢复器、logical索引和全部分片后：

~~~bash
python downloaded-dataset/restore_archive.py \
  --transport-root downloaded-dataset --output work/restored-history
python downloaded-dataset/restore_archive.py \
  --transport-root downloaded-dataset --verify-only work/restored-history
~~~

恢复器拒绝绝对路径、目录逃逸、所有链接与非普通文件，不覆盖旧目录；恢复后按原logical清单逐文件SHA校验。实际完整恢复已通过，不把历史blob自动当作当前split。真实图、历次标签修订、不可读、合成训练/压力集及各自域/来源都保留；合成图和历史引用不能加入4773真实独立数。[E14]

代码继承原项目适用MIT声明；官方权重、第三方库、字体和真实采集图片各按来源记录，不能把用户数据自动标MIT。公开数据只投影验证码标签、身份、审核与必要来源字段，不包含票据、原HTTP、session、私有路径或signed URL。

## 11. 启动同方案新run，先基线再训练

以下模板仅在上一节数据导出与版本验证完成后使用。`$WORK`由你设置为自己可写的新工作目录，不是任何人的私人路径。

~~~bash
export WORK="$PWD/work"
python local-finetune/scripts/expand_reviewed_head.py \
  --model "$WORK/models/retained-parent" \
  --official "$WORK/models/official-server" \
  --data "$WORK/data/full-train-val" \
  --out "$WORK/models/expanded-initial"

python local-finetune/scripts/mps_train.py \
  --model "$WORK/models/expanded-initial" \
  --data "$WORK/data/full-masked-train-val" \
  --data-kind reviewed \
  --run "$WORK/runs/reproduction-v1" \
  --device mps --epochs 8 --batch 8 --lr 0.00001 --patience 3 \
  --channel-order bgr
~~~

模型输出目录和run必须不存在。先检查扩展lineage的新增字符、非head一致性和reload一致性；训练器会在epoch000保存初始化基线。别省略基线，否则无法知道新训练是否真的优于起点。[E04,E05]

CPU调试可明确使用`--device cpu`，但它不是速度或跨设备逐位复现证明。CUDA路线只能在完成对应环境验证后把device改为cuda；不能仅凭参数存在就宣布4090已经验证。不要开启静默MPS→CPU fallback来掩盖不支持的操作；也不要把其他人的dtype/AMP设置直接套进当前FP32合同。[E04,E10,E12]

严格resume模板只适用于**仍有剩余计划且原合同完整匹配**的本地v2检查点：

~~~bash
python local-finetune/scripts/mps_train.py \
  --model "$WORK/models/expanded-initial" \
  --data "$WORK/data/full-masked-train-val" --data-kind reviewed \
  --run "$WORK/runs/same-experiment-resumed" \
  --resume "$WORK/runs/interrupted/epoch-NNN.pt" \
  --device mps --epochs 8 --batch 8 --lr 0.00001 --patience 3 \
  --channel-order bgr
~~~

不要把已经在第5轮早停的本次run用这个模板强行续到8。公开tensor-only权重也不能放到`--resume`冒充完整状态。[E12]

## 12. Canonical业务验证：每个候选用自己的TRAIN校准

训练器输出两个代理：`full`比较整串OCR；`target`把按存储字段过滤的目标视图直接识别。它们便于监控训练，却不是最终业务管线的端到端答案分数。[E04,E06]

Canonical管线从原图完整OCR出发，建立字符跨度、定位颜色，必要时参考目标掩膜OCR，再按真实题目组装答案与拒绝状态。颜色定位参数和门限只在TRAIN拟合；到VAL只能应用，不再拟合。每个checkpoint有自己的预测分布，因此应使用**该候选自己TRAIN预测**拟合配置，而不是无证据沿用另一个模型的阈值。[E06,E07]

~~~bash
python local-finetune/scripts/full_data_evaluate.py cache \
  --model "$WORK/models/expanded-initial" \
  --checkpoint "$WORK/runs/reproduction-v1/epoch-001.pt" \
  --data "$WORK/data/full-train-val" \
  --vocabulary captcha-workspace/ticket-captcha/assets/vocabulary.txt \
  --out "$WORK/cache/epoch-001" --device mps --batch 8 \
  --splits train val --top-k 16

python local-finetune/scripts/full_data_evaluate.py decode \
  --cache "$WORK/cache/epoch-001" \
  --out "$WORK/evaluation/epoch-001-greedy" \
  --method greedy --beam-width 8 --top-k 16
~~~

Greedy下beam_width不是本轮启用beam的证据。保留cache/model/checkpoint/源码SHA，避免用旧概率cache给新模型打分。开发工具只接受TRAIN/VAL；TEST由另一个锁定评估器处理。[E06,E07,E11]

### 为什么训练日志的best与最后选择规则需要分开

训练入口先比full-VAL exact，再比更低CER；本次summary记录epoch2为best，是这个代理规则的事实。部署要回答按题目取字的问题，因此本次另外比较了全部限定候选的canonical答案，最后按业务分数及CER tie-break锁定e2/e3平均。不能跳过这一步，把文件名`best`直接搬到网站上。[E04,E06]

## 13. 已完成五轮训练：loss很好看，后几轮却没有更好

| epoch | 平均CTC loss | full-VAL exact /594 | full CER | target代理 /594 |
|---:|---:|---:|---:|---:|
| 初始epoch000 | — | 519 | 0.027476 | 540 |
| 1 | 0.234033 | 533 | 0.021086 | 551 |
| 2 | 0.132496 | 544 | 0.016613 | 561 |
| 3 | 0.074473 | 541 | 0.018211 | 560 |
| 4 | 0.038057 | 539 | 0.020128 | 557 |
| 5 | 0.017111 | 537 | 0.019489 | 558 |

训练正常退出code0，耗时约2885.78秒，即48.10分钟；计划8轮、实际5轮是patience=3在epoch2以后连续三轮未改善的结果，不是崩溃，也不是完成了8轮。[E04]

从epoch1到5，训练loss大幅下降，full-VAL却在epoch2达到峰值后回落。这与逐渐记住训练分布、泛化收益停止的过拟合形态一致；也可能受标签难例、分布和随机波动共同影响。仅凭这一条曲线不能证明唯一因果，但它已经足够反对“loss越低就越该继续训练”的做法。保留早期checkpoint比只留最后一轮更有价值。

最大梯度范数有的轮次超过5，是裁剪前测得的最大值；函数随后进行clip，且非有限梯度会报错。这个日志数值不能单独证明训练失控。[E04]

### 五个epoch、两个平均与保留基线的最终同口径对照

|候选|full正确 /594|full CER|业务accepted /594|
|---|---:|---:|---:|
|retained V5平均基线|520|0.027157|557|
|epoch1|533|0.021086|562|
|epoch2|544|0.016613|572|
|epoch3|541|0.018211|569|
|epoch4|539|0.020128|569|
|epoch5|537|0.019489|566|
|epoch1/2等权平均|536|0.019489|566|
|**epoch2/3等权平均**|**544**|**0.016294**|**572**|

预先规则先比accepted业务exact，再比full exact，再比低full CER。e2/e3平均与e2的前两项打平，由CER胜出；不能说平均额外修好了更多整图。相对retained增加15例、2.53个百分点，是反复用于开发的VAL提升，不是官网成功率提升。epoch000的扩展头与保留父模型身份不同，519与520的full差异需按权重/字表/cache身份解释。[E06,E18]

两个平均只在同一轨迹相邻轮做0.5/0.5，286个可训练参数张量取均值，258个相同buffer继承；这些是张量数量，不是总标量参数只有286。无optimizer/RNG，都是weights-only候选，不可直接resume。原五轮full checkpoints、两个平均HF和weights-only原件、部署bundle全部保留，源SHA未变。[E18,E24]

### 两个有界解码对照

仅使用e2的3501 TRAIN+594 VAL cache；每个方法用自己的TRAIN预测重新校准，18个原固定颜色网格，1886条非ALL TRAIN参与拟合。native CPU单线程；没有TEST、truth override或扩展搜索。[E06]

|方法|TRAIN full / business正确|VAL full / business正确|退出/耗时|
|---|---:|---:|---|
|tax_greedy|3468 /3478，n3501|544 /572，n594|0；135.57秒|
|tax_beam_length，beam8/topk16，4/6长度先验|3468 /3478，n3501|544 /572，n594|0；213.51秒|

TRAIN full CER0.001844518；VAL full CER0.016613419。两方法分模式结果也相同：TRAIN ALL1612/1612（n1615）、蓝1090/1097（1109）、红750/752（760）、黄16/17（17）；VAL ALL272/272（282）、蓝159/175（180）、红110/122（129）、黄3/3（3），每格为full/business正确。

tax_allowed_indices恰好等于`list(range(3635))`：**额外排除的类别数量=0；blank class id0仍保留**。因此tax_greedy是数学no-op，实测预测JSON也与原greedy逐字节相同。beam_length同样没有改变最终指标，不再扩大宽度或加更多同义词表实验。保留简单greedy及固定颜色配置。

## 14. 指标、置信区间和分母：怎样读“96%”

| 指标 | 含义 | 常见误解 |
|---|---|---|
| full exact | 整串文字按规则完全相同 | 不是“所有题目最终答案正确” |
| CER | 字符编辑数 / 真值字符总数 | 字符多的图权重更大，不是整图成功率 |
| business_exact | 最终答案字符串相同 | 可能包含已知空答案相等 |
| accepted_exact | 正确且非空、状态满足接受政策 | 需要连同coverage和拒绝数报告 |
| coverage | 全部分母里输出可接受非空答案的比例 | 100% coverage不代表100%正确 |
| confidence | 解码/后处理的模型分数 | 不是已经校准的正确概率 |

Canonical证据包括全部594行，有1条已知空truth，不会为了美化分数删除；评分政策明确拒绝把空或被拒答的输出算作accepted成功。模式分组还要看真实canonical含义，而不是直接看legacy字段名。[E06,E07]

95% Wilson区间的一个可复算例子：[E17]

| 开发计数 | 点估计 | 95% Wilson区间（近似独立原图假设） |
|---|---:|---:|
| 557/594 | 93.77% | 91.53%—95.45% |
| 562/594 | 94.61% | 92.49%—96.16% |
| 572/594 | 96.30% | 94.46%—97.54% |

这不是“95%概率真实准确率就在区间里”的贝叶斯说法，也没有修正反复挑VAL最佳的选择偏差、模型辅助标注偏差或同站点会话相关性。黄色VAL只有3张；即使3/3，Wilson下界也只有约43.85%，不能宣布黄色已经解决。[E01,E04,E17]

~~~python
import math
def wilson(k, n, z=1.959963984540054):
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("invalid counts")
    p = k / n
    den = 1 + z*z/n
    mid = (p + z*z/(2*n)) / den
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return mid-half, mid+half
~~~

候选和基线在同一批图上预测，是配对比较。要给“提升量”区间，应保留双方逐原图成功/失败配对，按原图组做paired bootstrap，或用合适的配对检验；不能拿两条Wilson区间的端点相减。6998训练视图和40×B个CTC时序点都不能充当独立图片分母。最终655TEST已在一次锁后评估完成，下面分别报告新483、旧172及曝光限制。[E17,E19]

### 锁后唯一一次TEST结果

锁定SHA为`8bbfdd189755494e0e70155d52e90f674e05f4ef24b613d40689f1377421ca06`，receipt记录`test_evaluations=1`、`parameters_fitted_on_test=false`。模型、字表、预处理、greedy、颜色配置、源码和数据先闭合，再对TEST执行；没有看过结果再选其他候选。[E19]

|群体|n|full正确|full CER|业务accepted正确|业务率|
|---|---:|---:|---:|---:|---:|
|全部TEST|655|592|0.021159|620|94.66%|
|历史来源|172|150|0.024892|160|93.02%|
|新来源|483|442|0.019794|460|95.24%|

全部coverage654/655=99.85%；新来源482/483=99.79%。拒绝仍在分母，不能只报已接受答案中的准确率。95% Wilson区间全部92.66%—96.13%、历史88.20%—95.96%、新92.96%—96.81%，是有限数据描述，不能消除辅助标注与历史曝光偏差。

|模式|VAL n|VAL full /业务正确|TEST n|TEST full /业务正确|
|---|---:|---:|---:|---:|
|ALL|282|270 /270|295|284 /284|
|蓝|180|163 /175|206|176 /190|
|红|129|108 /124|147|127 /140|
|黄|3|3 /3|7|5 /6|

这些是最终平均模型的模式结果，与前节e2解码对照分布不同；不能把两个模型各自较好的格子拼成一张虚构表。VALID开发错误分析提出2条疑似标签问题，均标UNCONFIRMED、labels_changed=0；没有删行、改truth或改颜色来提分。[E19]

## 15. 之前真正试过什么：保存失败比重复搜参数更有用

以下是旧数据/旧合同中的历史记录，**不是本次新594VAL上的排名**。[E09]

| 方法/阶段 | 当时证据 | 这次学到什么 |
|---|---|---|
| 早期mobile/server微调 | 小开发集22张，full最好各17/22 | 小分母很抖，不能用它代表全网站 |
| 合成预热再真实微调 | 早期低lr阶段full18/22；后期synthetic6000→真实阶段canonical100/111 | 合成帮助与否必须回真实数据验证，不能用合成VAL当真实准确率 |
| 直接官方server全量微调 | full86/111、canonical92/111 | 全文与业务指标不同 |
| 域适应 + balanced12000回放 | epoch3 canonical102/111；epoch5 full更高但业务101/111 | 更低loss/更高full不自动提升颜色答案 |
| epoch3/4参数平均 | 旧canonical102/111，full96/111 | 平均是权重候选，不是另一次完整训练，也没有原优化器/RNG |
| 平均后real5重放继续训练 | 4轮full90/94/90/93，初始化full96仍保留 | “再训几轮”可能没有收益，保留epoch000 |
| V6 CPU→MPS真实训练 | 一次旧canonical98/111；停止阶段另候选102/111 | 新架构并未自动超过已保留的102基线 |
| tax beam / length beam | 若干候选full变化，业务仍102/111 | 搜索复杂度不是业务收益 |
| 单像素水平TTA | 旧canonical100/111，修1例却回归3例 | 不因“修好一个难例”就采用 |
| 三模型概率集成 | 旧canonical100/111 | 成本增加仍可能退步 |
| ALL前景清理 | 旧canonical99/111 | 预处理过强可能删掉有效笔画 |
| 排除3条争议TRAIN校准记录 | 仍102/111，配置与预测一致 | 这一次敏感性检查没有改善，不等于所有标签都无问题 |

旧报告里的某些“正在跑/只看到两轮”是当时快照，应看其后停止回执，不能照搬成今天的运行状态。旧18/22、19/22、43/59、102/111等不同数据与曝光定义的数字，不是新3291曲线上的连续测量。[E09]

方法之间要比较的不是模型名字，而是“权重 + 数据版本 + 真值 + 输入契约 + 解码与颜色配置 + 评分规则”。只改变一个有明确假设的变量，给出预算和停止规则，才能知道下一次学到了什么。

## 16. 本机加速：实际测过之后选择保留native

这部分不是建议尚未运行的Metal代码。结构化回执已经记录：受保护训练正常结束后，实际MPS数值测试**25通过、0跳过**；75张TRAIN/VAL图片（40 TRAIN、35 VAL）各跑ALL/BLACK/RED/BLUE/YELLOW，共375个真实图视图等价性检查；没有使用TEST或真值准确率选算子。[E10]

### 16.1 为什么先看真实shape和整条链

自写FP32 softmax/log_softmax及backward使用每行256线程、SIMD和threadgroup归约。非连续、half、CPU等走native；compact greedy只输出每个时刻的index与获胜概率，不支持需要完整分布的beam、概率导出或校准消费者。近tie可能让不同logit在softmax后舍入为相同概率，候选为含糊行保守回退native；检测同步和回退开销都进入计时。[E10]

隔离测试还验证了NaN/inf、storage offset、异步buffer lifetime、梯度，以及fused AdamW状态。但**单算子或小优化器测试通过，不代表完整OCR多步训练轨迹通过**。实验恢复相同初始权重、CPU/MPS RNG、全新优化器，保留loss有限检查、clip、标量回传，并在结束后恢复原实例状态。[E10]

### 16.2 实际端到端结果

| batch | 原生dense推理 ms | native compact ms | Metal compact ms |
|---:|---:|---:|---:|
| 1 | 11.258 | 11.453 | 11.626 |
| 8 | 75.670 | 76.178 | 76.977 |

compact的逻辑CPU输出字节约少1211.7倍，却没有使整条链更快。M4是统一内存，网络前向和同步开销比这个小输出更重要。微基准快、字节少、GPU占用高，都不能单独等于实际吞吐量提升。[E10]

六组batch8合成训练步骤中，原生中位270.570ms；Metal log_softmax272.220ms；去掉未用softmax但保留native log_softmax270.938ms；对应Metal270.884ms；fused AdamW260.278ms；去head softmax+fused260.274ms。Fused只约1.0395倍，且完整模型多步参数与梯度范数门槛未通过；Metal归一化组也未通过该门槛。loss接近不足以放行。[E10]

步骤计时覆盖host索引/LR、输入及目标构造与传输、前向、CTC、有限检查、反向、clip、优化器和标量复制；不包括整个epoch的数据准备、VAL和checkpoint I/O。不能拿它当实际epoch吞吐量。首次冷编译、warm-up、分段同步诊断与未分段计时分别记录。[E10]

门槛是至少7个端到端样本、数值一致、至少5%中位提升，再通过相关真实TRAIN/VAL门槛；没有候选过筛，因此不触发预先设定的反序确认，不放宽容差，不重复调到“赢”。结果：**本次不采纳任何自写算子或fused优化器候选**。[E10]

### 16.3 原生布局与batch的最后一次有界检查

| batch | NCHW ms/批 | channels_last ms/批 | NCHW图/秒 |
|---:|---:|---:|---:|
| 1 | 14.740 | 15.492 | 67.84 |
| 8 | 81.851 | 86.422 | 97.74 |
| 16 | 168.391 | 175.836 | 95.02 |
| 32 | 338.560 | 358.467 | 94.52 |

这是另一场有不同输入和背景条件的实测，不能把14.740与上一表11.258混在一起当布局差值。布局实验每项3次warm-up、9轮交替顺序计时，包含预处理、格式转换、传输、完整概率回传、解码与同步；真实图磁盘读取在计时外，模型布局转换/上设备属于另记的一次成本。[E10]

channels_last在同batch均较慢；native batch16/32没有提高图/秒。选择保留native NCHW与当前推理batch8，不更改训练batch或lr。60%推荐显存阈值没有触发；观察到的最高driver/recommended约9.95%，但这是同步后快照，不是精确峰值轨迹。未因为“还有显存”就无限增大batch。[E10]

本次有轻量上传后台活动，不是绝对空闲机器声明。结果仅适用于该模型、M4和实际软件版本。加速探索已关闭；新硬件或新瓶颈可以成为以后另一个有预算的实验，不需要把本次失败包装成成功。

### 16.4 最终业务pipeline的独立合成测速

最后对真正选定pipeline做了另一个范围明确的测速：M4 MPS、threads2、3次warmup、32张独立合成图重复10次共320次。它包括图像解码、预处理、网络、CTC与颜色后处理，不包括文件I/O、网络或官网；不是准确率测试。[E21]

|批量|每图阶段累计均值 /p95|整批平均latency|吞吐|首次冷调用|
|---|---:|---:|---:|---:|
|B1|27.962 /31.359 ms|27.997 ms|35.715图/秒|3461 ms|
|B8|19.519 /20.795 ms|156.267 ms|51.193图/秒|2008 ms|

B8的19.519ms是按批摊销的阶段时间，不能称一条实时请求19.519ms。该表和前面布局实验的97.74图/秒范围不同，不能拼接比较；尤其不能宣称官网吞吐35或51次/秒。网站交互由生命周期、节奏及返回语义决定。

## 17. 常见问题：先定位哪一环，再决定要不要重训

| 现象 | 首先核查 | 处理方向 |
|---|---|---|
| TRAIN loss降，VAL不升 | 数据身份、旧新分布、难例、曝光、full/业务指标 | 保留早期模型；停止盲目加epoch；有计划补独立数据 |
| 全文对但颜色答案错 | prompt解析、legacy black语义、逐字颜色、跨度、阈值 | 查业务链和TRAIN校准，不先加大网络 |
| 字符编码失败 | TRAIN字表、类别顺序、输出head维度 | 明确扩展并验证旧行；不偷看TEST补字表 |
| loss/梯度非有限 | 标签、CTC对齐、输入、dtype、设备支持 | 停止定位；不静默zero或CPU fallback |
| 重载后输出变 | 模型/config/字表/预处理/BGR/cache SHA | 严格state load和导出前后同输入比对 |
| resume拒绝 | 实际记录、源码、计划、RNG、早停状态 | 合同变了就新run warm-start，不绕过检查 |
| GPU忙却不更快 | 同步、拷贝、数据准备、网络主干、batch端到端计时 | 分段诊断定位，最终靠未分段测量 |
| compact输出错一字 | 近tie、blank/repeat、非有限、dtype/stride | 与native逐时刻比；不能只看折叠后平均confidence |
| 官网拒绝或限流 | 页面状态、验证码当前性、节奏、官方字段/返回语义 | 按官方流程停止/冷却；OCR分数不能解释全部网络错误 |
| 上传失败 | transport、重试/commit、远端清单与字节 | 以结构化receipt和远端核验为准，token/签名URL不进公开日志 |

这次实际遇到并处理的工程问题还包括：旧模式字段歧义、TRAIN-only新字缺失、公开代码漏掉原项目src/字表/测试资源、通用路径替换破坏合成测试、祖先symlink绕过、跨框架环境测试缺依赖，以及数值近tie与计时漏公共步骤。它们分别用字段保真投影、head逐张量验证、明确allowlist/完整依赖、合成回归、逐段路径检查、可选框架skip加真实对应环境测试、native回退及完整计时修正。具体发布修正的最终状态仍应以代码终验receipt为准。[E02,E05,E10,E15]

共同经验是：不要用“全部是bug”解释模型错误，也不要用“再训一次”掩盖数据或接口错误。先找一个能区分假设的检查，再安排下一次计算。

## 18. 什么时候才值得考虑4090；本地OCR不等于官网验真

4090首先改变的是计算资源和软件后端，不自动解决标签、字表、颜色题意或选择偏差。当前模型和batch已经能在M4完成受限实验，且训练在第5轮因VAL停止改善而结束；把同一份数据多跑更快，不会自动突破这个限制。[E04,E10]

值得另开CUDA实验的条件包括：更多经过审核且未跨组泄漏的数据；预先限定的多seed或更大模型实验确实被时间阻塞；实际profiling表明算力/显存是主要瓶颈；已有冻结数据、父权重、选择政策和可验证的CUDA环境。起点用公开权重和新run，记录实际CUDA/驱动/torch版本；跨MPS/CUDA不要承诺逐位resume。先比较小批数据前向/CTC/梯度，再做有预算的VAL比较。[E12]

官网真实验真则需要另一套验收：官方页面字段、当前验证码生命周期、prompt DOM、提交动作、正/负/未查到/限流等返回语义、串行节奏和真实授权票据。最终导出已在全部594 VAL逐行比对full_text/full_colors/answer/status/selected_view；离开checkout且移除PYTHONPATH的CLI验收、本地模块调用和真实localhost HTTP `/health`+`/v1/captcha`均通过同一VAL例的五字段一致性。实际final MPS已调用，HTTP receipt明确external_network=false；这些是本地运行验收，不是官网端到端成功。官网driver动态页面与返回语义尚未新验收。[E13,E20]

本地HTTP的invoice endpoint只支持dry-run；captcha endpoint已验收真实推理。真实submit要走明确的本地CLI与已复核profile；本文不提供任何真实票据字段示例，不把票据PDF、字段CSV、会话或响应放到GH/HF。节奏当前默认75秒、下限60秒，从上一尝试结束计算；发生限流后锁住并需人工重启。这个离线策略测试通过，也不保证官网会接受请求。[E13]

## 19. 最终交付状态与有意保留的边界

|项目|当前证据状态|
|---|---|
|五个epoch、两个相邻平均、两解码对照|全部完成；仅限定候选，无TEST调参|
|最终winner|e2/e3等权平均，VAL572/594；以CER打破与e2的平局|
|锁与最终TEST|锁SHA见第14节；一次655TEST，620正确；新/历史分别报告|
|导出和本地运行|594 VAL五字段一致；outside-checkout CLI、本地模块、真实localhost HTTP通过|
|标准HF模型根|14文件匿名SHA/size核验，revision `0bedb76d98eac48504414002fb915a8f0c8e0707`|
|HF数据集|15文件匿名SHA/size核验，revision `c92e31204d758c6ad213cbef20b019f04cbf51b7`|
|公开数据→native训练输入|4750 PNG与7592训练/VAL视图语义全量相等；新数据身份|
|历史原件保留|五轮full checkpoint、平均和部署原件均保留，已有源SHA未变|
|所有历史模型远端上传|仍分批进行；不冒充全部完成|
|环境|真实MPS完整freeze已保存；fresh-venv重装未验收|
|完整GitHub source/docs提交|由维护者做最终commit核验；bootstrap README不等于完整源码交付|
|官网真实driver|尚未完成新模型真实端到端验收|

以后复现同一实验结构，应当先TRAIN/VAL比较、再锁、最后一次TEST。`full_data_final.py lock/evaluate`和`full_data_export.py --help`提供边界工具；锁工具使用自己新run的完整checkpoint与SHA sidecar，不能伪造公开tensor-only权重为私人resume状态。[E11,E12]

公开报告不复制raw网络日志、token、服务器IP、私有绝对路径、票据PDF、字段CSV、原响应或session。模型HF放权重/部署配置/历史档案，dataset HF放真实与合成数据及历史谱系，GitHub只放代码、测试、环境、文档和小合成fixtures。数据和模型不会因为同名目录就被带进代码仓库。[E14,E15,E23]

## 20. 学会后应该能自己回答的十个问题

1. 为什么完整文字和最终答案要分开保存，ALL为什么不是BLACK？
2. 4773、4750、6998分别统计什么；为什么不能相加？
3. 模型预填后人工审核为什么不能被重新命名成盲测？
4. CTC blank怎样帮助表示相邻重复字符，为什么不能先去blank？
5. 新字为什么同时需要字表行和分类头权重，为什么只看TRAIN？
6. 冻结BN统计是否意味着没有参数更新？
7. 为什么epoch5 loss最低，却不应直接当winner？
8. 训练target代理、canonical答案和官网验真有什么不同？
9. 为什么compact少传一千多倍字节却没更快，为什么测试通过仍可能不采纳？
10. 当前TEST、远端根目录、本地HTTP已经验证什么；历史上传、fresh-install和官网验收仍缺什么？

能解释这些问题，再照着固定版本、明确数据角色、单次有界实验和锁后验收的顺序做，才算真正掌握了本项目的继续微调方式。报告可以记录成功，也应该准确记录没有收益、拒绝接入和仍未完成的部分。

---

### 证据使用说明

`source-evidence.json`保留所引用原始文件的SHA256及事实定位，不复制私人原文。相对项目路径用于维护者定位，外部资产以`$CAPTCHA_ASSET_ROOT`下的逻辑相对路径表示，不含设备名或个人目录。旧报告只作为历史证据，不是当前状态源。`[E17]`是按已给出的计数和公开公式直接计算的派生说明，不宣称进行过新的模型评测。正式版更新事实时应同步刷新证据hash和两种语言，而不是只改一句“best”。



### 实际合成审核界面截图

以下是真实运行的审核UI，但内容是合成、非TEST教学例，不是模型预测准确率展示。图片只显示公开本地示例；仓库文档会映射到`docs/assets/`。[E26]

![合成审核草稿](assets/review-draft.png)

草稿页示范先检查完整文字、逐字颜色、题意与派生答案，再保存。

![合成审核已保存](assets/review-saved.png)

已保存页示范审核状态变化和按红色提取答案；不能只看答案而忽略完整标签。
