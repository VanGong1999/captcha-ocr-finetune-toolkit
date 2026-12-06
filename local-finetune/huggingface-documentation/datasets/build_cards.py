"""Read-only source audit and bilingual documentation generation; writes only beside this file."""
from pathlib import Path
from collections import Counter,defaultdict
import json,hashlib,re
from PIL import Image
import yaml
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
DATA=ROOT/'local-finetune/data'
EXTERNAL=Path('/path/to/captcha-assets/accuracy-goal/data/original-style-v1')
def read(p):return json.loads(p.read_text())
def jsonl(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def counts(rows,key):return dict(Counter(str(r.get(key)) for r in rows))
SPECS=[('real-v1',DATA/'real-v1','manifest.json'),('real-reviewed-20261201-v1',DATA/'real-reviewed-20261201-v1','frozen-manifest.json'),('real-export-initial',DATA/'real-export-initial','frozen-manifest.json'),('synthetic-v1',DATA/'synthetic-v1','manifest.json'),('synthetic-color-v1',DATA/'synthetic-color-v1','manifest.json'),('synthetic-color-v2',DATA/'synthetic-color-v2','manifest.json'),('proposal-runs-20261130-v1',DATA/'proposal-runs/20261130-v1',None),('original-style-v1',EXTERNAL,'manifest.json'),('captcha-evaluation-20261130',ROOT/'测试记录','manifest.json'),('public-ocr-study-20261130',ROOT/'研究与实测记录','manifest.json')]
CAT=[]; ROWS={}
for name,base,mf in SPECS:
 raw=read(base/mf) if mf else jsonl(base/'proposals.jsonl')
 rows=raw['samples'] if isinstance(raw,dict) else raw
 ROWS[name]=rows
 files=[p for p in base.rglob('*') if p.is_file()]
 imagefiles=[p for p in files if p.suffix.lower() in ['.png','.jpg','.jpeg','.webp']]
 referenced=[]; missing=[]; hashes=defaultdict(list); pixels=defaultdict(list); mismatches=[]
 for r in rows:
  image=r.get('image')
  if not image:continue
  p=base/image
  if not p.is_file():missing.append(image);continue
  referenced.append(p);sha=digest(p);hashes[sha].append(r)
  if r.get('sha256') and r['sha256']!=sha:mismatches.append(image)
  with Image.open(p) as im:
   rgb=im.convert('RGB'); pix=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest();pixels[pix].append(r)
 def dup(groups):
  return {'duplicate_excess_rows':sum(len(v)-1 for v in groups.values()),'cross_split_groups':sum(len(set(r.get('split','evaluation') for r in v))>1 for v in groups.values())}
 included=[r for r in rows if r.get('included',True)]
 evidence=[]
 for p in sorted(base.iterdir()):
  if p.is_file() and p.suffix in ['.json','.jsonl','.txt']:evidence.append({'file':p.name,'bytes':p.stat().st_size,'sha256':digest(p)})
 entry={'id':name,'source_path':str(base),'source_exists':base.exists(),'source_total_files':len(files),'source_total_bytes':sum(p.stat().st_size for p in files),'source_image_files':len(imagefiles),'manifest_rows':len(rows),'manifest_splits':counts(rows,'split'),'included_rows':len(included),'included_splits':counts(included,'split'),'record_fields':sorted(set().union(*(r.keys() for r in rows))),'referenced_images':len(referenced),'missing_images':missing,'image_sha256_mismatches':mismatches,'file_duplicates':dup(hashes),'rgb_pixel_duplicates':dup(pixels),'evidence_files':evidence,'documentation_only':True}
 if name in ['real-v1','real-reviewed-20261201-v1','real-export-initial']:
  ap=base/('annotations.jsonl' if name=='real-v1' else 'annotations-snapshot.jsonl'); events=jsonl(ap);latest={r['id']:r for r in events};entry.update(annotation_events=len(events),annotation_unique_ids=len(latest),latest_annotation_status=counts(list(latest.values()),'status'))
 if name=='proposal-runs-20261130-v1':entry['annotation_images_resolve_against']='real-v1';entry['report']=read(base/'report.json')
 if name.startswith('synthetic-color'):
  kept=defaultdict(list)
  for r in included:kept[r['sha256']].append(r)
  entry['included_file_duplicates']=dup(kept)
 if name in ['real-v1','real-reviewed-20261201-v1','real-export-initial']:
  entry['included_fields_scope']='raw frozen image inventory; not supervised label counts'
 if name=='real-reviewed-20261201-v1':entry.update(supervised_export_rows=328,supervised_export_splits={'train':247,'val':22,'test':59})
 if name=='real-export-initial':entry.update(supervised_export_rows=0,supervised_export_splits={'train':0,'val':0,'test':0})
 if name=='real-v1':entry.update(reviewed_supervision=328,unreadable_rows=7,reviewed_supervision_scope='last annotation event per image id; original manifest splits unchanged')
 CAT.append(entry)
 print(name,len(rows),entry['source_image_files'],entry['file_duplicates'],entry['rgb_pixel_duplicates'])
# Cross-version byte identity overlap; these counts describe shared assets, not independent datasets.
image_hashsets={}
for name,base,mf in SPECS:
 hs=set()
 for r in ROWS[name]:
  if r.get('image') and (base/r['image']).is_file():hs.add(digest(base/r['image']))
 image_hashsets[name]=hs
for e in CAT:e['shared_image_sha256_counts']={n:len(image_hashsets[e['id']]&hs) for n,hs in image_hashsets.items() if n!=e['id'] and image_hashsets[e['id']]&hs}
(OUT/'dataset-catalog.json').write_text(json.dumps({'visibility':'private-local-inventory; do not publish unchanged','audit_date':'2026-12-01','datasets':CAT},ensure_ascii=False,indent=2)+'\n')
ZH={
'real-v1':('真实图像与追加标注工作集','原始1484个文件按PNG文件SHA256合并为1482张唯一图像；固定train=1197、val=111、test=174。清单中的status全部仍为unlabelled，这是冻结图像身份，不代表当前追加标注状态。当前annotations.jsonl为346条事件，按id最后一条折叠335张：328张reviewed、7张unreadable。proposals.jsonl与suggestions.jsonl是自动辅助，不是人工真值。','这是采集图像父版本，人工审核导出为real-reviewed-20261201-v1，初始空导出为real-export-initial；自动草稿另见proposal-runs-20261130-v1。划分按sha256("captcha-v1:"+图像哈希)桶固定，并强制22张历史评测真实图进入test。requested_colors计数black681/blue471/red320/yellow10为元数据出现次数，不能当成字符颜色分布。'),
'real-reviewed-20261201-v1':('人工审核真实OCR导出','1482张图像和冻结manifest保留完整父集；实际非空标签导出328张：train247、val22、test59。未标注1147、不可读7。annotations-snapshot.jsonl有346行追加事件，按id最后记录折叠为335张，其中328 reviewed、7 unreadable。报告empty_targets=3表示目标颜色答案为空，仍有完整text且包含在328条全字OCR导出中，不是额外3条或应剔除的空全文。','父集real-v1；train.txt/val.txt/test.txt每行为相对图像路径、TAB、完整text。必须通过annotation id关联最后审核事件，不能直接用frozen-manifest的unlabelled字段筛掉有效标签。这59张test在此前实验中已被查看；本次8个候选与门控规则在此次59张评估前已锁定，因此属于历史参考而非新盲测；22张原始历史真实样本也保留在test。'),
'real-export-initial':('初始空导出模板','train=0、val=0、test=0，annotations-snapshot.jsonl为空，1482张父图仍保留。export-report中unlabelled=1482、unreadable=0、empty_targets=0。此目录是准备阶段快照和空导出模板，不是可监督训练集。','父集real-v1；frozen-manifest仍是1482行、1197/111/174图像库存划分，不是实际训练样本数。后续有效导出见real-reviewed-20261201-v1。'),
'synthetic-v1':('初始合成OCR数据','576张程序生成图像，train512、val64，无test。truth_status=synthetic_known；标签来自生成器，非人工审核真实样本。字段text为全字串、colors与字符对齐、target_color为颜色指令、answer为对应子串；seed与sha256记录可追溯信息。','这是颜色派生v1/v2的共同父集，用于流程验证与warm start，不能据此宣称真实验证码准确率。provenance记录有限字表及字体哈希；图像域、字表和字体有限，合成验证与真实数据存在差距。'),
'synthetic-color-v1':('颜色派生合成数据第一版','从synthetic-v1的576个父样本生成2314条视图：train2055、val259，无test。full576、red445、blue423、black429、yellow441。8个颜色视图因掩码缺失拒绝，558个已知空目标不进入CTC训练；这两类不是manifest中的额外样本。第一版没有included字段，实际列表纳入2314条。','父图split保持不变，但过滤后不同父图可能完全相同：本版有一组跨train/val的相同蓝色视图（text=京）。因此本版验证存在重复泄漏，优先使用synthetic-color-v2并按included筛选。不能将多视图当作2314张独立采集图像。'),
'synthetic-color-v2':('颜色派生合成数据去重版','manifest保留2314条与2314个文件，原始split仍为2055/259；included=true仅2313条：train2054、val259，无test。一个train蓝色视图included=false（text=京），保留对应val视图，排除仅影响训练/评测列表，不删除物理文件。8个掩码缺失与558个空目标延续父派生报告。','共同父集synthetic-v1，逻辑上修正synthetic-color-v1的跨split相同PNG；保留高优先级split（test > val > train），不搬动父样本。使用included=true及实际train.txt/val.txt；完整manifest的split计数不是可用数量。'),
'proposal-runs-20261130-v1':('自动标注草稿档案','proposals.jsonl有1433条status=suggested的旧模型草稿。report明确必须人工显式保存才能进入训练导出，human_annotations_modified=false。启动时报告human_annotations_at_start=49；annotations-at-start.jsonl实际59条事件、58 reviewed+1 unreadable，按id最后事件折叠正好49个reviewed，吻合报告；旧unreadable事件已被后续审核覆盖。','图像id关联real-v1，本目录没有图像副本或独立train/val/test训练导出。模型选择仅使用train的25张校准样本，选中frozen-bn-warmup权重哈希e081a469218b67ffea12dfa3ce866f02eca21bb9aa6d8aca4edc9491bdaa12ff；exact=2/25、CER=0.5846153846153846为探索性标注辅助校准，不是独立测试准确率。旧1433条不得写成人工真值；与后续审核样本可能重叠。'),
'original-style-v1':('原生成器风格合成数据','2528张合成图像，train2400、val128，无test。train为960张4位纯字母数字+1440张3中文3字母数字混合6位；val为51+77。生成种子20261202是配置值，不是采集时间。生成器直接提供text、逐字colors、target_color、answer，truth_status=synthesized、label_source=generator。','使用原生成器、字体、变形与噪声流程，非真实人工标签。原字表3601，支持3600字符，其中中文3564；䜣因字体cmap缺失排除。train覆盖3564个支持中文，每字1–2次；val覆盖231字。provenance声明生成阶段未读真实图、真实标签或test59；这是生成过程声明，不代表后续训练评测从未用过test59。RGB像素SHA256拒绝跨/内split重复。'),
'captcha-evaluation-20261130':('验证码历史评测快照','57张固定样本：22真实未标注（unlabelled_not_scored）、4合成已知答案clean_control、31旧数据捆绑标签（bundled_label_not_independently_relabelled）。旧标签分层12 latin、12 mixed、7 chinese；不应称全部57张人工审核测试集。','真实图每颜色按SHA256排序取前6个可用候选，yellow仅4张；这22张与real-v1共享并保留test身份。旧样本来自历史datasets/test/inputs.npy并从归一化像素恢复；原采集时间、权重独立性未确立，分层切片不代表自然分布。该快照已用于多模型历史评测，没有新盲测地位，不代表站点级成功率。'),
'public-ocr-study-20261130':('公开文档OCR研究切片','16张OmniDocBench官方demo标注裁剪：printed4、handwritten4、table4、formula4；task=text8/table4/formula4。ground_truth分别为文本、HTML表格、LaTeX公式，来自上游annotation，未人工改答案；不能把不同任务统一当纯文本验证码训练标签。','来源固定OmniDocBench提交3b9b0bb6c778fff2a28c9123e2616443f1888296，推理前按固定哈希选择。printed/table各2中文2英文；handwritten来自两页各2块；formula来自符合条件的两页各2条。裁剪六像素边距，尺寸超过1280或面积超过600000才缩小；保留crop_box、resize_scale与source_url。这是已见公开demo研究切片，非完整benchmark、非独立未见留出集。')}
EN={
'real-v1':('Real-image inventory and append-only annotations','1484 source files were grouped by PNG-file SHA256 into 1482 unique images: train1197, val111, test174. All frozen manifest status fields remain unlabelled; this describes the original inventory, not current annotations. The current annotation log contains 346 events, resolving by last record per id to 335 images: 328 reviewed and 7 unreadable. Automatic proposals and suggestions are not human ground truth.','Parent of real-reviewed-20261201-v1, real-export-initial and proposal-runs-20261130-v1. Splits use SHA256("captcha-v1:"+image hash) buckets, with 22 previously evaluated real images forced into test. requested_colors counts black681/blue471/red320/yellow10 are metadata occurrences, not character frequencies.'),
'real-reviewed-20261201-v1':('Human-reviewed real OCR export','The directory retains all 1482 parent images and frozen inventory rows. Actual supervised export: 328 rows, train247/val22/test59; 1147 unlabelled and 7 unreadable. The annotation snapshot has 346 events; last record per id yields 335 images, with 328 reviewed and 7 unreadable. empty_targets=3 counts empty requested-color answers inside the 328 full-text OCR rows; these are neither extra rows nor empty full-text labels.','Parent: real-v1. Each split TXT line is relative image path, TAB, full text. Join annotations by id using the last event; frozen manifest status is not the current label state. These 59 test images had already been inspected in earlier experiments. The eight candidates and gating rules for the current experiment were locked before this evaluation of the 59 images; the set is therefore a historical reference rather than a fresh blind test. The original 22 evaluated real images remain in test.'),
'real-export-initial':('Initial empty export template','Actual exports are train0/val0/test0, with an empty annotation snapshot. All 1482 parent images remain present. The report records unlabelled1482, unreadable0 and empty_targets0. This is an initial inventory snapshot and empty export template, not a supervised training dataset.','Parent: real-v1. The frozen manifest inventory split1197/111/174 does not count exported training examples. See real-reviewed-20261201-v1 for the subsequent usable export.'),
'synthetic-v1':('Initial synthetic OCR data','576 generated images: train512/val64, no test. Labels are generator-known (synthetic_known), not human-reviewed real samples. text is the full string; colors aligns with characters; target_color selects a color; answer is its character subsequence. seed and sha256 support traceability.','Shared parent of synthetic-color-v1/v2. Intended for pipeline validation and warm start, not evidence of real CAPTCHA accuracy. Provenance records the limited alphabet and font hash; font, vocabulary and rendering coverage limit transfer to real images.'),
'synthetic-color-v1':('Synthetic color views, first version','2314 views from 576 synthetic-v1 parents: train2055/val259, no test. Views: full576/red445/blue423/black429/yellow441. Eight missing-mask views were rejected; 558 known empty targets were omitted from CTC training. Neither omission category is an extra manifest sample. All 2314 rows are listed; v1 has no included flag.','Parent splits are inherited, but different parents can yield identical filtered images. One identical blue view with text 京 appears in both train and val, causing leakage. Prefer synthetic-color-v2 with its inclusion filter. Views are correlated derivatives, not independently collected images.'),
'synthetic-color-v2':('Synthetic color views with duplicate exclusion','The manifest and physical images still contain 2314 rows/files (raw split2055/259). Only 2313 rows are included: train2054/val259, no test. One train blue view (text 京) is included=false; its val counterpart is retained. The file remains present. Eight missing masks and 558 empty targets remain recorded as omissions.','Common parent: synthetic-v1; corrects the v1 cross-split identical PNG. Duplicate ownership prefers test > val > train without moving parents. Filter included=true and follow the actual split TXT lists; raw manifest split totals are not the usable totals.'),
'proposal-runs-20261130-v1':('Archived automatic annotation drafts','1433 proposals have status=suggested. The report requires explicit human save before training export and records human_annotations_modified=false. It reports human_annotations_at_start=49; the startup log contains 59 events (58 reviewed, 1 unreadable), resolving by last event per id to exactly 49 reviewed images, consistent with the report. The old unreadable event was superseded by review.','Image ids resolve against real-v1; no local image copies or supervised split exports exist here. Exploratory selection used 25 train calibration samples. Selected frozen-bn-warmup weight SHA256: e081a469218b67ffea12dfa3ce866f02eca21bb9aa6d8aca4edc9491bdaa12ff. Exact2/25 and CER0.5846153846153846 are annotation-assistance calibration, not held-out accuracy. The 1433 old drafts are not human truth and can overlap later reviewed records.'),
'original-style-v1':('Original-generator-style synthetic data','2528 synthesized images: train2400/val128, no test. Train: 960 four-character alphanumeric +1440 six-character mixed (3 Chinese, 3 alphanumeric); val: 51+77. Seed20261202 is a configuration value, not a collection date. Generator labels include text, per-character colors, target_color and answer; truth_status=synthesized and label_source=generator.','Uses the original generator, fonts, distortions and noise. Original vocabulary3601; supported3600 including3564 Chinese characters; 䜣 excluded for missing font cmap. Train covers all3564 Chinese characters at1–2 occurrences each; val covers231. Provenance says generation read no real images, real labels or test59; this is a generation statement, not proof of later evaluation independence. RGB pixel SHA256 rejection covers within- and across-split duplicates.'),
'captcha-evaluation-20261130':('Historical CAPTCHA evaluation snapshot','57 frozen examples: 22 real unlabelled_not_scored, 4 generator-known clean controls, and31 bundled_label_not_independently_relabelled examples (12 Latin/12 mixed/7 Chinese). These are not57 human-reviewed test samples.','Real selection used the first six distinct SHA256-sorted candidates per color; yellow had only4. These22 images also occur in real-v1 and are reserved in test. Legacy images were recovered from normalized bundled datasets/test/inputs.npy; exact collection time and independence from weights are unknown. Stratified sampling does not represent natural proportions. This previously evaluated snapshot is not a fresh blind test or a site-level success benchmark.'),
'public-ocr-study-20261130':('Public-document OCR study subset','16 crops from official OmniDocBench demo annotations: printed4/handwritten4/table4/formula4; tasks text8/table4/formula4. ground_truth holds text, HTML or LaTeX from upstream annotations, without manual answer edits. These task types must not be collapsed into one plain CAPTCHA target.','Pinned OmniDocBench commit3b9b0bb6c778fff2a28c9123e2616443f1888296; deterministic selection before inference. Printed and table examples each include2 Chinese+2 English; handwriting uses2 blocks from each of2 pages; formulas use2 items from each of2 eligible pages. Crops add6 pixels and downscale only above1280 maximum side or600000 pixels. Preserve source_url, crop_box and resize_scale. This is an already observed public demo slice, not the full benchmark or an independent unseen holdout.')}
COMMON_ZH='''本次只准备说明文档；没有复制/改写原图与标签，没有转换Arrow/Parquet，也没有上传Hugging Face。数据文件不包含在此文档目录。许可未指定；本卡有意省略license元数据，不据公开可访问性推断再分发权。真实采集图、旧捆绑样本、上游文档页、字体和生成器代码的权限须分别确认，不能统一套用模型许可。公开文档可能包含姓名、联系方式等内容，发布前须审核对应内容及权利。用途为离线OCR研究与已授权的数据分析，局限包括小规模、字体/颜色/域偏差、历史曝光和标签噪声。'''
COMMON_EN='''Documentation only: original images and labels were not copied or edited; no Arrow/Parquet conversion or Hugging Face upload was performed. Data assets are not included in this documentation directory. License is unspecified, so license metadata is intentionally omitted. Public accessibility does not establish redistribution permission. Collection images, legacy samples, source document pages, fonts and generator code require separate rights review; model licenses do not automatically cover data. Public pages may contain names or contact details requiring review before release. Intended use is offline OCR research and authorized data analysis, with limits from small size, domain/font/color biases, historical exposure and label noise.'''
SCHEMA_ZH='''清单字段以本地证据为准：`image`为相对路径string；`split`为train/val/test（评测快照没有固定split）；`id`/`sha256`为string标识或文件哈希。`text`/`answer`为string，`colors`为与text逐字对齐的string数组，`target_color`/`view`为颜色名，`parent_id`链接父图；`included`为布尔值。真实图`size`为[宽,高]整数数组，`sources`/`requested_colors`为string数组；annotation事件含`status`与`reviewed_at`。草稿含浮点`confidence`、逐字`characters`对象数组、`warnings`和`weights_sha256`，不等于标签可信度认证。公开文档含`annotation`对象、`ground_truth`字符串、`source_url`、整数`crop_box`、`input_size`与浮点`resize_scale`。未列于本版本字段清单的字段不应凭空补造。'''
SCHEMA_EN='''Fields reflect local evidence: `image` is a relative string path; `split` is train/val/test (the evaluation snapshots have no fixed split). `id`/`sha256` are string identifiers/file hashes. `text`/`answer` are strings; `colors` is a per-character string array; `target_color`/`view` identify colors; `parent_id` links parents; `included` is boolean. Real-image `size` is integer [width,height]; `sources`/`requested_colors` are string arrays; annotation events contain `status` and `reviewed_at`. Drafts contain numeric `confidence`, per-character object arrays, warnings and a weights hash, none certifying truth. Public crops contain an annotation object, ground_truth string, source_url, integer crop_box/input_size and numeric resize_scale. Do not invent fields absent from this version's observed field list.'''
ADAPT_ZH='''下面是待执行的适配约定，并非已经导出的文件：建立新的`hf-data/train/`、`hf-data/validation/`、`hf-data/test/`，每个split放图像及`metadata.jsonl`；源`val`映射为`validation`。JSONL每行的`file_name`必须是相对于该metadata文件的真实图片路径；复制原`text`、`colors`、`answer`、来源和父关系，不用目录名推导OCR标签。例如（占位说明，不是本版真实样本）：

```json
{"file_name":"example.png","text":"A7","truth_status":"synthetic_known"}
```

转换时依本版规则选行：真实审核集按最后事件且status=reviewed并匹配导出TXT；v2按included=true；草稿仅供审查且status保留suggested，不作为监督训练；空模板没有可导出的监督行；评测样本放单独`evaluation/`并显式指定为test，不把它当新的盲测。评测R样本保留null真值；公开文档保留ground_truth/task，避免字段类型混用。跨颜色/视图必须保留parent_id和相同父split。目录中的未纳入图像不可随意被ImageFolder自动发现；只在新适配目录放选中图片。

适配后可本地检查（未在本次执行）：

```python
from datasets import load_dataset
ds = load_dataset("imagefolder", data_dir="hf-data", drop_labels=True)
# For an evaluation-only directory:
# ds = load_dataset("imagefolder", data_files={"test": "hf-data/evaluation/**"}, drop_labels=True)
```
'''
ADAPT_EN='''This is a proposed mapping, not an existing export: create a separate `hf-data/train/`, `validation/` and `test/`, each containing selected images and metadata.jsonl. Map source val to validation. Each JSONL `file_name` must resolve relative to that metadata file. Carry actual text/colors/answer, provenance and parent fields; do not infer OCR targets from folder names. Placeholder, not a real record:

```json
{"file_name":"example.png","text":"A7","truth_status":"synthetic_known"}
```

Select reviewed data by last annotation event, reviewed status and actual TXT membership; v2 by included=true. Keep draft status=suggested for review only; the empty template has no supervised rows. Evaluation-only samples belong in a separate evaluation directory explicitly mapped to test, retaining their historical status. R samples retain null truth; public document crops retain ground_truth/task with consistent field types. Preserve parent_id and parent split for views. Copy only selected images into the new directory, avoiding automatic discovery of excluded files.

Suggested local check after a future export (not executed here):

```python
from datasets import load_dataset
ds = load_dataset("imagefolder", data_dir="hf-data", drop_labels=True)
# Evaluation only:
# ds = load_dataset("imagefolder", data_files={"test": "hf-data/evaluation/**"}, drop_labels=True)
```
'''
LINKS='[Hugging Face dataset cards](https://huggingface.co/docs/hub/datasets-cards) · [ImageFolder and metadata](https://huggingface.co/docs/datasets/image_dataset)'
for entry in CAT:
 name=entry['id'];base=next(b for n,b,m in SPECS if n==name);dest=OUT/name;dest.mkdir(exist_ok=True)
 zh_title,zh_summary,zh_history=ZH[name];en_title,en_summary,en_history=EN[name]
 fields=', '.join('`'+k+'`' for k in entry['record_fields'])
 evidence=', '.join('`'+e['file']+'`' for e in entry['evidence_files'])
 actual=f"{entry['source_image_files']} image files; {entry['manifest_rows']} manifest/draft rows; {entry['file_duplicates']['duplicate_excess_rows']} repeated file-hash rows; {entry['rgb_pixel_duplicates']['cross_split_groups']} cross-split RGB duplicate groups (raw manifest)."
 zh=f'''# {name} — {zh_title}

## 数据身份与数量

{zh_summary}

## 来源、父子关系与评测曝光

{zh_history}

## 本地核验与字段

{actual}

实际字段：{fields}。

{SCHEMA_ZH}

证据：{evidence}。核验日期：2026-12-01。图像引用缺失{len(entry['missing_images'])}条，声明文件哈希不匹配{len(entry['image_sha256_mismatches'])}条。完整绝对源路径与字节大小仅在用户私有dataset-catalog.json，不应随公共卡发布。

## 使用范围、许可与限制

{COMMON_ZH}

## Hugging Face适配建议

{ADAPT_ZH}

官方文档（2026-12-01核对）：{LINKS}。
'''
 en=f'''# {name} — {en_title}

## Identity and counts

{en_summary}

## Provenance, relationships and evaluation exposure

{en_history}

## Local audit and schema

{actual}

Observed fields: {fields}.

{SCHEMA_EN}

Evidence: {evidence}. Audited2026-12-01. Missing image references: {len(entry['missing_images'])}; declared file-hash mismatches: {len(entry['image_sha256_mismatches'])}. Absolute source paths and byte sizes exist only in the private dataset-catalog.json, which must not accompany a public card unchanged.

## Use, rights and limitations

{COMMON_EN}

## Proposed Hugging Face adaptation

{ADAPT_EN}

Official documentation, checked2026-12-01: {LINKS}.
'''
 front='---\n'+yaml.safe_dump({'language':['zh','en'],'task_categories':['image-to-text'],'tags':['ocr','captcha' if name!='public-ocr-study-20261130' else 'document-ocr','documentation-only']},sort_keys=False)+'---\n\n'
 (dest/'README.zh-CN.md').write_text(zh)
 (dest/'README.en.md').write_text(en)
 (dest/'README.md').write_text(front+'中文说明见下；English follows.\n\n'+zh+'\n---\n\n'+en)
(OUT/'README.md').write_text('# 数据集文档 / Dataset documentation\n\n仅文档，未附数据、未转换、未上传。Documentation only; no data assets, conversion or upload.\n\n'+ '\n'.join(f"- [{e['id']}]({e['id']}/README.md) — rows {e['manifest_rows']}, included {e['included_rows']}" for e in CAT)+'\n\n`dataset-catalog.json` 是含绝对路径、哈希与大小的用户私有清单；不可原样公开。`build_cards.py`是本地可复核生成脚本，同样包含私有源路径，不属于公共卡。\n\n'+LINKS+'\n')
# Structural and numeric verification; no data source writes.
checks=[]
for e in CAT:
 d=OUT/e['id'];md=(d/'README.md').read_text();meta=yaml.safe_load(md.split('---',2)[1]);assert 'license' not in meta
 for p in d.glob('README*.md'):
  text=p.read_text();assert '/Users/' not in text and '/Volumes/' not in text
  for target in re.findall(r'\]\(([^)]+)\)',text):assert target.startswith('https://huggingface.co/docs/')
 assert not e['missing_images'] and not e['image_sha256_mismatches']
 checks.append({'dataset':e['id'],'yaml_valid':True,'three_cards_exist':len(list(d.glob('README*.md')))==3,'public_paths_scrubbed':True})
assert len(ROWS['synthetic-v1'])==576 and len(ROWS['original-style-v1'])==2528
assert len([r for r in ROWS['synthetic-color-v2'] if r['included']])==2313
report=read(DATA/'real-reviewed-20261201-v1/export-report.json');assert sum(report[s] for s in ['train','val','test'])==328
for name in ['real-reviewed-20261201-v1','real-export-initial','synthetic-v1','synthetic-color-v1','synthetic-color-v2','original-style-v1']:
 base=next(b for n,b,m in SPECS if n==name)
 for split in ['train','val','test']:
  p=base/(split+'.txt')
  if not p.exists():continue
  lines=p.read_text().splitlines();expected=report[split] if name=='real-reviewed-20261201-v1' else 0 if name=='real-export-initial' else sum(r.get('split')==split and r.get('included',True) for r in ROWS[name])
  assert len(lines)==expected,(name,split,len(lines),expected)
(OUT/'validation-report.json').write_text(json.dumps({'audit_date':'2026-12-01','status':'passed','checks':checks,'source_checks':['image references exist','declared PNG SHA256 matches','RGB duplicate grouping','split TXT row counts match usable records','reviewed latest-event and export report counts','synthetic totals and v2 included counts'],'external_docs':'two official Hugging Face pages opened successfully; loader example not executed','limitations':['No Arrow conversion or upload performed','No automated licensing clearance','Cards do not bundle actual datasets']},indent=2)+'\n')
# Additional legacy arrays and post-hoc derivative requested by the inventory audit.
import numpy as np
legacy=ROOT/'captcha-workspace/captcha/fpyzm'
legacytest=legacy/'datasets/test'
borrowed=read(ROOT/'测试记录/borrowed-files-before.json')
arrayaudit=[]
for p in sorted(legacytest.glob('*.npy')):
 a=np.load(p,allow_pickle=False,mmap_mode='r'); expected=next(v for k,v in borrowed.items() if k.endswith('/datasets/test/'+p.name));assert digest(p)==expected
 arrayaudit.append({'file':p.name,'bytes':p.stat().st_size,'shape':list(a.shape),'dtype':str(a.dtype),'min':float(a.min()),'max':float(a.max()),'sha256':digest(p),'matches_historical_hash':True})
inputs=np.load(legacytest/'inputs.npy',allow_pickle=False,mmap_mode='r'); ih=[hashlib.sha256(np.rint((a+1)*127.5).clip(0,255).astype('uint8').tobytes()).hexdigest() for a in inputs]
temp=legacy/'datasets/train/.inputs.npy.yWdbkE4QyU'
with temp.open('rb') as f:
 version=np.lib.format.read_magic(f)
 if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
 else:shape,fortran,dtype=np.lib.format.read_array_header_2_0(f)
 offset=f.tell()
expectedbytes=offset+int(np.prod(shape))*dtype.itemsize
assert temp.stat().st_size<expectedbytes
legacyentry={'id':'legacy-fpyzm-test','source_path':str(legacytest),'manifest_rows':644,'included_rows':644,'source_total_bytes':sum(a['bytes'] for a in arrayaudit),'arrays':arrayaudit,'recovered_pixel_duplicate_excess':len(ih)-len(set(ih)),'training_independence':'unknown','selected_historical_evaluation_rows':31,'label_origin':'bundled labels; not independently relabelled','documentation_only':True}
partialentry={'id':'legacy-fpyzm-train-partial','source_path':str(temp),'manifest_rows':0,'included_rows':0,'header_declared_shape':list(shape),'dtype':str(dtype),'header_bytes':offset,'source_total_bytes':temp.stat().st_size,'expected_total_bytes':expectedbytes,'missing_bytes':expectedbytes-temp.stat().st_size,'sha256':digest(temp),'training_labels_present':False,'status':'incomplete-transfer-residue; not a training dataset','documentation_only':True}
follow=read(ROOT/'研究与实测记录/followup-manifest.json')['samples'][0];fp=ROOT/'研究与实测记录'/follow['image'];assert digest(fp)==follow['sha256']
followentry={'id':'public-ocr-study-P02D-diagnostic','source_path':str(fp),'source_total_bytes':fp.stat().st_size,'manifest_rows':1,'included_rows':1,'new_independent_samples':0,'parent_id':'public-ocr-study-20261130/P02','sha256':digest(fp),'transform':follow['transform'],'documentation_only':True}
CAT.extend([legacyentry,partialentry,followentry])
(OUT/'dataset-catalog.json').write_text(json.dumps({'visibility':'private-local-inventory; do not publish unchanged','audit_date':'2026-12-01','datasets':CAT},ensure_ascii=False,indent=2)+'\n')
def extra_card(name,zh,en):
 dest=OUT/name;dest.mkdir(exist_ok=True)
 zh+="\n\n## 许可与状态\n\n"+COMMON_ZH+"\n\n"+LINKS+'\n'
 en+="\n\n## Rights and status\n\n"+COMMON_EN+"\n\n"+LINKS+'\n'
 front='---\nlanguage:\n- zh\n- en\ntask_categories:\n- image-to-text\ntags:\n- ocr\n- documentation-only\n---\n\n'
 for fn,txt in [('README.zh-CN.md',zh),('README.en.md',en),('README.md',front+zh+'\n\n---\n\n'+en)]:
  assert '/Users/' not in txt and '/Volumes/' not in txt
  (dest/fn).write_text(txt)
extra_card('legacy-fpyzm-test',f'''# legacy-fpyzm-test — 旧模型捆绑测试数组

## 实际文件与schema

完整本地文件：inputs.npy形状(644,35,90,3)，float64，值域[-1,1]；labels_str.npy与labels_color.npy均(644,6)，float64但语义是整数类别索引。文字索引0..1282；颜色索引0..3。三个文件均用np.load(allow_pickle=False,mmap_mode="r")实际读取，并逐个SHA256匹配历史borrowed-files-before.json。像素恢复后重复行额外数量={legacyentry['recovered_pixel_duplicate_excess']}。

## 来源与曝光

pretreat.py描述从get_captcha标注PNG及filename2labels.json转换，RGB/127.5-1归一化；每行6字符，文字索引按string.txt解码，颜色按color.txt（红黄蓝黑）解码。没有可核验采集日期或独立复标信息；不声称644行为新人工真值。唯一现有完整split为test644，本地没有完整train及其标签。31行已被抽取进captcha-evaluation-20261130，与该快照重叠，不可相加统计独立样本。模型训练与此test的独立性未建立；模型.h5本机缺失不妨碍说明现有数组，但不能声称模型可本地复现。

## 未来Hugging Face适配

在新目录将每张恢复为uint8 PNG：round((normalized+1)*127.5)，不生成新内容；按原始行号保留source_index，将字符索引和颜色索引用原表解码，构建test/metadata.jsonl的file_name、text、colors、truth_status=bundled_label_not_independently_relabelled。不要把类别索引直接当OCR文本或新增train。此处未执行转换。
''',f'''# legacy-fpyzm-test — Legacy bundled test arrays

## Files and schema

Complete local arrays: inputs.npy (644,35,90,3), float64 in[-1,1]; labels_str.npy and labels_color.npy both(644,6), float64 with integer class-index semantics. Character indices span0..1282; colors0..3. All three were opened with np.load(allow_pickle=False,mmap_mode="r") and their SHA256 values match historical borrowed-files-before.json individually. Recovered pixel duplicate excess: {legacyentry['recovered_pixel_duplicate_excess']}.

## Origin and exposure

pretreat.py documents conversion from annotated get_captcha PNGs plus filename2labels.json using RGB/127.5-1 normalization. Each row has6 characters; decode character indices with string.txt and colors with color.txt(red,yellow,blue,black). Collection dates and independent relabelling are unverified. The644 rows are bundled labels, not newly reviewed truth. Only test644 is complete locally; no complete training inputs and labels are present. Thirty-one rows already appear in captcha-evaluation-20261130 and must not be counted as new independent data. Independence from legacy model training is unknown; its .h5 file is absent locally, so no complete model reproduction is claimed.

## Future Hugging Face mapping

In a separate output directory recover uint8 PNGs with round((normalized+1)*127.5), preserving original row source_index. Decode through the original character/color tables and produce test/metadata.jsonl with file_name,text,colors and truth_status=bundled_label_not_independently_relabelled. Numeric indices are not OCR strings; do not invent a train split. No conversion was executed here.
''')
extra_card('legacy-fpyzm-train-partial',f'''# legacy-fpyzm-train-partial — 不完整传输残留

这是隐藏文件.inputs.npy.yWdbkE4QyU的存在性和损坏范围记录，不是完整训练集。NPY头声明shape={shape}、dtype={dtype}，头{offset}字节，完整应为{expectedbytes}字节；实际仅{temp.stat().st_size}字节，缺{expectedbytes-temp.stat().st_size}字节。只解析头并核实际大小，不能将头里的7000行称为7000张ready训练图；同目录未见train labels_str.npy或labels_color.npy。完整np.load/mmap不可作为可用数据加载，不从残片恢复、补零或生成标签。本次可用训练行数0、split不成立。若未来找回完整原输入和匹配标签，应先核哈希和逐行对齐，再另建版本与ImageFolder；当前没有可提供的imagefolder加载示例或metadata.jsonl。
''',f'''# legacy-fpyzm-train-partial — Incomplete transfer residue

This documents the hidden file .inputs.npy.yWdbkE4QyU, not a complete training dataset. Its NPY header declares shape={shape}, dtype={dtype}, header bytes={offset}; expected complete size={expectedbytes} bytes, actual={temp.stat().st_size}, missing={expectedbytes-temp.stat().st_size}. Only the header and actual byte size were inspected; a7000-row header does not establish7000 usable images. Matching training labels_str.npy and labels_color.npy are absent. The full array cannot be treated as loadable training data. No partial reconstruction, zero filling or inferred labels was attempted. Usable training rows=0; no valid split. A future recovered complete input+label set requires hashes and row alignment before a new version and ImageFolder export. There is no current loadable ImageFolder or metadata.jsonl.
''')
extra_card('public-ocr-study-P02D-diagnostic','''# public-ocr-study-P02D-diagnostic — 后验放大诊断

followup-manifest.json记录P02D_up3.png一张，由public-ocr-study-20261130的P02进行3倍Lanczos放大。source_page、annotation_id=83与ground_truth沿用P02；输入尺寸369×426。manifest的resize_scale仍为1，须结合transform="3x Lanczos of frozen P02, exploratory after observing failure"解读，不能把该字段误读为未变换。文件SHA256已核对。这是在观察失败后开展的诊断，独立样本增量为0，不把原16张变成17张新盲测；不替换原基准分数或据此概括模型排名。未来若映射ImageFolder，单独diagnostic/test分组并保留parent_id=P02、transform与ground_truth，不能与父图跨train/test拆分。仅说明文档，未生成适配文件。
''','''# public-ocr-study-P02D-diagnostic — Post-hoc upsampling diagnostic

followup-manifest.json records one P02D_up3.png image, a3x Lanczos derivative of public-ocr-study-20261130/P02. source_page, annotation_id83 and ground_truth are inherited. Input size369×426. The manifest still says resize_scale=1, which must be interpreted together with transform="3x Lanczos of frozen P02, exploratory after observing failure"; it does not imply an unmodified image. File SHA256 was verified. This diagnosis followed an observed failure and adds0 independent examples. It does not turn16 benchmark samples into17 fresh blind tests, replace original scores or justify model rankings. Any future ImageFolder mapping should isolate a diagnostic test group and retain parent_id=P02, transform and ground_truth; never separate parent and derivative across train/test. No adaptation files were produced.
''')
# Clarify total physical files versus referenced population, and preserve derivative accounting.
for e in CAT[:10]:
 for p in (OUT/e['id']).glob('README*.md'):
  txt=p.read_text();txt+='\n\nInventory note / 库存说明：Physical image counts above scan the entire source tree, including auxiliary and transformed images; manifest population is the version size. 上述物理图片数扫描整个源目录，包括辅助和变换图；版本样本数以manifest为准。\n'
  if e['id']=='public-ocr-study-20261130':txt+='P02D is a post-hoc3x Lanczos diagnostic of P02, adds0 independent samples; see public-ocr-study-P02D-diagnostic. P02D为P02后验3倍放大，独立样本增量0。\n'
  if e['id']=='synthetic-v1':txt+='The source tree has577 physical images but the manifest references576; do not automatically import unlisted auxiliary images. 源树577个图像文件不等于576条清单样本，未列辅助图不能自动加入。\n'
  p.write_text(txt)
(OUT/'README.md').write_text('# 数据集文档 / Dataset documentation\n\n仅文档，未附数据、未转换、未上传。Documentation only; no data assets, conversion or upload.\n\n'+'\n'.join(f"- [{e['id']}]({e['id']}/README.md) — rows {e['manifest_rows']}, included {e['included_rows']}" for e in CAT)+'\n\n`dataset-catalog.json`含绝对路径、哈希与大小，为用户私有清单；`build_cards.py`含私有源路径。两者不可原样发布。\n\n'+LINKS+'\n')
validation=read(OUT/'validation-report.json');validation['additional_checks']={'legacy_arrays_safe_numpy_load_and_hash_match':True,'partial_header_expected_and_actual_size':True,'P02D_hash_and_parent_transform':True,'total_documented_entries':len(CAT),'total_dataset_cards':len(list(OUT.glob('*/README*.md')))}
for p in OUT.glob('*/README.md'):
 meta=yaml.safe_load(p.read_text().split('---',2)[1]);assert isinstance(meta,dict) and 'license' not in meta
for p in OUT.glob('*/README*.md'):
 txt=p.read_text();assert '/Users/' not in txt and '/Volumes/' not in txt
 assert not re.search(r'\b(?:\d{1,3}\.){3}\d{1,3}\b',txt)
validation['additional_checks']['all_cards_yaml_and_private_path_scan']=True
(OUT/'validation-report.json').write_text(json.dumps(validation,indent=2)+'\n')
print('Additional entries and all cards verified:',len(CAT))
