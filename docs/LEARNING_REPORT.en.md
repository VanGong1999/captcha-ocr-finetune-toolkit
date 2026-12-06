# Learning report: fine-tuning with the new 3,291 CAPTCHAs
## From original images and CTC updates to complete color-conditioned answers

The final candidate is the **equal parameter mean of epoch002 and epoch003**. On the same 594 development VAL images, accepted business answers improve from the retained baseline's 557 to 572 (93.77% to 96.30%). A single post-lock evaluation gives 620/655 TEST (94.66%): 160/172 historical-source images (93.02%) and 460/483 new held-out images (95.24%). These labels were model-assisted human review, not blind independent annotation. Historical exposure and the new source group are reported separately. Full OCR, requested answers, a working local API and official website verification are separate outcomes. [E18,E19]

The standard model root has passed anonymous verification of all 14 files at revision `0bedb76d98eac48504414002fb915a8f0c8e0707`. All 15 dataset transport files passed the same check at `c92e31204d758c6ad213cbef20b019f04cbf51b7`. Historical model uploads remain in progress. A complete GitHub source/documentation commit and fresh-environment installation require their own receipts. The official website driver has not completed new-model end-to-end acceptance. None of those remaining boundaries is represented here as a passed check. [E23]

[Code](https://github.com/VanGong1999/captcha-ocr-finetune-toolkit) · [Model](https://huggingface.co/gong0907/tax-invoice-captcha-ocr) · [Dataset](https://huggingface.co/datasets/gong0907/tax-invoice-captcha-datasets) · [中文全文](LEARNING_REPORT.zh-CN.md)

Read sections 1–8 to understand the learning problem, 9–12 to reproduce the workflow, 13–17 to interpret results and failures, and 18–20 to decide what should happen next. Commands are reproduction templates, not claims that training or TEST inference was rerun while writing this report. Evidence labels refer to the adjacent positively projected `source-evidence.json`. The earlier draft is preserved as an earlier state of knowledge.

## 1. What was actually fine-tuned?

This is **OCR with CTC and color-conditioned business postprocessing**. The inputs are an image and its actual displayed question, for example “enter the verification text” or “enter the blue text.” The recognition network produces a distribution over characters along a horizontal sequence. CTC converts that sequence into text. The business runtime then combines the question, character spans, colors and, when needed, a masked view. A correct full transcription does not automatically imply a correct color-selected answer. [E07,E08]

This is not conversational prompting or LoRA training. The actual training script constructs AdamW over `model.parameters()` and continues updating learnable PP-OCRv5 recognition parameters. Freezing BatchNorm running statistics does not freeze the rest of the network or disable gradients. Model suggestions were not automatically promoted to ground truth. [E04]

Measured shapes are `[B,3,48,320]` at the input and `[B,40,3635]` at the classifier output. There are 19,258,411 scalar parameters, approximately 19.26M. `B` is batch size. Forty is the number of temporal positions, not a declaration that every image contains forty characters. The 3,635 classes include CTC blank id 0. These interfaces differ from language-model tokens and conversational context windows. [E10]

```text
original image + real question
  → review full text, every character color and label status
  → freeze original-image groups and TRAIN/VAL/TEST roles
  → TRAIN full/masked views → raw logits → log_softmax → CTC → updates
  → fit color/acceptance parameters on TRAIN; compare candidates on VAL
  → lock weights, vocabulary, preprocessing, decoder, color config and sources
  → evaluate frozen TEST once
  → accept local OCR and official website operation separately
```

The most useful first lesson is to identify which arrow failed. Extra training cannot repair an incorrectly parsed question or prove what a website response means.

## 2. What belongs in one reviewed label?

Use a completely invented teaching image: the left-to-right text is `林A8河`, with colors `black, blue, blue, red`. The full transcription is `林A8河`; the blue answer is `A8`; an ALL question asks for the whole string. [E01,E07]

|Field|Teaching value|Purpose|
|---|---|---|
|`text`|`林A8河`|Complete ordered text; current review/train/eval normalize ASCII uppercase; raw history retains originals|
|`colors`|`["black","blue","blue","red"]`|One aligned color for each character|
|`requested_modes`|`["blue"]`|The actual question, separate from glyph colors|
|`answer`|`A8`|Derived from full truth and the question|
|`status`|`reviewed`|Distinguish accepted truth, proposals and unreadables|
|parent/image identity|content identity|Trace derived views and prevent split leakage|
|split/exposure|TRAIN, VAL or TEST plus history|State which uses are allowed|

A proposal is a draft. A reviewer must inspect the entire image, each character, its color and the question before saving. Confirming only the requested answer leaves the other characters unchecked, even though full-image CTC training and span localization still need them.

`unreadable` means the reviewer cannot reliably establish truth, not merely that a model failed. Keep the original image, status and reason; unknown transcription remains null. A known empty answer `""` is different: the image may be readable but contain no character of the requested color. The current nonempty CTC training path does not consume an empty masked target. Business evaluation nevertheless keeps the original image and its known empty answer in the denominator. Removing inconvenient empties would change the task. [E02,E03]

## 3. ALL, literal BLACK and the legacy black channel

ALL selects every character. Literal BLACK selects only genuinely black characters. In the invented example, ALL returns `林A8河`, BLACK returns `林`, and BLUE returns `A8`. The label “black” attached to a character is always a literal glyph color; it must never be rewritten to ALL. [E07]

The historical collector used `requested_colors=["black"]` as an ALL-question channel. That field encoded a legacy question route; it did not assert that all glyphs were black. An explicit `requested_modes=["black"]` means literal BLACK. The resolver gives priority to the actual recognized question, then explicit modes, then the documented legacy convention. An unknown question fails for review instead of silently becoming black. [E02]

The public schema therefore keeps canonical `target_mode/requested_modes/answer` alongside `raw_target_color/raw_requested_colors/raw_requested_modes/raw_answer`. Resolution/status fields explain how the derived interpretation was obtained. Historical bytes and meaning remain traceable without requiring private original payloads.

The publication audit corrected 506 derived modes from black to ALL. Another 171 rows already had target ALL but retained a black requested-mode proxy, so 677 derived requested-mode rows changed in total. **Zero answer strings changed.** Original fields were retained. Current reviewed modes are ALL 2,192, blue 1,495, red 1,036 and yellow 27; real literal-BLACK questions number zero. Black glyphs and black training masks still exist. Their implementation tests do not establish an accuracy rate for a real question population with no observations. [E02]

This is a practical warning about impressive scores: if the target task is ambiguous, a model can appear accurate while answering a different question. Resolve the semantics before measuring or spending more compute.

## 4. Why 4,773 images, 4,750 reviewed examples and 6,998 views differ

|Original real images|New batch|Historical batch|Total|
|---|---:|---:|---:|
|All originals|3291|1482|4773|
|Readable and reviewed|3279|1471|4750|
|Unreadable|12|11|23|

Original-file and decoded-pixel audits found no old/new intersection and no cross-split pixel groups. A field named `unique_original_count=4750` refers to the readable supervised population; the population including unreadables is 4,773. Similar field names do not make those two counts contradictory. [E01]

|Source|TRAIN|VAL|TEST|
|---|---:|---:|---:|
|Historical 1471|1188|111|172|
|New 3279|2313|483|483|
|Total|3501|594|655|

Historical roles are preserved. New image-parent groups are stratified by question mode and presence of Chinese characters, with split seed 20261206 and an approximately 70/15/15 allocation. The table gives actual rounded counts. Splitting each derived image independently would allow related views of one original across roles and is unsuitable. [E01,E03]

Training has 3,501 original full views plus 3,497 admitted masked views, totaling 6,998 records. Each TRAIN parent receives at most one auxiliary mask. An ALL parent can contribute a literal-black mask as an auxiliary recognition exercise; this does not rewrite the ALL business question. Four empty mask targets are excluded from nonempty CTC supervision, while their original full views remain. [E03]

VAL is still 594 originals, not full-plus-mask copies presented as independent validation. The derived training package has no TEST supervision rows. Pixel-only duplicate guards do not consume TEST transcription truth. Masks are deterministic derivatives of reviewed labels and filtering rules, not separately independently reviewed photographs; artifacts or residual strokes remain possible.

Likewise, synthetic training/stress images, old revisions, replay rows, legacy arrays and repeated references to shared blobs do not increase the 4,773 independent real-original count. More files can mean more provenance rather than more evidence.

## 5. Assisted review is useful, but it is not blind annotation

The new labels are explicitly model-assisted human review. Prepopulation saves typing, but a suggested character can anchor the reviewer. Human corrections reduce errors without retroactively making the procedure blind. This limitation must survive into the dataset card and final accuracy report. [E01,E09]

All 61 previously assisted calibration examples are TRAIN-only. An earlier “60/61 agreement” description is not a fresh generalization score. The historical 172 TEST group includes especially the old 59 development-exposed examples; another 113 retain their historical role. Reporting source groups separately is more honest than calling all 655 a new blind test. The new 483 also retains assisted-label bias.

A test lock fixes the model, vocabulary, decoder, thresholds and selection policy before final TEST results. If a future developer studies those test errors and improves the model, that is permitted development, but the studied group has become exposed. A new final acceptance population is then needed. Renaming a file or moving it to a directory called test does not make it independent.

## 6. How CTC learns a complete string

The final classifier emits raw scores, or logits, at each temporal position. They are not probabilities. `log_softmax` across classes produces numerically stable log-emission probabilities, which CTC uses to sum the paths compatible with the target string. No manually drawn character boxes are needed for this training objective. [E04,E07]

```text
path:                         A, A, blank, A
merge consecutive repeats:   A, blank, A
remove blanks:                A, A
decoded string:               AA
```

Removing blank before collapsing repetitions would incorrectly return one A. Blank is class id 0, not a space and not an unreadable-label category. For a target to be alignable, the minimum number of temporal positions is its character count plus the number of adjacent equal-character pairs. A target such as AA needs separation in the CTC path.

The trainer checks alignment capacity and finite loss/gradients. It keeps `zero_infinity=False`; it does not silently erase an impossible alignment by zeroing infinite loss. Such a failure should lead to an input, label, width or vocabulary investigation.

A subtle framework interface mattered here: the installed HF recognition head returns softmax even in training. The project captures the final linear layer's **raw logits** with a hook and computes log_softmax and CTC explicitly. `log_softmax(softmax(logits))` is a different objective. A moving loss curve cannot prove that the intended mathematics was implemented. [E04]

Greedy takes the highest-scoring class at each time and then collapses the CTC path. Beam search retains multiple paths. A more elaborate decoder may change text without improving complete answers; changed text must also be realigned before assigning character colors. Reusing old spans after changing a string would mix incompatible interpretations.

## 7. Expanding the vocabulary requires classifier weights too

Each classifier row corresponds to a vocabulary entry. Order is part of the contract: the same weight tensor interpreted with a shuffled vocabulary predicts different characters. Editing only a text vocabulary file cannot manufacture a trained output row. [E05,E07]

TRAIN revealed one unsupported character, `抉`. The head expanded from 3,634 to 3,635 classes, retaining every previously trained classifier row and taking the new row's weight and bias from the official model's corresponding character. All non-head tensors were unchanged. Save/reload comparison was tensor-identical. Only the 3,501 TRAIN originals decided that a new row was required; VAL and TEST text did not extend the head. [E05]

This is initialization of one missing class, not training a network from scratch. Current TRAIN contains 656 distinct observed characters, but the inherited output vocabulary contains many additional legitimate pretrained characters. Deleting every unobserved class would change the problem and remove inherited capacity. A character absent from current TRAIN is not necessarily absent from the classifier.

Because head shape changed, the stage starts a new AdamW optimizer rather than pretending that the old optimizer state can be resumed unchanged. Preserve the expansion lineage so that a later reviewer can distinguish inherited parameters, copied official initialization and parameters learned in the new stage.

## 8. A training step and the actual hyperparameters

|Setting|Actual value|
|---|---|
|Initialization|Trained V5 averaged parent plus TRAIN-only new official row|
|Data|6998 TRAIN views, 594 original VAL images|
|Device/precision|MPS, FP32; no adopted AMP/half training path|
|Batch|8 views, not eight necessarily independent parent images|
|Planned epochs / actual|8 / 5, normal early stopping|
|Base learning rate|1e-5|
|Optimizer|Full-parameter AdamW, weight decay 1e-4|
|Gradient policy|clip norm 5; nonfinite gradients fail|
|Patience|3 under the trainer's full-VAL selection rule|
|Seeds|Training 20261201; split 20261206|
|Input|BGR, height 48, width up to 320, normalized zero padding|
|BatchNorm|Running statistics frozen after each train-mode transition|

A real step loads views in the epoch's shuffled order, sets LR, transfers input, clears gradients, runs the network, captures logits, builds targets and lengths, checks CTC alignment, computes log_softmax/CTC, checks finiteness, backpropagates, clips, updates AdamW and copies scalar logs. Clearing gradients clears accumulated derivatives, not the learned weights. [E04]

For planned `E=8`, one-based epoch `e`, batch start index `b` and `N=6998` views, the actual schedule is:

```text
progress = (e - 1 + b / N) / E
lr = base_lr * [0.2 + 0.8 * 0.5 * (1 + cos(pi * progress))]
             * min(1, e / 2)
```

The first epoch receives a 0.5 factor; later epochs receive 1. This is an epoch-level warmup factor, not an assumed batch-linear warmup. Changing planned epochs changes the trajectory even before an added epoch is reached.

Small-batch statistics can drift when transferring from broad text to CAPTCHAs. Freezing BN running mean/variance controls that state drift; affine parameters remain trainable. This is the adopted stable policy, not a proof that frozen BN wins on all future domains. Logged maximum gradient norms can exceed five because they are measured before clipping. That alone does not establish a clipping failure. [E04]

## 9. Warm-start, exact resume and public tensor-only weights

|Operation|Weights|Optimizer/RNG|Appropriate use|
|---|---|---|---|
|New-stage initialization|Inherited|New/reset|New data, vocabulary or explicit experimental stage|
|Strict resume|Restored|Restored and checked|Continue the same interrupted contract|
|Public safetensors|Tensor values|No complete training state|Inference or initialization of a new run|

The actual stage does not use `--resume`. The HF starting directory already contains trained parent weights and the new row; AdamW is fresh. Adding a word such as warm-start to a command is less important than describing that state correctly. [E04,E05]

The v2 resume checks cover consumed records/order, image bytes and pixels, vocabulary/architecture, source snapshots, library versions, batch, LR, planned epochs, patience, best/stale counters and Python/NumPy/CPU/device RNG. Matching directory names do not prove matching content. An already early-stopped or fully completed checkpoint is rejected as continuation of the original experiment; extending it requires an explicit new weights-only stage. [E12]

Historical public Torch exports are tensor-only safetensors with name, shape, dtype and byte proofs. Original pickle checkpoints with optimizer, RNG, private paths and lineage remain local. Public dataset projection also creates a new data identity. Public semantic reproduction and a new run are supported; matching a private resume contract or obtaining bitwise identical MPS/CUDA trajectories is not promised. Full local originals were retained rather than replaced by the public conversion. [E15,E24]

## 10. Reproduce from fixed public artifacts

The model/data revisions in the introduction are actually anonymously verified. Record the complete code commit you use separately. The known GitHub README bootstrap commit `05555d557ae6fde4d05be39feeff70a5fec73ebc` does not establish acceptance of every source/documentation file. [E23]

### Environment and standard deployment download

```bash
git clone https://github.com/VanGong1999/captcha-ocr-finetune-toolkit.git
cd captcha-ocr-finetune-toolkit
python3.12 -m venv .venv-mps
source .venv-mps/bin/activate
python -m pip install -r local-finetune/requirements-mps.lock.txt
```

The MPS lock is the complete freeze from the successfully used environment. Fresh-venv installation has not yet received a separate receipt. Choose platform-appropriate wheels; do not copy a Mac environment directory to Linux or claim an untested CUDA setup. Paddle/native tools and Arrow publication tools have separate dependency sets. Running every framework's suite in one incomplete environment produces misleading failures, while upgrading an active training venv changes the experiment. [E16]

```python
from huggingface_hub import snapshot_download
model_dir = snapshot_download(
    'gong0907/tax-invoice-captcha-ocr',
    revision='0bedb76d98eac48504414002fb915a8f0c8e0707',
    allow_patterns=['config.json','preprocessor_config.json',
                    'pipeline-config.json','model*.safetensors',
                    'model.safetensors.index.json','MANIFEST.json','LICENSES/**'],
    local_dir='downloads/selected-model')
```

The standard index and eight shards load with `AutoModelForTextRecognition.from_pretrained(model_dir, local_files_only=True)`. They total 77,315,132 shard bytes and contain 544 state tensors. Routine inference does not require downloading every historical model. The root's 14 files contain no runtime scripts; run the complete business CLI from the code checkout. [E22]

```bash
python local-finetune/scripts/full_data_predict.py \
  --model downloads/selected-model \
  --pipeline-config downloads/selected-model/pipeline-config.json \
  --image "$IMAGE_PATH" --prompt "请输入蓝色文字" --device cpu
```

The exact preprocessing contract is OpenCV uint8 **BGR**, resized height 48 and width `min(320, ceil(48*w/h))`, float32 CHW, `x/127.5-1`, and right-hand zero padding in normalized space to `[3,48,320]`. Preserve actual resized width for character spans. Color processing uses the original BGR image. A generic processor's RGB/resize defaults must not silently replace this validated contract. [E08,E20]

### Current Parquet to native training data

```python
from huggingface_hub import hf_hub_download
from datasets import load_dataset
files = {}
for split in ['train','validation','test']:
    files[split] = hf_hub_download(
        'gong0907/tax-invoice-captcha-datasets', f'current/{split}.parquet',
        repo_type='dataset', revision='c92e31204d758c6ad213cbef20b019f04cbf51b7',
        local_dir='downloaded-dataset')
# During development load only TRAIN/VAL; leave TEST to the locked evaluator.
dev = load_dataset('parquet', data_files={k:files[k] for k in ['train','validation']})
assert len(dev['train']) == 3501 and len(dev['validation']) == 594
```

In a pyarrow/Pillow environment:

```bash
python local-finetune/scripts/restore_current_captcha_dataset.py \
  --parquet-dir ./downloaded-dataset/current --output ./data/current-native
python local-finetune/scripts/build_full_data_masked.py --help
```

The bridge actually restored all 4,750 PNGs and verified each image SHA plus every character, color, requested mode and answer. Roles are 3501/594/655. Use the masked builder's documented input/output arguments on this restored version. Actual construction produced 6998 TRAIN + 594 VAL + 0 TEST supervision rows, with all 7,592 view identities, text, colors, canonical modes, answers and roles semantically equal to the original training inputs. [E25]

Forty-eight legacy VAL `target_color=black` proxies become canonical ALL. Effective modes/answers match, while raw history remains archived. Old target-proxy logs and a private resume contract are not thereby byte-identical. The public run obtains a new identity and its own receipts. Image bytes are copied and checked, not re-encoded through Pillow.

### Full historical restore and licensing

The full frozen snapshot has 53,337 logical files and 878,120,062 restored bytes. Four contiguous shards hold one gzip stream; an individual shard is not independently extractable. Download all same-revision shards, restore scripts, logical indexes and `TRANSPORT_MANIFEST.json`, then run:

```bash
python downloaded-dataset/restore_archive.py \
  --transport-root downloaded-dataset --output work/restored-history
python downloaded-dataset/restore_archive.py \
  --transport-root downloaded-dataset --verify-only work/restored-history
```

The restorer rejects absolute paths, path traversal, links and nonregular files, and does not overwrite an existing destination. Complete restoration with per-logical-file SHA verification already passed. Historical blobs are never automatically discovered as extra current training splits. Revisions, unreadables, synthetic training/stress sets and their origins remain separate. [E14]

Code retains applicable upstream MIT notices. Official weights, dependencies, fonts and collected images have their own source/licensing statements. Publishing user data does not automatically make it MIT. Only necessary CAPTCHA label, identity, review and known-origin fields are projected publicly; invoice material, HTTP/session payloads, private paths and signed URLs are excluded.

## 11. Start a new run: preserve the baseline first

Use the following only after checking the restored data and parent versions. Set `WORK` to a new writable local directory. To reproduce the historical stage, obtain the appropriate retained parent and official full-head version from their archive indexes; the selected deployment mean is a different possible future starting point, not the original stage's initialization. Do not relabel one as the other. [E04,E05]

```bash
export WORK="$PWD/work"
python local-finetune/scripts/expand_reviewed_head.py \
  --model "$WORK/models/retained-parent" \
  --official "$WORK/models/official-server" \
  --data "$WORK/data/full-train-val" \
  --out "$WORK/models/expanded-initial"

python local-finetune/scripts/mps_train.py \
  --model "$WORK/models/expanded-initial" \
  --data "$WORK/data/full-masked-train-val" --data-kind reviewed \
  --run "$WORK/runs/reproduction-v1" \
  --device mps --epochs 8 --batch 8 --lr 0.00001 --patience 3 \
  --channel-order bgr
```

Model output/run directories must be new. Inspect added characters, unchanged non-head tensors and reload identity before training. Epoch000 preserves initialization performance. Without a baseline, a developer can mistake a trained but worse model for progress merely because its final loss is small.

Explicit CPU is useful for debugging, not a performance claim or cross-device bitwise proof. CUDA requires its own environment and parity checks. Do not enable silent MPS-to-CPU fallback to hide unsupported operations, and do not borrow someone else's AMP/dtype configuration without changing and validating the contract.

Strict resume applies only to an interrupted run with remaining planned work and the same actual contract:

```bash
python local-finetune/scripts/mps_train.py \
  --model "$WORK/models/expanded-initial" \
  --data "$WORK/data/full-masked-train-val" --data-kind reviewed \
  --run "$WORK/runs/same-experiment-resumed" \
  --resume "$WORK/runs/interrupted/epoch-NNN.pt" \
  --device mps --epochs 8 --batch 8 --lr 0.00001 --patience 3 \
  --channel-order bgr
```

Do not use that template to force this already early-stopped five-epoch run to eight. Do not pass tensor-only public weights as a full resume checkpoint. A deliberately new stage should say so and obtain new optimizer state, identity and selection budget. [E12]

## 12. Canonical validation: each candidate calibrates on its own TRAIN

The trainer's `full` proxy scores the entire OCR string. Its stored-field `target` proxy reads a filtered target view. Both help monitor training, but neither is the complete production answer pipeline. Canonical evaluation starts from original-image OCR, establishes character spans, locates colors, optionally references the target-mask OCR, and constructs an answer and acceptance status from the actual question. [E04,E06,E07]

Color/acceptance parameters are fitted on TRAIN only, then applied unchanged to VAL. Different checkpoints produce different distributions; calibrate with each candidate's own TRAIN predictions rather than silently reusing a different model's fitted thresholds.

```bash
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
```

A beam-width argument accompanying method greedy does not mean beam search ran. Keep cache/model/checkpoint/source hashes so an old probability cache cannot masquerade as a new model. The development tool is limited to TRAIN/VAL; final TEST has a separate locked evaluator. [E11]

The trainer picks best epoch by full exact and then CER. Its summary's best epoch2 is therefore a valid statement about that proxy. Deployment selection uses complete accepted answers first. This project completed that additional comparison rather than shipping whichever checkpoint happened to be named best.

## 13. Five epochs, two parameter means and two decoder controls

|Epoch|Mean CTC loss|Full VAL correct /594|Full CER|Stored-target proxy /594|
|---|---:|---:|---:|---:|
|Initial 000|—|519|0.027476|540|
|1|0.234033|533|0.021086|551|
|2|0.132496|544|0.016613|561|
|3|0.074473|541|0.018211|560|
|4|0.038057|539|0.020128|557|
|5|0.017111|537|0.019489|558|

Training exited normally with code 0 after 2,885.78 seconds, about 48.10 minutes. Eight planned epochs and five actual epochs mean patience=3 stopped after three nonimproving epochs following epoch2. This was neither a crash nor eight completed epochs. [E04]

TRAIN loss falls sharply, while full VAL peaks at epoch2 and then declines. That pattern is consistent with diminishing generalization and overfitting, but one trajectory cannot isolate a single cause from label difficulty, distribution and randomness. It is already enough to reject “keep training until the loss is smallest.” Keeping early checkpoints has practical value.

|Canonical candidate|Full correct /594|Full CER|Accepted business correct /594|
|---|---:|---:|---:|
|Retained V5 averaged baseline|520|0.027157|557|
|Epoch1|533|0.021086|562|
|Epoch2|544|0.016613|572|
|Epoch3|541|0.018211|569|
|Epoch4|539|0.020128|569|
|Epoch5|537|0.019489|566|
|Epoch1/2 equal mean|536|0.019489|566|
|**Epoch2/3 equal mean**|**544**|**0.016294**|**572**|

The predeclared order is accepted business exact, full exact, then lower full CER. Epoch2/3 and epoch2 tie on the first two; CER selects the mean. It would be inaccurate to say averaging added more completely correct answers than epoch2. Relative to the retained baseline, it adds 15 correct development answers, 2.53 percentage points. That is repeatedly consulted VAL, not a website success-rate measurement. The expanded epoch000 head and retained parent are different model identities, so their 519 versus 520 full scores must be interpreted with their weights, vocabulary and pipeline. [E06,E18]

Both means are bounded 0.5/0.5 combinations of adjacent epochs from one compatible trajectory. They average 286 trainable parameter **tensors** and inherit 258 identical buffers; the model does not contain merely 286 scalar parameters. No optimizer or RNG is averaged. CPU strict byte checks and zero probes passed. Five original full checkpoints, both mean variants and deployment originals are preserved, with original source SHA identities unchanged. [E18,E24]

### Decoder controls on epoch002

The cache contains exactly 3,501 TRAIN + 594 VAL images and completed successfully. Each method recalibrated from its own TRAIN predictions, using the original bounded 18-point color grid and 1,886 non-ALL TRAIN rows. Native CPU execution was single-threaded; no TEST, truth override or enlarged search was introduced. [E06]

|Method|TRAIN full / business correct, n3501|VAL full / business correct, n594|Exit / elapsed|
|---|---:|---:|---|
|tax_greedy|3468 /3478|544 /572|0 /135.57 seconds|
|tax_beam_length, beam8/topk16, 4/6-length prior|3468 /3478|544 /572|0 /213.51 seconds|

Both have TRAIN full CER 0.001844518 and VAL CER 0.016613419. For both methods, TRAIN mode counts and full/business correct are ALL n1615:1612/1612; blue n1109:1090/1097; red n760:750/752; yellow n17:16/17. VAL is ALL n282:272/272; blue n180:159/175; red n129:110/122; yellow n3:3/3.

The allowed indices equal `list(range(3635))`: **zero additional classes are excluded, and blank class id 0 remains included**. Thus tax_greedy is mathematically a no-op here. Its prediction JSON is also byte-identical to original greedy. The bounded length beam yields the same metrics. No further synonymous vocabulary controls or wider beams were added. Simple greedy and the fixed color policy remain selected.

## 14. Read the metric, denominator and uncertainty together

|Metric|Meaning|What it does not mean|
|---|---|---|
|Full exact|The entire string matches under scoring normalization|Every requested answer is correct|
|CER|Character edit distance / total truth characters|An image-level success rate|
|Business exact|The final answer string matches|Necessarily nonempty accepted output|
|Accepted exact|Correct answer meeting the nonempty acceptance policy|Accuracy among a filtered easy subset|
|Coverage|Accepted nonempty output / all images|Correctness of those answers|
|Confidence|A decoder/postprocessor score|An automatically calibrated probability of correctness|

Canonical evaluation retains all 594 VAL rows, including one known empty truth. It does not remove empty/rejected rows to beautify accepted accuracy. ASCII is canonicalized to uppercase in current review/training/evaluation; Chinese characters are preserved. Raw historical fields retain original values. Two suspected VAL annotation issues are marked UNCONFIRMED, with `labels_changed=0`; no truth, color or row was changed to improve the score. [E07,E19]

For a binomial-style descriptive interval, Wilson can be computed without another model run:

```python
import math
def wilson(k, n, z=1.959963984540054):
    if n <= 0 or not 0 <= k <= n:
        raise ValueError('invalid counts')
    p = k / n
    den = 1 + z*z/n
    mid = (p + z*z/(2*n)) / den
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return mid-half, mid+half
```

Development examples are 557/594=93.77%, roughly 91.53%–95.45%; 562/594=94.61%, 92.49%–96.16%; and 572/594=96.30%, 94.46%–97.54%. A frequentist interval is not a posterior statement assigning 95% probability to this one fixed interval. It also does not correct repeated VAL selection, model-assisted labels or correlated same-site observations. Yellow VAL has only three images; 3/3 has a lower Wilson bound near 43.85%, not evidence that yellow is solved. [E17]

Models predict on the same originals, so improvement comparisons are paired. A suitable paired bootstrap or test needs per-original success/failure pairs. Subtracting two separate Wilson endpoints does not produce an improvement interval. Neither 6,998 correlated training views nor 40×B temporal positions are independent image denominators.

### The single locked TEST evaluation

The closure SHA is `8bbfdd189755494e0e70155d52e90f674e05f4ef24b613d40689f1377421ca06`. Receipts record `test_evaluations=1` and `parameters_fitted_on_test=false`. The weights, vocabulary, preprocessing, greedy decoder, color configuration, source and data closure were fixed before TEST. The observed results did not select another candidate. [E19]

|Population|n|Full correct|Full CER|Accepted business correct|Rate|
|---|---:|---:|---:|---:|---:|
|All TEST|655|592|0.021159|620|94.66%|
|Historical source|172|150|0.024892|160|93.02%|
|New held-out source|483|442|0.019794|460|95.24%|

Overall coverage is 654/655=99.85%, and new-source coverage is 482/483=99.79%. Rejections remain in the denominator. Descriptive 95% Wilson intervals are approximately 92.66%–96.13% overall, 88.20%–95.96% historical and 92.96%–96.81% new. These do not remove the provenance limitations described earlier.

|Mode|VAL n|VAL full / business correct|TEST n|TEST full / business correct|
|---|---:|---:|---:|---:|
|ALL|282|270 /270|295|284 /284|
|Blue|180|163 /175|206|176 /190|
|Red|129|108 /124|147|127 /140|
|Yellow|3|3 /3|7|5 /6|

These mode scores belong to the selected mean, whereas section 13's decoder control scores belong to epoch2. Combining the better cell from each candidate would fabricate a result no model achieved.

## 15. Earlier failures are useful historical evidence

The following runs used older data contracts. They are **not rankings on today's 594 VAL**. Preserve denominators and exposure rather than treating 22, 59, 111, 594 and 655 as one continuous learning curve. [E09]

|Historical approach|Observed evidence then|Lesson|
|---|---|---|
|Early mobile/server tuning|Best full 17/22 for each|Tiny denominators fluctuate substantially|
|Synthetic warmup then real tuning|Early full18/22; later synthetic6000→real canonical100/111|Synthetic validation cannot substitute for real validation|
|Official server direct fine-tuning|Full86/111, business92/111|Full and business metrics differ|
|Domain adaptation and balanced12000 replay|Epoch3 business102/111; epoch5 business101 despite better full|Loss/full improvements need not improve color answers|
|Epoch3/4 parameter mean|Full96/111, business102/111|A mean is a weights candidate, not a resumable training run|
|More real5 replay after averaging|Four epochs full90/94/90/93 versus initialization96|More training can fail to improve the parent|
|V6 CPU→MPS training|One candidate98/111; stopped-stage candidate102/111|A newer architecture need not beat the retained baseline|
|Tax/length beam|Full changes, business remains102/111|Search complexity needs measured business benefit|
|One-pixel horizontal TTA|Business100/111; fixes one but regresses three|A repaired showcase example does not justify adoption|
|Three-model probability ensemble|Business100/111|More cost can still reduce accuracy|
|ALL foreground cleanup|Business99/111|Aggressive cleanup can delete useful strokes|
|Exclude three disputed TRAIN calibration rows|Still102/111, same configuration/predictions|One sensitivity check is not proof all labels are correct|

Older reports saying “running” or “two epochs observed” are snapshots; later stop receipts determine final state. Historical agreement numbers are not new held-out results. Compare a complete tuple of weights, data/truth, preprocessing, decoder/color configuration and scoring policy. A bounded one-variable test teaches more than repeatedly changing several settings until a favorable number appears.

## 16. Actual acceleration experiments ended without adoption

After the protected training finished, actual MPS numerical tests passed **25 with zero skipped**. Seventy-five TRAIN/VAL images—40 TRAIN and 35 VAL—were checked in ALL/BLACK/RED/BLUE/YELLOW, producing 375 real-image view parity cases. TEST truth did not choose kernels. These are completed negative experiments, not proposed future work. [E10]

### Numerical and interface details

The custom FP32 softmax/log_softmax and backward use 256 threads per row with SIMD/threadgroup reductions. Unsupported half/noncontiguous/CPU paths remain native. Compact greedy emits only temporal indices and winning probabilities; beam, full-distribution export and calibration consumers need the full distribution. Near ties can round different logits to equal softmax probabilities, so ambiguous rows require conservative native fallback. Detection, synchronization and fallback costs belong in timing.

Isolated tests covered NaN/inf, offsets, asynchronous buffer lifetime, gradients and fused AdamW state. Passing a small optimizer test does not establish parity of a full OCR multi-step training trajectory. The experiment restored identical starting weights/RNG and fresh optimizer states, retained finite checks, clipping and scalar transfer, then restored original instances. [E10]

|Batch|Original native dense ms|Native compact ms|Metal compact ms|
|---|---:|---:|---:|
|1|11.258|11.453|11.626|
|8|75.670|76.178|76.977|

Compact logical CPU output shrank by about 1,211.7×, yet complete execution did not improve. On M4 unified memory, the recognition network, synchronization and remaining work matter more than this small output. Fewer bytes, a faster isolated operator or high GPU utilization is not a throughput result.

Six batch8 synthetic training-step arms measured native 270.570ms; custom normalization 272.220; raw-head/native normalization 270.938; raw-head/custom normalization 270.884; fused AdamW 260.278; and raw-head/fused 260.274. Fused is only about 1.0395× faster, below the 1.05 gate, and full-model multi-step parameter/gradient-norm parity fails. Custom-normalization arms fail that gate too; close loss alone is insufficient. The raw-head/native arm passes parity but offers no meaningful speed gain.

Step timing includes host indexing/LR, input/target construction and transfer, forward, CTC, finite checks, backward, clipping, optimizer and scalar copies. It excludes whole-epoch preparation, VAL and checkpoint I/O. It cannot be quoted as actual epoch throughput. Cold compilation, warmup and segmented diagnostic timing were recorded separately.

Adoption required at least seven end-to-end samples, numerical agreement, at least 5% median improvement and relevant real-image parity. No candidate qualified, so no predeclared reverse-order confirmation was triggered, tolerance was not loosened and repeated trials were not used to force a win. **No custom Metal operator or fused optimizer was adopted.** [E10]

### Native layout and batch check

|Batch|NCHW batch ms|channels_last batch ms|NCHW images/s|
|---|---:|---:|---:|
|1|14.740|15.492|67.84|
|8|81.851|86.422|97.74|
|16|168.391|175.836|95.02|
|32|338.560|358.467|94.52|

This is a different workload and background condition from the previous table; 14.740 versus 11.258 is not a layout effect. Each layout/batch had three warmups and nine alternating rounds, including preprocessing, layout conversion, transfer, full-probability return, decoding and synchronization. Image disk reading was outside; moving/layout-converting the model was a separate one-time cost.

channels_last was slower at each batch, and native B16/B32 did not improve images/s. Native NCHW and inference B8 remain selected; training batch/LR did not change. The 60%-of-recommended-memory guard never triggered. The highest observed driver/recommended ratio was about 9.95%, a synchronized snapshot rather than an exact peak trace. Spare memory is not a reason to enlarge batches without limit. Light background upload activity existed, so this is not a claim of an absolutely idle machine. The bounded exploration is closed. [E10]

### Final complete business-pipeline benchmark

The selected pipeline was separately measured on M4 MPS, threads2, three warmups and 32 unique synthetic images repeated ten times, totaling 320 calls. This includes image decoding, preprocessing, inference, CTC and color postprocessing. It excludes file I/O, network and website operation and is not an accuracy test. [E21]

|Batch|Per-image phase-sum mean /p95|Mean batch latency|Throughput|Cold first call|
|---|---:|---:|---:|---:|
|B1|27.962 /31.359ms|27.997ms|35.715 images/s|3461ms|
|B8|19.519 /20.795ms|156.267ms|51.193 images/s|2008ms|

B8's per-image time is amortized work, not a 19.519ms single-request latency. The earlier layout experiment's 97.74 images/s has a different scope. Neither result is official website throughput. Website cadence, challenge lifetime and response semantics remain separate constraints.

## 17. Troubleshoot the failed stage before retraining

|Symptom|First inspect|Useful action|
|---|---|---|
|TRAIN loss improves, VAL does not|Data identity/distribution, hard labels, exposure and metric|Keep early checkpoints; stop unbounded epochs; collect planned independent data|
|Full text correct, color answer wrong|Question, legacy ALL, colors, spans and thresholds|Debug business processing and TRAIN calibration|
|Character cannot be encoded|TRAIN vocabulary order and classifier width|Expand explicitly and verify old rows; do not mine TEST text|
|Nonfinite loss/gradients|CTC alignment, labels, dtype and device support|Fail visibly and identify the cause|
|Reload changes output|Weights/config/vocabulary/BGR/preprocessing/cache hashes|Strict reload and same-input field parity|
|Resume rejected|Actual records, source, plan, RNG and terminal status|Use a new stage if the contract changed|
|GPU busy but no speedup|Synchronization, copies, preparation, backbone and end-to-end scope|Profile components, decide with complete timing|
|Compact changes one character|Near ties, blank/repeat, finite values and stride|Compare temporal outputs to native|
|Website rejects or rate-limits|Page state, current challenge, cadence and response interpretation|Follow the official process; OCR alone cannot explain all failures|
|Upload interrupted|Transport/commits and anonymous remote manifests|Resume with bounded receipts; exclude credentials and raw responses|

Actual engineering issues included legacy field ambiguity, the missing TRAIN character, incomplete publication source/resource lists, overbroad path substitutions breaking synthetic tests, ancestor-symlink bypasses, mixed-framework missing dependencies, numerical ties and incomplete timing scope. The remedies are specific: positive projection, tensor checks, explicit allowlists, synthetic regression, per-component path checks, optional-dependency guards paired with actual native-environment tests, native fallback and complete timing. Final code acceptance remains a separate receipt. [E02,E05,E10,E15]

Do not call every wrong prediction a software bug. Equally, do not spend another training run to conceal a schema or interface error. Choose a check that can discriminate between explanations, and then decide whether new computation is warranted.

## 18. When more data or a 4090 helps; local OCR versus website verification

A 4090 changes available compute and the software backend. It does not repair labels, vocabulary, question semantics or selection bias. This small model already completed the bounded M4 experiment and stopped at epoch5 because VAL ceased improving. Running the same unhelpful continuation faster does not remove that limitation. [E04,E10]

A separate CUDA experiment is reasonable when reviewed, independently grouped data increases; a bounded multiseed/larger-model question is genuinely time-limited; profiling identifies compute or memory as the bottleneck; and frozen parent/data/policy plus a validated CUDA environment are available. Record actual driver/CUDA/Torch versions. Start from public weights as a new run. Compare a small batch's forward/CTC/gradients before bounded VAL evaluation; do not promise cross-MPS/CUDA bitwise resume. [E12]

More data should target failure mechanisms: independently reviewed difficult Chinese characters, ambiguous colors, varied rendering and current question wording. Preserve source groups and unreadables. Repeated synthetic copies or repeatedly relabeling the same exposed examples do not provide the same evidence as new originals. A blind or independently double-reviewed acceptance subset would reduce the assisted-label limitation more directly than extra epochs.

Final export matched `full_text/full_colors/answer/status/selected_view` on all 594 VAL images. A CLI invoked outside the checkout with PYTHONPATH removed matched a VAL example. The local module and actual localhost HTTP `/health` plus `/v1/captcha` also passed the five-field comparison using final MPS inference; the HTTP receipt records `external_network=false`. These demonstrate local deployment, not official invoice authenticity or new-driver end-to-end website acceptance. [E13,E20]

The **invoice endpoint** remains dry-run; the captcha endpoint performs actual OCR. Real website submission requires a separately reviewed local driver/profile and authorized material. Public documentation contains no actual invoice payload examples. The pacing policy defaults to 75 seconds with a 60-second floor after the prior attempt finishes; a rate-limit latch requires manual restart. Passing an offline pacing test does not guarantee website acceptance. Official page/challenge lifecycle, dynamic question extraction, submission and positive/negative/not-found/rate-limit response semantics still need their own acceptance.

## 19. Delivery state and explicit remaining boundaries

|Item|Current evidence|
|---|---|
|Five epochs, two means, two decoder controls|Complete within the bounded candidate set; no TEST tuning|
|Selected candidate|Epoch2/3 mean;572/594 VAL;CER breaks tie with epoch2|
|Lock and TEST|Recorded closure SHA;one655-image evaluation;620 accepted correct|
|Export/local deployment|594-row five-field parity;outside-checkout CLI,local module and actual localhost HTTP passed|
|Standard HF root|14 anonymous SHA/size matches at `0bedb76d98eac48504414002fb915a8f0c8e0707`|
|Dataset|15 anonymous SHA/size matches at `c92e31204d758c6ad213cbef20b019f04cbf51b7`|
|Public data bridge|4750 PNGs and7592 TRAIN/VAL views semantically verified;new data identity|
|Original preservation|Full training checkpoints,means and deployment originals retained;existing source SHAs unchanged|
|Every historical model remote upload|Still in progress;not represented as complete|
|Environment|Actual MPS freeze saved;fresh-venv installation not yet accepted|
|Complete GitHub source/docs commit|Maintainer's final verification separate from README bootstrap|
|Official new-model website driver|Not yet end-to-end accepted|

For a new reproduction, compare TRAIN/VAL, lock, then evaluate TEST once. `full_data_final.py lock/evaluate` and `full_data_export.py --help` expose those boundaries. The lock uses the new run's own full checkpoint and SHA sidecar. Public tensor-only weights cannot be disguised as a private resume checkpoint. The exporter now accepts the frozen 594-row identity set and retains the earlier 111-row regression. [E11,E12]

Public reports exclude raw network logs, tokens, server IPs, private absolute paths, invoice PDFs, extracted fields, original responses and sessions. Model HF holds deployment weights/configuration and model archives; dataset HF holds real/synthetic data and history; GitHub holds code, tests, environments, documentation and small synthetic fixtures. A similarly named directory is not permission to move data or weights into the code repository. [E14,E15,E23]

## 20. Ten questions a reader should now answer

1. Why store full text separately from the answer, and why is ALL not BLACK?
2. What do 4773,4750 and6998 count, and why can they not be added?
3. Why does model-assisted human review remain different from blind annotation?
4. How does CTC blank permit adjacent repeated characters, and why collapse before removing blank?
5. Why does a new character require both vocabulary identity and classifier weights, chosen from TRAIN?
6. Does freezing BN running statistics prevent learnable parameters from updating?
7. Why is the lowest-loss epoch5 not the selected model?
8. How do the target proxy, canonical business answer and official website outcome differ?
9. Why did a1200×smaller compact output fail to speed up the pipeline, and why can numerical tests pass without adoption?
10. What do locked TEST, anonymous root verification and localhost HTTP establish, and what remains unaccepted?

A practical continuation follows fixed versions, explicit roles, one bounded hypothesis, retained originals and post-selection acceptance. A useful report records improvements, failed methods, rejected optimizations and unfinished boundaries with equal precision.

### Evidence and actual synthetic review screenshots

`source-evidence.json` records source SHA256 and relevant fact locators without copying private originals. Project-relative paths locate maintainer evidence; external assets use `$CAPTCHA_ASSET_ROOT`. Calculated Wilson intervals are arithmetic on existing counts, not new inference. Update both languages and evidence hashes whenever final facts change.

The following are screenshots of the actual review UI with **synthetic, nonTEST teaching content**. They do not show an accuracy benchmark or a model prediction claim. The repository maps them to `docs/assets/`. [E26]

![Synthetic review draft](assets/review-draft.png)

The draft demonstrates checking the whole transcription, aligned colors, question and derived answer before saving.

![Saved synthetic review](assets/review-saved.png)

The saved state demonstrates review status and red-character extraction. Checking only the final answer would leave the rest of the training label unverified.
