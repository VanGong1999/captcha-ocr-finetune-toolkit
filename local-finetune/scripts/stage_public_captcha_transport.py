"""Build a low-file-count offline transport without changing the frozen logical dataset."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from public_captcha_archive import logical_files,pack_archive,restore_archive,safe_relative,sha256


def read_jsonl(path):
    with Path(path).open() as stream:return [json.loads(line) for line in stream if line.strip()]


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def write_parquet_split(source,target):
    import pyarrow as pa
    from datasets import Dataset,Image
    import pyarrow.parquet as pq
    pa.set_cpu_count(2);pa.set_io_thread_count(2)
    source=Path(source).resolve();target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():raise ValueError('refusing to overwrite a Parquet transport file')
    rows=read_jsonl(source/'metadata.jsonl')
    for row in rows:
        name=row['file_name'];relative=safe_relative(name)
        if len(relative.parts)!=1:raise ValueError('current image name must be a safe basename')
        image=source/name
        if image.is_symlink() or not image.resolve().is_relative_to(source):raise ValueError('unsafe image source')
        data=image.read_bytes()
        if hashlib.sha256(data).hexdigest()!=row['image_sha256']:raise ValueError('source PNG bytes differ from logical metadata')
        row['image']={'bytes':data,'path':name}
    dataset=Dataset.from_list(rows).cast_column('image',Image())
    table=dataset.data.table.replace_schema_metadata(dataset.features.arrow_schema.metadata)
    pq.write_table(table,str(target),row_group_size=256,compression='zstd',compression_level=1)
    return dict(file=target.name,rows=len(rows),bytes=target.stat().st_size,sha256=sha256(target),image_storage='original PNG bytes plus safe basename')


def validate_parquet(source,output,report_dir):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import load_dataset,Image
    from tax_captcha import parse_prompt,requested_mode,answer_for
    pa.set_cpu_count(2);pa.set_io_thread_count(2)
    source=Path(source);output=Path(output);report_dir=Path(report_dir)
    splits={'train':('train',3501),'validation':('val',594),'test':('test',655)}
    files={split:str(output/'current'/f'{split}.parquet') for split in splits}
    counts=Counter();rows_checked=0;decoded={}
    for split,(source_split,want) in splits.items():
        originals=read_jsonl(source/'data'/source_split/'metadata.jsonl')
        table=pq.read_table(files[split]);stored=table.to_pylist();assert len(stored)==want==len(originals)
        for original,row in zip(originals,stored):
            image=row.pop('image')
            assert row==original
            assert image['path']==original['file_name'] and len(safe_relative(image['path']).parts)==1
            assert hashlib.sha256(image['bytes']).hexdigest()==original['image_sha256']
            assert image['bytes']==(source/'data'/source_split/original['file_name']).read_bytes()
        metadata=table.schema.metadata or {}
        for value in metadata.values():
            if b'/Users/' in value or b'/Volumes/' in value or Path.home().name.encode() in value:raise ValueError('private path/name in Parquet schema metadata')
    loaded=load_dataset('parquet',data_files=files,cache_dir=str(report_dir/'parquet-loader-cache'))
    assert {k:len(v) for k,v in loaded.items()}=={k:v[1] for k,v in splits.items()}
    for split in splits:
        dataset=loaded[split]
        assert dataset.features['image'].__class__.__name__=='Image'
        for row in dataset.cast_column('image',Image(decode=False)):
            mode=parse_prompt(row['source_prompt']) if row['source_prompt'] is not None else requested_mode({'requested_modes':row['raw_requested_modes'],'requested_colors':row['raw_requested_colors']})
            assert row['target_mode']==mode and row['answer']==answer_for(row['text'],row['colors'],mode)
            assert hashlib.sha256(row['image']['bytes']).hexdigest()==row['image_sha256']
            assert len(safe_relative(row['image']['path']).parts)==1
            counts[mode]+=1;rows_checked+=1
        decoded[split]=[]
        for index in [0,len(dataset)//2,len(dataset)-1]:
            row=dataset[index];assert row['image'].format=='PNG'
            decoded[split].append(dict(image_size=list(row['image'].size),text_length=len(row['text']),color_length=len(row['colors']),target_mode=row['target_mode']))
    assert rows_checked==4750 and dict(counts)=={'all':2192,'blue':1495,'red':1036,'yellow':27}
    result=dict(verified=True,rows_checked=rows_checked,split_counts={k:v[1] for k,v in splits.items()},canonical_mode_counts=dict(counts),canonical_answer_mismatches=0,all_original_metadata_fields_exact=True,all_png_bytes_exact=True,all_embedded_png_sha256_match=True,all_image_paths_safe_basenames=True,representative_images_decoded=decoded,archive_in_default_splits=False,features={k:str(v) for k,v in loaded['train'].features.items()})
    write_json(report_dir/'parquet-validation.json',result);return result


def write_cards(output,logical,parquet,archive):
    output=Path(output)
    yaml='''---
language:
- zh
- en
task_categories:
- image-to-text
tags:
- captcha
- character-color
- parquet
- historical-archive
configs:
- config_name: current
  default: true
  data_files:
  - split: train
    path: current/train.parquet
  - split: validation
    path: current/validation.parquet
  - split: test
    path: current/test.parquet
---
'''
    zh='''# 验证码数据：当前Parquet与完整历史档案传输包

[English](README.en.md) · [原逻辑文件清单](logical/files.json) · [传输清单](TRANSPORT_MANIFEST.json)

本仓库使用低文件数传输布局：current/中3个Parquet保存全部4750条当前人工审核验证码，archive/中的gzip分片按原字节保存完整ImageFolder/历史档案包。分片只是同一条tar.gz字节流的连续切片，不能单独解压。真实原图、逐字文字/颜色、所有raw与派生字段均保留，未重新编码PNG。

## 当前Parquet数据

train3501、validation594、test655；另23张不可读图保留在完整历史档案中，不进入监督split。当前4750与不可读23合计4773张唯一真实图；合成、衍生视图、重采样行与外部metadata-only标签不计入此数。Parquet的image包含bytes（真正原PNG字节）及path（安全basename），逐图SHA与冻结metadata完全一致。

完整保留原metadata字段：text、colors、answer、target_mode、requested_modes、source_prompt、当前/原split、审核状态/日期、label_source、exposure、parent/view、image_sha256以及raw_target_color/raw_requested_colors/raw_requested_modes/raw_answer和resolution状态等。权威问题优先级：真实prompt→显式requested_modes→legacy requested_colors。旧black通道=all；字面黑色仅由明确black模式或真实黑色提示表示。

当前模式all2192/blue1495/red1036/yellow27，literal-black题目0；4条有效空答案与不可读null不同。此前506条错误派生black模式和677条requested_modes已修正，原始raw字段不改，答案改动0。全部4750条再次通过canonical模式/answer_for及原PNG嵌入hash验证。

```python
from datasets import load_dataset
data = load_dataset("gong0907/tax-invoice-captcha-datasets", name="current")
```

远端创建、上传与可访问状态由实际Hub commit核对；本卡不预先宣称远端已发布。离线可使用load_dataset('parquet', data_files={'train':'current/train.parquet','validation':'current/validation.parquet','test':'current/test.parquet'})。默认current配置只匹配Parquet，历史archive绝不自动混入train/val/test。

## 审核与评测边界

新批次采用模型预填加人工审核，不能称独立盲测。旧1471 reviewed保持原1188/111/172划分；新3279分2313/483/483。原先用于辅助校准的61张全部TRAIN-only；新483 test仅用于模型/管线锁定后最终一次评估。旧172中含已曝光/参与开发的历史材料，尤其旧59张须与新483分别报告。发布不等同于模型测试已完成，本仓库没有虚构新模型成绩。

## 完整档案与安全恢复

档案完整包含冻结ImageFolder包的{files}个逻辑文件：全部新旧真实图与标签、不可读、历史修订/split/审核事件、模型草稿、全部合成训练/压力集、legacy644原数组和字表、截断旧train数组、公开OCR研究材料及metadata-only记录。41个逻辑版本/记录、48411共享图像blob及4张被排除的生成残留均原样保留。历史text/colors/status和源数据未因规范派生模式而重写。

压缩采用gzip level1，单线程，文件顺序固定；tar仅含普通文件，硬链接的原字节分别写入；uid/gid=0、uname/gname为空、mtime=0，gzip filename为空且mtime=0，不携带本机用户名/绝对路径。每个压缩分片≤128MiB，sha与顺序见TRANSPORT_MANIFEST.json。

```bash
python restore_archive.py --transport-root . --output ../restored-imagefolder
python restore_archive.py --transport-root . --verify-only ../restored-imagefolder
```

恢复器只用Python标准库，离线按顺序读取分片并核验SHA/gzip完整性；拒绝绝对路径、..、反斜杠、重复成员、符号/硬链接及所有非普通文件；仅允许原logical manifest列出的文件，使用独占新建写入，并按原files.json/SHA256SUMS逐文件核验。目标目录必须新建或为空，不覆盖既有数据。恢复结果是原ImageFolder包，能继续使用其中的原双语卡、schema和版本索引。

两套清单口径不同：TRANSPORT_MANIFEST.json列本repo实际传输文件（Parquet、分片、恢复器和说明），不包含自身hash；logical/files.json与logical/SHA256SUMS.txt是原{files}文件档案的逻辑清单，原副本也完整置于archive内部，不能把两者文件数混用。

## 来源、许可与链接

真实验证码来源inv-veri.chinatax.gov.cn，合成器/字体/公开基准与上游代码权利边界详见归档内DATA_PROVENANCE.md；代码MIT不自动覆盖真实图片、标签、字体或上游权重，不为整个数据设定虚构MIT。字体文件未再分发，既存生成器/字体名称及hash保留于历史index。概率cache、票据PDF/字段、原HTTP/session、token和私人路径未进入此传输包。

[模型与历史权重](https://huggingface.co/gong0907/tax-invoice-captcha-ocr) · [代码](https://github.com/VanGong1999/captcha-ocr-finetune-toolkit)。此包只改变传输格式，没有改变原始PNG、历史内容、split或训练结果。
'''.replace('{files}',str(logical['file_count']))
    en='''# CAPTCHA datasets: current Parquet and complete historical transport archive

[中文](README.zh-CN.md) · [Logical file index](logical/files.json) · [Transport manifest](TRANSPORT_MANIFEST.json)

This low-file-count layout provides three current Parquet files containing all4750 reviewed examples, plus byte-split shards of one complete tar.gz stream preserving every file in the frozen ImageFolder/history package. Individual shards are not standalone archives. Image bytes are the original PNGs, not re-encoded images.

## Current supervised data

train3501, validation594, test655. Another23 unreadable originals remain in the complete archive, outside supervision;4750+23=4773 unique real originals. Synthetic images, transformed views, repeated sampling rows and external label-only metadata are separate populations.

Each image is an HF Image struct with original PNG bytes and a safe basename path. All original metadata fields remain exact: full text/character colors/answer, prompt/derived modes, original/current split, review state/dates/source/exposure, parent/view/hash, raw question/answer values and resolution status. Prompt semantics use actual source_prompt first, explicit requested_modes second, then legacy requested_colors, whose historical black channel means all. Literal black requires an explicit mode or a recognized black prompt.

Current requested modes: all2192, blue1495, red1036, yellow27, literal-black0. Four reviewed empty answers differ from unreadable null labels. The earlier506 incorrect derived black modes and677 requested_modes were corrected while retaining original raw fields;0 answers changed. All4750 rows were checked against canonical mode/answer_for and exact embedded PNG hashes.

```python
from datasets import load_dataset
data = load_dataset("gong0907/tax-invoice-captcha-datasets", name="current")
```

Actual remote availability is determined by verified Hub commits, not claimed in advance by this prepared card. Offline use load_dataset('parquet', data_files={'train':'current/train.parquet','validation':'current/validation.parquet','test':'current/test.parquet'}). The default current configuration matches only Parquet. Historical archives never become implicit training/validation/test rows.

## Review and evaluation exposure

Annotations are model-assisted human review, not independent blind labels. Historical1471 reviewed images keep1188/111/172; new3279 use2313/483/483. The61 previously used for assisted calibration are TRAIN-only. New483 test is reserved for one final evaluation after locking. Historical172 includes previously examined/development-exposed material, particularly old59; report it separately from new483. Publishing data does not claim model evaluation has happened, and no model scores are invented here.

## Complete archive and strict offline restore

All{files} original logical files are retained: all real images/labels/unreadables, annotation corrections and split lineage, drafts, synthetic training/stress versions, complete legacy644 numeric arrays/tables, the truncated legacy train array, public OCR study material and metadata-only records. This includes41 logical versions/records,48411 shared image blobs and4 excluded generated remnants. Historical text/colors/status and original sources were not rewritten during semantic normalization.

One-thread gzip level1 uses fixed file order. Tar stores only regular files, dereferencing original hardlinks into independent bytes, with uid/gid0, empty uname/gname and mtime0. Gzip filename is empty and mtime0. No local username or absolute path is carried in headers. Each compressed shard is at most128MiB; its order/hash is in TRANSPORT_MANIFEST.json.

```bash
python restore_archive.py --transport-root . --output ../restored-imagefolder
python restore_archive.py --transport-root . --verify-only ../restored-imagefolder
```

The standard-library-only restorer validates shard hashes and gzip integrity offline, refusing absolute/traversal/backslash paths, duplicate members, symlinks, hardlinks and every non-regular member. It only writes the original logical allowlist using exclusive creation and validates each restored file against the original files.json/SHA256SUMS. The destination must be new or empty. The restored ImageFolder package includes its original bilingual cards, schema and history indexes.

TRANSPORT_MANIFEST.json describes actual transport-repository files (Parquet, shards, restore code and docs), excluding its own hash. logical/files.json and logical/SHA256SUMS.txt describe the original{files} logical archive files; identical originals also remain inside the archive. These counts and manifests are not interchangeable.

## Provenance and terms

Real CAPTCHA source: inv-veri.chinatax.gov.cn. See archived DATA_PROVENANCE.md for generator/font/public-benchmark/code terms and known gaps. A code MIT grant does not automatically cover real images/labels, fonts or upstream weights; no blanket MIT license is invented. Font binaries are not redistributed; historical indexes preserve generator/font names and hashes. No probability cache, invoice PDF/private field, HTTP/session payload, token or private source path is included.

[Models and historical checkpoints](https://huggingface.co/gong0907/tax-invoice-captcha-ocr) · [Code](https://github.com/VanGong1999/captcha-ocr-finetune-toolkit). Only transport format changes; PNG bytes, original history, splits and training results remain unchanged.
'''.replace('{files}',str(logical['file_count']))
    zh+='\n当前代码仓库链接以本仓库根目录README为准；完整档案内旧README的链接是保留原字节的历史快照。\n'
    en+='\nThe current code repository is the link in this root README; links in archived READMEs remain byte-preserved historical snapshots.\n'
    (output/'README.md').write_text(yaml+zh+'\n---\n\n'+en)
    (output/'README.zh-CN.md').write_text(zh);(output/'README.en.md').write_text(en)
    (output/'.gitattributes').write_text('*.parquet filter=lfs diff=lfs merge=lfs -text\n*.part-* filter=lfs diff=lfs merge=lfs -text\nlogical/files.json filter=lfs diff=lfs merge=lfs -text\n')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--restored',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--source-receipt',type=Path,required=True)
    args=parser.parse_args(argv)
    os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('HF_DATASETS_OFFLINE','1')
    os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
    source=args.source.resolve();output=args.output.resolve();report=args.report.resolve();receipt=json.loads(args.source_receipt.read_text())
    if output.exists() and any(output.iterdir()):raise ValueError('transport target must be new or empty')
    if output==source or output.is_relative_to(source) or args.restored.resolve().is_relative_to(output):raise ValueError('transport/restore directories must be separate from sources and each other')
    output.mkdir(parents=True,exist_ok=True);report.mkdir(parents=True,exist_ok=True)
    if sha256(source/'files.json')!=receipt['files_manifest_sha256'] or sha256(source/'SHA256SUMS.txt')!=receipt['sha256sums_sha256']:raise ValueError('frozen logical manifest does not match approved receipt')
    expected=logical_files(source,verify=False)
    logical=dict(file_count=len(expected),files_manifest='logical/files.json',files_manifest_sha256=receipt['files_manifest_sha256'],sha256sums='logical/SHA256SUMS.txt',sha256sums_sha256=receipt['sha256sums_sha256'],source_semantic_schema='canonical-question-v2')
    (output/'logical').mkdir()
    for name in ['files.json','SHA256SUMS.txt']:shutil.copyfile(source/name,output/'logical'/name)
    current={}
    for split,original in [('train','train'),('validation','val'),('test','test')]:
        print('parquet '+split,flush=True);item=write_parquet_split(source/'data'/original,output/'current'/f'{split}.parquet');item['file']='current/'+item['file'];current[split]=item
    print('validating Parquet',flush=True);parquet_validation=validate_parquet(source,output,report)
    print('packing complete logical archive with one gzip thread',flush=True);started=time.monotonic();archive=pack_archive(source,output,expected);archive['seconds']=time.monotonic()-started
    restore_source=Path(__file__).with_name('public_captcha_archive.py');shutil.copyfile(restore_source,output/'restore_archive.py')
    write_cards(output,logical,current,archive)
    manifest=dict(schema='captcha-dataset-transport-v1',logical=logical,current=current,archive={k:v for k,v in archive.items() if k!='seconds'},default_dataset='current Parquet only; archive is never a default split',files=[],self_hash_policy='files excludes TRANSPORT_MANIFEST.json itself; final receipt records its SHA256')
    for path in sorted(output.rglob('*')):
        if path.is_file():manifest['files'].append(dict(file=path.relative_to(output).as_posix(),bytes=path.stat().st_size,sha256=sha256(path)))
    write_json(output/'TRANSPORT_MANIFEST.json',manifest)
    print('restoring complete archive and checking every logical SHA256',flush=True);started=time.monotonic();restored=restore_archive(output,args.restored,manifest);restore_seconds=time.monotonic()-started
    assert restored['verified_files']==receipt['public_file_paths']==53337
    # Restored files are independently created, never hardlinked back to source/staging.
    assert (args.restored/'data/train'/read_jsonl(source/'data/train/metadata.jsonl')[0]['file_name']).stat().st_ino!=(source/'data/train'/read_jsonl(source/'data/train/metadata.jsonl')[0]['file_name']).stat().st_ino
    result=dict(verified=True,network_actions=False,logical_file_count=len(expected),logical_files_manifest_sha256=logical['files_manifest_sha256'],transport_file_count=len(manifest['files'])+1,transport_bytes=sum(x['bytes'] for x in manifest['files'])+(output/'TRANSPORT_MANIFEST.json').stat().st_size,transport_manifest_sha256=sha256(output/'TRANSPORT_MANIFEST.json'),archive_parts=len(archive['parts']),archive_compressed_bytes=archive['bytes'],archive_sha256=archive['sha256'],compression_seconds=archive['seconds'],restore_seconds=restore_seconds,archive_restore=restored,parquet_validation=parquet_validation,restored_directory=str(args.restored.resolve()),transport_directory=str(output),heavy_cpu_work_complete=True)
    write_json(report/'transport-receipt.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='parquet_validation'},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
