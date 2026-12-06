from pathlib import Path
from collections import Counter
import json,sys
import datasets
from datasets import load_dataset,Image
sys.path.insert(0,str(Path.cwd()/'local-finetune/scripts'))
from tax_captcha import requested_mode,parse_prompt,answer_for
root=Path('/path/to/captcha-assets/new3291-goal-20261206/publish/hf-datasets-v1')
report=Path(__file__).parent
collection=load_dataset('imagefolder',data_dir=str(root/'data'),cache_dir=str(report/'hf-loader-cache-semantics-v2'))
expected={'train':3501,'validation':594,'test':655}
assert {k:len(v) for k,v in collection.items()}==expected
counts=Counter();checked=0;raw_black=Counter();samples={}
for split in expected:
    original=collection[split]
    assert {'raw_target_color','raw_requested_modes','raw_requested_colors','raw_answer','target_resolution','target_answer_status'}<=set(original.column_names)
    for row in original.cast_column('image',Image(decode=False)):
        question={'requested_modes':row['raw_requested_modes'],'requested_colors':row['raw_requested_colors']}
        target=parse_prompt(row['source_prompt']) if row['source_prompt'] is not None else requested_mode(question)
        assert row['target_mode']==target
        assert row['requested_modes'][0]==target
        assert row['answer']==answer_for(row['text'],row['colors'],target)
        assert row['raw_answer']==row['answer']
        assert row['target_answer_status']=='derived_from_complete_text_and_colors'
        counts[target]+=1;checked+=1
        if row['raw_requested_colors']==['black']:raw_black[row['raw_target_color']]+=1
    samples[split]=[]
    for i in [0,len(original)//2,len(original)-1]:
        row=original[i];assert row['image'].format=='PNG'
        samples[split].append({'image_size':list(row['image'].size),'target_mode':row['target_mode'],'text_length':len(row['text']),'color_length':len(row['colors'])})
assert checked==4750 and dict(counts)=={'all':2192,'blue':1495,'red':1036,'yellow':27}
assert dict(raw_black)=={'black':506,'all':171}
result=dict(verified=True,offline=True,datasets_version=datasets.__version__,loader='datasets.load_dataset(imagefolder, data_dir=package/data)',split_counts=expected,canonical_rows_checked=checked,canonical_mode_counts=dict(counts),canonical_answer_mismatches=0,raw_answer_changes=0,raw_legacy_black_composition=dict(raw_black),features={k:str(v) for k,v in collection['train'].features.items()},representative_images_decoded_per_split=samples,archive_in_current_loader=False)
(report/'imagefolder-loader.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ['features','representative_images_decoded_per_split']},ensure_ascii=False,indent=2))
