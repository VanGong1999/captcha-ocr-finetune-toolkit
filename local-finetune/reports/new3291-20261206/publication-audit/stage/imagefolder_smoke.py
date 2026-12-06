from pathlib import Path
import json
import datasets
from datasets import load_dataset
root=Path('/path/to/captcha-assets/new3291-goal-20261206/publish/hf-datasets-v1')
report=Path(__file__).parent
collection=load_dataset('imagefolder',data_dir=str(root/'data'),cache_dir=str(report/'hf-loader-cache'))
expected={'train':3501,'validation':594,'test':655}
assert {k:len(v) for k,v in collection.items()}==expected
samples={}
for split in expected:
    data=collection[split]
    assert {'image','text','colors','answer','target_mode','requested_modes','status','label_source','source_original_split'}<=set(data.column_names)
    rows=[data[i] for i in [0,len(data)//2,len(data)-1]]
    assert all(len(r['text'])==len(r['colors']) for r in rows)
    assert all(r['image'].format=='PNG' for r in rows)
    assert all(r['status']=='reviewed' for r in rows)
    samples[split]=[{'image_size':list(r['image'].size),'text_length':len(r['text']),'color_length':len(r['colors']),'target_mode':r['target_mode']} for r in rows]
result={'verified':True,'offline':True,'datasets_version':datasets.__version__,'loader':'datasets.load_dataset(imagefolder, data_dir=package/data)','split_counts':expected,'features':{k:str(v) for k,v in collection['train'].features.items()},'representative_images_decoded_per_split':samples,'archive_in_current_loader':False}
(report/'imagefolder-loader.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
