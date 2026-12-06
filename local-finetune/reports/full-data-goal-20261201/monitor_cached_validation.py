"""Development-only monitor with an explicitly fixed prior TRAIN color config."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
import cv2
from full_data_evaluate import load_development_cache,read_pack
from full_data_eval_core import prediction_from_cache,score_business
from full_data_postprocess import build_business_result
cache,config_path,out=map(Path,sys.argv[1:4])
manifest,prepared=load_development_cache(cache)
config=json.loads(config_path.read_text())['config']
rows=[];predictions=[];proxy=[]
for entry,row,path in prepared:
 if row['split']!='val':continue
 views=[]
 for name in ('full','masked'):
  info=entry.get(name)
  if info is None:views.append(None);continue
  prediction=prediction_from_cache(read_pack(cache/info['path']),manifest['characters'],method='greedy',original_width=entry['original_width'],resized_width=info['resized_width'],padded_width=manifest['padded_width'])
  prediction['mask_present']=info.get('mask_present',True);views.append(prediction)
 full,masked=views
 result=build_business_result(cv2.imread(str(path)),full,masked,row['target_mode'],config)
 predictions.append(dict(id=row['id'],**result))
 proxy.append(dict(id=row['id'],full_text=full['text'],answer=(full if row['target_mode']=='all' else masked)['text'],status='suggested'))
 rows.append(row)
report=dict(fixed_prior_train_config=score_business(rows,predictions),canonical_mask_only_proxy=score_business(rows,proxy),cache=str(cache.resolve()),cache_manifest_sha256=hashlib.sha256((cache/'manifest.json').read_bytes()).hexdigest(),fixed_config_source=str(config_path.resolve()),fixed_config_source_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),note='VAL monitoring only; fixed config from previous candidate TRAIN, not candidate recalibration or final selection. No TEST inference.')
with out.open('x') as stream:json.dump(report,stream,ensure_ascii=False,indent=2)
with out.with_name(out.stem+'-predictions.json').open('x') as stream:json.dump(predictions,stream,ensure_ascii=False,indent=2)
print(json.dumps(report,ensure_ascii=False,indent=2))
