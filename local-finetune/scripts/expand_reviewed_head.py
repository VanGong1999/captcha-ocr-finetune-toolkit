"""Preserve a trained CTC model, initializing new TRAIN characters from official rows."""
import argparse
import hashlib
import json
from pathlib import Path

def extend_linear(trained,characters,official,official_characters,train_texts):
    import torch
    if (trained.in_features!=official.in_features or trained.weight.dtype!=official.weight.dtype
            or (trained.bias is None)!=(official.bias is None)
            or len(characters)!=trained.out_features or len(official_characters)!=official.out_features
            or len(set(characters))!=len(characters) or len(set(official_characters))!=len(official_characters)):
        raise ValueError('Incompatible CTC heads or character tables')
    added=sorted(set(''.join(train_texts))-set(characters))
    if any(c not in official_characters for c in added):raise ValueError('TRAIN character absent from official model')
    target=torch.nn.Linear(trained.in_features,len(characters)+len(added),
        bias=trained.bias is not None,dtype=trained.weight.dtype,device=trained.weight.device)
    with torch.no_grad():
        target.weight[:len(characters)].copy_(trained.weight)
        if target.bias is not None:target.bias[:len(characters)].copy_(trained.bias)
        for i,c in enumerate(added,len(characters)):
            j=official_characters.index(c);target.weight[i].copy_(official.weight[j])
            if target.bias is not None:target.bias[i].copy_(official.bias[j])
    return target,characters+added

def export(model,official,data,out):
    import torch
    from mps_ocr import load_model
    from evaluation_data import read_records
    torch.set_num_threads(2)
    model,official,data,out=map(Path,[model,official,data,out])
    if out.exists():raise FileExistsError(out)
    trained,chars=load_model(model,'cpu');public,public_chars=load_model(official,'cpu')
    rows=read_records(data,'reviewed','train')
    original={k:v.clone() for k,v in trained.state_dict().items()}
    trained.head.head,newchars=extend_linear(trained.head.head,chars,public.head.head,public_chars,[x['text'] for x in rows])
    trained.config.head_out_channels=len(newchars)
    expected=trained.state_dict()
    for k,v in original.items():
        if k not in ['head.head.weight','head.head.bias'] and not torch.equal(v,expected[k]):raise ValueError('Non-head state changed')
    out.mkdir(parents=True,exist_ok=False);trained.save_pretrained(out)
    processor=json.loads((model/'preprocessor_config.json').read_text());processor['character_list']=newchars
    (out/'preprocessor_config.json').write_text(json.dumps(processor,ensure_ascii=False,indent=2))
    reloaded,reloaded_chars=load_model(out,'cpu')
    if reloaded_chars!=newchars or any(not torch.equal(v,reloaded.state_dict()[k]) for k,v in expected.items()):raise ValueError('Reload mismatch')
    payload=json.dumps([[x['id'],x['text']] for x in rows],ensure_ascii=False,separators=(',',':')).encode()
    report={'schema':'train-only-head-expansion-v1','source_trained_model':str(model.resolve()),'official_row_source':str(official.resolve()),'source_classes':len(chars),'new_classes':len(newchars),'added_characters':newchars[len(chars):],'train_records':len(rows),'train_texts_sha256':hashlib.sha256(payload).hexdigest(),'heldout_texts_used':False,'trained_existing_rows_retained':True,'non_head_state_identical':True,'full_export_reload_identical':True,'optimizer':'fresh on next training run; HF weights are the initialized trained parent'}
    (out/'head-expansion-lineage.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));return report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['model','official','data','out']:p.add_argument('--'+n,required=True,type=Path)
    a=p.parse_args();print(json.dumps(export(a.model,a.official,a.data,a.out),ensure_ascii=False,indent=2))
