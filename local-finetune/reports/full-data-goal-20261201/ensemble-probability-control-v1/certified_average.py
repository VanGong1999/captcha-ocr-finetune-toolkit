"""Equal-probability average: certify greedy winners from compact inputs.

Missing token probabilities are unknown, bounded by that model's omitted mass.
Only tokens retained in EVERY input can supply exact emission/confidence values.
This research pack is valid for certified greedy decoding only, never beam search.
"""
import numpy as np
from ctc_compact_cache import compact_ctc

def average(records):
    if len(records)<2:raise ValueError('At least two source models required')
    classes=int(records[0]['original_classes'])
    time=records[0]['probabilities'].shape[0]
    lower=np.zeros((time,classes),dtype=np.float64)
    upper=np.zeros_like(lower);common=set(range(classes));totals=np.zeros(time)
    for record in records:
        compact=compact_ctc(record)
        ids=list(record['indices'])
        if (int(record['original_classes'])!=classes or compact.shape[0]!=time or
            not ids or ids[0]!=0 or ids!=sorted(set(ids)) or min(ids)<0 or max(ids)>=classes or
            len(ids)!=compact.shape[1]-1):
            raise ValueError('Incompatible compact input')
        common.intersection_update(ids)
        known=np.zeros_like(lower);known[:,ids]=compact[:,:-1]
        missing=np.ones(classes,dtype=bool);missing[ids]=False
        lower+=known/len(records)
        upper+=(known+compact[:,-1,None]*missing[None,:])/len(records)
        totals+=compact.sum(1)/len(records)
    ids=np.array(sorted(common),dtype=np.int64)
    winners=ids[np.argmax(lower[:,ids],axis=1)]
    upper[np.arange(time),winners]=-np.inf
    margins=lower[np.arange(time),winners]-upper.max(axis=1)
    uncertain=np.flatnonzero(margins<=1e-12)
    retained=lower[:,ids];tail=totals-retained.sum(1)
    if tail.min(initial=0)<-1e-10:raise ValueError('Invalid negative omitted mass')
    packed=dict(indices=ids,probabilities=retained,tail_mass=np.maximum(tail,0),
                original_classes=classes,top_k=0,allowed_set_hashes=[])
    proof=dict(certified=len(uncertain)==0,winner_ids=winners.tolist(),
               uncertified_frames=uncertain.tolist(),minimum_margin=float(margins.min(initial=1)),
               exactness='Every greedy winner retained by all models; beats every omitted-token upper bound; exact averaged winner emission values.')
    return packed,proof
