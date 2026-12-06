import numpy as np


def encode_texts(texts,characters):
    lookup={c:i for i,c in enumerate(characters)}
    encoded=[]
    for text in texts:
        if not text:raise ValueError('empty text is not a CTC training target')
        if any(c not in lookup or lookup[c]==0 for c in text):raise ValueError('unknown/blank target character: '+text)
        encoded.append([lookup[c] for c in text])
    return encoded,[len(x) for x in encoded]


def decode_probabilities(probabilities,characters):
    result=[]
    for sample in np.asarray(probabilities):
        indices=sample.argmax(-1);text=[];raw=[];scores=[]
        for t,index in enumerate(indices):
            if index and (t==0 or index!=indices[t-1]):
                c=characters[int(index)];raw.append(c)
                text.append(''.join(v.upper() if 'a'<=v<='z' else v for v in c));scores.append(float(sample[t,index]))
        result.append(dict(text=''.join(text),raw_text=''.join(raw),confidence=float(np.mean(scores)) if scores else 0.))
    return result
