import json
from pathlib import Path


def read_records(data, kind, split='val'):
    data = Path(data)
    if kind == 'reviewed' and (data / 'frozen-manifest.json').is_file():
        frozen = json.loads((data / 'frozen-manifest.json').read_text())
        labels = {}
        for line in (data / 'annotations-snapshot.jsonl').read_text().splitlines():
            label = json.loads(line)
            labels[label['id']] = label
        fields = {'text', 'colors', 'status', 'target_color', 'answer', 'reviewed_at'}
        records = [{**r, **{k: v for k, v in labels[r['id']].items() if k in fields}}
                   for r in frozen if labels.get(r['id'], {}).get('status') == 'reviewed']
    else:
        records = json.loads((data / 'manifest.json').read_text())
    if kind == 'historical':
        return [r for r in records['samples'] if r['kind'] == 'legacy_labelled']
    if kind == 'reviewed':
        records = [r for r in records if (r.get('status') == 'reviewed' or r.get('truth_status') == 'reviewed')
                   and r.get('included', True)]
    if kind in ['synthetic', 'reviewed'] and split != 'all':
        records = [r for r in records if r['split'] == split]
    if not records:
        raise ValueError('no eligible records in the requested evaluation split')
    return records
