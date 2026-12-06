"""Freeze completed assisted reviews; compare immutable pre-review predictions only."""
import collections
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[3]
sys.path.insert(0, str(LOCAL / 'scripts'))
from annotate_assisted_test import checked_annotation, load_rows
from tax_captcha import answer_for

ROOT = Path('/path/to/captcha-assets/full-data-goal-20261201')
SOURCE = ROOT / 'data/real-assisted-test500-live-20261201-v1'
FROZEN = ROOT / 'data/real-assisted-reviewed31-20261201-v1'
PREDICTIONS = ROOT / 'proposal-runs/assisted-average-live-20261201-v1/predictions.jsonl'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def inventory(root):
    out = {}
    for p in sorted(root.rglob('*')):
        if p.is_symlink():
            raise ValueError('Symlink not allowed')
        if p.is_file():
            out[str(p.relative_to(root))] = {'size': p.stat().st_size, 'sha256': digest(p)}
    return out

def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')

def main():
    before = inventory(SOURCE)
    rows, policy, raw_rows = load_rows(SOURCE)
    vocabulary = set((SOURCE / 'label-vocabulary.txt').read_text().splitlines()) | {' '}
    by_id = {r['id']: r for r in rows}
    history = [json.loads(s) for s in (SOURCE / 'annotations.jsonl').read_text().splitlines() if s.strip()]
    initial = [json.loads(s) for s in PREDICTIONS.read_text().splitlines() if s.strip()]
    predictions = {p['id']: p for p in initial}
    assert len(predictions) == len(initial) == len(rows) == 31
    latest = {}
    for label in history:
        checked_annotation(by_id[label['id']], label, vocabulary)
        assert label['label_source'] == 'model_assisted_human'
        ref = label.get('proposal_provenance')
        if ref:
            packed = json.dumps(ref['record'], ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
            assert hashlib.sha256(packed).hexdigest() == ref['sha256']
            assert ref['record'] == predictions[label['id']]
        latest[label['id']] = label
    assert set(latest) == set(by_id) == set(predictions)
    assert all(x['status'] == 'reviewed' for x in latest.values())
    assert all(p['status'] == 'suggested' for p in initial)
    assert all(p['image_sha256'] == p['id'] for p in initial)
    # Final scores are descriptive agreement with assisted human review, not a
    # blind benchmark, a model-selection result, or permission to train on TEST.
    details = []
    first_id = raw_rows[0]['id']
    for row in rows:
        ident = row['id']; human = latest[ident]; pred = predictions[ident]
        assert pred['target_color'] == human['target_color'] == row['requested_modes'][0]
        assert human['answer'] == answer_for(human['text'], human['colors'], human['target_color'])
        details.append(dict(id=ident, cohort='initial_one' if ident == first_id else 'new_thirty',
                            mode=human['target_color'], text_exact=pred['text'] == human['text'],
                            colors_exact=pred['colors'] == human['colors'],
                            text_and_colors_exact=(pred['text'], pred['colors']) == (human['text'], human['colors']),
                            draft_answer_exact=pred['answer'] == human['answer'],
                            pipeline_answer_exact=pred.get('pipeline_answer') == human['answer'],
                            initial=dict(text=pred['text'], colors=pred['colors'], answer=pred['answer'],
                                         pipeline_answer=pred.get('pipeline_answer')),
                            human=dict(text=human['text'], colors=human['colors'], answer=human['answer']),
                            reviewed_at=human['reviewed_at']))
    def scores(items):
        return dict(samples=len(items), **{k: dict(correct=sum(x[k] for x in items),
                     total=len(items), agreement=sum(x[k] for x in items)/len(items) if items else None)
                     for k in ['text_exact','colors_exact','text_and_colors_exact','draft_answer_exact','pipeline_answer_exact']})
    assert inventory(SOURCE) == before, 'Live source changed during audit; retry with a new version'
    if FROZEN.exists():
        # A report-generation failure may leave a completely copied snapshot.
        # Reuse only its exact original bytes; never overwrite existing files.
        assert inventory(FROZEN) == before, 'Existing snapshot differs; refuse overwrite'
    else:
        FROZEN.mkdir(exist_ok=False)
        for rel in before:
            target = FROZEN / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(SOURCE / rel, target)
    assert inventory(FROZEN) == before
    assert inventory(SOURCE) == before, 'Live source changed during snapshot'
    save(HERE / 'source-file-inventory.json', before)
    save(HERE / 'initial-vs-human.json', details)
    report = dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source=str(SOURCE), frozen_snapshot=str(FROZEN), role='real_model_assisted_test',
        training_allowed=False, independent_blind_benchmark=False, evaluation_eligible=False,
        interpretation='Descriptive agreement against human reviews exposed to initial model suggestions; not generalization accuracy or model selection.',
        saved_images=31, reviewed_images=31, pending_images=0, history_events=len(history),
        source_unchanged=True, copy_verified=True, files_copied=len(before),
        annotation_history_sha256=before['annotations.jsonl']['sha256'],
        predictions_sha256=digest(PREDICTIONS), audit_script_sha256=digest(Path(__file__)),
        model_weight_sha256=[json.loads(x) for x in sorted({json.dumps(p['model_weight_sha256'],sort_keys=True) for p in initial})],
        pipeline_sha256=sorted({p['pipeline_sha256'] for p in initial}),
        all_31=scores(details), new_30=scores([x for x in details if x['cohort']=='new_thirty']),
        by_mode={mode:scores([x for x in details if x['mode']==mode]) for mode in sorted({x['mode'] for x in details})},
        no_new_inference=True, no_website_requests=True, no_label_changes=True)
    save(HERE / 'verification-and-agreement.json', report)
    save(FROZEN / 'snapshot-provenance.json', dict(source=str(SOURCE), source_inventory=before,
         report=str(HERE / 'verification-and-agreement.json'), role='real_model_assisted_test',
         training_allowed=False, evaluation_eligible=False, copied_utc=report['created_utc']))
    print(json.dumps({k: report[k] for k in ['saved_images','pending_images','history_events','files_copied','all_31','new_30','by_mode','frozen_snapshot']}, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
