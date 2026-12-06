import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class ExperimentLockTests(unittest.TestCase):
    def test_reference_lock_requires_all_referenced_weights_data_and_running_sources(self):
        import json
        from experiment_lock import validate_reference_inputs, REFERENCE_SOURCES
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); scripts=root/'scripts'; scripts.mkdir()
            for name in REFERENCE_SOURCES: (scripts/name).write_text('recorded source')
            data=root/'data'; data.mkdir(); (data/'one.png').write_bytes(b'image fixture')
            (data/'frozen-manifest.json').write_text(json.dumps([dict(id='one',image='one.png',split='train')]))
            (data/'annotations-snapshot.jsonl').write_text(json.dumps(dict(id='one',status='reviewed',text='A',colors=['red'],target_color='red',answer='A'))+'\n')
            for name in ['train.txt','val.txt']: (data/name).write_text('')
            model=root/'model'; model.mkdir()
            for name in ['config.json','preprocessor_config.json','model.safetensors']: (model/name).write_bytes(b'model artifact')
            checkpoint=root/'model.pt';checkpoint.write_bytes(b'checkpoint')
            Path(str(checkpoint)+'.sha256').write_text(hashlib.sha256(b'checkpoint').hexdigest()+'  model.pt\n')
            policy=root/'policy.json';policy.write_text('{}')
            config=root/'color.json';config.write_text('{}')
            payload=dict(purpose='historical-reference',data=str(data),selection_policy=str(policy),
                         variants=[dict(id='A',model=str(model),checkpoint=str(checkpoint),color_config=str(config))])
            paths=[p for p in root.rglob('*') if p.is_file()]
            payload['input_files']=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths]
            validate_reference_inputs(payload,source_root=scripts)
            for missing in [checkpoint,model/'config.json',model/'model.safetensors',data/'one.png',config,scripts/'mps_predict.py']:
                partial={**payload,'input_files':[r for r in payload['input_files'] if r['path']!=str(missing)]}
                with self.subTest(missing=missing):
                    with self.assertRaisesRegex(ValueError,'missing|unlocked'):
                        validate_reference_inputs(partial,source_root=scripts)

    def test_rejects_mutated_checkpoint_and_mutated_lock_before_evaluation(self):
        from experiment_lock import seal_lock, load_lock
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            model = directory/'model.pt'; model.write_bytes(b'original model')
            payload = dict(selected_variant='A', variants=[{'id':'A'}],
                input_files=[{'path':str(model),'sha256':hashlib.sha256(b'original model').hexdigest()}])
            path = directory/'selection.json'
            seal_lock(path, payload)
            self.assertEqual(load_lock(path)['selected_variant'], 'A')
            model.write_bytes(b'changed model')
            with self.assertRaisesRegex(ValueError, 'input.*changed'):
                load_lock(path)
            model.write_bytes(b'original model')
            path.write_text(path.read_text().replace('"selected_variant": "A"', '"selected_variant": "B"'))
            with self.assertRaisesRegex(ValueError, 'lock.*changed'):
                load_lock(path)

    def test_preserves_previous_lock_and_refuses_unknown_or_duplicate_winner(self):
        from experiment_lock import seal_lock, load_lock
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'selection.json'
            payload = dict(selected_variant='A', variants=[{'id':'A'}], input_files=[])
            seal_lock(path, payload)
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                seal_lock(path, payload)
            self.assertEqual(before, path.read_bytes())
            with self.assertRaisesRegex(ValueError, 'winner|variant'):
                seal_lock(Path(tmp)/'invalid.json', {**payload,'selected_variant':'missing'})
            with self.assertRaisesRegex(ValueError, 'duplicate|variant'):
                seal_lock(Path(tmp)/'duplicate.json', {**payload,'variants':[{'id':'A'},{'id':'A'}]})


if __name__ == '__main__':
    unittest.main()
