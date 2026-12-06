"""Fail-closed same-trajectory regressions; no OCR data/model reads."""
import copy
from pathlib import Path
import unittest
from averaging_candidate_v2 import validate_same_trajectory


class SameTrajectoryTests(unittest.TestCase):
    def pair(self):
        identity = dict(schema='mps-records-v2', actual_records_sha256='1'*64,
                        characters_sha256='2'*64, images_sha256='3'*64,
                        counts=dict(train=5, val=2))
        config = dict(run='/runs/one', data='/data/one', model='/seed/model', seed=12,
                      device='mps', resume=None, warm_start=None)
        a = dict(schema=2, dataset_identity=identity, config=config, epoch=3)
        b = copy.deepcopy(a); b['epoch'] = 4
        return [a, b], [Path('/runs/one/epoch-003.pt'), Path('/runs/one/epoch-004.pt')], ['a'*64, 'b'*64]

    def test_accepts_matching_trajectory_in_forward_epoch_order(self):
        payloads, paths, shas = self.pair()
        result = validate_same_trajectory(payloads, paths, shas)
        self.assertEqual(result['epochs'], [3, 4])
        self.assertTrue(result['dataset_identity_equal'])
        self.assertTrue(result['training_config_equal'])
        self.assertEqual(result['run'], '/runs/one')

    def test_rejects_any_changed_dataset_identity_component(self):
        for key in ('schema', 'actual_records_sha256', 'characters_sha256', 'images_sha256', 'counts'):
            with self.subTest(key=key):
                p, paths, shas = self.pair()
                p[1]['dataset_identity'][key] = 'different'
                with self.assertRaises(ValueError): validate_same_trajectory(p, paths, shas)

    def test_rejects_missing_dataset_identity(self):
        p, paths, shas = self.pair(); del p[1]['dataset_identity']
        with self.assertRaises(ValueError): validate_same_trajectory(p, paths, shas)

    def test_rejects_changed_run_or_training_config(self):
        for key in ('run', 'data', 'model', 'seed', 'device', 'resume', 'warm_start'):
            with self.subTest(key=key):
                p, paths, shas = self.pair(); p[1]['config'][key] = 'different'
                with self.assertRaises(ValueError): validate_same_trajectory(p, paths, shas)

    def test_rejects_matching_claimed_run_when_source_parent_differs(self):
        p, paths, shas = self.pair(); paths[1] = Path('/runs/two/epoch-004.pt')
        with self.assertRaises(ValueError): validate_same_trajectory(p, paths, shas)

    def test_rejects_missing_run_and_missing_config(self):
        for change in ('missing_run', 'missing_config'):
            with self.subTest(change=change):
                p, paths, shas = self.pair()
                if change == 'missing_run':
                    for item in p: del item['config']['run']
                else: del p[1]['config']
                with self.assertRaises(ValueError): validate_same_trajectory(p, paths, shas)

    def test_rejects_repeated_reversed_or_noninteger_epoch(self):
        for epoch in (3, 2, -1, 4.5, True, None):
            with self.subTest(epoch=epoch):
                p, paths, shas = self.pair(); p[1]['epoch'] = epoch
                with self.assertRaises(ValueError): validate_same_trajectory(p, paths, shas)

    def test_rejects_duplicate_source_sha_or_path(self):
        for duplicate in ('sha', 'path'):
            with self.subTest(duplicate=duplicate):
                p, paths, shas = self.pair()
                if duplicate == 'sha': shas[1] = shas[0]
                else: paths[1] = paths[0]
                with self.assertRaises(ValueError): validate_same_trajectory(p, paths, shas)

    def test_rejects_incomplete_source_contract(self):
        for component in ('payload', 'path', 'sha', 'bad_sha'):
            with self.subTest(component=component):
                p, paths, shas = self.pair()
                if component == 'payload': p.pop()
                if component == 'path': paths.pop()
                if component == 'sha': shas.pop()
                if component == 'bad_sha': shas[1] = 'not-a-sha256'
                with self.assertRaises(ValueError): validate_same_trajectory(p, paths, shas)


if __name__ == '__main__': unittest.main()
