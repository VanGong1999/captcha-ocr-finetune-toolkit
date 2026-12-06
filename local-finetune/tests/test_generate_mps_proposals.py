import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))


class MPSProposalTests(unittest.TestCase):
    def test_all_proposal_uses_full_text_and_ignores_mask_branch(self):
        from generate_mps_proposals import annotation_proposal, validate_proposal
        prediction=dict(full_text='A中',full_colors=['red','black'],answer='A中',selected_view='full',status='suggested',
            full_characters=[dict(text=c,confidence=.95) for c in 'A中'],
            evidence=dict(full=dict(raw_text='A中',confidence=.95),masked=None,localized_answer='A中'))
        record=annotation_proposal(dict(id='a',requested_modes=['all']),prediction,{})
        self.assertEqual(record['target_color'],'all')
        self.assertEqual(record['answer'],'A中')
        self.assertIsNone(record['masked_prediction'])
        validate_proposal(record)

    def test_pending_excludes_all_human_statuses(self):
        from generate_mps_proposals import pending_rows
        rows=[dict(id=x) for x in ['a','b','c']]
        labels={'a':dict(status='reviewed'),'b':dict(status='unreadable')}
        self.assertEqual([r['id'] for r in pending_rows(rows,labels)],['c'])

    def test_annotation_answer_stays_consistent_when_pipeline_view_disagrees(self):
        from generate_mps_proposals import annotation_proposal
        prediction=dict(full_text='ABC',full_colors=['blue','black','blue'],answer='X',
            selected_view='baseline',status='suggested',
            full_characters=[dict(text=c,raw_text=c,confidence=.9,color=col) for c,col in zip('ABC',['blue','black','blue'])],
            evidence=dict(localized_answer='AC',localized_confidence=.9,
                          full=dict(raw_text='ABC',confidence=.9),masked=dict(text='X',confidence=.95)))
        result=annotation_proposal(dict(id='a',requested_colors=['blue']),prediction,dict(weights_sha256='hash'))
        self.assertEqual(result['text'],'ABC')
        self.assertEqual(result['answer'],'AC')
        self.assertEqual(result['pipeline_answer'],'X')
        self.assertEqual(result['status'],'suggested')
        self.assertTrue(result['warnings'])

    def test_activation_preserves_history_old_proposals_and_new_human_reviews(self):
        from generate_mps_proposals import activate_proposals
        with tempfile.TemporaryDirectory() as tmp:
            data=Path(tmp)/'data';run=Path(tmp)/'run';data.mkdir();run.mkdir()
            rows=[dict(id=x) for x in ['a','b','c']]
            initial=json.dumps(dict(id='b',status='unreadable'))+'\n'
            history=initial+json.dumps(dict(id='a',status='reviewed',text='HUMAN'))+'\n'
            (data/'annotations.jsonl').write_text(history)
            old=json.dumps(dict(id='a',text='OLD'))+'\n';(data/'proposals.jsonl').write_text(old)
            results=[dict(id=x,text='A',colors=['black'],target_color='black',answer='A',status='suggested') for x in ['a','c']]
            report=activate_proposals(data,run,rows,results,initial.encode())
            active=[json.loads(s) for s in (data/'proposals.jsonl').read_text().splitlines()]
            self.assertEqual([r['id'] for r in active],['c'])
            self.assertEqual((data/'annotations.jsonl').read_text(),history)
            self.assertEqual((run/'previous-active-proposals.jsonl').read_text(),old)
            self.assertEqual(report['activated'],1)

    def test_missing_or_invalid_proposals_leave_active_file_unchanged(self):
        from generate_mps_proposals import activate_proposals
        with tempfile.TemporaryDirectory() as tmp:
            data=Path(tmp)/'data';data.mkdir();(data/'annotations.jsonl').write_text('')
            old='{"id":"old"}\n';(data/'proposals.jsonl').write_text(old)
            rows=[dict(id='a')]
            for index,results in enumerate([[],[dict(id='a',text='AB',colors=['black'],target_color='black',answer='A',status='suggested')]]):
                run=Path(tmp)/str(index);run.mkdir()
                with self.assertRaises(ValueError):
                    activate_proposals(data,run,rows,results,b'')
                self.assertEqual((data/'proposals.jsonl').read_text(),old)

    def test_human_save_during_payload_write_refuses_activation(self):
        import generate_mps_proposals as generator
        with tempfile.TemporaryDirectory() as tmp:
            data=Path(tmp)/'data';run=Path(tmp)/'run';data.mkdir();run.mkdir()
            history=data/'annotations.jsonl';history.write_bytes(b'')
            active=data/'proposals.jsonl';old=b'{"id":"old"}\n';active.write_bytes(old)
            human=b'{"id":"a","status":"reviewed","text":"HUMAN"}\n'
            record=dict(id='a',text='A',colors=['black'],target_color='black',answer='A',status='suggested')
            fsync=generator.os.fsync
            def save_during_sync(fd):
                fsync(fd)
                history.write_bytes(human)
            with patch.object(generator.os,'fsync',side_effect=save_during_sync):
                with self.assertRaisesRegex(ValueError,'human history changed during activation'):
                    generator.activate_proposals(data,run,[dict(id='a')],[record],b'')
            self.assertEqual(history.read_bytes(),human)
            self.assertEqual(active.read_bytes(),old)
            self.assertEqual((run/'previous-active-proposals.jsonl').read_bytes(),old)


if __name__=='__main__':
    unittest.main()
