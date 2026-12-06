"""CPU-only inference checkpoint means: precision, trajectory and artifact contract."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import torch

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))

class AverageStateTests(unittest.TestCase):
    def states(self):
        return {'weight':torch.tensor([3e38,2.]),'running_mean':torch.tensor([-0.,2.]),'count':torch.tensor(4)}

    def test_fp64_mean_avoids_overflow_and_frozen_signed_zero_is_byte_preserved(self):
        from average_ocr_checkpoints import average_states,tensor_sha
        a=self.states();b=self.states();b['weight'][1]=6
        before={k:tensor_sha(v) for k,v in a.items()}
        out=average_states(a,b,{'weight'})
        torch.testing.assert_close(out['weight'],torch.tensor([3e38,4.]),rtol=0,atol=0)
        self.assertTrue(torch.signbit(out['running_mean'][0]));self.assertEqual(out['count'].item(),4)
        self.assertEqual(before,{k:tensor_sha(v) for k,v in a.items()})
        self.assertNotEqual(out['running_mean'].data_ptr(),a['running_mean'].data_ptr())

    def test_rejects_changed_frozen_bytes_layout_and_nonfinite_sources(self):
        from average_ocr_checkpoints import average_states
        for change in ['signed_zero','integer_buffer','keys','shape','dtype','missing_parameter','nan','inf','non_fp32','meta']:
            with self.subTest(change=change):
                a=self.states();b=self.states();names={'weight'}
                if change=='signed_zero':b['running_mean'][0]=0.
                if change=='integer_buffer':b['count']+=1
                if change=='keys':del b['count']
                if change=='shape':b['weight']=b['weight'].reshape(1,2)
                if change=='dtype':b['weight']=b['weight'].double()
                if change=='missing_parameter':names.add('missing')
                if change=='nan':b['running_mean'][0]=float('nan')
                if change=='inf':a['weight'][0]=float('inf')
                if change=='non_fp32':a['weight']=a['weight'].double();b['weight']=b['weight'].double()
                if change=='meta':b['weight']=torch.empty(2,device='meta')
                with self.assertRaises(ValueError):average_states(a,b,names)

class TrajectoryTests(unittest.TestCase):
    def pair(self,run=Path('/runs/one')):
        identity=dict(schema='mps-records-v2',actual_records_sha256='1'*64,characters_sha256='2'*64,images_sha256='3'*64,counts={'train':7,'val':3})
        config=dict(run=str(run),data='/data/one',model='/seed/model',seed=12,device='mps',warm_start=None,resume=None)
        contract={'schema':2,'training':{'freeze_bn_statistics':True},'sources':{'scripts/train.py':'d'*64}}
        first=dict(schema=2,dataset_identity=identity,config=config,contract=contract,epoch=1)
        second=copy.deepcopy(first);second['epoch']=2
        return [first,second],[run/'epoch-001.pt',run/'epoch-002.pt'],['a'*64,'b'*64]

    def test_validates_full_same_trajectory_without_reading_a_dataset(self):
        from average_ocr_checkpoints import validate_same_trajectory
        p,paths,shas=self.pair();result=validate_same_trajectory(p,paths,shas)
        self.assertTrue(result['dataset_identity_equal']);self.assertTrue(result['contracts_equal'])
        self.assertEqual(result['epochs'],[1,2])

    def test_rejects_dataset_config_contract_parent_epoch_or_source_identity_mismatch(self):
        from average_ocr_checkpoints import validate_same_trajectory
        for change in ['dataset','config','contract','parent','epoch','same_path','same_sha','bad_sha','missing_dataset']:
            with self.subTest(change=change):
                p,paths,shas=self.pair()
                if change=='dataset':p[1]['dataset_identity']['images_sha256']='9'*64
                if change=='config':p[1]['config']['warm_start']='different'
                if change=='contract':p[1]['contract']['sources']['scripts/train.py']='e'*64
                if change=='parent':paths[1]=Path('/runs/two/epoch-002.pt')
                if change=='epoch':p[1]['epoch']=True
                if change=='same_path':paths[1]=paths[0]
                if change=='same_sha':shas[1]=shas[0]
                if change=='bad_sha':shas[1]='invalid'
                if change=='missing_dataset':del p[1]['dataset_identity']
                with self.assertRaises(ValueError):validate_same_trajectory(p,paths,shas)

    def test_snapshot_and_manifest_tampering_is_rejected(self):
        from average_ocr_checkpoints import digest,validate_run_artifacts
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'run';run.mkdir();project=root/'project'
            source=run/'source/scripts/train.py';source.parent.mkdir(parents=True);source.write_text('VALUE=1\n')
            current=project/'scripts/train.py';current.parent.mkdir(parents=True);current.write_bytes(source.read_bytes())
            p,_,_=self.pair(run);payload=p[0];payload['contract']['sources']={'scripts/train.py':digest(source)}
            payload['contract']['model_config']={'kernel':(1,3),'id2label':{0:'LABEL'}}
            for name,data in [('config.json',payload['config']),('dataset-identity.json',payload['dataset_identity']),('training-contract.json',payload['contract']),('source-sha256.json',payload['contract']['sources'])]:
                (run/name).write_text(json.dumps(data))
            evidence=validate_run_artifacts(run,payload,project)
            self.assertTrue(evidence['snapshot_sources_verified']);self.assertTrue(evidence['current_sources_verified'])
            source.write_text('VALUE=2\n')
            with self.assertRaisesRegex(ValueError,'source'):validate_run_artifacts(run,payload,project)

class VocabularyAndArtifactTests(unittest.TestCase):
    def test_contract_accepts_expanded_vocabulary_without_fixed_legacy_count(self):
        from average_ocr_checkpoints import validate_seed_contract
        class Config:
            head_out_channels=3635
            def to_dict(self):return {'head_out_channels':3635,'_name_or_path':'local'}
        class Model(torch.nn.Module):
            def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.zeros(1));self.config=Config()
        model=Model();characters=['']+[str(i) for i in range(3634)]
        contract={'schema':2,'training':{'freeze_bn_statistics':True},'model_config':{'head_out_channels':3635},'characters':characters,'state_layout':{'weight':{'shape':[1],'dtype':'torch.float32'}}}
        evidence=validate_seed_contract(model,characters,contract)
        self.assertEqual(evidence['characters'],3635);self.assertEqual(evidence['trainable_names'],{'weight'})
        contract['model_config']['head_out_channels']=3634
        with self.assertRaises(ValueError):validate_seed_contract(model,characters,contract)

    def test_weights_only_schema1_roundtrips_without_optimizer_or_rng(self):
        from average_ocr_checkpoints import export_weights_only,tensor_sha
        from mps_warmstart import warm_start_model
        model=torch.nn.Linear(2,2);weights=model.state_dict();characters=['','A']
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'weights-only.pt'
            evidence=export_weights_only(path,weights,characters,{'inference_only':True,'resume_artifact':False})
            payload=torch.load(path,map_location='cpu',weights_only=True)
            self.assertEqual(set(payload),{'schema','epoch','characters','model','role','provenance'})
            self.assertEqual(payload['schema'],1);self.assertEqual(payload['characters'],characters)
            self.assertFalse(evidence['resume_artifact']);self.assertFalse(evidence['optimizer_exported']);self.assertFalse(evidence['rng_exported'])
            target=torch.nn.Linear(2,2);result=warm_start_model(path,target,characters)
            self.assertFalse(result['optimizer_restored']);self.assertFalse(result['rng_restored'])
            for key,value in target.state_dict().items():self.assertEqual(tensor_sha(value),tensor_sha(weights[key]))
            with self.assertRaises(FileExistsError):export_weights_only(path,weights,characters,{})

    def test_weights_only_rejects_nested_training_state_and_invalid_tensors_before_creation(self):
        from average_ocr_checkpoints import export_weights_only
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'weights-only.pt'
            for provenance in [{'optimizer':{}},{'source':{'rng':torch.tensor([1])}}]:
                with self.assertRaises(ValueError):export_weights_only(path,{'weight':torch.ones(1)},['','A'],provenance)
                self.assertFalse(path.exists())

if __name__=='__main__':unittest.main()
