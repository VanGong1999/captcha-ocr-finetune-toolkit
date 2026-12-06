"""Transport behavior: deterministic plain-file archives, safe restore and exact PNG Parquet."""
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
try:
    import public_captcha_archive as archive
    import stage_public_captcha_transport as transport
except ImportError:
    archive=transport=None

class Availability(unittest.TestCase):
    def test_transport_implementation_exists(self):
        self.assertIsNotNone(archive);self.assertIsNotNone(transport)

@unittest.skipIf(archive is None or transport is None,'implementation missing')
class ArchiveBehavior(unittest.TestCase):
    def fixture(self,base):
        root=base/'logical';root.mkdir()
        (root/'images').mkdir();(root/'images/a.png').write_bytes(bytes(range(256))*80)
        (root/'history.jsonl').write_text('{"id":"old","raw_target_color":"black","target_mode":"all"}\n')
        os.link(root/'images/a.png',root/'images/copy.png')
        entries=[]
        for p in sorted(root.rglob('*')):
            if p.is_file():entries.append({'path':p.relative_to(root).as_posix(),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
        (root/'files.json').write_text(json.dumps(entries))
        (root/'SHA256SUMS.txt').write_text(''.join(x['sha256']+'  '+x['path']+'\n' for x in entries))
        return root

    def descriptor(self,source,package,parts):
        logical=package/'logical';logical.mkdir(exist_ok=True)
        for name in ['files.json','SHA256SUMS.txt']:(logical/name).write_bytes((source/name).read_bytes())
        return {'logical':{'files_manifest':'logical/files.json','files_manifest_sha256':archive.sha256(logical/'files.json'),'sha256sums':'logical/SHA256SUMS.txt','sha256sums_sha256':archive.sha256(logical/'SHA256SUMS.txt'),'file_count':5},'archive':parts}

    def test_split_archive_restores_every_byte_as_plain_independent_files(self):
        with tempfile.TemporaryDirectory() as td:
            b=Path(td);source=self.fixture(b);package=b/'package';package.mkdir()
            logical=archive.logical_files(source)
            parts=archive.pack_archive(source,package,logical,part_bytes=128)
            self.assertGreater(len(parts['parts']),1)
            self.assertTrue(all(x['bytes']<=128 for x in parts['parts']))
            manifest=self.descriptor(source,package,parts)
            result=archive.restore_archive(package,b/'restored',manifest)
            self.assertEqual(result['verified_files'],5)
            for original in source.rglob('*'):
                if original.is_file():
                    recovered=b/'restored'/original.relative_to(source)
                    self.assertEqual(recovered.read_bytes(),original.read_bytes())
                    self.assertNotEqual(recovered.stat().st_ino,original.stat().st_ino)
            stream=b''.join((package/x['file']).read_bytes() for x in parts['parts'])
            with tarfile.open(fileobj=io.BytesIO(stream),mode='r:gz') as tar:
                for item in tar:
                    self.assertTrue(item.isfile());self.assertEqual((item.uid,item.gid,item.uname,item.gname,item.mtime),(0,0,'','',0))
                    self.assertFalse(item.name.startswith('/'))
            self.assertEqual(stream[4:8],b'\0\0\0\0')
            self.assertEqual(stream[3]&8,0) # gzip has no filename field

    def test_archive_is_deterministic_despite_source_mtime_changes(self):
        with tempfile.TemporaryDirectory() as td:
            b=Path(td);source=self.fixture(b);one=b/'one';two=b/'two';one.mkdir();two.mkdir()
            first=archive.pack_archive(source,one,archive.logical_files(source),part_bytes=100000)
            for p in source.rglob('*'):
                if p.is_file():os.utime(p,(123456,123456))
            second=archive.pack_archive(source,two,archive.logical_files(source),part_bytes=100000)
            self.assertEqual(first['sha256'],second['sha256'])
            self.assertEqual((one/first['parts'][0]['file']).read_bytes(),(two/second['parts'][0]['file']).read_bytes())

    def test_restore_rejects_traversal_and_every_link_type(self):
        for name,kind in [('../outside',tarfile.REGTYPE),('/absolute',tarfile.REGTYPE),('link',tarfile.SYMTYPE),('hardlink',tarfile.LNKTYPE)]:
            with self.subTest(name=name),tempfile.TemporaryDirectory() as td:
                b=Path(td);source=self.fixture(b);package=b/'package';package.mkdir();(package/'archive').mkdir()
                path=package/'archive/test.part-000'
                with tarfile.open(path,'w:gz') as tar:
                    info=tarfile.TarInfo(name);info.type=kind;info.linkname='../../private';info.size=1 if kind==tarfile.REGTYPE else 0
                    tar.addfile(info,io.BytesIO(b'x') if info.size else None)
                parts={'parts':[{'file':'archive/test.part-000','bytes':path.stat().st_size,'sha256':archive.sha256(path)}]}
                manifest=self.descriptor(source,package,parts)
                with self.assertRaises(ValueError):archive.restore_archive(package,b/'restore',manifest)
                self.assertFalse((b/'outside').exists())

    def test_restore_rejects_corrupt_part_and_source_hash_change(self):
        with tempfile.TemporaryDirectory() as td:
            b=Path(td);source=self.fixture(b);package=b/'package';package.mkdir()
            expected=archive.logical_files(source)
            original=(source/'history.jsonl').read_bytes()
            (source/'history.jsonl').write_text('changed')
            with self.assertRaises(ValueError):archive.pack_archive(source,package,expected,part_bytes=100000)
            (source/'history.jsonl').write_bytes(original)
            other=b/'other';other.mkdir();parts=archive.pack_archive(source,other,archive.logical_files(source),part_bytes=100000)
            manifest=self.descriptor(source,other,parts)
            part=other/parts['parts'][0]['file'];part.write_bytes(part.read_bytes()[:-5])
            with self.assertRaises(ValueError):archive.restore_archive(other,b/'restored',manifest)

    def test_parquet_embeds_original_bytes_safe_name_and_raw_semantics(self):
        from PIL import Image
        import pyarrow.parquet as pq
        from datasets import load_dataset
        with tempfile.TemporaryDirectory() as td:
            b=Path(td);source=b/'train';source.mkdir();Image.new('RGB',(4,3),'red').save(source/'safe.png')
            raw=(source/'safe.png').read_bytes();row={'id':'a','file_name':'safe.png','image_sha256':hashlib.sha256(raw).hexdigest(),'text':'AB','colors':['red','blue'],'target_mode':'all','requested_modes':['all'],'answer':'AB','raw_target_color':'black','raw_requested_colors':['black'],'raw_requested_modes':[],'raw_answer':'AB','target_resolution':'legacy_requested_colors_black_is_all'}
            (source/'metadata.jsonl').write_text(json.dumps(row)+'\n')
            target=b/'current/train.parquet';transport.write_parquet_split(source,target)
            stored=pq.read_table(target).to_pylist()[0]
            self.assertEqual(stored['image'],{'bytes':raw,'path':'safe.png'})
            self.assertEqual(stored['raw_requested_colors'],['black'])
            loaded=load_dataset('parquet',data_files={'train':str(target)},cache_dir=str(b/'cache'))['train'][0]
            self.assertEqual(loaded['image'].size,(4,3));self.assertEqual(loaded['answer'],'AB')
            row['file_name']='../private.png';(source/'metadata.jsonl').write_text(json.dumps(row)+'\n')
            with self.assertRaises(ValueError):transport.write_parquet_split(source,b/'bad.parquet')

    def test_transport_parent_symlinks_are_refused(self):
        for folder in ['logical','archive']:
            with self.subTest(folder=folder),tempfile.TemporaryDirectory() as td:
                b=Path(td);source=self.fixture(b);package=b/'package';package.mkdir()
                parts=archive.pack_archive(source,package,archive.logical_files(source),part_bytes=100000)
                manifest=self.descriptor(source,package,parts)
                outside=b/('outside-'+folder);(package/folder).rename(outside);os.symlink(outside,package/folder)
                with self.assertRaises(ValueError):archive.restore_archive(package,b/'restored',manifest)

    def test_large_logical_manifest_is_explicitly_classified_as_lfs(self):
        import subprocess
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            subprocess.run(['git','init','--quiet',str(root)],check=True)
            (root/'logical').mkdir();(root/'logical/files.json').write_text('[]')
            transport.write_cards(root,{'file_count':53337},{},{})
            output=subprocess.check_output(['git','check-attr','filter','diff','merge','--','logical/files.json'],cwd=root,text=True)
            attributes={line.split(': ')[1]:line.split(': ')[2] for line in output.splitlines()}
            self.assertEqual(attributes,{'filter':'lfs','diff':'lfs','merge':'lfs'})
