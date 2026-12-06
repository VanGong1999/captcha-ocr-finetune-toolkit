"""Deterministic plain-file tar/gzip shards and strict offline restore. Standard library only."""
import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def safe_relative(name):
    if not isinstance(name,str) or not name or '\\' in name or '\x00' in name or '\n' in name or ':' in name:
        raise ValueError('unsafe archive-relative name')
    p=PurePosixPath(name)
    if p.is_absolute() or any(x in {'.','..'} for x in name.split('/')) or str(p)!=name:
        raise ValueError('archive path traversal refused')
    return p



def regular_transport_file(root,name):
    """Refuse symlinks in every component below the explicit transport root."""
    root=Path(root).resolve();path=root
    for part in safe_relative(name).parts:
        path=path/part
        if path.is_symlink():raise ValueError('transport parent/file symlink refused')
    if not path.is_file() or not path.resolve().is_relative_to(root):raise ValueError('transport file missing or escaped root')
    return path


def _expected_records(records):
    expected={}
    for row in records:
        name=str(safe_relative(row['path']))
        if name in expected or not isinstance(row['bytes'],int) or row['bytes']<0 or not re.fullmatch('[0-9a-f]{64}',row['sha256']):
            raise ValueError('invalid logical manifest entry')
        expected[name]={'bytes':row['bytes'],'sha256':row['sha256']}
    return expected


def logical_files(root,verify=True):
    """Original files.json excludes itself and SHA256SUMS; add both without a hash cycle."""
    root=Path(root).resolve()
    expected=_expected_records(json.loads((root/'files.json').read_text()))
    for name in ['files.json','SHA256SUMS.txt']:
        if name in expected:raise ValueError('logical checksum lists must not be self-contained')
        path=root/name
        expected[name]={'bytes':path.stat().st_size,'sha256':sha256(path)}
    for name,record in expected.items():
        path=root/name
        if path.is_symlink() or not path.is_file() or path.stat().st_size!=record['bytes']:raise ValueError('logical source file missing, linked or wrong size')
        if verify and sha256(path)!=record['sha256']:raise ValueError('logical source SHA256 mismatch')
    return expected


class ShardWriter:
    def __init__(self,root,limit):
        if limit<=0:raise ValueError('part size must be positive')
        self.root=Path(root);self.limit=limit;self.parts=[];self.file=None;self.current=None;self.current_hash=None;self.total_hash=hashlib.sha256();self.total=0
    def _start(self):
        name=f'archive/imagefolder-v2.tar.gz.part-{len(self.parts):05d}'
        path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True)
        self.file=path.open('xb');self.current=dict(file=name,bytes=0);self.current_hash=hashlib.sha256()
    def _finish_part(self):
        if self.file is None:return
        self.file.close();self.current['sha256']=self.current_hash.hexdigest();self.parts.append(self.current);self.file=None
    def write(self,data):
        data=memoryview(data);amount=len(data);self.total_hash.update(data);self.total+=amount
        while data:
            if self.file is None:self._start()
            take=min(len(data),self.limit-self.current['bytes'])
            piece=data[:take];self.file.write(piece);self.current_hash.update(piece);self.current['bytes']+=take;data=data[take:]
            if self.current['bytes']==self.limit:self._finish_part()
        return amount
    def flush(self):
        if self.file:self.file.flush()
    def tell(self):return self.total
    def finish(self):
        self._finish_part()
        return dict(format='single-tar-gzip-stream-split-at-byte-boundaries',part_limit_bytes=self.limit,parts=self.parts,bytes=self.total,sha256=self.total_hash.hexdigest(),gzip_level=1,gzip_mtime=0,gzip_filename='',tar_member_type='regular-files-only',tar_uid=0,tar_gid=0,tar_uname='',tar_gname='',tar_mtime=0)


class HashingReader:
    def __init__(self,stream):self.stream=stream;self.hash=hashlib.sha256()
    def read(self,size=-1):
        data=self.stream.read(size);self.hash.update(data);return data


def pack_archive(source,output,expected,part_bytes=128*1024*1024):
    source=Path(source).resolve();writer=ShardWriter(output,part_bytes)
    try:
        with gzip.GzipFile(filename='',mode='wb',fileobj=writer,compresslevel=1,mtime=0) as compressed:
            with tarfile.open(fileobj=compressed,mode='w|',format=tarfile.PAX_FORMAT,dereference=True) as tar:
                for name in sorted(expected):
                    safe_relative(name);path=source/name;record=expected[name]
                    if path.is_symlink() or not stat.S_ISREG(path.stat().st_mode) or path.stat().st_size!=record['bytes']:raise ValueError('invalid source file during archiving')
                    info=tarfile.TarInfo(name);info.size=record['bytes'];info.mode=0o644;info.uid=info.gid=0;info.uname=info.gname='';info.mtime=0;info.type=tarfile.REGTYPE
                    with path.open('rb') as stream:
                        checked=HashingReader(stream);tar.addfile(info,checked)
                    if checked.hash.hexdigest()!=record['sha256']:raise ValueError('source SHA256 changed while archiving')
    finally:
        writer.flush();writer._finish_part()
    return writer.finish()


class ShardReader:
    def __init__(self,root,parts):
        self.root=Path(root).resolve();self.parts=list(parts);self.index=0;self.file=None;self.hash=None;self.count=0;self.total_hash=hashlib.sha256();self.total=0
    def _open(self):
        if self.index>=len(self.parts):return False
        item=self.parts[self.index];name=str(safe_relative(item['file']));path=regular_transport_file(self.root,name)
        if path.is_symlink() or not path.is_file() or path.stat().st_size!=item['bytes']:raise ValueError('archive part missing or size mismatch')
        self.file=path.open('rb');self.hash=hashlib.sha256();self.count=0;return True
    def _end(self):
        item=self.parts[self.index]
        if self.count!=item['bytes'] or self.hash.hexdigest()!=item['sha256']:raise ValueError('archive part SHA256 mismatch')
        self.file.close();self.file=None;self.index+=1
    def read(self,size=-1):
        chunks=[];remaining=size
        while remaining!=0:
            if self.file is None and not self._open():break
            data=self.file.read(1024*1024 if remaining<0 else remaining)
            if not data:self._end();continue
            self.hash.update(data);self.total_hash.update(data);self.count+=len(data);self.total+=len(data);chunks.append(data)
            if remaining>0:remaining-=len(data)
        return b''.join(chunks)
    def seekable(self):return False
    def close(self):
        if self.file:self.file.close();self.file=None


def expected_from_transport(root,manifest):
    root=Path(root).resolve();logical=manifest['logical']
    paths={}
    for key,hash_key in [('files_manifest','files_manifest_sha256'),('sha256sums','sha256sums_sha256')]:
        path=regular_transport_file(root,str(safe_relative(logical[key])))
        if path.is_symlink() or sha256(path)!=logical[hash_key]:raise ValueError('transport logical index SHA256 mismatch')
        paths[key]=path
    expected=_expected_records(json.loads(paths['files_manifest'].read_text()))
    sums={}
    for line in paths['sha256sums'].read_text().splitlines():
        digest,name=line.split('  ',1);safe_relative(name)
        if name in sums:raise ValueError('duplicate logical checksum entry')
        sums[name]=digest
    if sums!={name:row['sha256'] for name,row in expected.items()}:raise ValueError('logical checksum lists disagree')
    for name,key,hash_key in [('files.json','files_manifest','files_manifest_sha256'),('SHA256SUMS.txt','sha256sums','sha256sums_sha256')]:
        if name in expected:raise ValueError('self-contained logical index refused')
        expected[name]=dict(bytes=paths[key].stat().st_size,sha256=logical[hash_key])
    if len(expected)!=logical['file_count']:raise ValueError('logical file count mismatch')
    return expected


def restore_archive(transport_root,output,manifest):
    expected=expected_from_transport(transport_root,manifest);output=Path(output)
    if output.is_symlink() or output.exists() and any(output.iterdir()):raise ValueError('restore target must be new or empty, without links')
    output.mkdir(parents=True,exist_ok=True);output=output.resolve();seen={};reader=ShardReader(transport_root,manifest['archive']['parts'])
    try:
        with gzip.GzipFile(fileobj=reader,mode='rb') as decompressed:
            with tarfile.open(fileobj=decompressed,mode='r|') as tar:
                for member in tar:
                    if not member.isfile() or member.issym() or member.islnk():raise ValueError('all archive link and non-regular member types are refused')
                    name=str(safe_relative(member.name))
                    if name not in expected or name in seen:raise ValueError('unexpected or duplicate archive member')
                    want=expected[name]
                    if member.size!=want['bytes']:raise ValueError('archive member size mismatch')
                    target=output/name
                    if not target.resolve().is_relative_to(output):raise ValueError('restore path escape')
                    target.parent.mkdir(parents=True,exist_ok=True)
                    extracted=tar.extractfile(member);h=hashlib.sha256();size=0
                    with target.open('xb') as stream:
                        for data in iter(lambda:extracted.read(1024*1024),b''):
                            stream.write(data);h.update(data);size+=len(data)
                    if size!=want['bytes'] or h.hexdigest()!=want['sha256']:raise ValueError('restored logical SHA256 mismatch')
                    seen[name]=h.hexdigest()
            # Validate gzip CRC/footer and every compressed part through EOF.
            while decompressed.read(1024*1024):pass
        while reader.read(1024*1024):pass
        archive=manifest['archive']
        if archive.get('sha256') and reader.total_hash.hexdigest()!=archive['sha256']:raise ValueError('full compressed archive SHA256 mismatch')
        if archive.get('bytes') is not None and reader.total!=archive['bytes']:raise ValueError('full compressed archive size mismatch')
    except (EOFError,tarfile.TarError,OSError) as error:
        raise ValueError('archive is corrupt or incomplete') from error
    finally:reader.close()
    if set(seen)!=set(expected):raise ValueError('archive did not restore the complete logical manifest')
    return dict(verified=True,verified_files=len(seen),verified_bytes=sum(row['bytes'] for row in expected.values()),all_files_plain=True,all_logical_sha256_match=True)


def verify_restored(transport_root,output,manifest):
    expected=expected_from_transport(transport_root,manifest);output=Path(output).resolve();seen=set()
    for path in output.rglob('*'):
        if path.is_symlink():raise ValueError('restored symlink refused')
        if path.is_file():seen.add(path.relative_to(output).as_posix())
    if seen!=set(expected):raise ValueError('restored file set differs from logical manifest')
    for name,row in expected.items():
        path=output/name
        if path.stat().st_size!=row['bytes'] or sha256(path)!=row['sha256']:raise ValueError('restored SHA256 mismatch')
    return dict(verified=True,verified_files=len(expected),all_logical_sha256_match=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transport-root',type=Path,default=Path(__file__).resolve().parent)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--output',type=Path,help='New/empty directory to restore every logical file')
    group.add_argument('--verify-only',type=Path,help='Verify an existing restored directory')
    args=parser.parse_args(argv);manifest=json.loads(regular_transport_file(args.transport_root,'TRANSPORT_MANIFEST.json').read_text())
    result=restore_archive(args.transport_root,args.output,manifest) if args.output else verify_restored(args.transport_root,args.verify_only,manifest)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
