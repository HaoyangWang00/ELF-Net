"""Verify and unpack the three downloaded ELF-Net artifact resources.

Uses only Python's standard library. Requires Python >= 3.12 for safe tar
extraction. Run the copied standalone version beside release.json.
"""
import argparse,hashlib,json,os,shutil,stat,tarfile,tempfile,zipfile
from pathlib import Path

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts-dir',type=Path,required=True,help='Folder containing the downloaded source zip, checkpoint, and data tar')
    p.add_argument('--manifest',type=Path,default=Path(__file__).with_name('release.json'))
    p.add_argument('--destination',type=Path,required=True,help='A new, nonexistent output directory')
    a=p.parse_args();destination=a.destination.resolve()
    if destination.exists():p.error('Destination exists; select a new directory to prevent overwrites')
    manifest=json.loads(a.manifest.read_text());resources={}
    for item in manifest['resources']:
        path=a.artifacts_dir/item['filename']
        if not path.is_file():p.error('Missing resource: '+str(path))
        print('Verifying '+path.name,flush=True)
        if path.stat().st_size!=item['bytes'] or digest(path)!=item['sha256']:raise ValueError('Checksum mismatch: '+str(path))
        resources[item['role']]=path
    destination.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix='.elf-net-prepare-',dir=destination.parent))
    try:
        with zipfile.ZipFile(resources['source']) as archive:
            for member in archive.infolist():
                path=(staging/member.filename).resolve()
                if not path.is_relative_to(staging/'code') or stat.S_ISLNK(member.external_attr>>16):raise ValueError('Unsafe source archive member')
            archive.extractall(staging)
        with tarfile.open(resources['dataset']) as archive:
            for member in archive.getmembers():
                if not (staging/member.name).resolve().is_relative_to(staging/'dataset') or member.issym() or member.islnk():raise ValueError('Unsafe dataset archive member')
            archive.extractall(staging,filter='data')
        checkpoint=staging/'code/checkpoints/elf_net.pth';checkpoint.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(resources['checkpoint'],checkpoint)
        (staging/'PREPARED.json').write_text(json.dumps(manifest,indent=2))
        staging.rename(destination)
    except BaseException:
        shutil.rmtree(staging,ignore_errors=True);raise
    print('Prepared independent artifact: '+str(destination))
    print('Next: cd '+str(destination/'code'))
    print('Then follow README.md or run bash scripts/setup.sh and the Python printed by setup.')
if __name__=='__main__':main()
