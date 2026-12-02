"""Build small source/docs downloads and optionally a complete dataset archive."""
import argparse,shutil,tarfile,zipfile,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BUNDLE=ROOT.parent;WEB=BUNDLE/'website';DEST=WEB/'assets/downloads'
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset-archive',action='store_true');a=p.parse_args();DEST.mkdir(parents=True,exist_ok=True)
 for src,name in [(ROOT/'README.md','code-readme.md'),(ROOT/'docs/REVIEWER_GUIDE.md','reviewer-guide.md'),(ROOT/'docs/EVALUATION.md','evaluation-protocol.md'),(BUNDLE/'dataset/README.md','dataset-readme.md')]:shutil.copy2(src,DEST/name)
 # Keep source provenance hashes synchronized with the released source.
 hashes=[]
 for file in sorted(ROOT.rglob('*')):
  if not file.is_file() or file.name=='SOURCE_SHA256.txt' or file.suffix in ['.so','.pyc','.pth','.npy'] or any(x in file.relative_to(ROOT).parts for x in ['build','__pycache__','validation','runs','.venv']):continue
  with file.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
  hashes.append(digest+'  '+str(Path('code')/file.relative_to(ROOT)))
 (ROOT/'docs/SOURCE_SHA256.txt').write_text('\n'.join(hashes)+'\n')
 source=DEST/'elf-net-source.zip'
 with zipfile.ZipFile(source,'w',zipfile.ZIP_DEFLATED) as z:
  for f in sorted(ROOT.rglob('*')):
   if not f.is_file() or f.suffix in ['.so','.pyc','.pth'] or any(x in f.relative_to(ROOT).parts for x in ['build','__pycache__','validation','runs','.venv']):continue
   z.write(f,Path('code')/f.relative_to(ROOT))
 if a.dataset_archive:
  data=BUNDLE/'dataset';archive=data/'elf-net-dsec-eval.tar'
  with tarfile.open(archive,'w') as t:
   for name in ['dsec_eval','splits','files.csv','manifest.json','README.md','verify.py']:t.add(data/name,arcname=str(Path('dataset')/name))
  with archive.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
  (data/'archive.sha256').write_text(digest+'  elf-net-dsec-eval.tar\n')
 # The standalone preparation command validates these three resource files.
 resources=[]
 for role,path in [('source',source),('checkpoint',ROOT/'checkpoints/elf_net.pth'),('dataset',BUNDLE/'dataset/elf-net-dsec-eval.tar')]:
  if not path.exists():raise FileNotFoundError(path)
  with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
  resources.append(dict(role=role,filename=path.name,bytes=path.stat().st_size,sha256=digest))
 (DEST/'release.json').write_text(json.dumps(dict(version='overall-performance-reviewer-workflow-1',resources=resources),indent=2))
 shutil.copy2(ROOT/'tools/prepare_artifact.py',DEST/'prepare_artifact.py')
 print('Source:',source)
if __name__=='__main__':main()
