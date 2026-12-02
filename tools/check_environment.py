"""Check the compiler/runtime environment and checkpoint before evaluation."""
import hashlib,json,platform,sys
from importlib.metadata import version
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
import BpOps
from models import Net
manifest=json.loads((ROOT/'checkpoints/manifest.json').read_text())
p=ROOT/'checkpoints'/manifest['file']
with p.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
assert digest==manifest['sha256'],'Checkpoint checksum differs'
ck=torch.load(p,map_location='cpu',weights_only=True);net=Net();net.load_state_dict(ck['net'],strict=True)
assert sum(p.numel() for p in net.parameters())==89873730
dependencies={name:version(name) for name in ['numpy','opencv-python','torch','torchvision','timm','einops','setuptools']}
print(json.dumps(dict(dependencies=dependencies,python=platform.python_version(),torch=torch.__version__,cuda_available=torch.cuda.is_available(),gpu_count=torch.cuda.device_count(),cuda_runtime=torch.version.cuda,checkpoint_sha256=digest,strict_load=True,parameters=89873730),indent=2))
if not torch.cuda.is_available():raise SystemExit('A CUDA GPU is required for inference (CPU score aggregation still works).')
