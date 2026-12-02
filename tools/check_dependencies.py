"""Verify the direct dependency versions required by the reviewer workflow."""
import json
from importlib.metadata import version,PackageNotFoundError
from pathlib import Path
from packaging.requirements import Requirement
from packaging.version import Version
ROOT=Path(__file__).resolve().parents[1]
required=[Requirement(s) for s in (ROOT/'requirements.txt').read_text().splitlines() if s.strip() and not s.startswith('#')]
required.extend([Requirement('torch==2.3.1'),Requirement('torchvision==0.18.1')])
checked={};errors=[]
for r in required:
    try:actual=version(r.name)
    except PackageNotFoundError:errors.append(f'Missing {r.name}');continue
    # Public PyTorch release numbers can carry a CUDA local-version suffix.
    check=Version(actual).base_version if r.name in ['torch','torchvision'] else actual
    checked[r.name]=actual
    if not r.specifier.contains(check,prereleases=True):errors.append(f'{r}: installed {actual}')
print(json.dumps(dict(dependencies=checked,status='FAIL' if errors else 'PASS',errors=errors),indent=2))
if errors:raise SystemExit('Dependency check failed. Run scripts/setup.sh or install the pinned requirements in an isolated environment.')
