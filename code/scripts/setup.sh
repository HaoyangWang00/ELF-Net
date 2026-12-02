#!/usr/bin/env bash
set -euo pipefail
code_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin=python3
venv_path="$code_root/.venv"
reuse_packages=false
skip_install=false
while (($#)); do
  case "$1" in
    --python) python_bin="$2"; shift 2;;
    --venv) venv_path="$2"; shift 2;;
    --system-site-packages) reuse_packages=true; shift;;
    --skip-install) skip_install=true; shift;;
    -h|--help) echo 'Usage: bash scripts/setup.sh [--python python3.12] [--venv PATH] [--system-site-packages --skip-install]'; exit 0;;
    *) echo "Unknown option: $1" >&2; exit 2;;
  esac
done
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3,12), "Use Python 3.12 (e.g. --python /path/to/python3.12)"'
if [[ -e "$venv_path" ]]; then echo "Environment already exists: $venv_path. Use its Python or choose a new --venv path." >&2; exit 2; fi
if "$reuse_packages"; then "$python_bin" -m venv --system-site-packages "$venv_path"; else "$python_bin" -m venv "$venv_path"; fi
venv_python="$venv_path/bin/python"
if ! "$skip_install"; then
  "$venv_python" -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
  "$venv_python" -m pip install -r "$code_root/requirements.txt"
fi
"$venv_python" -c 'import torch, torchvision, cv2, timm, einops, numpy; print("Environment dependencies imported.")'
printf '\nEnvironment prepared. From the code directory run:\n  "%s" tools/run_artifact.py --device cuda:0\n' "$venv_python"
