#!/usr/bin/env bash
set -euo pipefail
code_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$code_root"
python ops/setup.py build_ext --inplace
