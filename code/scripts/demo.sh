#!/usr/bin/env bash
set -euo pipefail
code_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$code_root"
python evaluate.py --split ../dataset/splits/demo.txt --output results/runs/demo --save-predictions "$@"
python tools/report.py --csv results/runs/demo/per_frame.csv
