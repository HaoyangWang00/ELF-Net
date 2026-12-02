# ELF-Net

ELF-Net estimates dense disparity from motion-aware event representations and sparse LiDAR measurements. This repository provides the frozen student implementation, C++/CUDA operators, and evaluation scripts for the Overall Performance results on 4,540 prepared DSEC frames.

## Artifact files

The [GitHub release](https://github.com/HaoyangWang00/ELF-Net/releases) provides `elf-net-source.zip`, the frozen checkpoint `elf_net.pth`, the preparation script `prepare_artifact.py`, and the checksum manifest `release.json`. The evaluation uses `elf-net-dsec-eval.tar`, described in the [dataset guide](dataset/README.md).

Place the five files in one directory. On Linux with Python 3.12, an NVIDIA CUDA GPU, CUDA Toolkit with `nvcc`, and a C++17 compiler, run:

```bash
python3.12 prepare_artifact.py --artifacts-dir . --manifest release.json --destination ./elf-net-review
cd elf-net-review/code
bash scripts/setup.sh --python python3.12
.venv/bin/python tools/run_artifact.py --device cuda:0
```

The workflow verifies the archive and checkpoint, runs inference on all 4,540 frames, compares 12 Full/Night/Day metrics with Table I, and saves six prediction examples. Open `REPORT.md` in the printed output directory. The full split has a reference MAE of **0.71 px** and RMSE of **1.59 px**.

See the [evaluation README](code/README.md) for environment details and individual checks. The student and CUDA propagation implementation retain the BP-Net [MIT license](code/LICENSE). See the [dataset guide](dataset/README.md) for DSEC attribution and CC BY-SA 4.0 terms.
