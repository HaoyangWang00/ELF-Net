# ELF-Net — Artifact Evaluation

This artifact reproduces the ELF-Net Overall Performance results in Table I. It includes the 89,873,730-parameter ELF-Net student, its frozen checkpoint, C++/CUDA propagation operators, and an evaluator for 4,540 prepared DSEC frames.

## Method overview

![Two-stage training of ELF-Net with Pseudo-LiDAR pretraining and structure-guided metric depth learning](ELF-Net-method-overview.png)

1. **Pseudo-LiDAR pretraining.** Depth Anything V2 generates dense pseudo-depth from synchronized RGB images. A LiDAR scan mask samples the pseudo-depth into sparse Pseudo-LiDAR. The student learns to reconstruct the dense target from these samples and synchronized events.
2. **Structure-guided metric depth learning.** The pretrained student combines flow-augmented events with real sparse LiDAR. Local foundation-model geometry guides surface structure, and LiDAR supervision anchors metric scale.

For DSEC evaluation, the frozen student predicts dense disparity from the prepared motion-aware event representation and sparse LiDAR disparity.

## Results notebook and video

- [Results notebook](ELF-Net-results.ipynb) shows the Full, Night and Day evaluation scores, the 12 reference checks, and six prediction examples from the recorded A6000 run.
- [Evaluation walkthrough (MP4, 2 min 19 s)](ELF-Net-evaluation-walkthrough.mp4) introduces the fusion method and shows how to prepare the files, run the evaluation, and read the output. The inference segment replays the recorded run at increased speed.

<video controls preload="metadata" width="760" src="./ELF-Net-evaluation-walkthrough.mp4" aria-label="ELF-Net evaluation walkthrough"></video>

## Expected result

| Group | Frames | 1PE (%) | 2PE (%) | MAE (px) | RMSE (px) |
|---|---:|---:|---:|---:|---:|
| Full | 4,540 | 16.68 | 6.66 | 0.71 | 1.59 |
| Night | 2,361 | 19.19 | 8.15 | 0.80 | 1.77 |
| Day | 2,179 | 13.95 | 5.04 | 0.61 | 1.39 |

See the [evaluation protocol](docs/EVALUATION.md) for metric definitions and dataset grouping.

## Reviewer workflow

### Prepare the files

Download [`elf-net-dsec-eval.tar` from Figshare](https://doi.org/10.6084/m9.figshare.35183224). Put it in one folder with `elf-net-source.zip`, `elf_net.pth`, `prepare_artifact.py` and `release.json`. Use Python 3.12 and choose a new destination directory.

```bash
python3.12 prepare_artifact.py --artifacts-dir . --manifest release.json \
  --destination ./elf-net-review
cd elf-net-review/code
```

The preparation script checks the size and SHA-256 of the source archive, checkpoint, and dataset archive. It unpacks `code/` and `dataset/` and installs the checkpoint under `code/checkpoints/`. With the complete folder bundle, begin the installation step in `code/`.

### Install the environment

Use Linux, Python 3.12, an NVIDIA GPU with CUDA support, a CUDA toolkit with `nvcc`, and a C++17 compiler. The setup script creates a virtual environment in `.venv/`.

```bash
bash scripts/setup.sh --python python3.12
```

Set `CUDA_HOME` to your CUDA toolkit path if needed, such as `/usr/local/cuda-12.4`. Setup installs PyTorch 2.3.1 and torchvision 0.18.1 for CUDA 12.1, NumPy 1.26.4, OpenCV 4.10.0.84, and the rest of `requirements.txt`. Use `conda create -n elf-net-ae python=3.12 pip` to obtain Python 3.12, or use `environment.yml` to manage the dependencies with Conda.

### Run the evaluation

```bash
.venv/bin/python tools/run_artifact.py --device cuda:0
```

This command verifies the dataset and checkpoint, builds the CUDA extension, checks strict model loading, and runs fresh inference on all 4,540 frames. It compares all 12 Full/Night/Day metrics with the reference results and generates six prediction figures.

The command prints a new output directory and ends with `PASS: full workflow, 4540 freshly inferred frames`. The output directory contains the following files.

- `REPORT.md` shows the result table rounded to two decimals.
- `table1.csv` and `table1.json` record results at full precision.
- `comparison.json` records metric differences, tolerances and rounding checks.
- `examples/` contains six prediction figures and their per-image metrics.
- `inference/per_frame.csv` contains one row per evaluation frame.
- `workflow.json` and the numbered logs record run metadata and stage results.

The complete reviewer command took about 7 minutes 52 seconds on one RTX A6000 with PyTorch 2.3.1+cu121 and CUDA Toolkit 12.4. Use `--device cuda:4` to choose another GPU or `--output /path/to/new-run` to choose an output directory. Paths containing spaces and `&` are supported.

### Run individual checks

```bash
# Run the six-frame smoke test
.venv/bin/python tools/run_artifact.py --mode smoke --device cuda:0

# Reuse a compatible CUDA extension from a previous build
.venv/bin/python tools/run_artifact.py --device cuda:0 --skip-build

# Verify dataset checksums on CPU
python3.12 ../dataset/verify.py --hash

# Recompute the archived reference table on CPU
python3.12 tools/report.py
```

Use `evaluate.py`, `tools/report.py`, and the scripts under `scripts/` to run individual stages. For a host with compatible packages already installed, setup supports `--system-site-packages --skip-install` to reuse them.

## Included files

- `models/` contains the student implementation used by the checkpoint.
- `ops/` contains C++/CUDA propagation source and the build script.
- `checkpoints/manifest.json` describes `elf_net.pth` and records its SHA-256.
- `evaluate.py` runs inference and computes image-averaged disparity metrics.
- `tools/report.py` aggregates per-frame scores into the Full/Night/Day table.
- `results/reference/` contains archived per-frame measurements and Table I reference values.

## Attribution

The student and CUDA propagation implementation derive from BP-Net and retain the MIT license. See the [upstream implementation](https://github.com/kakaxi314/BP-Net) and the bundled [LICENSE](LICENSE).

The prepared inputs and references follow DSEC's CC BY-SA 4.0 terms. See the [dataset documentation](../dataset/README.md).
