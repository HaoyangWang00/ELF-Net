# ELF-Net

ELF-Net combines events and sparse LiDAR to estimate dense geometry. This artifact reproduces the Overall Performance results in Table I on **4,540 prepared DSEC frames** using the released frozen checkpoint.

[Download weights](https://github.com/HaoyangWang00/ELF-Net/releases/download/v1.0.0/elf_net.pth) · [Download dataset](https://doi.org/10.6084/m9.figshare.35183224.v1) · [Open the results notebook](ELF-Net-results.ipynb) · [Watch the evaluation](#evaluation-walkthrough)

## Method overview

![Two-stage training of ELF-Net with Pseudo-LiDAR pretraining and structure-guided metric depth learning](ELF-Net-method-overview.png)

1. **Pseudo-LiDAR pretraining.** Depth Anything V2 generates dense pseudo-depth from synchronized RGB images. A LiDAR scan mask samples those predictions into sparse Pseudo-LiDAR. The student learns to reconstruct the dense target from these sparse samples and synchronized events.
2. **Structure-guided metric depth learning.** The pretrained student combines flow-augmented events with real sparse LiDAR. Local foundation-model geometry guides surface structure, and LiDAR supervision anchors the metric scale.

The DSEC evaluator runs the frozen student on a prepared motion-aware event representation and sparse LiDAR disparity. Event-guided propagation and multi-scale fusion produce a dense disparity map for each frame.

## Results

| Subset | Frames | 1PE (%) ↓ | 2PE (%) ↓ | MAE (px) ↓ | RMSE (px) ↓ |
|---|---:|---:|---:|---:|---:|
| **Full** | **4,540** | **16.68** | **6.66** | **0.71** | **1.59** |
| Night | 2,361 | 19.19 | 8.15 | 0.80 | 1.77 |
| Day | 2,179 | 13.95 | 5.04 | 0.61 | 1.39 |

The evaluator scores valid reference pixels in each image and averages the per-image scores within each subset. The [results notebook](ELF-Net-results.ipynb) includes all 12 reference comparisons and six examples showing the event input, sparse LiDAR, prediction, and reference disparity. See the [evaluation protocol](docs/EVALUATION.md) for metric definitions and the split.

### Evaluation walkthrough

The 2 min 19 s walkthrough follows the evaluation from the input files to the result table and prediction examples. It replays terminal output from the recorded RTX A6000 run at increased speed.

https://github.com/user-attachments/assets/68029c70-8448-440e-bf95-2da87c543346

[Download the walkthrough MP4](ELF-Net-evaluation-walkthrough.mp4)

<video controls preload="metadata" width="760" src="./ELF-Net-evaluation-walkthrough.mp4" aria-label="ELF-Net evaluation walkthrough"></video>

## Run the evaluation

Use Linux with Python 3.12, an NVIDIA CUDA GPU and driver, a CUDA Toolkit with `nvcc`, and a C++17 compiler. The checkpoint is **344 MiB** and the evaluation archive is **3.20 GiB**.

### Get the code, dataset, and weights

The commands below check out the `v1.0.0` release, extract the [prepared DSEC dataset](https://doi.org/10.6084/m9.figshare.35183224.v1), and save the [frozen checkpoint](https://github.com/HaoyangWang00/ELF-Net/releases/tag/v1.0.0) in `code/checkpoints/`.

```bash
mkdir elf-net-review
cd elf-net-review
git clone --depth 1 --branch v1.0.0 https://github.com/HaoyangWang00/ELF-Net.git code
curl -fL https://ndownloader.figshare.com/files/72125407 -o elf-net-dsec-eval.tar
tar -xf elf-net-dsec-eval.tar
curl -fL https://github.com/HaoyangWang00/ELF-Net/releases/download/v1.0.0/elf_net.pth \
  -o code/checkpoints/elf_net.pth
cd code
```

The extracted `dataset/` directory sits next to `code/`. The workflow checks the dataset files against their SHA-256 manifest and checks the checkpoint against [`checkpoints/manifest.json`](checkpoints/manifest.json).

### Install and evaluate

```bash
bash scripts/setup.sh --python python3.12
.venv/bin/python tools/run_artifact.py --device cuda:0
```

Setup creates `.venv/` with PyTorch 2.3.1, torchvision 0.18.1, and the pinned dependencies in [`requirements.txt`](requirements.txt). Set `CUDA_HOME` to the CUDA Toolkit directory if needed. The reviewer command verifies the inputs, builds the CUDA extension, runs inference on all 4,540 frames, and compares the 12 reported scores against the reference. A complete run took about **7 min 52 s** on one RTX A6000 with PyTorch 2.3.1+cu121 and CUDA Toolkit 12.4.

For a shorter check on the six example frames, run:

```bash
.venv/bin/python tools/run_artifact.py --device cuda:0 --mode smoke
```

### Find the outputs

The full workflow prints `PASS: full workflow, 4540 freshly inferred frames` and the path to its output directory.

| File or directory | Contents |
|---|---|
| `REPORT.md` | Full, Night, and Day scores at a glance |
| `table1.csv` and `table1.json` | Scores at full precision |
| `comparison.json` | All 12 differences, tolerances, and rounding checks |
| `inference/per_frame.csv` | One metric row per evaluated frame |
| `examples/` | Six prediction figures with frame-level scores |
| `workflow.json` and numbered logs | Checkpoint metadata, runtime, and stage status |

## Attribution

The prepared inputs are derived from **DSEC: A Stereo Event Camera Dataset for Driving Scenarios** by Mathias Gehrig, Willem Aarents, Daniel Gehrig, and Davide Scaramuzza. The prepared data retain the DSEC CC BY-SA 4.0 license. [DSEC dataset and license](https://dsec.ifi.uzh.ch/#license)

The student and CUDA propagation implementation derive from BP-Net and retain the bundled MIT license. [BP-Net](https://github.com/kakaxi314/BP-Net) · [MIT license](LICENSE)
