<h1 align="center">ELF-Net</h1>

<p align="center"><strong>Dense disparity from events and sparse LiDAR</strong></p>

<p align="center">
  <a href="#method-overview">⚙️ Method</a> ·
  <a href="#evaluation-results">📊 Results</a> ·
  <a href="#evaluation-walkthrough">🎬 Video</a> ·
  <a href="#run-the-evaluation">▶️ Run the evaluation</a>
</p>

<p align="center">
  <a href="https://github.com/HaoyangWang00/ELF-Net/releases/download/v1.0.0/elf_net.pth">📦 <strong>Weights</strong> (344 MiB)</a> ·
  <a href="https://doi.org/10.6084/m9.figshare.35183224.v1">🗂️ <strong>DSEC data</strong> (3.20 GiB)</a>
</p>

> [!TIP]
> **[Open the results notebook](ELF-Net-results.ipynb)**
>
> See all **12 reference comparisons** and **six frame-by-frame examples** with the event input, sparse LiDAR, prediction, and DSEC reference.
>
> You can also [watch the evaluation walkthrough](#evaluation-walkthrough).

## Method overview

![Two-stage training of ELF-Net with Pseudo-LiDAR pretraining and structure-guided metric depth learning](ELF-Net-method-overview.png)

1. **Pseudo-LiDAR pretraining.** Depth Anything V2 generates dense pseudo-depth from synchronized RGB images. A scan mask samples these predictions into sparse Pseudo-LiDAR. The student learns to reconstruct the dense target from these samples and synchronized events.
2. **Structure-guided metric depth learning.** The pretrained student combines flow-augmented events with real sparse LiDAR. Local foundation-model geometry guides surface structure, and LiDAR supervision anchors the metric scale.

During DSEC evaluation, the frozen student uses event-guided propagation and multi-scale fusion to predict dense disparity from a prepared event representation and sparse LiDAR disparity.

## Evaluation results

The artifact reproduces the **Overall Performance** results from Table I on **4,540 prepared DSEC frames**. The evaluator scores valid reference pixels in each image and averages the per-image metrics within each subset.

| Subset | Frames | 1PE (%) ↓ | 2PE (%) ↓ | MAE (px) ↓ | RMSE (px) ↓ |
|:---|---:|---:|---:|---:|---:|
| **Full** | **4,540** | **16.68** | **6.66** | **0.71** | **1.59** |
| Night | 2,361 | 19.19 | 8.15 | 0.80 | 1.77 |
| Day | 2,179 | 13.95 | 5.04 | 0.61 | 1.39 |

All **12 reference checks** passed. See the [results notebook](ELF-Net-results.ipynb) for the comparisons and the [evaluation protocol](docs/EVALUATION.md) for metric definitions and the split.

### Night and day predictions

![Night and day DSEC examples showing event representations, sparse LiDAR, ELF-Net predictions, and reference disparities](docs/ELF-Net-qualitative-preview.jpg)

These frames and their scores come from the recorded RTX A6000 run.

### Evaluation walkthrough

Follow the commands from the input files to the result table and prediction examples. The **2 min 19 s** walkthrough uses English subtitles and accelerates the recorded inference output.

https://github.com/user-attachments/assets/284021e7-e061-4257-b426-501311f7881b

[Download the walkthrough MP4](ELF-Net-evaluation-walkthrough.mp4)

<video controls preload="metadata" width="760" src="./ELF-Net-evaluation-walkthrough.mp4" aria-label="ELF-Net evaluation walkthrough with English subtitles"></video>

## Run the evaluation

Use Linux with Python 3.12, an NVIDIA CUDA GPU and driver, a CUDA Toolkit with `nvcc`, and a C++17 compiler.

### 1. Get the code, dataset, and weights

```bash
mkdir elf-net-review
cd elf-net-review
git clone --depth 1 --branch v1.0.0 https://github.com/HaoyangWang00/ELF-Net.git code
curl -fL https://ndownloader.figshare.com/files/72125407 -o elf-net-dsec-eval.tar
tar -xf elf-net-dsec-eval.tar
curl -fL https://github.com/HaoyangWang00/ELF-Net/releases/download/v1.0.0/elf_net.pth -o code/checkpoints/elf_net.pth
cd code
```

The extracted `dataset/` directory sits next to `code/`. The workflow checks the dataset files and the [checkpoint SHA-256](checkpoints/manifest.json) before running inference.

### 2. Install and evaluate

```bash
bash scripts/setup.sh --python python3.12
.venv/bin/python tools/run_artifact.py --device cuda:0
```

Setup creates `.venv/` with PyTorch 2.3.1, torchvision 0.18.1, and the pinned dependencies in [`requirements.txt`](requirements.txt). Set `CUDA_HOME` to your CUDA Toolkit directory if needed. The full workflow builds the CUDA extension, runs all 4,540 frames, and compares the 12 scores with the reference. A complete run took **7 min 52 s** on one RTX A6000 with CUDA Toolkit 12.4.

For a quick check on the six example frames, run `.venv/bin/python tools/run_artifact.py --device cuda:0 --mode smoke`.

### 3. Open the results

The full workflow prints `PASS: full workflow, 4540 freshly inferred frames` and the path to its output directory.

| Output | Contents |
|:---|:---|
| `REPORT.md` | Rounded Full, Night, and Day scores |
| `table1.csv` and `table1.json` | Full-precision results |
| `comparison.json` | Reference checks, differences, and tolerances |
| `inference/per_frame.csv` | One metric row per evaluated frame |
| `examples/` | Six predictions with per-frame scores |
| `workflow.json` and numbered logs | Checkpoint metadata, runtime, and stage status |

## Attribution

The prepared DSEC inputs and references retain the **CC BY-SA 4.0** license. DSEC was created by Mathias Gehrig, Willem Aarents, Daniel Gehrig, and Davide Scaramuzza. [DSEC dataset and license](https://dsec.ifi.uzh.ch/#license)

The student and CUDA propagation implementation derive from BP-Net and retain the bundled MIT license. [BP-Net](https://github.com/kakaxi314/BP-Net) · [MIT license](LICENSE)
