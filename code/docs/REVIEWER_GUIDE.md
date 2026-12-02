# Reviewer guide — Overall Performance

## Goal and expected result

Run the supplied frozen single-frame ELF-Net network on every frame of the
prepared DSEC evaluation split. The full workflow produces twelve metrics,
matching Table I's ELF-Net row to two decimals: Full 16.68 / 6.66 / 0.71 / 1.59,
Night 19.19 / 8.15 / 0.80 / 1.77, Day 13.95 / 5.04 / 0.61 / 1.39 (1PE, 2PE, MAE,
RMSE). It also produces six qualitative figures from the new predictions.

## Run the workflow

1. Put the source zip, checkpoint and dataset tar beside `prepare_artifact.py`
   and `release.json`. Run `python3.12 prepare_artifact.py --artifacts-dir .
   --manifest release.json --destination ./elf-net-review`.
2. Enter `elf-net-review/code`. Run `bash scripts/setup.sh --python python3.12`.
   A CUDA toolkit/compiler and NVIDIA driver must already be installed.
3. Run `.venv/bin/python tools/run_artifact.py --device cuda:0`.
4. Open the printed output directory's `REPORT.md`, `comparison.json`, and
   `examples/`. A successful full run ends in `PASS` and records 4,540 fresh
   inference rows plus twelve passing comparisons in `workflow.json`.

The provided complete folder bundle can start at step 2. A short smoke test
uses `--mode smoke`; its six-frame scores are not the paper's complete result.
The full workflow never uses archived scores to replace predictions and has
no option to skip inference. The expected scores are used only for the final
comparison. It refuses existing output directories and leaves numbered stage
logs on failure. See `README.md` for environment alternatives and output files.

## Metric protocol and scope

Use the arithmetic mean of per-image metrics on reference-valid pixels.
Disparity MAE/RMSE are in pixels; 1PE/2PE are percentages. The complete-set
comparison uses an absolute tolerance of 0.0005 and requires matching rounded
paper values. The source, weights, data hashes, split and runtime environment
are recorded. Dense reference disparity is used only for scoring after forward
prediction; no optimization or model update occurs.

This artifact covers the standalone ELF-Net row and qualitative examples of
that network. It does not rerun comparison methods, training, raw-event feature
generation, self-collected scene metrics, MOS, or runtime benchmarks. The exact
original preprocessing settings and full checkpoint training lineage are not
established; prepared inputs are provided for a reproducible evaluation boundary.
