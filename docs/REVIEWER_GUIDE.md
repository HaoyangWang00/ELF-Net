# Reviewer guide — Overall Performance

## Goal and expected result

Run the supplied frozen single-frame ELF-Net network on every frame of the
prepared DSEC evaluation split. The full workflow produces twelve metrics,
matching Table I's ELF-Net row to two decimals: Full 16.68 / 6.66 / 0.71 / 1.59,
Night 19.19 / 8.15 / 0.80 / 1.77, Day 13.95 / 5.04 / 0.61 / 1.39 (1PE, 2PE, MAE,
RMSE). It also produces six qualitative figures from the new predictions.

## Run the workflow

1. Follow the [README download steps](../README.md#run-the-evaluation) to check
   out the versioned GitHub code, extract the prepared Figshare dataset next to
   the checkout, and put the released checkpoint in `code/checkpoints/`.
2. From the code directory, run `bash scripts/setup.sh --python python3.12`.
   Use an NVIDIA driver, a CUDA toolkit, and a C++17 compiler.
3. Run `.venv/bin/python tools/run_artifact.py --device cuda:0`. For a quick
   check on the six example frames, add `--mode smoke`.
4. Open the printed output directory's `REPORT.md`, `comparison.json`, and
   `examples/`. A successful full run records 4,540 fresh inference rows and
   twelve passing comparisons.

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
