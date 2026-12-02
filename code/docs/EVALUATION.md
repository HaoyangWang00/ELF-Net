# Evaluation protocol

## Input and output

- Resolution: 640 × 480; inference precision: FP32; model in `.eval()` under `torch.inference_mode()`.
- Input representation: prepared `flow-img/<frame>.png`, decoded BGR-to-RGB.
- Mean: `[94.2826,119.4478,102.4289]`; std: `[43.1135,62.4756,54.9715]`.
- Sparse input: `disparity/raw/<frame>.png`, uint16 divided by 256.
- Evaluation reference: `disparity/event/<2*frame>.png`, uint16 divided by 256.
- Output: final-scale prediction in **disparity pixels**, not metres. It is not clipped, aligned to the reference, or median-rescaled.
- Identity intrinsics match the archived evaluator used for this checkpoint.
- Reference pixels must be finite and positive. References are used only after forward inference for scoring; there is no optimizer, adaptation, or fitting in evaluation.

For each image, let `e = abs(prediction - reference)` on its valid reference pixels. Compute `1PE = 100*mean(e>1)`, `2PE = 100*mean(e>2)`, `MAE = mean(e)`, and `RMSE = sqrt(mean(e^2))`. Average those **per-image** metrics arithmetically within each group. The optional `pixel_average` fields in the JSON are a different diagnostic and are not Table I metrics. RMSE is the average of image RMSEs, not the square root of the mean of all pixels across the dataset.

## Split

4,540 frames across five sequences: `zurich_city_10_a` (1,158), `10_b` (1,203), `11_a` (233), `11_b` (967), and `11_c` (979). Night is the two `10_*` sequences; Day is the three `11_*` sequences. This is an author-defined subset of DSEC's ground-truth training sequences, not a submission to the official hidden test benchmark. Current recorded training/evaluation sequence lists are disjoint; that fact alone does not establish every stage of the archived checkpoint's training lineage.

## Historical correction

The earlier evaluator called `.squeeze()` on an entire prediction batch. A final batch of size one became an H×W tensor, and its rows were counted as separate images. For `zurich_city_11_a/000232`, this produced 401 effective samples rather than one, raising the overall weight count from 4,540 to 4,940. The corrected evaluator selects one batch element explicitly, masks its pixels, and adds exactly one row to `per_frame.csv`. It uses `drop_last=False` and accepts unequal final batch sizes.

The corrected full-precision reference is in `results/reference/table1.json`; original archived predictions were used to verify the correction. Tables and website round to two decimals. Comparison tolerance is absolute 0.0005 in each reported metric; the data, checkpoint and normalization must match. Small CUDA/PyTorch differences are possible across platforms. A tolerance failure should be inspected, not silently rounded away or normalized against the reference.

## Artifact scope

This release verifies the ELF-Net row only, with no optimization backend. It does not claim fresh reproductions of comparison methods, self-collected scene metrics, scan-pattern studies, or runtime benchmarks. The provided source checksum, checkpoint checksum, complete split, file-level dataset hashes and reference scores support auditing this scope.

## Validation recorded for this package

The package was rebuilt and evaluated on all 4,540 bundled frames on 2026-12-02.
The resulting Full metrics are 16.6753888144 / 6.6585999349 / 0.7086361501 /
1.5860612070 (1PE, 2PE, MAE, RMSE). All Full/Night/Day metrics agree with the
archived reference within absolute 0.0005. The run took about 377 seconds on
one RTX A6000 under the observed host load; this is evaluation wall time,
not a network latency measurement.

A separate batch-1 run of the six smoke frames verifies one score row per
image, including the former singleton edge case. MAE/RMSE differences from
the full batch-4 run are below 0.0005; threshold metrics differ by at most
five classified pixels per image. Such small threshold crossings can arise
from CUDA/compiler/cuDNN numerical differences. The complete split comparison,
not equality of every image's threshold metric, is the acceptance check.
See `results/validation/validation.json` and `full_comparison.log`.
