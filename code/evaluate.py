"""Evaluate the released single-frame ELF-Net student with strict checkpoint loading.

Uses the repository's DSEC conventions: RGB event images, disparity / 256,
GT index = event index * 2, identity intrinsics, FP32, final prediction.
"""

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO = Path(__file__).resolve().parent
BUNDLE = REPO.parent
sys.path.insert(0, str(REPO))



def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class DSECEvaluation(Dataset):
    def __init__(self, root, entries, mode, sparse_folder="disparity/raw", target_format="disparity"):
        self.root, self.entries, self.mode = root, entries, mode
        self.sparse_folder, self.target_format = sparse_folder, target_format
        self.mean = np.array([178.4737] * 3 if mode == "event" else
                             [94.2826, 119.4478, 102.4289], dtype=np.float32)
        self.std = np.array([91.8425] * 3 if mode == "event" else
                            [43.1135, 62.4756, 54.9715], dtype=np.float32)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        cv2.setNumThreads(0)
        entry = self.entries[index]
        seq, fid = entry.split("/")[0], Path(entry).stem
        folder = self.root / seq
        image = cv2.imread(str(folder / ("events-image" if self.mode == "event"
                                          else "flow-img") / f"{fid}.png"))
        sparse = cv2.imread(str(folder / self.sparse_folder / f"{fid}.png"),
                            cv2.IMREAD_UNCHANGED)
        if self.target_format == "pseudo-npy":
            target = np.load(folder / "depth_npy" / f"{int(fid) * 2:06d}.npy").astype(np.float32)
        else:
            target = cv2.imread(str(folder / "disparity/event" /
                                    f"{int(fid) * 2:06d}.png"), cv2.IMREAD_UNCHANGED)
        if image is None or sparse is None or target is None:
            raise FileNotFoundError(f"Missing input or GT for {entry}")
        if sparse.dtype not in (np.uint8, np.uint16):
            raise ValueError(f"Unexpected sparse-map encoding: {entry}")
        if self.target_format == "disparity" and target.dtype != np.uint16:
            raise ValueError(f"Expected uint16 GT disparity: {entry}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
        image = (image - self.mean) / self.std
        sparse_scale = 256.0 if sparse.dtype == np.uint16 else 1.0
        sparse = sparse.astype(np.float32) / sparse_scale
        target = target.astype(np.float32) / (256.0 if self.target_format == "disparity" else 1.0)
        if image.shape[:2] != (480, 640) or sparse.shape != target.shape or \
                sparse.shape != image.shape[:2]:
            raise ValueError(f"Unexpected image shapes for {entry}")
        return (torch.from_numpy(image.transpose(2, 0, 1).copy()),
                torch.from_numpy(sparse[None]), torch.from_numpy(target[None]),
                seq, fid)


def summarize(rows):
    n = sum(r["valid_pixels"] for r in rows)
    return {
        "frames": len(rows), "valid_pixels": n,
        "image_average": {key: float(np.mean([r[key] for r in rows]))
                          for key in ("1PE", "2PE", "MAE", "RMSE")},
        "pixel_average": {
            "1PE": 100.0 * sum(r["bad1"] for r in rows) / n,
            "2PE": 100.0 * sum(r["bad2"] for r in rows) / n,
            "MAE": sum(r["absolute_error_sum"] for r in rows) / n,
            "RMSE": (sum(r["squared_error_sum"] for r in rows) / n) ** 0.5,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        default=BUNDLE / "dataset/dsec_eval")
    parser.add_argument("--split", type=Path)
    parser.add_argument("--checkpoint", type=Path,
                        default=REPO / "checkpoints/elf_net.pth")
    parser.add_argument("--output", type=Path, default=REPO / "results/runs/overall")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--input-mode", choices=["flow"], default="flow")
    parser.add_argument("--save-predictions", action="store_true",
                        help="Save raw FP32 disparity predictions as NPY files")
    parser.add_argument("--save-examples", action="store_true", help="Save only the six predefined qualitative example predictions")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--strided", action="store_true",
                        help="Spread a limited smoke run over the whole test set")
    args = parser.parse_args()
    examples = {(s.split("/")[0], Path(s).stem) for s in (BUNDLE / "dataset/splits/demo.txt").read_text().splitlines() if s.strip()} if args.save_examples else set()
    args.sparse_folder = "disparity/raw"
    args.target_format = "disparity"
    args.split = args.split or args.data_root / "splits-seq/test.txt"
    entries = [s.strip().lstrip("\ufeff") for s in args.split.read_text().splitlines()
               if s.strip() and not s.lstrip().startswith("#")]
    if len(entries) != len(set(entries)):
        raise ValueError("Duplicate evaluation samples")
    total_entries = len(entries)
    if not entries:
        parser.error("The evaluation split is empty")
    if args.batch_size < 1 or args.limit < 0 or args.workers < 0:
        parser.error("Invalid batch size, limit, or worker count")
    if args.limit:
        entries = ([entries[i] for i in np.linspace(0, len(entries) - 1,
                                                    min(args.limit, len(entries)), dtype=int)]
                   if args.strided else entries[:args.limit])
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run with GPU access")
    torch.cuda.set_device(args.device)
    torch.set_num_threads(4)
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed_all(1)
    torch.backends.cudnn.benchmark = True
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    source = REPO / "models/BPNet.py"
    from models.BPNet import Net
    net = Net()
    net.load_state_dict(checkpoint["net"], strict=True)
    net.to(args.device).eval()
    loader = DataLoader(DSECEvaluation(args.data_root, entries, args.input_mode,
                                      args.sparse_folder, args.target_format),
                        batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True, drop_last=False)
    if (args.output / "metrics.json").exists() or (args.output / "per_frame.csv").exists():
        raise FileExistsError(f"Use a fresh output directory: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_saved_metric": checkpoint.get("best_metric_ema"),
        "architecture_commit": "459c22c",
        "architecture": "released_single_frame", "architecture_sha256": sha256(source),
        "model_utils_sha256": sha256(REPO / "models/utils.py"),
        "parameters": sum(p.numel() for p in net.parameters()),
        "strict_loading": True, "input_mode": args.input_mode,
        "sparse_folder": args.sparse_folder, "target_format": args.target_format,
        "split": str(args.split), "split_sha256": sha256(args.split),
        "split_frames": total_entries, "requested_frames": len(entries),
        "torch": torch.__version__, "device": args.device,
        "gpu": torch.cuda.get_device_name(), "precision": "float32",
        "batch_size": args.batch_size,
        "protocol": "Per-image metrics, then arithmetic mean; GT > 0",
        "version": "ELF-Net Overall Performance artifact, single frame",
        "target_units": "disparity pixels" if args.target_format == "disparity" else "native pseudo-depth units",
        "grouping": {"Night": ["zurich_city_10_a", "zurich_city_10_b"],
                     "Day": ["zurich_city_11_a", "zurich_city_11_b", "zurich_city_11_c"]},
        "grouping_basis": "Checked the corresponding local RGB frames: sequence 10 is night/dusk, sequence 11 is daylight",
        "intrinsics": "identity, matching the existing DSEC evaluation code",
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print("MODEL", json.dumps(metadata), flush=True)
    fields = ["sequence", "frame", "valid_pixels", "1PE", "2PE", "MAE", "RMSE",
              "bad1", "bad2", "absolute_error_sum", "squared_error_sum"]
    rows = []
    start = time.monotonic()
    with (args.output / "per_frame.csv").open("w", newline="") as f, torch.inference_mode():
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for image, sparse, target, sequences, frame_ids in loader:
            image, sparse = image.to(args.device), sparse.to(args.device)
            K = torch.eye(3, device=args.device).expand(image.shape[0], -1, -1).contiguous()
            pred = net(image, sparse, K)[-1].cpu()
            for i, (seq, fid) in enumerate(zip(sequences, frame_ids)):
                if args.save_predictions or (seq, fid) in examples:
                    cache_dir = args.output / "predictions" / seq
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    np.save(cache_dir / f"{fid}.npy", pred[i].squeeze(0).numpy())
                mask = torch.isfinite(target[i]) & (target[i] > 0)
                error = (pred[i][mask] - target[i][mask]).abs().double()
                if error.numel() == 0 or not torch.isfinite(error).all():
                    raise ValueError(f"Empty GT or nonfinite prediction: {seq}/{fid}")
                absolute_sum, squared_sum = error.sum().item(), error.square().sum().item()
                n, bad1, bad2 = error.numel(), (error > 1).sum().item(), (error > 2).sum().item()
                row = dict(zip(fields, [seq, fid, n, 100 * bad1 / n, 100 * bad2 / n,
                                       absolute_sum / n, (squared_sum / n) ** 0.5,
                                       bad1, bad2, absolute_sum, squared_sum]))
                rows.append(row)
                writer.writerow(row)
            if len(rows) % 100 < args.batch_size or len(rows) == len(entries):
                f.flush()
                elapsed = time.monotonic() - start
                rate = len(rows) / elapsed
                print(f"PROGRESS {len(rows)}/{len(entries)} {rate:.2f} fps "
                      f"ETA {(len(entries)-len(rows))/rate:.0f}s", flush=True)
    groups = defaultdict(list)
    for row in rows:
        groups["Full"].append(row)
        groups[row["sequence"]].append(row)
        for name, sequences in metadata["grouping"].items():
            if row["sequence"] in sequences:
                groups[name].append(row)
    result = {"metadata": metadata, "elapsed_seconds": time.monotonic() - start,
              "completed_frames": len(rows), "complete": len(rows) == total_entries,
              "metrics": {key: summarize(value) for key, value in groups.items()}}
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2))
    print("RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
