"""Choose fastMRI knee validation slices that carry fastMRI+ lesion boxes (Paper 2).

Downloads the fastMRI+ knee labels (MIT licence, microsoft/fastmri-plus), keeps focal
findings, and picks volumes present and readable in BOTH single-coil and multi-coil
validation folders, excluding Paper 1's volumes. Volumes are split by a fixed seed into a
calibration set (for ABID's threshold) and a test set; nothing is tuned on the test set.

Writes (data/ is git-ignored; fastMRI data never leaves the DGX):
  data/lesion_slices_{singlecoil,multicoil}.json   slice lists in mirovia_bench format
  data/lesion_boxes.csv                            boxes for the chosen slices, with split
Prints only counts.

fastMRI+ boxes are in 320x320 image coordinates of the DICOM-converted images, which were
flipped up/down: row y in the label is row (320 - y - height) in fastMRI's reconstruction.
Use lesion_utils.box_rows() rather than the raw y.

    python scripts/prepare_lesion_slices.py --root /raid/abid-dataset/fastmri
"""
from __future__ import annotations

import argparse
import io
import json
import random
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd

LABELS_URL = "https://raw.githubusercontent.com/microsoft/fastmri-plus/main/Annotations/knee.csv"
FOCAL = {
    "Meniscus Tear", "Cartilage - Partial Thickness loss/defect", "Cartilage - Full Thickness loss/defect",
    "Bone- Subchondral edema", "Bone - Lesion", "Bone-Fracture/Contusion/dislocation",
    "Periarticular cysts", "Displaced Meniscal Tissue",
}


def readable(path: Path) -> bool:
    import h5py
    try:
        with h5py.File(path, "r") as hf:
            hf["kspace"].shape
        return True
    except Exception:  # noqa: BLE001
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/raid/abid-dataset/fastmri")
    ap.add_argument("--exclude", nargs="*", default=["../mirovia-bench/data/slices_singlecoil.json",
                                                     "../mirovia-bench/data/slices_multicoil.json"])
    ap.add_argument("--volumes", type=int, default=20)
    ap.add_argument("--calibration", type=int, default=5)
    ap.add_argument("--slices-per-volume", type=int, default=2)
    ap.add_argument("--min-box", type=int, default=6, help="drop boxes smaller than this (pixels) in width or height")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    with urllib.request.urlopen(LABELS_URL, timeout=60) as r:
        lab = pd.read_csv(io.BytesIO(r.read()))
    lab = lab[(lab.study_level == "No") & lab.label.isin(FOCAL)
              & (lab.width >= args.min_box) & (lab.height >= args.min_box)].copy()

    sc_dir, mc_dir = Path(args.root) / "singlecoil_val", Path(args.root) / "multicoil_val"
    excluded = set()
    for f in args.exclude:
        p = Path(f)
        if p.exists():
            excluded |= {d["fname"] for d in json.loads(p.read_text())}
    cands = sorted({f"{f}.h5" for f in lab.file} - excluded)
    cands = [n for n in cands if (sc_dir / n).exists() and (mc_dir / n).exists()]
    rng = random.Random(args.seed)
    rng.shuffle(cands)

    chosen, rows = [], []
    for name in cands:
        if len(chosen) == args.volumes:
            break
        if not (readable(sc_dir / name) and readable(mc_dir / name)):
            continue
        boxes = lab[lab.file == name[:-3]]
        per_slice = boxes.groupby("slice").size().sort_values(ascending=False)
        slices = sorted(per_slice.index[: args.slices_per_volume].tolist())
        split = "calibration" if len(chosen) < args.calibration else "test"
        chosen.append((name, slices, split))
        b = boxes[boxes.slice.isin(slices)].assign(fname=name, split=split)
        rows.append(b)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for track, d in (("singlecoil", sc_dir), ("multicoil", mc_dir)):
        refs = [{"track": track, "path": str(d / n), "fname": n, "slice_idx": int(s)}
                for n, ss, _ in chosen for s in ss]
        (out / f"lesion_slices_{track}.json").write_text(json.dumps(refs, indent=1))
    boxes = pd.concat(rows, ignore_index=True)
    boxes.to_csv(out / "lesion_boxes.csv", index=False)

    n_cal = sum(1 for c in chosen if c[2] == "calibration")
    print(f"volumes: {len(chosen)} (calibration {n_cal}, test {len(chosen) - n_cal}); "
          f"slices per track: {sum(len(c[1]) for c in chosen)}; boxes: {len(boxes)}")
    print("boxes per label:")
    for k, v in Counter(boxes.label).most_common():
        print(f"  {v:4d}  {k}")
    print(f"median box: {boxes.width.median():.0f} x {boxes.height.median():.0f} px")


if __name__ == "__main__":
    main()
