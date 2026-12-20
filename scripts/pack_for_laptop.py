"""Pack what the ABID analysis needs into one archive, so it can run on a laptop (no h5 files).

Contents of results/paper2_pack.tar:
  refs.npz          per track and slice: reference image, volume max, k-space width
  masks.npz         per track, slice and R: the sampled phase-encode columns (same seed as the run)
  lesion_boxes.csv, lesion_slices_{multicoil,singlecoil}.json
  worker*.csv       the run's measurements (energy, time, metrics)
  recon/*.npy       every saved reconstruction of the paper2 run
The archive holds fastMRI-derived images: copy it only to your own computer (scp), never to a
cloud drive, ntfy or GitHub.

    python scripts/pack_for_laptop.py      # writes results/paper2_pack.tar
"""
from __future__ import annotations

import glob
import json
import tarfile
from pathlib import Path

import numpy as np


def main() -> None:
    from mirovia_bench.data import load_slice, load_slice_list
    from mirovia_bench.masks import column_mask

    out = Path("results/paper2_pack")
    out.mkdir(parents=True, exist_ok=True)
    refs, masks = {}, {}
    for track in ("multicoil", "singlecoil"):
        for ref in load_slice_list(f"data/lesion_slices_{track}.json"):
            sd = load_slice(ref)
            key = f"{track}|{ref.fname}|{ref.slice_idx}"
            width = int(sd.kspace.shape[-1])
            refs[key + "|target"] = sd.target.astype(np.float32)
            refs[key + "|meta"] = np.array([sd.maxval, width], np.float64)
            for accel, cf in ((4, 0.08), (8, 0.04)):
                m, _ = column_mask(width, accel, cf, ref.fname)
                masks[f"{key}|R{accel}"] = np.asarray(m).reshape(-1) > 0
    np.savez_compressed(out / "refs.npz", **refs)
    np.savez_compressed(out / "masks.npz", **masks)
    with tarfile.open("results/paper2_pack.tar", "w") as tar:
        tar.add(out / "refs.npz", "refs.npz")
        tar.add(out / "masks.npz", "masks.npz")
        tar.add("data/lesion_boxes.csv", "lesion_boxes.csv")
        for t in ("multicoil", "singlecoil"):
            tar.add(f"data/lesion_slices_{t}.json", f"lesion_slices_{t}.json")
        for f in glob.glob("results/paper2/worker*.csv"):
            tar.add(f, Path(f).name)
        for f in glob.glob("results/paper2/recon/*.npy"):
            tar.add(f, "recon/" + Path(f).name)
    n = len(glob.glob("results/paper2/recon/*.npy"))
    size = Path("results/paper2_pack.tar").stat().st_size / 2**20
    print(f"wrote results/paper2_pack.tar ({size:.0f} MB): {len(refs) // 2} reference slices, {n} reconstructions")


if __name__ == "__main__":
    main()
