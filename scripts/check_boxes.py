"""Visual check that fastMRI+ boxes land on the anatomy (run once, before any lesion metric).

Draws each chosen slice's fully sampled reference with its boxes twice: solid red = flipped
rows (what lesion_utils.box_rows uses), dashed cyan = raw label rows. The red boxes should sit
on the menisci/cartilage/bone the label names. The PDF contains fastMRI images: it stays on
the DGX or goes to the laptop by scp only, never ntfy or GitHub.

    python scripts/check_boxes.py --slices data/lesion_slices_multicoil.json --n 8
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lesion_utils import box_rows  # noqa: E402


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    from mirovia_bench.data import load_slice, load_slice_list

    ap = argparse.ArgumentParser()
    ap.add_argument("--slices", default="data/lesion_slices_multicoil.json")
    ap.add_argument("--boxes", default="data/lesion_boxes.csv")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default="results/box_check.pdf")
    args = ap.parse_args()

    refs = load_slice_list(args.slices)[: args.n]
    boxes = pd.read_csv(args.boxes)
    cols = 4
    rows = int(np.ceil(len(refs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows))
    for ax, ref in zip(np.ravel(axes), refs):
        sd = load_slice(ref)
        img = sd.target
        ax.imshow(img, cmap="gray", vmin=0, vmax=np.percentile(img, 99.5))
        b = boxes[(boxes.fname == ref.fname) & (boxes.slice == ref.slice_idx)]
        for _, r in b.iterrows():
            r0, _ = box_rows(r.y, r.height, img.shape[0])
            ax.add_patch(mpatches.Rectangle((r.x, r0), r.width, r.height, fill=False, ec="red", lw=1.2))
            ax.add_patch(mpatches.Rectangle((r.x, r.y), r.width, r.height, fill=False, ec="cyan", lw=0.8, ls="--"))
        ax.set_title(f"{ref.fname[:-3]} s{ref.slice_idx}\n" + "; ".join(sorted(set(b.label)))[:60], fontsize=6)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in np.ravel(axes)[len(refs):]:
        ax.axis("off")
    fig.suptitle("red = flipped rows (used), cyan dashed = raw label rows", fontsize=8)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"wrote {args.out} ({len(refs)} slices)")


if __name__ == "__main__":
    main()
