"""Numbers-only box-alignment check (safe to send by ntfy: no images, aggregate values only).

For every chosen box: the fraction of its pixels on knee tissue (intensity above 10% of the
slice's 99th percentile) and its mean intensity, at the flipped rows we use (lesion_utils.box_rows)
and at the raw label rows. Lesions sit on tissue, so the right orientation should show clearly
more tissue inside the boxes.

    python scripts/check_boxes_numeric.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lesion_utils import box_rows  # noqa: E402


def main() -> None:
    from mirovia_bench.data import load_slice, load_slice_list

    boxes = pd.read_csv("data/lesion_boxes.csv")
    out = []
    for track in ("multicoil", "singlecoil"):
        for ref in load_slice_list(f"data/lesion_slices_{track}.json"):
            img = load_slice(ref).target
            p99 = np.percentile(img, 99)
            tissue = img > 0.10 * p99
            H = img.shape[0]
            for _, r in boxes[(boxes.fname == ref.fname) & (boxes.slice == ref.slice_idx)].iterrows():
                c0, c1 = int(r.x), min(H, int(r.x + r.width))
                f0, f1 = box_rows(r.y, r.height, H)
                w0, w1 = int(r.y), min(H, int(r.y + r.height))
                if f1 <= f0 or w1 <= w0 or c1 <= c0:
                    continue
                out.append(dict(track=track, label=r.label,
                                tissue_flipped=tissue[f0:f1, c0:c1].mean(), tissue_raw=tissue[w0:w1, c0:c1].mean(),
                                mean_flipped=img[f0:f1, c0:c1].mean() / p99, mean_raw=img[w0:w1, c0:c1].mean() / p99))
    d = pd.DataFrame(out)
    print("box alignment check (numbers only)")
    for track, g in d.groupby("track"):
        better = (g.tissue_flipped > g.tissue_raw).mean()
        print(f"[{track}] boxes {len(g)}: tissue fraction median flipped {g.tissue_flipped.median():.2f} "
              f"vs raw {g.tissue_raw.median():.2f}; mean intensity flipped {g.mean_flipped.median():.2f} "
              f"vs raw {g.mean_raw.median():.2f}; flipped has more tissue in {better:.0%} of boxes")
    print("expected if the flip is right: flipped tissue fraction near 1, clearly above raw")


if __name__ == "__main__":
    main()
