"""ABID v2: the four fixes and the safety-flag view, on the packed results (numpy + pandas only).

    python scripts/abid_v2.py <unpacked paper2_pack folder> [--out abid_v2]

Policies, per track and R (all on the same slices, energy from the run's measurements):
  cheap   K quick samples (DDS 50 steps FP16, K = 2 or 3); the reconstruction is sample 0 or the
          mean of the K samples ("avg")
  signal  D_img: mean pixelwise std of the K samples / volume max
          D_k:   std of the samples' 2-D spectra on the UNMEASURED phase-encode columns, relative
                 to their mean spectral energy (approximation: magnitude images, mask mapped to the
                 320-column crop)
  escalate the slices whose signal is above a threshold to DDS T steps FP32 (T = 100, 200, 500);
          thresholds come from 5-fold cross-validation over volumes (fit on 4 folds, apply to the 5th)
  energy  K x E(50, FP16) + (share escalated) x E(T, FP32)
Compared at matched energy with fixed-step DDS (FP32 50/100/200/500 and FP16 50), with every
non-adaptive option (fixed steps or averaging K samples), and with random
and oracle escalation at the same share. Safety flag: AUROC of each signal for the worst quarter of
slices by lesion PSNR of the cheap reconstruction.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lesion_utils import box_slices  # noqa: E402

TRACKS = {"multicoil": "mc", "singlecoil": "sc"}
QS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7]
TARGETS = [100, 200, 500]
FOLDS = 5


def psnr(mse, mx):
    return float(10 * np.log10(mx ** 2 / max(mse, 1e-20)))


def auroc(score, positive):
    """Probability that a random positive scores above a random negative (ties count half)."""
    s, y = np.asarray(score, float), np.asarray(positive, bool)
    if y.all() or not y.any():
        return float("nan")
    r = pd.Series(s).rank().to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def kspace_disagreement(samples, mask_cols, width):
    """Std across samples of |FFT2| on unmeasured columns, over mean |FFT2| there (dimensionless)."""
    n = samples.shape[-1]
    spec = np.abs(np.fft.fftshift(np.fft.fft2(samples, norm="ortho"), axes=(-2, -1)))
    # column j of the cropped image's spectrum ~ original column width/2 + (j - n/2) * width / n
    orig = np.clip(np.round(width / 2 + (np.arange(n) - n / 2) * width / n).astype(int), 0, width - 1)
    unmeasured = ~mask_cols[orig]
    if not unmeasured.any():
        return float("nan")
    sub = spec[:, :, unmeasured]
    return float(sub.std(0).mean() / max(sub.mean(), 1e-20))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("--out", default="abid_v2")
    args = ap.parse_args()
    pk = Path(args.pack)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    refs = np.load(pk / "refs.npz")
    masks = np.load(pk / "masks.npz")
    boxes = pd.read_csv(pk / "lesion_boxes.csv")
    rows = pd.concat([pd.read_csv(f) for f in glob.glob(str(pk / "worker*.csv"))], ignore_index=True)
    rows = rows[(rows.status == "ok") & (rows.energy_source == "counter")]
    E = rows.groupby(["track", "method", "accel", "steps", "precision"]).energy_dynamic_j.median()
    rdir = pk / "recon"
    lines = []

    for track, tag in TRACKS.items():
        slices = json.loads((pk / f"lesion_slices_{track}.json").read_text())
        for accel in (4, 8):
            recs = []
            for s in slices:
                fname, sl = s["fname"], s["slice_idx"]
                key = f"{track}|{fname}|{sl}"
                gt = refs[key + "|target"]
                mx, width = refs[key + "|meta"]
                b = boxes[(boxes.fname == fname) & (boxes.slice == sl)]
                union = np.zeros(gt.shape, bool)
                for _, r in b.iterrows():
                    rs, cs = box_slices(r.x, r.y, r.width, r.height, gt.shape[0])
                    union[rs, cs] = True
                if not union.any():
                    continue

                def load(method, steps, prec):
                    f = rdir / f"{track}__{method}__R{accel}__N{steps}__{prec}__{fname}__{sl}.npy"
                    return np.load(f) if f.exists() else None

                smp = [load(m, 50, "fp16") for m in (f"dds_{tag}", f"dds_{tag}_s1", f"dds_{tag}_s2")]
                if any(x is None for x in smp):
                    continue
                smp = np.stack(smp)
                rec = dict(fname=fname, slice=sl)

                def lesion(x):
                    return psnr(((x - gt) ** 2)[union].mean(), mx)

                rec["cheap0"] = lesion(smp[0])
                rec["avg2"] = lesion(smp[:2].mean(0))
                rec["avg3"] = lesion(smp.mean(0))
                for n in (50, 100, 200, 500):
                    x = load(f"dds_{tag}", n, "fp32")
                    rec[f"fixed{n}"] = lesion(x) if x is not None else np.nan
                mcols = masks[f"{key}|R{accel}"]
                rec["Dimg3"] = float(smp.std(0).mean() / mx)
                rec["Dimg2"] = float(smp[:2].std(0).mean() / mx)
                rec["Dk3"] = kspace_disagreement(smp, mcols, int(width))
                rec["Dk2"] = kspace_disagreement(smp[:2], mcols, int(width))
                recs.append(rec)
            d = pd.DataFrame(recs)
            if d.empty:
                continue
            d.to_csv(out / f"slices_{tag}_R{accel}.csv", index=False)
            vols = sorted(d.fname.unique())
            fold = {v: i % FOLDS for i, v in enumerate(vols)}
            d["fold"] = d.fname.map(fold)

            e16 = E.get((track, f"dds_{tag}", accel, 50, "fp16"), np.nan)
            fixed = [(E.get((track, f"dds_{tag}", accel, n, "fp32"), np.nan), d[f"fixed{n}"].mean(), f"fixed{n}")
                     for n in (50, 100, 200, 500)] + [(e16, d.cheap0.mean(), "fp16_50")]
            fx = sorted([f for f in fixed if np.isfinite(f[0])])
            fj, fl = np.log([f[0] for f in fx]), np.array([f[1] for f in fx])
            best_fixed = np.maximum.accumulate(fl)          # best fixed setting at or below each energy

            def fixed_at(j):
                return float(np.interp(np.log(j), fj, best_fixed, left=np.nan, right=best_fixed[-1]))

            # every non-adaptive option: fixed steps plus averaging K quick samples
            na = sorted(fx + [(2 * e16, d.avg2.mean(), "avg2"), (3 * e16, d.avg3.mean(), "avg3")])
            nj, nl = np.log([f[0] for f in na]), np.maximum.accumulate([f[1] for f in na])

            def nonadaptive_at(j):
                return float(np.interp(np.log(j), nj, nl, left=np.nan, right=nl[-1]))

            lines.append(f"\n[{track} R={accel}] {len(d)} slices, {len(vols)} volumes, {FOLDS}-fold CV")
            lines.append("fixed: " + "; ".join(f"{n} {l:.2f} dB @ {j:.0f} J" for j, l, n in fx))
            pol = []
            for K in (2, 3):
                for recon in ("cheap0", f"avg{K}"):
                    for sig in (f"Dimg{K}", f"Dk{K}"):
                        for T in TARGETS:
                            eT = E.get((track, f"dds_{tag}", accel, T, "fp32"), np.nan)
                            for q in QS:
                                up = np.zeros(len(d), bool)
                                for k in range(FOLDS):
                                    tr, te = d.fold != k, d.fold == k
                                    if te.any() and tr.any():
                                        up[te.to_numpy()] = (d.loc[te, sig] > d.loc[tr, sig].quantile(1 - q)).to_numpy()
                                rate = up.mean()
                                les = np.where(up, d[f"fixed{T}"], d[recon]).mean()
                                rnd = (1 - rate) * d[recon].mean() + rate * d[f"fixed{T}"].mean()
                                gain = (d[f"fixed{T}"] - d[recon]).sort_values(ascending=False)
                                k_ = int(round(rate * len(d)))
                                orc = (d[recon].sum() + gain.iloc[:k_].sum()) / len(d)
                                J = K * e16 + rate * eT
                                pol.append(dict(K=K, recon=recon, signal=sig, target=T, q=q, escalated=rate,
                                                lesion=les, random=rnd, oracle=orc, J=J,
                                                vs_fixed=les - fixed_at(J), vs_nonadaptive=les - nonadaptive_at(J),
                                                vs_random=les - rnd))
            p = pd.DataFrame(pol)
            p.to_csv(out / f"policies_{tag}_R{accel}.csv", index=False)
            top = p.sort_values("vs_fixed", ascending=False).head(5)
            lines.append("best 5 policies by lesion PSNR minus best fixed DDS at the same energy:")
            lines.append("K,recon,signal,target,escalated,lesion,J,vs_fixed,vs_nonadaptive,vs_random")
            for r in top.itertuples():
                lines.append(f"{r.K},{r.recon},{r.signal},{r.target},{r.escalated:.2f},{r.lesion:.2f},{r.J:.0f},"
                             f"{r.vs_fixed:+.2f},{r.vs_nonadaptive:+.2f},{r.vs_random:+.2f}")
            lines.append(f"policies beating fixed DDS at equal energy: {(p.vs_fixed > 0.05).sum()} of {len(p)}; "
                         f"beating every non-adaptive option (fixed or averaging): {(p.vs_nonadaptive > 0.05).sum()}; "
                         f"beating random at equal rate: {(p.vs_random > 0.05).sum()} of {len(p)}")
            lines.append(f"averaging alone: K=2 {d.avg2.mean():.2f} dB @ {2 * e16:.0f} J, K=3 {d.avg3.mean():.2f} dB @ {3 * e16:.0f} J "
                         f"(sample 0: {d.cheap0.mean():.2f} dB @ {e16:.0f} J)")

            worst = d.cheap0 <= d.cheap0.quantile(0.25)
            flags = ", ".join(f"{s} {auroc(d[s], worst):.2f}" for s in ("Dimg2", "Dimg3", "Dk2", "Dk3"))
            rho = ", ".join(f"{s} {d[s].corr(d.cheap0, method='spearman'):+.2f}" for s in ("Dimg3", "Dk3"))
            lines.append(f"safety flag, AUROC for the worst quarter of slices: {flags}; Spearman with lesion PSNR: {rho}")

    text = "\n".join(lines)
    (out / "summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
