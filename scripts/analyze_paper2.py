"""Paper 2 analysis: lesion-box quality vs global quality, and ABID's escalation policy vs energy.

Reads results/paper2/worker*.csv and the saved reconstructions, the lesion slice lists and
boxes from data/. Writes results/paper2_lesion/*.csv and prints a compact text summary
(aggregate numbers only, safe for ntfy).

Box rows use lesion_utils.box_rows (up/down flip). PROVISIONAL until the box-alignment
figure (results/box_check.pdf) has been checked by eye.

ABID (per track and R):
  cheap      = DDS 50 steps FP16, sample 0;  K = 3 samples (seeds 0, 1, 2) are always paid for
  signal D   = mean pixelwise standard deviation of the K samples / volume max (no boxes used)
  escalate   = slices with D above a threshold set on the CALIBRATION volumes at quantile 1 - q;
               escalated slices use DDS 500 steps FP32 (extra energy)
  compared with fixed-step DDS, random escalation at the same rate, and an oracle that
  escalates the slices with the largest lesion error (upper bound), all on the TEST volumes.

    python scripts/analyze_paper2.py
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lesion_utils import box_slices  # noqa: E402

TRACKS = {"multicoil": ("mc", "varnet_mc"), "singlecoil": ("sc", "unet_sc")}
ESCALATE_TO = (500, "fp32")
QS = [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]


def recon_path(rdir: Path, track, method, accel, steps, prec, fname, sl):
    return rdir / f"{track}__{method}__R{accel}__N{steps}__{prec}__{fname}__{sl}.npy"


def psnr(mse, maxval):
    return 10 * np.log10(maxval ** 2 / max(mse, 1e-20))


def main() -> None:
    from mirovia_bench.data import load_slice, load_slice_list

    res = Path("results/paper2")
    rdir = res / "recon"
    out = Path("results/paper2_lesion")
    out.mkdir(parents=True, exist_ok=True)
    rows = pd.concat([pd.read_csv(f) for f in glob.glob(str(res / "worker*.csv"))], ignore_index=True)
    rows = rows[rows.status == "ok"]
    energy = (rows[rows.energy_source == "counter"]
              .groupby(["track", "method", "accel", "steps", "precision"]).energy_dynamic_j.median())
    boxes = pd.read_csv("data/lesion_boxes.csv")
    lines = ["PROVISIONAL (box alignment not yet checked by eye)"]

    for track, (tag, unrolled) in TRACKS.items():
        refs = load_slice_list(f"data/lesion_slices_{track}.json")
        configs = (rows[rows.track == track][["method", "accel", "steps", "precision"]]
                   .drop_duplicates().itertuples(index=False))
        configs = list(configs)
        per = []          # one row per slice x config: global and lesion metrics
        disagree = []     # one row per slice x R: ABID signal
        for ref in refs:
            sd = load_slice(ref)
            gt, mx = sd.target, sd.maxval
            b = boxes[(boxes.fname == ref.fname) & (boxes.slice == ref.slice_idx)]
            split = b.split.iloc[0] if len(b) else "test"
            masks = []
            for _, r in b.iterrows():
                rs, cs = box_slices(r.x, r.y, r.width, r.height, gt.shape[0])
                if (rs.stop - rs.start) > 0 and (cs.stop - cs.start) > 0:
                    masks.append((rs, cs))
            if not masks:
                continue
            union = np.zeros(gt.shape, bool)
            for rs, cs in masks:
                union[rs, cs] = True
            for c in configs:
                f = recon_path(rdir, track, c.method, c.accel, c.steps, c.precision, ref.fname, ref.slice_idx)
                if not f.exists():
                    continue
                x = np.load(f)
                err = (x - gt) ** 2
                per.append(dict(track=track, fname=ref.fname, slice=ref.slice_idx, split=split,
                                method=c.method, accel=c.accel, steps=c.steps, precision=c.precision,
                                psnr_global=psnr(err.mean(), mx), psnr_lesion=psnr(err[union].mean(), mx),
                                nmse_lesion=err[union].sum() / max((gt[union] ** 2).sum(), 1e-20)))
            for accel in sorted({c.accel for c in configs}):
                samples = [recon_path(rdir, track, m, accel, 50, "fp16", ref.fname, ref.slice_idx)
                           for m in (f"dds_{tag}", f"dds_{tag}_s1", f"dds_{tag}_s2")]
                if all(p.exists() for p in samples):
                    st = np.stack([np.load(p) for p in samples])
                    disagree.append(dict(fname=ref.fname, slice=ref.slice_idx, accel=accel, split=split,
                                         D=float(st.std(0).mean() / mx),
                                         D_lesion=float(st.std(0)[union].mean() / mx)))
        per = pd.DataFrame(per)
        dis = pd.DataFrame(disagree)
        per.to_csv(out / f"per_slice_{tag}.csv", index=False)
        dis.to_csv(out / f"disagreement_{tag}.csv", index=False)
        if per.empty:
            lines.append(f"[{track}] no reconstructions found")
            continue

        # ---- study: lesion vs global quality per configuration (all slices)
        s = (per.groupby(["method", "accel", "steps", "precision"])
             [["psnr_global", "psnr_lesion", "nmse_lesion"]].mean().reset_index())
        s["J"] = [energy.get((track, m, a, n, p), np.nan) for m, a, n, p in
                  zip(s.method, s.accel, s.steps, s.precision)]
        s["gap"] = s.psnr_global - s.psnr_lesion
        s.to_csv(out / f"study_{tag}.csv", index=False)
        lines.append(f"\n[{track}] slices {per[['fname','slice']].drop_duplicates().shape[0]}  "
                     f"(mean over slices; lesion = inside fastMRI+ boxes)")
        lines.append("method,R,steps,prec,psnr_global,psnr_lesion,gap,J")
        for r in s.sort_values(["accel", "method", "steps"]).itertuples():
            lines.append(f"{r.method},{r.accel},{r.steps},{r.precision},{r.psnr_global:.2f},"
                         f"{r.psnr_lesion:.2f},{r.gap:.2f},{r.J:.1f}")

        # ---- ABID on test volumes
        if dis.empty:
            lines.append(f"[{track}] ABID: no K-sample reconstructions")
            continue
        for accel in sorted(dis.accel.unique()):
            d = dis[dis.accel == accel]
            key = ["fname", "slice"]
            cheap = per[(per.method == f"dds_{tag}") & (per.accel == accel) & (per.steps == 50)
                        & (per.precision == "fp16")][key + ["psnr_lesion", "psnr_global"]]
            esc = per[(per.method == f"dds_{tag}") & (per.accel == accel) & (per.steps == ESCALATE_TO[0])
                      & (per.precision == ESCALATE_TO[1])][key + ["psnr_lesion", "psnr_global"]]
            m = d.merge(cheap, on=key).merge(esc, on=key, suffixes=("_cheap", "_esc"))
            e_cheap = energy.get((track, f"dds_{tag}", accel, 50, "fp16"), np.nan)
            e_esc = energy.get((track, f"dds_{tag}", accel, *ESCALATE_TO), np.nan)
            cal, test = m[m.split == "calibration"], m[m.split == "test"]
            if test.empty or cal.empty:
                lines.append(f"[{track} R={accel}] ABID: calibration or test split empty")
                continue
            rho = test.D.corr(test.psnr_lesion_cheap, method="spearman")
            gain = test.psnr_lesion_esc - test.psnr_lesion_cheap
            rho_gain = test.D.corr(gain, method="spearman")
            lines.append(f"\n[{track} R={accel}] ABID on {len(test)} test slices "
                         f"(threshold from {len(cal)} calibration slices)")
            lines.append(f"Spearman(D, lesion PSNR of cheap) = {rho:+.2f}; Spearman(D, gain from escalation) = {rho_gain:+.2f}")
            lines.append("policy,q,escalated,psnr_lesion,psnr_global,J_per_slice")
            pol = []
            for q in QS:
                t = np.inf if q == 0 else (-np.inf if q == 1 else cal.D.quantile(1 - q))
                up = test.D > t
                pl = np.where(up, test.psnr_lesion_esc, test.psnr_lesion_cheap).mean()
                pg = np.where(up, test.psnr_global_esc, test.psnr_global_cheap).mean()
                J = 3 * e_cheap + up.mean() * e_esc
                rate = up.mean()
                rl = (1 - rate) * test.psnr_lesion_cheap.mean() + rate * test.psnr_lesion_esc.mean()
                order = gain.sort_values(ascending=False).index
                k = int(round(rate * len(test)))
                ol = (test.psnr_lesion_cheap.sum() + gain.loc[order[:k]].sum()) / len(test)
                pol.append(dict(track=track, accel=accel, q=q, escalated=rate, abid_lesion=pl, abid_global=pg,
                                random_lesion=rl, oracle_lesion=ol, J=J))
                lines.append(f"ABID,{q},{rate:.2f},{pl:.2f},{pg:.2f},{J:.0f}")
                lines.append(f"random,{q},{rate:.2f},{rl:.2f},,{J:.0f}")
                lines.append(f"oracle,{q},{rate:.2f},{ol:.2f},,{J:.0f}")
            for n in (50, 100, 200, 500):
                f_ = per[(per.method == f"dds_{tag}") & (per.accel == accel) & (per.steps == n)
                         & (per.precision == "fp32")].merge(test[key], on=key)
                if len(f_):
                    lines.append(f"fixed{n},,,{f_.psnr_lesion.mean():.2f},{f_.psnr_global.mean():.2f},"
                                 f"{energy.get((track, f'dds_{tag}', accel, n, 'fp32'), np.nan):.0f}")
            pd.DataFrame(pol).to_csv(out / f"abid_{tag}_R{accel}.csv", index=False)

    text = "\n".join(lines)
    (out / "summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
