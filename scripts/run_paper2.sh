#!/usr/bin/env bash
# Paper 2 end to end on the DGX, results to the phone:
#   1. choose lesion slices + box check (if not done)   2. wait for >= N free GPUs (uses all free ones)
#   3. run configs/paper2.yaml on exactly those GPUs     4. send the summary table by ntfy
#   5. lesion-box metrics + ABID evaluation (CPU)          6. send them by ntfy
#   bash scripts/run_paper2.sh <ntfy-topic> [min_free_gpus]        (inside tmux)
# Run the GPU guard next to it:  bash ../mirovia-bench/scripts/guard_gpus.sh <topic> run_paper2.log
set -uo pipefail
TOPIC=${1:?usage: run_paper2.sh <ntfy-topic> [min_free_gpus]}
MIN_FREE=${2:-1}
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source "${MIROVIA_ENV:-/raid/abid-dataset/envs/mirovia}/bin/activate"
BENCH=${BENCH:-/raid/abid-dataset/mirovia-bench}
export MIROVIA_WEIGHTS="$BENCH/weights" DDS_DIR="$BENCH/third_party/DDS"
log() { echo "$(date +%H:%M:%S) $*"; }
note() { curl -s -H "Title: $1" -d "$2" "ntfy.sh/$TOPIC" >/dev/null || true; }
send_file() { curl -s -H "Title: $1" --data-binary @"$2" "ntfy.sh/$TOPIC" >/dev/null || true; }

if [ ! -f data/lesion_slices_multicoil.json ]; then
  log "step 1: choosing lesion slices"; bash scripts/step1_select.sh "$TOPIC"
fi
[ -f data/lesion_slices_multicoil.json ] || { note "MIROVIA paper 2 STOPPED" "slice selection failed - see results/step1.txt"; exit 1; }

note "MIROVIA paper 2 queued" "Waiting for at least $MIN_FREE free GPUs."
free_gpus() { python - <<'PY'
import pynvml
pynvml.nvmlInit()
print(",".join(str(i) for i in range(pynvml.nvmlDeviceGetCount())
               if not pynvml.nvmlDeviceGetComputeRunningProcesses(pynvml.nvmlDeviceGetHandleByIndex(i))))
PY
}
while true; do
  F=$(free_gpus); n=$(echo "$F" | tr ',' '\n' | grep -c .)
  [ "$n" -ge "$MIN_FREE" ] && break
  log "waiting: free GPUs [$F] (need $MIN_FREE)"; sleep 300
done
log "starting the paper 2 run on GPUs $F"
python -m mirovia_bench.launch --config configs/paper2.yaml --gpus "$F" --ntfy "$TOPIC"
log "paper 2 run finished"

python -m mirovia_bench.analyze results/paper2 --out results/paper2_summary > results/analyze.txt 2>&1
python - <<'PY' > results/paper2_compact.csv
import pandas as pd
d = pd.read_csv("results/paper2_summary/summary.csv")
cols = {"track": "track", "method": "method", "accel": "R", "steps": "steps", "precision": "prec",
        "psnr_mean": "psnr", "ssim_mean": "ssim", "seconds_median": "sec", "energy_dynamic_j_median": "J"}
d = d[[c for c in cols if c in d.columns]].rename(columns=cols).round(3)
print(d.to_csv(index=False))
PY
python - <<'PY'
import pandas as pd
rows = pd.concat([pd.read_csv(f) for f in __import__("glob").glob("results/paper2/worker*.csv")])
print(f"rows ok {int((rows.status=='ok').sum())}, errors {int((rows.status=='error').sum())}, "
      f"shared-GPU runs {int((rows.other_procs.fillna(0)>0).sum())}")
PY
split -b 3400 -d results/paper2_compact.csv results/p2chunk_
for f in results/p2chunk_*; do send_file "MIROVIA paper 2 results ($(basename "$f"))" "$f"; done
log "lesion analysis"
if python scripts/analyze_paper2.py > results/paper2_lesion.txt 2> results/paper2_lesion.err; then
  split -b 3400 -d results/paper2_lesion.txt results/p2lesion_
  for f in results/p2lesion_*; do send_file "MIROVIA paper 2 lesion+ABID ($(basename "$f"))" "$f"; done
else
  tail -15 results/paper2_lesion.err > results/p2lesion_fail.txt
  send_file "MIROVIA paper 2 lesion analysis FAILED" results/p2lesion_fail.txt
fi
log "all done: results/paper2_summary/ and results/paper2_lesion/"
