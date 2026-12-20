#!/usr/bin/env bash
# Paper 2, step 1: choose lesion slices and draw the box-alignment check.
#   bash scripts/step1_select.sh <ntfy-topic>
set -uo pipefail
TOPIC=${1:?usage: step1_select.sh <ntfy-topic>}
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source "${MIROVIA_ENV:-/raid/abid-dataset/envs/mirovia}/bin/activate"
mkdir -p results
{ python scripts/prepare_lesion_slices.py --root /raid/abid-dataset/fastmri
  python scripts/check_boxes.py --slices data/lesion_slices_multicoil.json --n 8
} > results/step1.txt 2>&1
cat results/step1.txt
curl -s -H "Title: MIROVIA paper 2 step 1" --data-binary @results/step1.txt "ntfy.sh/$TOPIC" >/dev/null || true
