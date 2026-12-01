#!/usr/bin/env bash
# Usage (from anywhere):  bash scripts/kodak_relu_propolar.sh
#   KODAK_DIR  folder with kodim01.png ... kodim24.png   (default: data/kodak, see download_kodak.sh)
#   OUT_ROOT   output folder, one sub-folder per image     (default: results/kodak_relu_propolar)
#   IMAGES     subset of image ids, e.g. IMAGES="01 02"    (default: all 24)
#   PYTHON     python executable                           (default: python)
# Select the GPU with CUDA_VISIBLE_DEVICES as usual.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python}
KODAK_DIR=${KODAK_DIR:-data/kodak}
OUT_ROOT=${OUT_ROOT:-results/kodak_relu_propolar}
IMAGES=${IMAGES:-$(seq -w 1 24)}
EPOCHS=${EPOCHS:-5000}

for i in ${IMAGES}; do
  echo "=== kodim${i}"
  "${PYTHON}" fit_image.py \
    --image "${KODAK_DIR}/kodim${i}.png" \
    --out_dir "${OUT_ROOT}/kodim${i}" \
    --seed 42 \
    --epochs "${EPOCHS}" \
    --log_n_epochs 500 \
    --model relu_mlp \
    --num_layers 5 \
    --hidden_dim 300 \
    --optimizer propolar \
    --lr 1e-3 \
    --propolar_lr 2e-2 \
    --auto_init_rank_start \
    --rank_start 150 \
    --rank_warmup_steps 4000 \
    --ns_steps 5 \
    --momentum 0.95 \
    --oversample 4 \
    --scheduler rank_wsd \
    --T_max 5000 \
    --eta_min 1e-6
done

"${PYTHON}" summarize.py "${OUT_ROOT}" --csv "${OUT_ROOT}/summary.csv"
