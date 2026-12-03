#!/bin/bash
# Regenerate the deployed models' nine-test predictions (runs_nine settings, --methods none, 4 threads).
# Usage: scripts/deployed_preds.sh [window ...]   (default 2018..2026); at most 4 jobs at once.
cd "$(dirname "$0")/.."
W=${*:-2018 2019 2020 2021 2022 2023 2024 2025 2026}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
for w in $W; do for news in none k8; do for model in logreg mlp; do
  extra=()
  [ "$news" = k8 ] && extra+=(--news k8)
  [ "$model" = mlp ] && extra+=(--mlp-seeds 5)
  while [ "$(jobs -rp | wc -l)" -ge 4 ]; do sleep 2; done
  echo "start w$w $news $model ${extra[*]}"
  nice -n 10 .venv/bin/python -m splitstudy.run_study --window "$w" --horizons 63d --target return \
    --loss l1 --split-set v2 --models "$model" "${extra[@]}" --methods none --threads 4 \
    --out results/deployed/rerun --tag "_nine_return_${news}_${model}" \
    --save-preds results/deployed/preds > "results/deployed/rerun/log_w${w}_${news}_${model}.txt" 2>&1 &
done; done; done
wait
echo done
