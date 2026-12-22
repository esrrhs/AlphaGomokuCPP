#!/bin/bash
# Local CPU recipe: 64x4 CNN PPO, aligned with the sibling PerfectPaoCPP CPU
# recipe (2 rollout threads + single-core learn, OMP=1, fixed lr with KL early
# stop). Output: ckpt_ppo64/
set -u
cd "$(dirname "$0")/.."

export DYLD_LIBRARY_PATH=$(python3 -c "import os,torch;print(os.path.join(os.path.dirname(torch.__file__),'lib'))"):${DYLD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

OUT_DIR=ckpt_ppo64
mkdir -p "$OUT_DIR/logs"
LOG="$OUT_DIR/logs/train_$(date +%Y%m%d_%H%M%S).log"
echo "$LOG" > "$OUT_DIR/current_train_log.txt"

if [ -f "$OUT_DIR/train.pid" ] && kill -0 "$(cat "$OUT_DIR/train.pid")" 2>/dev/null; then
    echo "[skip] training already running: pid=$(cat "$OUT_DIR/train.pid")"
    exit 0
fi

RESUME_FLAG=""
if [ -f "$OUT_DIR/meta.txt" ]; then
    RESUME_FLAG="--resume $OUT_DIR"
fi

EXT_EVAL_FLAG=""
if [ -f .external/rapfi_dist/pbrain-rapfi ]; then
    EXT_EVAL_FLAG="--external-eval-every 250 --external-eval-games 30 --external-eval-turn-ms 300 --external-engine-dir .external/rapfi_dist"
fi

nice -n 10 ./build/alphagomoku_train \
    --backend cpu --threads 2 --torch-threads 1 \
    --updates 1000000 \
    --channels 64 --blocks 4 --value-hidden 128 \
    --games 32 --epochs 1 --mb 2048 --lr 1.1e-4 \
    --clip 0.2 --ent 0.03 --gamma 1.0 --lambda 0.95 --target-kl 0.03 \
    --oracle-reward --oracle-coef 0.2 \
    --pool-size 16 --archive-size 16 --pool-every 20 \
    --historical-prob 0.20 --rule-opponent-prob 0.15 --search-opp-prob 0.0 \
    --out "$OUT_DIR" $RESUME_FLAG \
    --eval-every 50 --eval-games 100 \
    $EXT_EVAL_FLAG \
    --snapshot-every 50 --seed 1 "$@" >> "$LOG" 2>&1 &
TPID=$!
echo "$TPID" > "$OUT_DIR/train.pid"
echo "started pid=$TPID log=$LOG"

nice -n 10 ./scripts/auto_plot.sh "$OUT_DIR" >> "$OUT_DIR/logs/auto_plot.log" 2>&1 &
wait "$TPID"
STATUS=$?
exit "$STATUS"
