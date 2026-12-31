#!/bin/bash
# Local CPU recipe: 32x3 GroupNorm + GlobalPool Fully-Conv PPO + MCTS Expert
# Iteration (ExIt). Uses exact PBRS oracle shaping, D4 symmetry augmentation,
# radius-2 candidate masking, and Actor+Critic MCTS for external Rapfi eval.
# Output: ckpt_ppo32/
set -u
cd "$(dirname "$0")/.."

export DYLD_LIBRARY_PATH=$(python3 -c "import os,torch;print(os.path.join(os.path.dirname(torch.__file__),'lib'))"):${DYLD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

OUT_DIR=${OUT_DIR:-ckpt_ppo32}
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
    EXT_EVAL_FLAG="--external-eval-every 500 --external-eval-games 30 --external-eval-turn-ms 1000 --external-eval-sims 200 --external-engine-dir .external/rapfi_dist"
fi

nice -n 10 ./build/perfectgomoku_train \
    --backend cpu --threads 2 --torch-threads 2 \
    --updates 1000000 \
    --channels 32 --blocks 3 --value-hidden 64 \
    --games 256 --epochs 2 --mb 1024 --lr 3e-4 \
    --clip 0.2 --ent 0.01 --gamma 1.0 --lambda 0.95 --target-kl 0.03 \
    --oracle-reward --oracle-coef 0.02 \
    --mcts-games 16 --mcts-sims 48 --mcts-distill-mb 256 --mcts-distill-coef 1.0 \
    --pool-size 16 --archive-size 16 --pool-every 20 \
    --historical-prob 0.20 --rule-opponent-prob 0.20 --search-opp-prob 0.0 --random-open-plies 4 \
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
