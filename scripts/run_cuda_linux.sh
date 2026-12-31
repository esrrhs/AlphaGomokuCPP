#!/bin/bash
# GPU recipe (Linux): 64x6 GroupNorm + GlobalPool Fully-Conv PPO + MCTS Expert
# Iteration (ExIt) for scaling to beat both Greedy and external Rapfi.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs

export LD_LIBRARY_PATH=$(python3 -c "import os,torch;print(os.path.join(os.path.dirname(torch.__file__),'lib'))"):${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

OUT_DIR=${OUT_DIR:-ckpt_ppo}
RESUME_FLAG=""
if [ -f "$OUT_DIR/meta.txt" ]; then
    RESUME_FLAG="--resume $OUT_DIR"
fi

EXT_EVAL_FLAG=""
if [ -f .external/rapfi_dist/pbrain-rapfi ]; then
    EXT_EVAL_FLAG="--external-eval-every 250 --external-eval-games 30 --external-eval-turn-ms 300 --external-eval-sims 400 --d4-eval --external-engine-dir .external/rapfi_dist"
fi

mkdir -p "$OUT_DIR"
echo "[$(date -Is)] launching perfectgomoku_train (cuda)"
nohup ./build/perfectgomoku_train \
    --backend cuda --threads 16 --torch-threads 1 \
    --updates 1000000 \
    --channels 64 --blocks 6 --value-hidden 128 \
    --games 512 --epochs 2 --mb 2048 --lr 3e-4 \
    --clip 0.2 --ent 0.01 --gamma 1.0 --lambda 0.95 --target-kl 0.03 \
    --oracle-reward --oracle-coef 0.02 \
    --mcts-games 48 --mcts-sims 128 --mcts-distill-mb 512 --mcts-distill-coef 1.0 \
    --pool-size 16 --archive-size 16 --pool-every 20 \
    --historical-prob 0.20 --rule-opponent-prob 0.15 --search-opp-prob 0.0 --random-open-plies 4 \
    --out "$OUT_DIR" $RESUME_FLAG \
    --eval-every 50 --eval-games 100 \
    $EXT_EVAL_FLAG \
    --snapshot-every 50 --seed 1 "$@" >> logs/train.log 2>&1 &
echo $! > "$OUT_DIR/train.pid"
echo "pid=$(cat "$OUT_DIR/train.pid")"
