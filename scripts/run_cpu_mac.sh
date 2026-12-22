#!/bin/bash
# AlphaGomokuCPP - CPU launch script for the local Mac.
# Auto-resumes from ckpt_gomoku when meta.txt exists; nohup + pid file.
set -u
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TORCH_LIB=$(python3 -c "import os,torch; print(os.path.join(os.path.dirname(torch.__file__),'lib'))" 2>/dev/null || true)
if [ -z "$TORCH_LIB" ]; then
    TORCH_LIB="$HOME/Library/Python/3.7/lib/python/site-packages/torch/lib"
fi
export DYLD_LIBRARY_PATH="$TORCH_LIB:${DYLD_LIBRARY_PATH:-}"
export PATH="/usr/bin:/bin:/usr/sbin:/sbin:$HOME/Library/Python/3.7/bin"
mkdir -p ckpt_gomoku/logs

if [ -f ckpt_gomoku/train.pid ] && kill -0 "$(cat ckpt_gomoku/train.pid)" 2>/dev/null; then
    echo "[skip] training already running: pid=$(cat ckpt_gomoku/train.pid)"
    exit 0
fi

RESUME_FLAG=""
[ -f ckpt_gomoku/meta.txt ] && RESUME_FLAG="--resume ckpt_gomoku"

# CPU-friendly recipe: 32x2 residual net, 12 games, 32 simulations per move.
LOG="ckpt_gomoku/logs/train_$(date +%Y%m%d_%H%M%S).log"
nohup nice -n 10 ./build/alphagomoku_train \
    --backend cpu --torch-threads 2 \
    --updates 300 --games 12 --sims 32 --mb 128 --steps 0 \
    --channels 32 --blocks 2 --value-hidden 64 \
    --out ckpt_gomoku $RESUME_FLAG \
    --eval-every 10 --eval-games 10 --eval-sims 16 \
    --eval-opponents random,blocker,greedy \
    --pool-size 16 --archive-size 16 --pool-every 20 --historical-prob 0.20 \
    --snapshot-every 20 "$@" > "$LOG" 2>&1 &
echo $! > ckpt_gomoku/train.pid
echo "[started] pid=$(cat ckpt_gomoku/train.pid) log=$LOG"
