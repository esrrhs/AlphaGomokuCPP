#!/bin/bash
# PerfectGomokuCPP - CPU launch script for the local Mac.
# Auto-resumes from ckpt_gomoku when meta.txt exists; nohup + pid file.
set -u
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export DYLD_LIBRARY_PATH="$HOME/Library/Python/3.7/lib/python/site-packages/torch/lib:${DYLD_LIBRARY_PATH:-}"
export PATH="/usr/bin:/bin:/usr/sbin:/sbin:$HOME/Library/Python/3.7/bin"
mkdir -p ckpt_gomoku/logs

if [ -f ckpt_gomoku/train.pid ] && kill -0 "$(cat ckpt_gomoku/train.pid)" 2>/dev/null; then
    echo "[skip] training already running: pid=$(cat ckpt_gomoku/train.pid)"
    exit 0
fi

RESUME_FLAG=""
[ -f ckpt_gomoku/meta.txt ] && RESUME_FLAG="--resume ckpt_gomoku"

LOG="ckpt_gomoku/logs/train_$(date +%Y%m%d_%H%M%S).log"
nohup nice -n 10 ./build/perfectgomoku_train \
    --backend cpu --torch-threads 2 \
    --updates 200 --games 16 --sims 64 --mb 128 --steps 0 \
    --out ckpt_gomoku $RESUME_FLAG \
    --eval-every 10 --eval-games 10 --eval-sims 32 \
    --snapshot-every 20 "$@" > "$LOG" 2>&1 &
echo $! > ckpt_gomoku/train.pid
echo "[started] pid=$(cat ckpt_gomoku/train.pid) log=$LOG"
