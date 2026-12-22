#!/bin/bash
# PerfectGomokuCPP - GPU launch script (Linux + NVIDIA/CUDA).
# Auto-resumes from ckpt_gomoku when meta.txt exists.
set -e
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
mkdir -p logs ckpt_gomoku

# LibTorch CUDA runtime libs (pip torch or extracted libtorch both work)
TORCH_LIB=$(python3 -c "import os,torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))" 2>/dev/null || true)
if [ -n "$TORCH_LIB" ]; then
    export LD_LIBRARY_PATH="$TORCH_LIB:${LD_LIBRARY_PATH:-}"
fi

RESUME_FLAG=""
if [ -f ckpt_gomoku/meta.txt ]; then
    echo "[$(date -Is)] resuming ckpt_gomoku: $(tr '\n' ' ' < ckpt_gomoku/meta.txt)"
    RESUME_FLAG="--resume ckpt_gomoku"
fi

echo "[$(date -Is)] launching perfectgomoku_train (cuda)"
nohup ./build/perfectgomoku_train \
    --backend cuda --torch-threads 1 \
    --updates 400 --games 128 --sims 128 --mb 512 --steps 0 \
    --out ckpt_gomoku $RESUME_FLAG \
    --eval-every 10 --eval-games 20 --eval-sims 64 \
    --eval-opponents random,blocker,greedy \
    --snapshot-every 20 "$@" >> logs/train.log 2>&1 &
echo $! > ckpt_gomoku/train.pid
echo "[started] pid=$(cat ckpt_gomoku/train.pid) log=logs/train.log"
