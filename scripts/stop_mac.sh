#!/bin/bash
# Stop training on macOS.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
if [ -f ckpt_gomoku/train.pid ]; then
    kill "$(cat ckpt_gomoku/train.pid)" 2>/dev/null || true
    rm -f ckpt_gomoku/train.pid
fi
pkill -f "build/perfectgomoku_train" || true
echo "stopped"
