#!/bin/bash
# Stop training on Linux.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
pkill -f "build/perfectgomoku_train" || true
echo "stopped"
