#!/bin/bash
# Auto-redraw evaluation curves while training runs.
#
# Watches <out>/eval_vs_*.csv and redraws <out>/eval_curves.png whenever the
# CSV row count changes. Exits once the training process recorded in
# <out>/train.pid is gone (after one final render).
#
# Usage:
#   ./scripts/auto_plot.sh [ckpt_dir] [--once]
#   ./scripts/auto_plot.sh ckpt_gomoku            # daemon until training ends
#   ./scripts/auto_plot.sh ckpt_gomoku --once     # render once and exit
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR" || exit 1

OUT_DIR="${1:-ckpt_gomoku}"
ONCE=0
[ "${2:-}" = "--once" ] && ONCE=1
POLL="${PLOT_POLL:-10}"
PIDFILE="$OUT_DIR/auto_plot.pid"
TRAIN_PIDFILE="$OUT_DIR/train.pid"
mkdir -p "$OUT_DIR/logs"

log() { echo "[$(date '+%F %T')] $*" >> "$OUT_DIR/logs/auto_plot.log"; }

render_eval() {
    local csvs=() labels=()
    local name f
    for name in random blocker greedy rapfi; do
        f="$OUT_DIR/eval_vs_${name}.csv"
        if [ -s "$f" ]; then
            csvs+=("$f")
            labels+=("vs $name")
        fi
    done
    if [ "${#csvs[@]}" -eq 0 ]; then
        return
    fi
    if python3 "$ROOT_DIR/tools/plot_eval.py" --csv "${csvs[@]}" --labels "${labels[@]}" \
        --out "$OUT_DIR/eval_curves.png" >> "$OUT_DIR/logs/auto_plot.log" 2>&1; then
        log "rendered $OUT_DIR/eval_curves.png (eval_rows=$(eval_rows))"
    else
        log "plot_eval failed"
    fi
}

render_train() {
    local f="$OUT_DIR/train_metrics.csv"
    [ -s "$f" ] || return
    if python3 "$ROOT_DIR/tools/plot_train.py" --csv "$f" \
        --out "$OUT_DIR/train_curves.png" >> "$OUT_DIR/logs/auto_plot.log" 2>&1; then
        log "rendered $OUT_DIR/train_curves.png (train_rows=$(wc -l < "$f" | tr -d ' '))"
    else
        log "plot_train failed"
    fi
}

render() {
    render_eval
    render_train
}

eval_rows() {
    local n=0 f
    for f in "$OUT_DIR"/eval_vs_*.csv; do
        [ -f "$f" ] && n=$((n + $(wc -l < "$f" | tr -d ' ')))
    done
    echo "$n"
}

total_rows() {
    local n
    n="$(eval_rows)"
    if [ -f "$OUT_DIR/train_metrics.csv" ]; then
        n=$((n + $(wc -l < "$OUT_DIR/train_metrics.csv" | tr -d ' ')))
    fi
    echo "$n"
}

if [ "$ONCE" = "1" ]; then
    render
    exit 0
fi

# Prevent duplicate daemons.
if [ -f "$PIDFILE" ]; then
    OLD="$(cat "$PIDFILE" 2>/dev/null)"
    if [ -n "$OLD" ] && kill -0 "$OLD" 2>/dev/null; then
        echo "[skip] auto_plot already running: pid=$OLD"
        exit 0
    fi
    rm -f "$PIDFILE"
fi
echo $$ > "$PIDFILE"
trap 'rm -f "$PIDFILE"' EXIT

log "auto_plot started (out=$OUT_DIR poll=${POLL}s)"
LAST_ROWS="-1"
while true; do
    ROWS="$(total_rows)"
    if [ "$ROWS" != "$LAST_ROWS" ]; then
        render
        LAST_ROWS="$ROWS"
    fi
    if [ -f "$TRAIN_PIDFILE" ]; then
        TPID="$(cat "$TRAIN_PIDFILE" 2>/dev/null)"
        if [ -z "$TPID" ] || ! kill -0 "$TPID" 2>/dev/null; then
            render
            log "training stopped (upd=$(grep -h '^update=' "$OUT_DIR/meta.txt" 2>/dev/null | cut -d= -f2)), auto_plot exiting"
            break
        fi
    fi
    sleep "$POLL"
done
