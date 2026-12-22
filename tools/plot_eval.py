#!/usr/bin/env python3
"""Plot evaluation curves from the CSV appended by perfectgomoku_train.

CSV columns: update,games,wins,draws,losses,score,avg_plies

Usage:
  python tools/plot_eval.py --csv ckpt_gomoku/eval.csv --out ckpt_gomoku/eval_curve.png
  python tools/plot_eval.py --csv a/eval.csv b/eval.csv --labels "run A" "run B" --out ab.png
  python tools/plot_eval.py --csv ckpt_gomoku/eval.csv --out ckpt_gomoku/eval_curve.png --watch 30
"""
import argparse
import os
import sys
import time

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    print("matplotlib is required: pip install matplotlib", file=sys.stderr)
    sys.exit(1)


def load_csv(path):
    rows = []
    if not os.path.isfile(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        idx = {name: i for i, name in enumerate(header)}
        for line in f:
            parts = line.strip().split(",")
            if len(parts) != len(header):
                continue
            try:
                rows.append((int(parts[idx["update"]]),
                             float(parts[idx["score"]]),
                             float(parts[idx["avg_plies"]])))
            except (KeyError, ValueError):
                continue
    rows.sort(key=lambda r: r[0])
    return rows


def render(paths, labels, out):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    for path, label in zip(paths, labels):
        rows = load_csv(path)
        if not rows:
            print(f"warning: no data rows in {path}", file=sys.stderr)
            continue
        upd = [r[0] for r in rows]
        score = [r[1] for r in rows]
        plies = [r[2] for r in rows]
        ax1.plot(upd, score, marker="o", markersize=3, label=label)
        ax2.plot(upd, plies, marker="o", markersize=3, label=label)
    ax1.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="even score (0.5)")
    ax1.set_ylabel("arena score (win=1, draw=0.5)")
    ax1.set_ylim(0, 1)
    ax1.grid(alpha=0.3)
    ax1.legend()
    ax2.set_ylabel("avg plies per game")
    ax2.set_xlabel("update")
    ax2.grid(alpha=0.3)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--watch", type=int, default=0,
                    help="re-render every N seconds until interrupted")
    args = ap.parse_args()

    labels = args.labels if args.labels else [os.path.basename(p) for p in args.csv]
    if len(labels) != len(args.csv):
        ap.error("--labels count must match --csv count")

    while True:
        render(args.csv, labels, args.out)
        if args.watch <= 0:
            break
        try:
            time.sleep(args.watch)
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    main()
