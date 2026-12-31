#!/usr/bin/env python3
"""Plot evaluation curves from the CSVs appended by perfectgomoku_train / eval.

CSV columns: update,games,wins,draws,losses,score,avg_plies

Typical usage (one CSV per opponent anchor):
  python tools/plot_eval.py \
      --csv ckpt_gomoku/eval_vs_random.csv ckpt_gomoku/eval_vs_greedy.csv \
      --labels "vs random" "vs greedy" \
      --out ckpt_gomoku/eval_curves.png

Other options:
  # A/B comparison across runs
  python tools/plot_eval.py --csv a/eval_vs_random.csv b/eval_vs_random.csv \
      --labels "run A" "run B" --out ab.png
  # Keep the chart updated while training runs
  python tools/plot_eval.py --csv ckpt_gomoku/eval_vs_random.csv \
      --out ckpt_gomoku/eval_curves.png --watch 30
"""
import argparse
import csv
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
    """Returns rows sorted by update, de-duplicated (last row wins)."""
    rows = {}
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                upd = int(row["update"])
                rows[upd] = (
                    upd,
                    float(row["score"]),
                    float(row["avg_plies"]),
                    int(row.get("wins", 0)),
                    int(row.get("draws", 0)),
                    int(row.get("losses", 0)),
                )
            except (KeyError, TypeError, ValueError):
                continue
    return [rows[k] for k in sorted(rows)]


def auto_label(path):
    base = os.path.splitext(os.path.basename(path))[0]
    if base.startswith("eval_vs_"):
        return "vs " + base[len("eval_vs_"):]
    if base == "eval":
        return "eval"
    return base


def render(paths, labels, out, title="PerfectGomokuCPP evaluation"):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    any_data = False
    for path, label in zip(paths, labels):
        rows = load_csv(path)
        if not rows:
            print(f"warning: no data rows in {path}", file=sys.stderr)
            continue
        any_data = True
        upd = [r[0] for r in rows]
        score = [r[1] for r in rows]
        plies = [r[2] for r in rows]
        ax1.plot(upd, score, marker="o", markersize=3, linewidth=1.5, label=label)
        ax2.plot(upd, plies, marker="o", markersize=3, linewidth=1.5, label=label)
        # Mark the latest point with its score.
        ax1.annotate(f"{score[-1]:.2f}", (upd[-1], score[-1]),
                     textcoords="offset points", xytext=(4, 4), fontsize=8)

    ax1.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="even score (0.5)")
    ax1.set_ylabel("arena score (win=1, draw=0.5)")
    ax1.set_ylim(0, 1.05)
    ax1.grid(alpha=0.3)
    ax1.set_title(title)
    ax1.legend(loc="best")
    ax2.set_ylabel("avg plies per game")
    ax2.set_xlabel("update")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="best")

    out_dir = os.path.dirname(os.path.abspath(out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    if any_data:
        print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="PerfectGomokuCPP evaluation")
    ap.add_argument("--watch", type=int, default=0,
                    help="re-render every N seconds until interrupted")
    args = ap.parse_args()

    labels = args.labels if args.labels else [auto_label(p) for p in args.csv]
    if len(labels) != len(args.csv):
        ap.error("--labels count must match --csv count")

    while True:
        render(args.csv, labels, args.out, args.title)
        if args.watch <= 0:
            break
        try:
            time.sleep(args.watch)
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    main()
