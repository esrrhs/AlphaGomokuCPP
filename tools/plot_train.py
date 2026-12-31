#!/usr/bin/env python3
"""Plot PPO training curves from <out>/train_metrics.csv.

CSV columns:
  update,wall_secs,learn_secs,games,train_samples,avg_plies,pure_games,hist_games,
  rule_games,search_games,lr,entropy,vloss,approx_kl,clip_frac,pg_loss,
  black_wins,white_wins,draws

Usage:
  python tools/plot_train.py --csv ckpt_ppo64/train_metrics.csv \
      --out ckpt_ppo64/train_curves.png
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


def _f(row, key, default=0.0):
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def load_metrics(path):
    """Returns rows sorted by update, de-duplicated (last row wins)."""
    rows = {}
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                upd = int(row["update"])
            except (KeyError, TypeError, ValueError):
                continue
            rows[upd] = row
    return [(upd, rows[upd]) for upd in sorted(rows)]


def render(path, out, title="PerfectGomokuCPP training curves"):
    rows = load_metrics(path)
    if not rows:
        print(f"warning: no data rows in {path}", file=sys.stderr)
        return
    upd = [r[0] for r in rows]
    cols = {k: [_f(r[1], k) for r in rows] for k in (
        "pg_loss", "vloss", "entropy", "approx_kl", "clip_frac", "avg_plies",
        "pure_games", "hist_games", "rule_games", "search_games")}

    fig, axes = plt.subplots(3, 2, figsize=(11, 12), sharex=True)
    ax_loss, ax_ent, ax_kl, ax_clip, ax_plies, ax_mix = axes.ravel()

    ax_loss.plot(upd, cols["pg_loss"], linewidth=1.3, label="policy loss")
    ax_loss.plot(upd, cols["vloss"], linewidth=1.3, label="value loss")
    ax_loss.set_title("PPO losses")
    ax_loss.set_ylabel("loss")
    ax_loss.grid(alpha=0.3)
    ax_loss.legend(loc="best")

    ax_ent.plot(upd, cols["entropy"], color="tab:orange", linewidth=1.3)
    ax_ent.set_title("Policy entropy")
    ax_ent.set_ylabel("entropy")
    ax_ent.grid(alpha=0.3)

    ax_kl.plot(upd, cols["approx_kl"], color="tab:green", linewidth=1.3)
    ax_kl.set_title("Approx KL")
    ax_kl.set_ylabel("KL")
    ax_kl.grid(alpha=0.3)

    ax_clip.plot(upd, cols["clip_frac"], color="tab:red", linewidth=1.3)
    ax_clip.set_title("PPO clip fraction")
    ax_clip.set_ylabel("clipped fraction")
    ax_clip.set_ylim(bottom=0)
    ax_clip.grid(alpha=0.3)

    ax_plies.plot(upd, cols["avg_plies"], color="tab:purple", linewidth=1.3)
    ax_plies.set_title("Avg plies per game")
    ax_plies.set_ylabel("plies")
    ax_plies.set_xlabel("update")
    ax_plies.grid(alpha=0.3)

    ax_mix.stackplot(
        upd, cols["pure_games"], cols["hist_games"], cols["rule_games"], cols["search_games"],
        labels=["pure self-play", "historical pool", "greedy rule", "search"],
        alpha=0.75)
    ax_mix.set_title("Rollout opponent mix (games per update)")
    ax_mix.set_ylabel("games")
    ax_mix.set_xlabel("update")
    ax_mix.legend(loc="best", fontsize=8)

    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out_dir = os.path.dirname(os.path.abspath(out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="PerfectGomokuCPP training curves")
    ap.add_argument("--watch", type=int, default=0,
                    help="re-render every N seconds until interrupted")
    args = ap.parse_args()

    while True:
        render(args.csv, args.out, args.title)
        if args.watch <= 0:
            break
        try:
            time.sleep(args.watch)
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    main()
