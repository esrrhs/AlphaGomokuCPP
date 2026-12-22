# AlphaGomokuCPP

[![CI](https://github.com/esrrhs/AlphaGomokuCPP/actions/workflows/ci.yml/badge.svg)](https://github.com/esrrhs/AlphaGomokuCPP/actions/workflows/ci.yml)
[![Language](https://img.shields.io/badge/language-C%2B%2B20-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B20)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](https://github.com/esrrhs/AlphaGomokuCPP)

[**English**](README.md) | [**中文说明**](README_zh.md)

**AlphaGomokuCPP** is a pure **C++20 + LibTorch** AlphaZero-style self-play reinforcement learning and evaluation system for **15×15 freestyle Gomoku (五子棋)**. Its engineering layout (CMake + gtest, batched CPU/GPU execution, periodic arena evaluation with CSV and plotting, checkpoint/resume, CI smoke training) is adapted from the sibling card-game project **[PerfectPaoCPP](https://github.com/esrrhs/PerfectPaoCPP)** — changed from imperfect-information three-player shedding to a two-player perfect-information board game.

No pre-trained weights are shipped; train your own `ckpt_gomoku/model.pt`.

---

## Features

- **Rules engine** ([board.h](src/gomoku/board.h)): 15×15 freestyle Gomoku (five or more in a row wins), incremental win detection with winning line, undo, full-board draw, and neighborhood candidate-move generation.
- **Features** ([features.h](src/gomoku/features.h)): 3 input planes from the side-to-move's perspective — own stones, opponent stones, last move — plus all 8 D4 dihedral symmetries applied on the fly as training augmentation.
- **Search** ([mcts.h](src/algo/mcts.h)): two-phase batched PUCT MCTS. Every game in a batch advances in lockstep, and all leaf positions are merged into a **single network forward pass** per simulation. Includes root Dirichlet noise, temperature schedule, visit-count policy targets, and negamax value backup with terminal detection. Expansion is restricted to the `candidateRadius = 2` neighbourhood of existing stones by default (`MCTSConfig`), which focuses a small simulation budget and shrinks the tree (~24 children instead of up to 225).
- **Network** ([model.h](src/torch_nn/model.h)): residual CNN with a policy head (225 logits) and a value head (tanh). Configurable `--channels`, `--blocks`, `--value-hidden`; default is 64 channels / 4 blocks / 128 value hidden.
- **Training** ([trainer.h](src/torch_nn/trainer.h), [selfplay.h](src/algo/selfplay.h)): self-play (mixed with historical-pool league games) → ring replay buffer → cross-entropy on MCTS visit policy + MSE on final outcome; Adam with weight decay; gradient clipping; auto or fixed gradient steps per update. The historical pool follows the sibling project: a **recent rolling pool + geometric archive**. Every `--pool-every` updates the current network is snapshotted; each game has `--historical-prob` chance that one seat is played by a frozen snapshot (only the current network's seat produces training samples; the snapshot plays greedily). This prevents rock-paper-scissors cycling/collapse against a single evolving opponent. The pool is saved and restored with checkpoints (`hist_pool/`).
- **Evaluation** ([arena.h](src/algo/arena.h)): a three-rung built-in baseline ladder — **random**, **blocker** (takes immediate wins / blocks immediate fives, otherwise random), and **greedy** (window pattern scoring) — plus checkpoint-vs-checkpoint matches (`--opponent ckpt --opp-ckpt ...`), all color-swapped with batched MCTS. Periodic evaluation runs every `--eval-every` updates against built-in anchors; an optional low-frequency external evaluation (`--external-eval-every`) runs our network against the strong **Rapfi** engine (NNUE weights via a Piskvork-protocol subprocess, installed locally under `.external/rapfi_dist/`, not redistributed) and appends `eval_vs_rapfi.csv`. `tools/plot_eval.py` / `scripts/auto_plot.sh` render these CSVs into curves.
- **Checkpoints**: `model.pt` + `meta.txt` (update, architecture, sims, seed) + `hist_pool/`; `--resume` restores architecture, historical pool and continues at the next update; optional snapshots; CSV logging + auto-refreshed curve image during training.
- **Tests & CI**: 27 gtest cases covering rules, features, MCTS/self-play/league pool/arena and the network/trainer; GitHub Actions on Linux/macOS/Windows including an end-to-end training/eval/resume smoke test.

---

## Quick start

```bash
pip install torch
export CMAKE_PREFIX_PATH=$(python -c "import torch; print(torch.utils.cmake_prefix_path)")
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure        # 27 tests

# Starter run (or scripts/run_cpu_mac.sh for a lighter CPU recipe)
./build/alphagomoku_train --updates 200 --games 16 --sims 64 --mb 128 \
    --out ckpt_gomoku \
    --eval-every 10 --eval-games 10 --eval-sims 32 \
    --eval-opponents random,blocker,greedy --snapshot-every 20

# Keep eval_curves.png updated while training runs (optional)
./scripts/auto_plot.sh ckpt_gomoku &

# Evaluate the checkpoint (even --games gives balanced colors)
./build/alphagomoku_eval --ckpt ckpt_gomoku --games 20 --sims 128 --opponent random
./build/alphagomoku_eval --ckpt ckpt_gomoku --games 20 --sims 128 --opponent blocker
./build/alphagomoku_eval --ckpt ckpt_gomoku --games 20 --sims 128 --opponent greedy
./build/alphagomoku_eval --ckpt ckpt_gomoku --games 20 --sims 128 \
    --opponent ckpt --opp-ckpt some_other_ckpt
# External strong engine Rapfi (install it under .external/rapfi_dist/ first)
./build/alphagomoku_eval --ckpt ckpt_gomoku --games 10 --sims 128 \
    --opponent rapfi --engine-dir .external/rapfi_dist --turn-ms 300
# Append one evaluation row to a CSV (handy for backfilling snapshots)
./build/alphagomoku_eval --ckpt ckpt_gomoku/snapshots/u300 --games 10 --sims 32 \
    --opponent random --csv ckpt_gomoku/eval_vs_random.csv --update 300

# Resume: architecture comes from meta.txt, training continues at update + 1
./build/alphagomoku_train --updates 200 --games 16 --sims 64 --mb 128 \
    --out ckpt_gomoku --resume ckpt_gomoku

# Plot the per-anchor evaluation curves (score and average game length)
python tools/plot_eval.py \
    --csv ckpt_gomoku/eval_vs_random.csv ckpt_gomoku/eval_vs_blocker.csv ckpt_gomoku/eval_vs_greedy.csv \
    --labels "vs random" "vs blocker" "vs greedy" --out ckpt_gomoku/eval_curves.png
```

Windows / Linux CUDA recipes: [scripts/run_cuda.bat](scripts/run_cuda.bat), [scripts/run_cuda_linux.sh](scripts/run_cuda_linux.sh), stop with [scripts/stop_all_linux.sh](scripts/stop_all_linux.sh) / [scripts/stop_mac.sh](scripts/stop_mac.sh).

---

## Training options (selected)

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--updates` | 200 | Number of training updates to run |
| `--games` | 64 | Self-play games per update (also inference batch width) |
| `--sims` | 128 | MCTS simulations per move in self-play |
| `--c-puct` | 1.5 | PUCT exploration constant |
| `--dirichlet-alpha` / `--dirichlet-eps` | 0.3 / 0.25 | Root Dirichlet noise |
| `--temp-moves` | 12 | Plies played with temperature 1, then greedy |
| `--mb` | 256 | Minibatch size for training |
| `--steps` | 0 | Gradient steps per update; 0 = `ceil(new_positions * epochs / mb)` |
| `--epochs` | 1 | Multiplier used when `--steps 0` |
| `--lr` / `--weight-decay` | 1e-3 / 1e-4 | Adam settings |
| `--value-coef` / `--grad-clip` | 1.0 / 5.0 | Value loss weight / gradient clip norm |
| `--buffer` | 100000 | Replay capacity (≈110 MB RAM at default sample size) |
| `--channels` / `--blocks` / `--value-hidden` | 64 / 4 / 128 | Network architecture |
| `--no-augment` | off | Disable random D4 symmetry augmentation |
| `--eval-every` / `--eval-games` / `--eval-sims` | 10 / 10 / 32 | Periodic arena evaluation (0 disables) |
| `--eval-opponents` | `random,blocker,greedy` | Comma-separated anchor list; each gets its own `eval_vs_<name>.csv` |
| `--pool-size` / `--archive-size` | 16 / 16 | Historical pool: recent rolling snapshots / geometric archive snapshots |
| `--pool-every` | 20 | Add current network to the pool every N updates (0 disables) |
| `--historical-prob` | 0.2 | Fraction of self-play games where one seat faces a frozen pool snapshot |
| `--external-eval-every` | 0 (off) | Run external engine evaluation every N updates (e.g. 100; 0 disables) |
| `--external-eval-games` / `--external-eval-sims` | 10 / 96 | Games per external eval / our MCTS simulations per move |
| `--external-eval-turn-ms` | 300 | External engine thinking time per move (ms, 1 thread) |
| `--external-engine-dir` / `--external-engine-exe` | `.external/rapfi_dist` / `pbrain-rapfi` | Rapfi executable directory / executable name |
| `--snapshot-every` | 0 | Save `<out>/snapshots/u<update>/` every N updates |
| `--backend` / `--torch-threads` | cpu / 1 | `cpu`, `cuda`, `mps`; PyTorch intra-op threads |
| `--seed` | 1 | RNG seed |
| `--max-plies` | 225 | Games exceeding this count as draws (handy for smoke tests) |

`--resume <dir>` restores the model, architecture, update counter and historical pool (`hist_pool/`) from `<dir>` and starts at `update + 1`. The replay buffer and Adam moments are not persisted and start fresh after a resume. Training does **not** stop automatically; it keeps self-playing until `--updates` is reached or it is stopped manually.

---

## Outputs

- `<out>/model.pt` — network weights (latest update)
- `<out>/meta.txt` — `update`, `channels`, `blocks`, `value_hidden`, `sims`, `seed`
- `<out>/eval_vs_<anchor>.csv` — `update,games,wins,draws,losses,score,avg_plies` per evaluation anchor (`random`, `blocker`, `greedy`, `rapfi`)
- `<out>/hist_pool/` — historical opponent pool snapshots (`pool_meta.txt` + `recent_*.pt` / `archive_*.pt`), restored on resume
- `<out>/eval_curves.png` — score + average game length curves rendered by `tools/plot_eval.py` / `scripts/auto_plot.sh`
- `<out>/snapshots/u<N>/model.pt` + `meta.txt` when `--snapshot-every > 0`

`score = (wins + 0.5 * draws) / games`. In the arena, even-indexed games give the neural side Black and odd-indexed games White; use an even `--games` for color balance.

---

## Layout

```
src/gomoku/      board rules, features/symmetries, built-in agents (random, greedy)
src/algo/        batched PUCT MCTS, self-play/league runner, arena, Rapfi Piskvork bridge, replay buffer
src/torch_nn/    residual policy+value network, neural evaluator, trainer, checkpoints
src/train_main.cpp   alphagomoku_train entry point
src/eval_main.cpp    alphagomoku_eval entry point
tests/           gtest suites (board, features, mcts, model)
tools/           plot_eval.py (multi-CSV curve renderer with dedup + auto labels)
scripts/         CPU macOS / CUDA Linux / CUDA Windows launch and stop scripts, auto_plot.sh
```

---

## How it works

1. **Self-play / league**: `--games` games advance in lockstep. Each game has `--historical-prob` chance to have one seat played by a frozen snapshot from the historical pool (70% recent rolling pool / 30% archive when both exist; pure self-play otherwise). For each move every active game runs `--sims` PUCT simulations; leaf boards are grouped by the network that must evaluate them and batched per network. Current-network seats use the temperature schedule and record training samples (normalized root visits with Dirichlet noise at the root); frozen league seats play greedily and do not produce training samples. Every `--pool-every` updates the current network is added to the recent pool and, at powers of two / every 100 updates, to the geometric archive.
2. **Learning**: positions go into the replay buffer; each update trains on random minibatches with random symmetry augmentation, minimizing policy cross-entropy against visit targets plus `--value-coef` × value MSE against the final outcome (+1 win / −1 loss / 0 draw from each position's side-to-move perspective).
3. **Evaluation**: every `--eval-every` updates, the current network plays color-swapped batched-MCTS matches against each anchor in `--eval-opponents` — `random`, `blocker` (immediate win / block immediate five, otherwise random), and `greedy` (window pattern scoring) — appending a row to `eval_vs_<anchor>.csv`. Every `--external-eval-every` updates it additionally plays a small match against the external Rapfi engine (Piskvork-protocol subprocess, default 300ms/move), appending `eval_vs_rapfi.csv`. `scripts/auto_plot.sh` watches those CSVs and redraws `eval_curves.png` whenever new rows appear, exiting after the training process ends.

---

## Tips

- **Stronger play**: raise `--sims` (64 → 200 → 400), train more updates with more games per update. Since `--games` is also the inference batch width, larger game batches use the CPU/GPU more efficiently.
- **GPU**: `--backend cuda --torch-threads 1 --games 128 --sims 128 --mb 512` (see `scripts/run_cuda_linux.sh` / `scripts/run_cuda.bat`).
- **64×4 + sims128 continuous run (historical-pool league + low-frequency Rapfi eval)** (use `--backend cuda` on a GPU machine; use a fresh output dir or resume same architecture because 32×2 weights are shape-incompatible):
  ```bash
  ./build/alphagomoku_train --updates 1000000 \
      --channels 64 --blocks 4 --value-hidden 128 \
      --games 12 --sims 128 --mb 128 --epochs 2 \
      --out ckpt_gomoku64 \
      --pool-size 16 --archive-size 16 --pool-every 10 --historical-prob 0.20 \
      --eval-every 50 --eval-games 10 --eval-sims 96 --eval-opponents greedy \
      --external-eval-every 100 --external-eval-games 10 --external-eval-sims 128 \
      --external-eval-turn-ms 300 --external-engine-dir .external/rapfi_dist \
      --snapshot-every 20
  ```
  On CUDA raise `--games 128 --mb 512 --torch-threads 1`. Training never stops automatically: it keeps self-playing, updates the historical pool, and periodically appraises against Rapfi. Rapfi is a GPL v3 external engine (CC0 weights) not redistributed here; set `--external-eval-every 0` if it is not installed.
- **CPU**: keep `--torch-threads` at 1–2; the batched self-play already amortizes network overhead across games. A lighter CPU recipe (`--channels 32 --blocks 2 --value-hidden 64 --games 12 --sims 32 --eval-sims 16`, as in `scripts/run_cpu_mac.sh`) is ~10× faster per update than the 64×4 defaults.
- **Smoke tests / CI**: tiny `--channels 16 --blocks 1 --value-hidden 16 --max-plies 20 --sims 6` gives a complete update in well under a second on CPU.

---

## References

1. Silver, D. et al. *Mastering the game of Go without human knowledge*. Nature, 2017 (AlphaZero).
2. junxiaosong/AlphaZero_Gomoku — AlphaZero reference implementation for Gomoku.
3. [PerfectPaoCPP](https://github.com/esrrhs/PerfectPaoCPP) / PerfectDouCPP — C++20 + LibTorch training framework layout this project follows.
4. Freestyle Gomoku rules: 15×15 board, Black moves first, five or more stones in a row wins.
