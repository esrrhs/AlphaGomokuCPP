# PerfectGomokuCPP

[![CI](https://github.com/esrrhs/PerfectGomokuCPP/actions/workflows/ci.yml/badge.svg)](https://github.com/esrrhs/PerfectGomokuCPP/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](CMakeLists.txt)
[![LibTorch](https://img.shields.io/badge/LibTorch-PyTorch%20C%2B%2B-EE4C2C.svg)](https://pytorch.org/cppdocs/)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](.github/workflows/ci.yml)

A pure C++20 + LibTorch 15×15 freestyle Gomoku AI trained with on-policy PPO Actor-Critic (residual CNN), hierarchical historical-opponent league, and perfect-information oracle difference rewards.

[中文 README](README_zh.md)

> Status: `PPO Actor-Critic + hierarchical historical-opponent league + perfect-information oracle difference reward + low-frequency external Rapfi evaluation`. The old AlphaZero MCTS training code remains in the library (`model.h/trainer.h/selfplay.h/arena.h`, also reused by the optional MCTS search opponent), but the main trainer `perfectgomoku_train` is now fully PPO.

## Features

- **Board & rules** (`src/gomoku/board.*`): 15×15 freestyle, five or more in a row horizontally/vertically/diagonally wins, full-board draw; incremental win detection.
- **Features** (`src/gomoku/features.*`): three `15×15` side-to-move planes — own stones, opponent stones, opponent last move (one-hot).
- **PPO models** (`src/torch_nn/ppo_models.*`): separate **Actor** (policy, 225 logits, illegal cells masked to `-1e9`) and **Critic** (value) residual CNNs (default `64×4`, final linear layer of both zero-initialized).
- **PPO learner** (`src/torch_nn/ppo_learner.*`): separate Adam optimizers; clipped surrogate policy loss + entropy bonus; clipped critic MSE; gradient clipping `0.5 / 5.0`; fixed lr/ent with per-epoch average approximate-KL early stop (`> 1.5 × --target-kl`); `--epochs` passes over minibatches of `--mb`.
- **Rollout / league** (`src/algo/rollout.*`): `--threads` concurrent rollout workers, all active games advance in lockstep with per-seat streams (Black/White). Per game, opponent selection uses a mixed league:
  - `--historical-prob` (default 0.2): one seat plays a frozen historical Actor snapshot (70% recent rolling pool / 30% geometric archive);
  - `--rule-opponent-prob` (default 0.15): one seat plays the greedy window-scoring rule agent;
  - `--search-opp-prob` (default 0): one seat plays an MCTS search opponent (configure with `--search-opp-sims`);
  - otherwise pure self-play (both seats current network).
  Frozen/rule/search seats produce no training samples; current-network seats record transitions, and GAE chains within `(game, seat)` trajectories. Every `--pool-every` updates the current Actor is snapshotted into the recent ring (`--pool-size`) and a geometrically spaced archive (`--archive-size`, powers of two / every 100 updates). The pool is saved/restored with checkpoints (`hist_pool/`).
- **Perfect-information oracle reward** (minimum-steps-to-five difference reward): for each seat `dist = minimum empty cells in any unblocked 5-cell window`, `adv(seat) = dist(seat) - dist(opponent)`; after each move the acting seat receives `(lastAdv - curAdv) × --oracle-coef` (default 0.2), plus terminal `+1/-1/0`.
- **GAE / PPO** (`src/algo/ppo.*`, `src/torch_nn/tensor_bridge.*`): `gamma=1.0`, `lambda=0.95`; GAE chained per `gameId` (unique per game/seat); global advantage normalization; PPO clipped surrogate + entropy, critic `0.5 * vfCoef * (v-ret)^2` (`vfCoef=0.5`).
- **Periodic evaluation & curves**:
  - training-progress comparison: every `--eval-every` updates (local recipe 50) the current Actor plays `--eval-games` (100) color-swapped games vs the **greedy rule agent** (greedy argmax, no search, async), appending `eval_vs_greedy.csv` and saving `eval_snapshots/u<N>/actor.pt`;
  - strong external baseline: every `--external-eval-every` updates (local recipe 250, low frequency) the current Actor plays `--external-eval-games` (30) games vs the strong external **Rapfi** engine (NNUE via Piskvork-protocol subprocess, 300ms/move by default), appending `eval_vs_rapfi.csv`;
  - training metrics: per-update rows appended to `train_metrics.csv` (losses, entropy, KL, clip fraction, avg plies, opponent mix, etc.);
  - `scripts/auto_plot.sh` watches these CSVs and refreshes `eval_curves.png` (greedy + Rapfi) and `train_curves.png` (PPO training curves).
- **Checkpoints**: `actor.pt`, `critic.pt`, `opt.pt`, `meta.txt`, `hist_pool/`; `--resume <dir>` restores models/optimizer/historical pool and continues at `meta.update + 1`. Training never auto-stops; it runs until `--updates` (final absolute update index, default 100000) or manual termination.
- **Tests & CI**: 30 gtest cases covering board/features/MCTS/legacy components/PPO models/learner/GAE/rollout league/Actor evaluation; GitHub Actions builds/tests on Linux/macOS/Windows and runs a PPO train/eval/resume smoke test.

## Build

```bash
# Requirements: CMake >= 3.12, a C++20 compiler, LibTorch (from PyTorch C++ libs)
export CMAKE_PREFIX_PATH=$(python3 -c "import torch; print(torch.utils.cmake_prefix_path)")
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure   # 30 tests
```

Runtime library path:

```bash
export DYLD_LIBRARY_PATH=$(python3 -c "import os,torch;print(os.path.join(os.path.dirname(torch.__file__),'lib'))"):$DYLD_LIBRARY_PATH   # macOS
export LD_LIBRARY_PATH=$(python3 -c "import os,torch;print(os.path.join(os.path.dirname(torch.__file__),'lib'))"):$LD_LIBRARY_PATH     # Linux
```

## Training

```bash
./build/perfectgomoku_train \
    --backend cpu --threads 2 --torch-threads 2 \
    --updates 1000000 \
    --channels 32 --blocks 3 --value-hidden 64 \
    --games 512 --epochs 2 --mb 2048 --lr 3e-4 \
    --clip 0.2 --ent 0.03 --gamma 1.0 --lambda 0.95 --target-kl 0.03 \
    --oracle-reward --oracle-coef 0.05 \
    --pool-size 16 --archive-size 16 --pool-every 20 \
    --historical-prob 0.15 --rule-opponent-prob 0.30 --random-open-plies 4 --search-opp-prob 0.0 \
    --out ckpt_ppo32 \
    --eval-every 25 --eval-games 100 \
    --external-eval-every 200 --external-eval-games 30 --external-eval-turn-ms 300 \
    --external-engine-dir .external/rapfi_dist --external-engine-exe pbrain-rapfi \
    --snapshot-every 50 --seed 1
```

> Local CPU recipe note: the earlier 64×4 + `--games 32 --mb 2048` setup produced only ~850 samples and a single gradient step per update (KL≈0.002); the net regressed after `u4000` and never beat greedy. The recipe now uses a **32×3** net so each update can afford `--games 128` (~9.5k samples, ~19 gradient steps at `--mb 512`), with oracle diff coefficient lowered to 0.05, historical pool to 0.10 and greedy rule opponent raised to 0.20 (defense teacher). PPO/GAE/league/oracle semantics stay identical to the sibling project; only the local scale changes.

On CUDA raise `--backend cuda --threads 16 --games 768 --mb 2048` (sibling recipe); GPU only accelerates learning/inference and does not change the training algorithm. Note `--updates` is the absolute final update index (resuming continues from `meta.update + 1`). To resume, repeat the command with `--resume ckpt_ppo32` (requires `actor.pt/critic.pt/opt.pt/meta.txt`).

## Standalone evaluation

```bash
# vs greedy rule agent (greedy argmax, no MCTS)
./build/perfectgomoku_eval --ckpt ckpt_ppo64 --games 100 --opponent greedy
# vs another checkpoint
./build/perfectgomoku_eval --ckpt ckpt_ppo64 --games 100 --opponent ckpt --opp-ckpt other_ckpt
# vs external Rapfi (installed under .external/rapfi_dist/)
./build/perfectgomoku_eval --ckpt ckpt_ppo64 --games 30 --opponent rapfi \
    --engine-dir .external/rapfi_dist --turn-ms 300
# append to a CSV
./build/perfectgomoku_eval --ckpt ckpt_ppo64 --games 100 --opponent greedy \
    --csv ckpt_ppo64/eval_manual.csv --update 999
```

## Training Details

| Item | Implementation |
|---|---|
| Algorithm | On-policy PPO Actor-Critic with separate Actor/Critic and Adam optimizers |
| GAE | `gamma=1.0`, `lambda=0.95`; per-seat trajectory chaining; global advantage normalization |
| PPO | `clip=0.2`, constant `ent=0.03`, `epochs=2/1`, `mb=2048`, `target-kl=0.03` with early stop at `1.5×target_kl`, grad clip `0.5/5.0`, `vf_coef=0.5` |
| lr | Constant (default `3e-4`; long local recipe `1.1e-4`); no cosine schedule or oracle curriculum switches |
| Historical pool | Recent ring + geometric archive; snapshot every `--pool-every` updates; 70%/30% sampling; default league probabilities `20%` historical / `15%` rule / `0%` search |
| Oracle dense reward | Perfect-information distance-to-five difference advantage reward with constant `0.2` coefficient |
| Evaluation | Periodic comparison vs rule agent (greedy argmax, no search) + low-frequency external Rapfi eval; also logs per-update training metrics and auto-refreshes training/eval curves |
| Checkpoints | `actor.pt` / `critic.pt` / `opt.pt` / `meta.txt` / `hist_pool/`; resume restores optimizer and pool |

### Key flags

| Flag | Default | Meaning |
|---|---|---|
| `--updates` | 100000 | Final absolute update index (resume starts at meta.update+1) |
| `--start-update` | 1 | Explicit starting update (overrides meta) |
| `--games` | 768 | Games per rollout chunk |
| `--threads` | logical CPUs (1..16) | Rollout worker threads |
| `--torch-threads` | 1 | LibTorch intra-op threads (use with `OMP_NUM_THREADS=1`) |
| `--channels` / `--blocks` / `--value-hidden` | 64 / 4 / 128 | Actor/Critic residual CNN config |
| `--epochs` / `--mb` | 2 / 2048 | PPO epochs per update / minibatch size |
| `--lr` / `--clip` / `--ent` | 3e-4 / 0.2 / 0.03 | Constant PPO hyperparameters |
| `--gamma` / `--lambda` / `--target-kl` | 1.0 / 0.95 / 0.03 | GAE and KL early stopping |
| `--oracle-reward` / `--no-oracle-reward` / `--oracle-coef` | on / — / 0.2 | Perfect-information oracle difference reward |
| `--pool-size` / `--archive-size` / `--pool-every` | 16 / 16 / 20 | Historical pool sizes and snapshot cadence |
| `--historical-prob` / `--rule-opponent-prob` / `--search-opp-prob` | 0.2 / 0.15 / 0.0 | League opponent probabilities (search = MCTS opponent) |
| `--search-opp-sims` | 60 | MCTS simulations per move for optional search opponent |
| `--seed` / `--out` / `--resume` | 1 / ckpt_long / empty | Seed, output directory, resume directory |
| `--snapshot-every` | 50 | Full checkpoint cadence |
| `--eval-every` / `--eval-games` | 50 / 100 | Greedy rule-agent comparison cadence/games (`--eval-sync` for synchronous, 0 = off) |
| `--eval-csv` / `--eval-save-dir` / `--eval-max-snapshots` | auto | Eval CSV, snapshot directory, snapshot retention (0 = keep all) |
| `--metrics-csv` | `<out>/train_metrics.csv` | Per-update training metrics log |
| `--external-eval-every` / `--external-eval-games` / `--external-eval-turn-ms` | 500 / 30 / 300 | Low-frequency Rapfi eval settings (0 = off) |
| `--external-engine-dir` / `--external-engine-exe` | `.external/rapfi_dist` / `pbrain-rapfi` | Rapfi directory / executable |
| `--backend` | cpu | `cpu` / `cuda` / `mps` (Apple Silicon only) |

## External strong model: Rapfi

- [Rapfi](https://github.com/dotb1ue/rapfi) is a champion-level open-source Gomoku engine (GPL v3, Alpha-Beta + NNUE); weights come from [rapfi-networks](https://github.com/dotb1ue/rapfi-networks) (CC0).
- We talk to it over a Piskvork-protocol subprocess ([external_engine.cpp](src/algo/external_engine.cpp)) **for low-frequency evaluation only**; it is not used for training and is not redistributed. Local install lives under `.external/rapfi_dist/` (gitignored): `pbrain-rapfi`, `config.toml` (`coord_conversion_mode = "none"`) and weights.
- If it is not installed, training still works by setting `--external-eval-every 0` (external evaluation disabled); the greedy rule opponent used inside the training league is unaffected.

## Training loop

1. **Rollout**: `--games` games advance in lockstep across rollout workers; current Actor samples moves in batches (obs/action/logp/old Critic value), rule seats move directly, historical snapshots batch by snapshot, optional search seats run MCTS. Transitions are recorded per seat and oracle step rewards are added.
2. **GAE / PPO update**: merge both seat streams → GAE per `(game,seat)` → advantage normalization → `--epochs` random-minibatch PPO (Actor surrogate + entropy; Critic MSE; KL early stop).
3. **Weight sync**: copy learner Actor/Critic parameters and BatchNorm buffers to CPU rollout copies.
4. **Historical pool**: every `--pool-every` updates snapshot the current Actor into recent/archive.
5. **Checkpoint & eval**: full checkpoint every `--snapshot-every` updates; per-update `train_metrics.csv`; periodic greedy rule-agent and low-frequency Rapfi evaluation append CSVs and refresh eval/training curves.

## Outputs

- `<out>/actor.pt`, `<out>/critic.pt`, `<out>/opt.pt` — PPO Actor/Critic/optimizer checkpoints
- `<out>/meta.txt` — `update / seed / lr / ent / oracle_reward / oracle_coef / channels / blocks / value_hidden`
- `<out>/hist_pool/` — `pool_meta.txt` + `recent_*_actor.pt` / `archive_*_actor.pt`
- `<out>/train_metrics.csv` — per-update training metrics (`update,wall_secs,learn_secs,games,train_samples,avg_plies,pure_games,hist_games,rule_games,search_games,lr,entropy,vloss,approx_kl,clip_frac,pg_loss,black_wins,white_wins,draws`)
- `<out>/eval_vs_greedy.csv`, `<out>/eval_vs_rapfi.csv` — greedy comparison and external Rapfi evaluation logs (`update,minutes,timestamp,label,games,wins,draws,losses,score,avg_plies`)
- `<out>/eval_snapshots/u<N>/actor.pt` — greedy evaluation snapshots
- `<out>/eval_curves.png` — evaluation curves (greedy + Rapfi) rendered by `tools/plot_eval.py` / `scripts/auto_plot.sh`
- `<out>/train_curves.png` — training curves (loss / entropy / KL / clip / avg plies / opponent mix) rendered by `tools/plot_train.py`

## Layout

```
src/
  gomoku/        rules, features, built-in rule agents (greedy / blocker / random)
  algo/          batched MCTS, PPO rollout/GAE, Actor eval, Rapfi bridge;
                 legacy AlphaZero selfplay/arena/replay kept for MCTS search opponent & tests
  torch_nn/      PPO Actor/Critic, PPO learner, tensor bridge, eval/checkpoints;
                 legacy GomokuNet/trainer kept for MCTS search opponent & tests
  train_main.cpp PPO training entry
  eval_main.cpp  standalone PPO Actor evaluation entry
tests/           gtest suite (30 tests)
tools/           plot_eval.py (CSV -> PNG curves)
scripts/         run_cuda_linux.sh / run_cuda.bat / run_cpu_mac.sh / auto_plot.sh / stop scripts
.github/workflows/ci.yml  Linux/macOS/Windows build, test and PPO smoke test
```

## Notes

- **Local CPU 64×4**: the residual CNN is heavy on a dual-core CPU; the local recipe uses `--threads 2 --torch-threads 1 --games 32 --epochs 1 --lr 1.1e-4 --snapshot-every 50` and `OMP_NUM_THREADS=1`, with `scripts/auto_plot.sh ckpt_ppo64` refreshing curves.
- **GPU**: switch to `--backend cuda` and scale `--threads 16 --games 768 --mb 2048`; all other training details are identical.
- **Old AlphaZero checkpoints are incompatible**: `ckpt_gomoku64/model.pt` is the old single-network AlphaZero format and cannot be resumed as a PPO `actor.pt/critic.pt`; PPO uses a fresh output directory.
- **Rapfi eval**: early `eval_vs_rapfi.csv` scores will likely stay near 0 (Rapfi at 300ms/move is very strong); watch the trend over long PPO runs.
