# PerfectGomokuCPP

[![CI](https://github.com/esrrhs/PerfectGomokuCPP/actions/workflows/ci.yml/badge.svg)](https://github.com/esrrhs/PerfectGomokuCPP/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](CMakeLists.txt)
[![LibTorch](https://img.shields.io/badge/LibTorch-PyTorch%20C%2B%2B-EE4C2C.svg)](https://pytorch.org/cppdocs/)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](.github/workflows/ci.yml)

纯 C++20 + LibTorch 实现的 15×15 无禁手五子棋 AI，采用 On-policy PPO Actor-Critic（残差 CNN）、历史对手池联赛与完美信息 oracle 差分奖励进行训练。

[English README](README.md)

> 状态：`PPO Actor-Critic + 历史对手池联赛 + 完美信息 oracle 差分奖励 + 低频外部 Rapfi 评估`。旧的 AlphaZero MCTS 自对弈代码保留在库中（`model.h/trainer.h/selfplay.h/arena.h`，也是可选 MCTS 搜索对手的基础），但主训练入口 `perfectgomoku_train` 已完全切换为 PPO。

## 功能特性

- **棋盘与规则**（`src/gomoku/board.*`）：15×15 无禁手，横竖斜连续 ≥5 子胜，满盘和棋；增量判胜与合法点生成。
- **状态特征**（`src/gomoku/features.*`）：从当前行棋方视角编码 3 个 `15×15` 平面——己方棋子、对方棋子、对手上一步（one-hot）。
- **PPO 模型**（`src/torch_nn/ppo_models.*`）：独立的 **Actor**（策略，225 logits，非法点 mask 为 `-1e9`）与 **Critic**（局面价值），均为残差 CNN（默认 `64×4`，策略/价值头最终线性层零初始化，初始策略对合法点均匀、初始价值为 0）。
- **PPO 训练器**（`src/torch_nn/ppo_learner.*`）：独立 Adam（actor/critic）；策略裁剪 surrogate + 熵正则、critic MSE、actor/critic 梯度裁剪（`0.5 / 5.0`）；固定 `lr` 与 `ent`，按 epoch 平均近似 KL 提前停止（`> 1.5 × --target-kl`）；每轮从 `--mb` 切 minibatch，`--epochs` 轮。
- **Rollout / 联赛**（`src/algo/rollout.*`）：`--threads` 个并发 rollout worker，所有活跃棋局按座位（黑/白两条轨迹流）推进；每局按概率选择：
  - `--historical-prob`（默认 0.2）：一个座位对战历史池冻结 Actor 快照（70% recent 滚动池 / 30% archive 几何归档）；
  - `--rule-opponent-prob`（默认 0.15）：一个座位对战规则 Agent（`greedy` 窗口棋型打分）；
  - `--search-opp-prob`（默认 0）：一个座位对战 MCTS 搜索对手（可用 `--search-opp-sims` 设置模拟次数）；
  - 其余为纯自对弈（双方当前网络）。
  历史/规则/搜索座位只走棋、不产生训练样本；当前网络两个座位都会记录样本（按 `(game, seat)` 分离轨迹，GAE 在同一座位内链式回溯）。`--pool-every` 轮末把当前 Actor 推入池：recent 环形池（`--pool-size`）与几何归档 archive（`--archive-size`，2 的幂/每 100 轮）；池随检查点保存/恢复（`hist_pool/`）。
- **完美信息 oracle 奖励**（基于“距离成五最少空位”的差分奖励）：对每个座位计算 `dist = 任意未被对手封堵的 5 连窗口中最少空位数`，`adv(seat) = dist(seat) - dist(opponent)`；每步走子后该座位获得 `(lastAdv - curAdv) × --oracle-coef`（默认 0.2）的差分密集奖励；终局再叠加 `+1/-1/0`。
- **GAE / PPO 目标**（`src/algo/ppo.*`、`src/torch_nn/tensor_bridge.*`）：`gamma=1.0`、`lambda=0.95`；按 `gameId`（每局每座位唯一）链式计算 GAE；全局优势归一化；策略交叉熵变为 PPO clipped surrogate + 熵奖励，critic 为 `0.5 * vfCoef * (v-ret)^2`（`vfCoef=0.5`）。
- **周期评测与曲线**：
  - 训练进度对比：每 `--eval-every` 轮（本地配方 50）异步让当前 Actor 贪心 argmax 对战 **greedy 规则 Agent**（`--eval-games 100`，黑白互换、无搜索），写 `eval_vs_greedy.csv` 并保存 `eval_snapshots/u<N>/actor.pt`；
  - 外部强力基准：每 `--external-eval-every` 轮（本地配方 250，低频）让当前 Actor 贪心 argmax 对战外部强力引擎 **Rapfi**（NNUE，Piskvork 协议子进程，默认 300ms/步，`--external-eval-games 30`），写 `eval_vs_rapfi.csv`；
  - 训练指标：每轮追加写入 `train_metrics.csv`（loss、entropy、KL、clip frac、平均步数、对手分布等）；
  - `scripts/auto_plot.sh` 监听这些 CSV，自动刷新 `eval_curves.png`（greedy + Rapfi 对比）与 `train_curves.png`（自身训练曲线）。
- **检查点**：`actor.pt`、`critic.pt`、`opt.pt`、`meta.txt`、`hist_pool/`；`--resume <dir>` 恢复模型/优化器/历史池并从 `meta.update + 1` 继续。训练不会自动停止，持续到 `--updates` 指定的**最终轮次编号**（默认 100000，可设很大）或手动停止。
- **测试与 CI**：30 个 gtest 用例覆盖棋盘/特征/MCTS/旧组件/PPO 模型/PPO learner/GAE/rollout 联赛/Actor 评测；GitHub Actions 在 Linux/macOS/Windows 上编译测试并执行 PPO 训练/评测/续训端到端冒烟测试。

## 构建

```bash
# 依赖：CMake >= 3.12、C++20 编译器、LibTorch（PyTorch C++ 库）
export CMAKE_PREFIX_PATH=$(python3 -c "import torch; print(torch.utils.cmake_prefix_path)")
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure   # 30 项单测
```

运行需让动态链接器能找到 LibTorch：

```bash
export DYLD_LIBRARY_PATH=$(python3 -c "import os,torch;print(os.path.join(os.path.dirname(torch.__file__),'lib'))"):$DYLD_LIBRARY_PATH   # macOS
export LD_LIBRARY_PATH=$(python3 -c "import os,torch;print(os.path.join(os.path.dirname(torch.__file__),'lib'))"):$LD_LIBRARY_PATH     # Linux
```

## 训练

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

> 本地 CPU 配方说明：早先用 64×4 + `--games 32 --mb 2048` 时每轮只产生约 850 个样本、仅 1 个梯度步（KL≈0.002），网络在 `u4000` 后反而退化且始终赢不了 greedy。现在改成 **32×3** 的小网络换取更大的批量：`--games 512` 每轮约 3.6 万样本、`--mb 2048` × `--epochs 2` 约 36 个梯度步；每局前 4 手随机开局（`--random-open-plies 4`），使训练分布与随机开局评测一致；oracle 差分系数 0.05、历史池 0.15、greedy 规则对手 0.30（防守老师）。greedy 与 Rapfi 只用于周期性外部评估，不参与训练对局。算法与超参（PPO/GAE/联赛/oracle）保持不变，只改本地训练规模。

CUDA 机器上可换成 `--backend cuda --threads 16 --games 768 --mb 2048`；GPU 只加速学习/推理，训练算法与 CPU 完全一致。注意 `--updates` 是最终轮次编号（续训时从 `meta.txt` 的 update + 1 继续）。

续训只需重复同一命令并加 `--resume ckpt_ppo32`（历史池、优化器、轮次自动恢复）；`--resume` 目录中需有 `actor.pt/critic.pt/opt.pt/meta.txt`。

## 独立评测

```bash
# 对规则 Agent（贪心 argmax，无 MCTS）
./build/perfectgomoku_eval --ckpt ckpt_ppo64 --games 100 --opponent greedy
# 对另一检查点
./build/perfectgomoku_eval --ckpt ckpt_ppo64 --games 100 --opponent ckpt --opp-ckpt other_ckpt
# 对外部 Rapfi（需安装于 .external/rapfi_dist/）
./build/perfectgomoku_eval --ckpt ckpt_ppo64 --games 30 --opponent rapfi \
    --engine-dir .external/rapfi_dist --turn-ms 300
# 追加到 CSV（格式与自动评测一致）
./build/perfectgomoku_eval --ckpt ckpt_ppo64 --games 100 --opponent greedy \
    --csv ckpt_ppo64/eval_manual.csv --update 999
```

## 训练细节

| 项目 | 实现 |
|---|---|
| 学习算法 | On-policy PPO Actor-Critic（独立 Actor/Critic + 独立 Adam） |
| GAE | `gamma=1.0`, `lambda=0.95`，按座位轨迹流链式回溯，全局优势归一化 |
| PPO | `clip=0.2`，`ent=0.03`（恒定），`epochs=2/1`，`mb=2048`，`target-kl=0.03`，KL 早停阈值 `1.5×target_kl`，actor/critic 梯度裁剪 `0.5/5.0`，`vf_coef=0.5` |
| lr | 恒定常数（默认 `3e-4`，本地长时间配方 `1.1e-4`），无余弦退火/无课程开关 |
| 历史对手池 | recent 滚动池 + 几何归档 archive（每 `--pool-every` 轮保存 Actor 快照；70%/30% 采样；默认 `20%/15%/0%` 历史/规则/搜索对手） |
| Oracle 密集奖励 | 完美信息“距离成五最少空位”差分优势奖励，系数恒定 `0.2` |
| 评测 | 规则 Agent（greedy 贪心 argmax、无搜索）周期对比 + 低频外部 Rapfi 评测；同时记录 `train_metrics.csv` 训练曲线并自动绘图 |
| 检查点 | `actor.pt` / `critic.pt` / `opt.pt` / `meta.txt` / `hist_pool/`；续训恢复优化器与历史池 |

### 主要参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--updates` | 100000 | 最终轮次编号（绝对值）；续训从 meta.update+1 开始 |
| `--start-update` | 1 | 显式指定起始轮次（覆盖 meta） |
| `--games` | 768 | 每次 rollout 生成的棋局数 |
| `--threads` | CPU 逻辑核数(1..16) | rollout 并发线程数 |
| `--torch-threads` | 1 | LibTorch 算子线程数（配合 `OMP_NUM_THREADS=1`） |
| `--channels` / `--blocks` / `--value-hidden` | 64 / 4 / 128 | Actor/Critic 残差 CNN 配置 |
| `--epochs` / `--mb` | 2 / 2048 | PPO 每轮 epoch 数与 minibatch 大小 |
| `--lr` / `--clip` / `--ent` | 3e-4 / 0.2 / 0.03 | PPO 恒定超参 |
| `--gamma` / `--lambda` / `--target-kl` | 1.0 / 0.95 / 0.03 | GAE 与 KL 早停 |
| `--oracle-reward` / `--no-oracle-reward` / `--oracle-coef` | 开 / — / 0.2 | 完美信息 oracle 差分密集奖励 |
| `--pool-size` / `--archive-size` / `--pool-every` | 16 / 16 / 20 | 历史对手池规模与快照频率 |
| `--historical-prob` / `--rule-opponent-prob` / `--search-opp-prob` | 0.2 / 0.15 / 0.0 | 联赛对手概率（搜索对手即 MCTS 座位） |
| `--search-opp-sims` | 60 | 可选 MCTS 搜索对手每题模拟次数 |
| `--seed` / `--out` / `--resume` | 1 / ckpt_long / 空 | 随机种子、输出目录、续训目录 |
| `--snapshot-every` | 50 | 每 N 轮保存完整检查点（默认 50） |
| `--eval-every` / `--eval-games` | 50 / 100 | 对 greedy 规则 Agent 的对比评测频率/局数（`--eval-sync` 可改同步，0 关闭） |
| `--eval-csv` / `--eval-save-dir` / `--eval-max-snapshots` | 自动 | 评测 CSV、快照目录及历史快照保留数（0 不清理） |
| `--metrics-csv` | `<out>/train_metrics.csv` | 每轮训练指标记录文件 |
| `--external-eval-every` / `--external-eval-games` / `--external-eval-turn-ms` | 500 / 30 / 300 | 对 Rapfi 的低频评测设置（0 关闭） |
| `--external-engine-dir` / `--external-engine-exe` | `.external/rapfi_dist` / `pbrain-rapfi` | Rapfi 可执行文件/配置/权重目录与名字 |
| `--backend` | cpu | `cpu` / `cuda` / `mps`（仅 Apple Silicon） |

## 外部强力模型：Rapfi

- [Rapfi](https://github.com/dotb1ue/rapfi) 是 Gomocup 冠军级开源五子棋引擎（GPL v3），使用 Alpha-Beta + NNUE 网络权重；权重来自 [rapfi-networks](https://github.com/dotb1ue/rapfi-networks)（CC0）。
- 本项目通过 Piskvork 协议子进程与其对弈（[external_engine.cpp](src/algo/external_engine.cpp)），只用于**低频评估**，不参与训练、也不随仓库分发。安装位置为 `.external/rapfi_dist/`（已加入 `.gitignore`）：`pbrain-rapfi`、`config.toml`（`coord_conversion_mode = "none"`）及网络权重。
- 若未安装 Rapfi：训练仍可继续（设置 `--external-eval-every 0` 即可关闭外部评测）；训练联赛中的 greedy 规则对手不受影响。

## 训练循环

1. **Rollout**：`--games` 盘棋在各 rollout 线程中同步推进；当前 Actor 批量采样落子（记录 obs/action/logp/旧 Critic 价值），规则 Agent 直接走子，历史快照按快照分组批处理，搜索对手走 MCTS。按座位记录样本，并累加 oracle 差分奖励。
2. **GAE / PPO 更新**：合并两座位样本 → 按 `(game,seat)` 链式计算 GAE → 优势归一化 → `--epochs` 轮随机 minibatch PPO（Actor surrogate + entropy；Critic MSE；KL 早停）。
3. **同步权重**：将 learner 的 Actor/Critic 参数与 BatchNorm buffer 同步到 CPU rollout 副本。
4. **历史池**：每 `--pool-every` 轮保存当前 Actor 快照到 recent/archive。
5. **检查点与评测**：每 `--snapshot-every` 轮保存完整检查点；每轮写 `train_metrics.csv`；周期对 greedy 规则 Agent 与低频 Rapfi 评测并追加 CSV，自动刷新评估曲线和训练曲线。

## 输出文件

- `<out>/actor.pt`、`<out>/critic.pt`、`<out>/opt.pt` — PPO Actor/Critic/优化器检查点
- `<out>/meta.txt` — `update / seed / lr / ent / oracle_reward / oracle_coef / channels / blocks / value_hidden`
- `<out>/hist_pool/` — `pool_meta.txt` + `recent_*_actor.pt` / `archive_*_actor.pt`
- `<out>/train_metrics.csv` — 每轮训练指标（`update,wall_secs,learn_secs,games,train_samples,avg_plies,pure_games,hist_games,rule_games,search_games,lr,entropy,vloss,approx_kl,clip_frac,pg_loss,black_wins,white_wins,draws`）
- `<out>/eval_vs_greedy.csv`、`<out>/eval_vs_rapfi.csv` — greedy 对比与 Rapfi 外部评测记录（`update,minutes,timestamp,label,games,wins,draws,losses,score,avg_plies`）
- `<out>/eval_snapshots/u<N>/actor.pt` — greedy 评测快照
- `<out>/eval_curves.png` — 评估对比曲线（greedy + Rapfi，由 `tools/plot_eval.py` / `scripts/auto_plot.sh` 渲染）
- `<out>/train_curves.png` — 训练曲线（loss / entropy / KL / clip / avg plies / 对手分布，由 `tools/plot_train.py` 渲染）

## 文件结构

```
src/
  gomoku/        规则与特征、内置规则 Agent（greedy / blocker / random）
  algo/          批处理 MCTS、PPO rollout/GAE、Actor 评测、Rapfi 协议桥；
                 另保留旧 AlphaZero selfplay/arena/replay 供 MCTS 搜索对手与单测使用
  torch_nn/      PPO Actor/Critic、PPO learner、tensor bridge、评测/检查点；
                 另保留旧 GomokuNet/trainer 供 MCTS 搜索对手与单测使用
  train_main.cpp PPO 训练主循环
  eval_main.cpp  PPO Actor 独立评测入口
tests/           gtest 单测（棋盘/特征/MCTS/PPO 等 30 项）
tools/           plot_eval.py（CSV → PNG 曲线）
scripts/         run_cuda_linux.sh / run_cuda.bat / run_cpu_mac.sh / auto_plot.sh / stop 脚本
.github/workflows/ci.yml  Linux/macOS/Windows 构建、测试与 PPO 冒烟
```

## 小贴士

- **本地 CPU 64×4**：残差 CNN 64×4 在双核 CPU 上学习阶段较慢；本地配方采用 `--threads 2 --torch-threads 1 --games 32 --epochs 1 --lr 1.1e-4 --snapshot-every 50`，并设置 `OMP_NUM_THREADS=1`，用 `scripts/auto_plot.sh ckpt_ppo64` 自动刷新曲线。
- **GPU**：换 `--backend cuda` 后可把 `--threads 16 --games 768 --mb 2048` 放大；其余训练细节不变。
- **不兼容旧 AlphaZero 检查点**：`ckpt_gomoku64` 中的 `model.pt` 是旧 AlphaZero 单网络格式，不能作为 PPO 的 `actor.pt/critic.pt` 续训；PPO 使用新的输出目录。
- **外部 Rapfi**：`eval_vs_rapfi.csv` 初始几批评测分数大概率接近 0（Rapfi 即使每步 300ms 也很强），随着 PPO 训练后期再看趋势。
