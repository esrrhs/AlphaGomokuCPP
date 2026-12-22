# AlphaGomokuCPP

[![CI](https://github.com/esrrhs/AlphaGomokuCPP/actions/workflows/ci.yml/badge.svg)](https://github.com/esrrhs/AlphaGomokuCPP/actions/workflows/ci.yml)
[![Language](https://img.shields.io/badge/language-C%2B%2B20-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B20)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](https://github.com/esrrhs/AlphaGomokuCPP)

[**English**](README.md) | [**中文说明**](README_zh.md)

**AlphaGomokuCPP** 是一套纯 **C++20 + LibTorch** 的 **15×15 无禁手五子棋** AlphaZero 风格自对弈强化学习训练与评测系统。
工程结构（CMake + gtest、CPU/GPU 批处理、周期竞技场评测 + CSV/绘图、断点续训、CI 冒烟训练）参考兄弟项目 **[PerfectPaoCPP](https://github.com/esrrhs/PerfectPaoCPP)**，从三人不完全信息跑得快改造为双人完全信息棋类。

仓库不附带预训练权重，请自行训练得到 `ckpt_gomoku/model.pt`。

---

## 主要特性

- **规则引擎**（[board.h](src/gomoku/board.h)）：15×15 无禁手五子棋（连成五子及以上即胜），落子增量判胜并记录获胜连线、支持悔棋、满盘和棋、邻近候选点生成。
- **特征编码**（[features.h](src/gomoku/features.h)）：从当前行棋方视角编码 3 个平面——己方棋子、对方棋子、上一步落点；训练时在线使用全部 8 种 D4 二面体对称做数据增强。
- **搜索**（[mcts.h](src/algo/mcts.h)）：两阶段批处理 PUCT MCTS。一个批次内多盘棋同步推进，每步模拟把所有活跃棋局的叶子局面合并成**一次网络前向**。支持根节点 Dirichlet 噪声、温度采样、以访问次数作为策略目标、带终局判定的 negamax 价值回传。默认将扩展限制在已有棋子周围 `candidateRadius = 2` 的邻域（可在 `MCTSConfig` 调整），把小预算集中在相关着法并显著缩小树体（约 24 个子节点而不是最多 225 个）。
- **网络**（[model.h](src/torch_nn/model.h)）：残差 CNN，策略头输出 225 个 logits，价值头输出 tanh 标量。`--channels`、`--blocks`、`--value-hidden` 可调，默认 64 通道 / 4 残差块 / 128 价值隐藏层。
- **训练**（[trainer.h](src/torch_nn/trainer.h)、[selfplay.h](src/algo/selfplay.h)）：自对弈（混入历史对手池联赛）→ 环形回放池 → MCTS 访问策略交叉熵 + 终局结果 MSE；Adam + 权重衰减 + 梯度裁剪；每轮梯度步数可自动或固定。历史池参考兄弟项目实现为 **recent 滚动池 + 几何归档 archive**：每 `--pool-every` 轮保存当前网络快照，每局按 `--historical-prob` 概率让其中一个座位由冻结快照执子（仅记录当前模型座位的训练样本，对手贪心落子），避免只用单一当前对手造成“石头剪刀布”循环/遗忘；池随检查点保存与恢复（`hist_pool/`）。
- **评测**（[arena.h](src/algo/arena.h)）：三级内置基线天梯——**random**（随机）、**blocker**（能立即成五就赢、对手四连就挡，否则随机）、**greedy**（窗口棋型打分），另支持与另一检查点对战（`--opponent ckpt --opp-ckpt ...`）；全部黑白互换并使用批处理 MCTS。训练中每 `--eval-every` 轮自动评测内置对手；另外支持低频（`--external-eval-every`）调用外部强力引擎 **Rapfi**（NNUE 网络权重，通过 Piskvork 协议子进程对弈，独立安装于 `.external/rapfi_dist/`，不随仓库分发）写入 `eval_vs_rapfi.csv`。各对手 CSV 由 `tools/plot_eval.py` / `scripts/auto_plot.sh` 绘制曲线。
- **检查点**：`model.pt` + `meta.txt`（轮次、网络结构、模拟次数、随机种子）+ `hist_pool/`；`--resume` 自动恢复结构、历史池并从下一轮继续；可选快照；CSV 记录 + 训练期间自动刷新曲线图。
- **测试与 CI**：27 个 gtest 用例覆盖规则、特征、MCTS/自对弈/历史对手池/竞技场、网络与训练器；GitHub Actions 在 Linux/macOS/Windows 上编译测试，并执行训练/评测/续训端到端冒烟测试。

---

## 快速开始

```bash
pip install torch
export CMAKE_PREFIX_PATH=$(python -c "import torch; print(torch.utils.cmake_prefix_path)")
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure        # 27 项单测

# 起步训练（scripts/run_cpu_mac.sh 提供了更轻量的 CPU 配方）
./build/alphagomoku_train --updates 200 --games 16 --sims 64 --mb 128 \
    --out ckpt_gomoku \
    --eval-every 10 --eval-games 10 --eval-sims 32 \
    --eval-opponents random,blocker,greedy --snapshot-every 20

# 训练期间自动刷新曲线图（可选）
./scripts/auto_plot.sh ckpt_gomoku &

# 评测（--games 取偶数可保证黑白平衡）
./build/alphagomoku_eval --ckpt ckpt_gomoku --games 20 --sims 128 --opponent random
./build/alphagomoku_eval --ckpt ckpt_gomoku --games 20 --sims 128 --opponent blocker
./build/alphagomoku_eval --ckpt ckpt_gomoku --games 20 --sims 128 --opponent greedy
./build/alphagomoku_eval --ckpt ckpt_gomoku --games 20 --sims 128 \
    --opponent ckpt --opp-ckpt some_other_ckpt
# 外部强引擎 Rapfi（需先将其安装在 .external/rapfi_dist/）
./build/alphagomoku_eval --ckpt ckpt_gomoku --games 10 --sims 128 \
    --opponent rapfi --engine-dir .external/rapfi_dist --turn-ms 300
# 追加一行评测结果到 CSV（便于回填历史快照）
./build/alphagomoku_eval --ckpt ckpt_gomoku/snapshots/u300 --games 10 --sims 32 \
    --opponent random --csv ckpt_gomoku/eval_vs_random.csv --update 300

# 续训：结构从 meta.txt 读取，轮次自动从 update + 1 开始
./build/alphagomoku_train --updates 200 --games 16 --sims 64 --mb 128 \
    --out ckpt_gomoku --resume ckpt_gomoku

# 绘制各对手评测曲线（得分与平均对局步数）
python tools/plot_eval.py \
    --csv ckpt_gomoku/eval_vs_random.csv ckpt_gomoku/eval_vs_blocker.csv ckpt_gomoku/eval_vs_greedy.csv \
    --labels "vs random" "vs blocker" "vs greedy" --out ckpt_gomoku/eval_curves.png
```

Windows / Linux CUDA 启动脚本：[scripts/run_cuda.bat](scripts/run_cuda.bat)、[scripts/run_cuda_linux.sh](scripts/run_cuda_linux.sh)；停止脚本：[scripts/stop_all_linux.sh](scripts/stop_all_linux.sh)、[scripts/stop_mac.sh](scripts/stop_mac.sh)。

---

## 训练参数（常用）

| 参数 | 默认值 | 含义 |
| :--- | :--- | :--- |
| `--updates` | 200 | 训练轮数 |
| `--games` | 64 | 每轮自对弈局数（也是网络推理批宽） |
| `--sims` | 128 | 自对弈每步 MCTS 模拟次数 |
| `--c-puct` | 1.5 | PUCT 探索常数 |
| `--dirichlet-alpha` / `--dirichlet-eps` | 0.3 / 0.25 | 根节点 Dirichlet 噪声 |
| `--temp-moves` | 12 | 前 N 步温度 1 采样，之后贪心 |
| `--mb` | 256 | 训练 minibatch 大小 |
| `--steps` | 0 | 每轮梯度步数；0 = `ceil(新样本数 * epochs / mb)` |
| `--epochs` | 1 | `--steps 0` 时的样本遍历倍率 |
| `--lr` / `--weight-decay` | 1e-3 / 1e-4 | Adam 参数 |
| `--value-coef` / `--grad-clip` | 1.0 / 5.0 | 价值损失权重 / 梯度裁剪范数 |
| `--buffer` | 100000 | 回放池容量（默认样本约 110 MB 内存） |
| `--channels` / `--blocks` / `--value-hidden` | 64 / 4 / 128 | 网络结构 |
| `--no-augment` | 关 | 关闭随机 D4 对称增强 |
| `--eval-every` / `--eval-games` / `--eval-sims` | 10 / 10 / 32 | 周期竞技场评测（0 关闭） |
| `--eval-opponents` | `random,blocker,greedy` | 逗号分隔的评测对手列表，每个对手单独写 `eval_vs_<name>.csv` |
| `--pool-size` / `--archive-size` | 16 / 16 | 历史对手池：recent 滚动快照数 / 几何归档快照数 |
| `--pool-every` | 20 | 每 N 轮把当前网络加入历史池（0 关闭，需配合 `--historical-prob`） |
| `--historical-prob` | 0.2 | 每局自对弈中有多少比例对局让一个座位对战池中冻结快照 |
| `--external-eval-every` | 0（关闭） | 每 N 轮对 Rapfi 评测一次（例如 100，低频评估；0 关闭） |
| `--external-eval-games` / `--external-eval-sims` | 10 / 96 | 对外部引擎评测局数 / 我方 MCTS 模拟次数 |
| `--external-eval-turn-ms` | 300 | 外部引擎每步思考时间（毫秒，1 线程） |
| `--external-engine-dir` / `--external-engine-exe` | `.external/rapfi_dist` / `pbrain-rapfi` | Rapfi 可执行文件与配置/权重所在目录 |
| `--snapshot-every` | 0 | 每 N 轮保存 `<out>/snapshots/u<update>/` |
| `--backend` / `--torch-threads` | cpu / 1 | `cpu`、`cuda`、`mps`；PyTorch 算子线程数 |
| `--seed` | 1 | 随机种子 |
| `--max-plies` | 225 | 超过该步数按和棋处理（便于冒烟测试） |

`--resume <dir>` 从 `<dir>/meta.txt` 恢复网络结构、轮次与历史池（`hist_pool/`），并从 `update + 1` 继续。回放池与 Adam 动量不持久化，续训后重新累积。训练默认**不会自动停止**，会持续自对弈直到达到 `--updates` 或手动终止。

---

## 产物

- `<out>/model.pt` — 当前最新轮次网络权重
- `<out>/meta.txt` — `update`、`channels`、`blocks`、`value_hidden`、`sims`、`seed`
- `<out>/eval_vs_<anchor>.csv` — 各评测对手一行：`update,games,wins,draws,losses,score,avg_plies`（`random` / `blocker` / `greedy` / `rapfi`）
- `<out>/hist_pool/` — 历史对手池快照（`pool_meta.txt` + `recent_*.pt` / `archive_*.pt`），随续训恢复
- `<out>/eval_curves.png` — 由 `tools/plot_eval.py` / `scripts/auto_plot.sh` 渲染的得分与平均步数曲线
- `--snapshot-every > 0` 时的 `<out>/snapshots/u<N>/model.pt` 与 `meta.txt`

`score = (wins + 0.5 * draws) / games`。竞技场中偶数局神经网络执黑、奇数局执白，建议 `--games` 取偶数以保证黑白平衡。

---

## 目录结构

```
src/gomoku/      棋盘规则、特征/对称变换、内置对手（随机、贪心）
src/algo/        批处理 PUCT MCTS、自对弈/历史池联赛、竞技场、Rapfi 外部引擎协议桥、回放池
src/torch_nn/    残差策略价值网络、神经评估器、训练器、检查点
src/train_main.cpp   alphagomoku_train 入口
src/eval_main.cpp    alphagomoku_eval 入口
tests/           gtest 测试（board、features、mcts、model）
tools/           plot_eval.py（多 CSV 曲线绘制，支持去重与自动标签）
scripts/         macOS CPU / Linux CUDA / Windows CUDA 启动与停止脚本、auto_plot.sh
```

---

## 工作原理

1. **自对弈 / 联赛**：`--games` 盘棋同步推进，每局按 `--historical-prob` 决定是否让其中一个座位由历史池中的冻结快照执子（70% 取 recent 滚动池、30% 取 archive 归档；纯自对弈时双方都是当前网络）。每一步所有活跃棋局各自执行 `--sims` 次 PUCT 模拟，叶子按所需网络分组批处理前向。当前网络座位使用温度采样并记录训练样本（策略目标为根节点访问次数归一化，混入 Dirichlet 噪声）；历史快照座位贪心落子且不产生训练样本。每 `--pool-every` 轮把当前网络加入 recent 池，并在 2 的幂次/每 100 轮加入几何 archive。
2. **学习**：样本进入回放池，每轮随机抽取 minibatch 并随机做对称增强，最小化策略交叉熵（对访问次数分布）与 `--value-coef` × 价值 MSE（对最终胜负：从每个局面行棋方视角 +1 胜 / -1 负 / 0 和）。
3. **评测**：每 `--eval-every` 轮让当前网络与 `--eval-opponents` 中的各基线（`random` / `blocker` / `greedy`）进行黑白互换的批处理 MCTS 对局；每 `--external-eval-every` 轮额外与外部 Rapfi 引擎对弈少量局（通过 Piskvork 协议子进程，默认每步 300ms），写入 `eval_vs_rapfi.csv`。`scripts/auto_plot.sh` 监听这些 CSV，有新数据就重画 `eval_curves.png`，训练进程结束后退出。

---

## 小贴士

- **提升棋力**：提高 `--sims`（64 → 200 → 400），增加轮数和每轮局数。由于 `--games` 同时是推理批宽，增大局数能更充分利用 CPU/GPU。
- **GPU**：`--backend cuda --torch-threads 1 --games 128 --sims 128 --mb 512`（见 `scripts/run_cuda_linux.sh` / `scripts/run_cuda.bat`）。
- **64×4 + sims128 持续训练（历史池联赛 + 低频 Rapfi 评估）**（GPU 机器加 `--backend cuda`；因 32×2 权重形状不兼容，需要全新输出目录或同架构续训）：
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
  CUDA 上可把 `--games 128 --mb 512 --torch-threads 1` 放大。训练不会自动停止，会一直自对弈并周期性更新历史池、低频对 Rapfi 评估。Rapfi 为 GPL v3 外部引擎（权重 CC0），不随仓库分发；若未安装可把 `--external-eval-every` 设为 0。
- **CPU**：`--torch-threads` 保持 1–2；批处理自对弈已在多局之间摊薄网络开销。轻量 CPU 配方（`--channels 32 --blocks 2 --value-hidden 64 --games 12 --sims 32 --eval-sims 16`，见 `scripts/run_cpu_mac.sh`）单轮速度约为默认 64×4 的 10 倍。
- **冒烟 / CI**：`--channels 16 --blocks 1 --value-hidden 16 --max-plies 20 --sims 6` 在 CPU 上单轮远低于 1 秒。

---

## 参考文献

1. Silver, D. et al. *Mastering the game of Go without human knowledge*. Nature, 2017（AlphaZero）。
2. junxiaosong/AlphaZero_Gomoku — 五子棋 AlphaZero 参考实现。
3. [PerfectPaoCPP](https://github.com/esrrhs/PerfectPaoCPP) / PerfectDouCPP — 本项目沿用的 C++20 + LibTorch 训练工程结构。
4. 无禁手五子棋规则：15×15 棋盘，黑先，横竖斜连续五子及以上获胜。
