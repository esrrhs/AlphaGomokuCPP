// PerfectGomokuCPP — 15x15 Gomoku AlphaZero-style self-play training entry.
//
// Loop per update:
//   1. Batched self-play games with the current network (MCTS visit targets)
//   2. Push positions into the replay buffer and run gradient steps on
//      policy cross-entropy + value MSE (with random D4 symmetry augmentation)
//   3. Periodic arena evaluation vs a built-in baseline (greedy / random)
//   4. Save model.pt + meta.txt (and optional timestamped snapshots)
//
// Example:
//   perfectgomoku_train --updates 200 --games 64 --sims 128 --out ckpt_gomoku
#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "algo/arena.h"
#include "algo/replay.h"
#include "algo/selfplay.h"
#include "torch_nn/batch_eval.h"
#include "torch_nn/checkpoint.h"
#include "torch_nn/model.h"
#include "torch_nn/trainer.h"

namespace {

struct Args {
    int updates = 200;
    int games = 64;
    int sims = 128;
    float cPuct = 1.5f;
    float dirichletAlpha = 0.3f;
    float dirichletEps = 0.25f;
    int tempMoves = 12;
    int maxPlies = gomoku::kCells;
    int batchSize = 256;
    int trainSteps = 0;  // 0 = auto from fresh samples, epochs and batch size
    int epochs = 1;
    float lr = 1e-3f;
    float weightDecay = 1e-4f;
    float valueCoef = 1.0f;
    float gradClip = 5.0f;
    size_t bufferSize = 100000;
    int channels = 64;
    int blocks = 4;
    int valueHidden = 128;
    uint64_t seed = 1;
    std::string out = "ckpt_gomoku";
    std::string resume;
    std::string backend = "cpu";
    int torchThreads = 1;
    int evalEvery = 10;
    int evalGames = 10;
    int evalSims = 32;
    std::string evalOpponents = "random,blocker,greedy";
    float stopGreedyScore = 0.0f;  // >0: stop once eval score vs greedy reaches this
    int stopGreedyConfirm = 1;     // consecutive greedy evals needed to stop
    int snapshotEvery = 0;
    bool augment = true;
};

void parseArgs(int argc, char** argv, Args& a) {
    auto argStr = [&](const char* key, const std::string& def) -> std::string {
        const std::string k = key;
        // Last occurrence wins so launch scripts can append user overrides.
        for (int i = argc - 2; i >= 1; --i) {
            if (k == argv[i]) return argv[i + 1];
        }
        return def;
    };
    auto argInt = [&](const char* key, int def) {
        return std::atoi(argStr(key, std::to_string(def)).c_str());
    };
    auto argFloat = [&](const char* key, float def) {
        return static_cast<float>(std::atof(argStr(key, std::to_string(def)).c_str()));
    };
    auto hasFlag = [&](const char* key) {
        for (int i = 1; i < argc; ++i) {
            if (std::string(key) == argv[i]) return true;
        }
        return false;
    };

    a.updates = argInt("--updates", a.updates);
    a.games = argInt("--games", a.games);
    a.sims = argInt("--sims", a.sims);
    a.cPuct = argFloat("--c-puct", a.cPuct);
    a.dirichletAlpha = argFloat("--dirichlet-alpha", a.dirichletAlpha);
    a.dirichletEps = argFloat("--dirichlet-eps", a.dirichletEps);
    a.tempMoves = argInt("--temp-moves", a.tempMoves);
    a.maxPlies = argInt("--max-plies", a.maxPlies);
    a.batchSize = argInt("--mb", argInt("--batch-size", a.batchSize));
    a.trainSteps = argInt("--steps", a.trainSteps);
    a.epochs = argInt("--epochs", a.epochs);
    a.lr = argFloat("--lr", a.lr);
    a.weightDecay = argFloat("--weight-decay", a.weightDecay);
    a.valueCoef = argFloat("--value-coef", a.valueCoef);
    a.gradClip = argFloat("--grad-clip", a.gradClip);
    a.bufferSize = static_cast<size_t>(std::max(1, argInt("--buffer", static_cast<int>(a.bufferSize))));
    a.channels = argInt("--channels", a.channels);
    a.blocks = argInt("--blocks", a.blocks);
    a.valueHidden = argInt("--value-hidden", a.valueHidden);
    a.seed = std::stoull(argStr("--seed", std::to_string(a.seed)));
    a.out = argStr("--out", a.out);
    a.resume = argStr("--resume", a.resume);
    a.backend = argStr("--backend", a.backend);
    a.torchThreads = argInt("--torch-threads", a.torchThreads);
    a.evalEvery = argInt("--eval-every", a.evalEvery);
    a.evalGames = argInt("--eval-games", a.evalGames);
    a.evalSims = argInt("--eval-sims", a.evalSims);
    a.evalOpponents = argStr("--eval-opponents", a.evalOpponents);
    a.stopGreedyScore = argFloat("--stop-greedy-score", a.stopGreedyScore);
    a.stopGreedyConfirm = argInt("--stop-greedy-confirm", a.stopGreedyConfirm);
    a.snapshotEvery = argInt("--snapshot-every", a.snapshotEvery);
    if (hasFlag("--no-augment")) a.augment = false;
}

std::string fmt(double v, int prec) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(prec) << v;
    return os.str();
}

void appendEvalCsv(const std::string& path, int update, const algo::ArenaResult& res) {
    std::ofstream f(path, std::ios::app);
    f << update << "," << res.games << "," << res.wins << "," << res.draws << ","
      << res.losses << "," << std::fixed << std::setprecision(4) << res.score << ","
      << res.avgPlies << "\n";
}

struct EvalOpponent {
    std::string name;
    algo::OpponentKind kind;
    std::string csvPath;
};

std::string trim(const std::string& s) {
    const auto begin = s.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) return "";
    const auto end = s.find_last_not_of(" \t\r\n");
    return s.substr(begin, end - begin + 1);
}

// Parses a comma-separated opponent list such as "random,greedy".
bool parseEvalOpponents(const std::string& spec, const std::string& outDir,
                        std::vector<EvalOpponent>& out) {
    out.clear();
    size_t start = 0;
    while (start <= spec.size()) {
        const size_t comma = spec.find(',', start);
        const std::string token =
            trim(spec.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
        if (!token.empty()) {
            algo::OpponentKind kind;
            if (token == "random") {
                kind = algo::OpponentKind::Random;
            } else if (token == "blocker") {
                kind = algo::OpponentKind::Blocker;
            } else if (token == "greedy") {
                kind = algo::OpponentKind::Greedy;
            } else {
                std::cerr << "unknown eval opponent: " << token
                          << " (supported: random, blocker, greedy)" << std::endl;
                return false;
            }
            EvalOpponent e;
            e.name = token;
            e.kind = kind;
            e.csvPath = outDir + "/eval_vs_" + token + ".csv";
            out.push_back(e);
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return !out.empty();
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    parseArgs(argc, argv, a);

    try {
        torch::set_num_threads(std::max(1, a.torchThreads));
        torch::Device device(a.backend);

        std::filesystem::create_directories(a.out);

        torch_nn::ModelConfig mcfg;
        mcfg.channels = a.channels;
        mcfg.blocks = a.blocks;
        mcfg.valueHidden = a.valueHidden;

        int startUpdate = 1;
        torch_nn::CheckpointMeta meta;
        if (!a.resume.empty()) {
            if (!torch_nn::readMeta(a.resume, meta)) {
                std::cerr << "cannot read " << a.resume << "/meta.txt" << std::endl;
                return 1;
            }
            if (meta.config.channels != mcfg.channels || meta.config.blocks != mcfg.blocks ||
                meta.config.valueHidden != mcfg.valueHidden) {
                std::cerr << "[warn] resume overrides network arch: channels " << mcfg.channels
                          << "->" << meta.config.channels << ", blocks " << mcfg.blocks << "->"
                          << meta.config.blocks << ", value_hidden " << mcfg.valueHidden << "->"
                          << meta.config.valueHidden << std::endl;
            }
            mcfg = meta.config;
            startUpdate = static_cast<int>(meta.update) + 1;
        }

        torch_nn::GomokuNet net(mcfg);
        if (!a.resume.empty() && !torch_nn::loadCheckpoint(net, a.resume)) {
            return 1;
        }
        net->to(device);

        std::vector<EvalOpponent> evalOpponents;
        if (a.evalEvery > 0 &&
            !parseEvalOpponents(a.evalOpponents, a.out, evalOpponents)) {
            return 1;
        }
        bool hasGreedyEval = false;
        for (const auto& opp : evalOpponents) {
            if (opp.kind == algo::OpponentKind::Greedy) hasGreedyEval = true;
        }
        if (a.stopGreedyScore > 0.0f && !hasGreedyEval) {
            std::cerr << "--stop-greedy-score requires greedy in --eval-opponents"
                      << std::endl;
            return 1;
        }

        std::mt19937_64 rng(a.seed);

        algo::MCTSConfig spMcts;
        spMcts.simulations = a.sims;
        spMcts.cPuct = a.cPuct;
        spMcts.dirichletAlpha = a.dirichletAlpha;
        spMcts.dirichletEps = a.dirichletEps;
        spMcts.addRootNoise = true;

        algo::SelfPlayConfig spCfg;
        spCfg.games = a.games;
        spCfg.mcts = spMcts;
        spCfg.tempMoves = a.tempMoves;
        spCfg.maxPlies = a.maxPlies;
        algo::SelfPlayRunner runner(spCfg);

        torch_nn::NeuralEvaluator neural(net, device);

        torch_nn::TrainConfig tcfg;
        tcfg.lr = a.lr;
        tcfg.weightDecay = a.weightDecay;
        tcfg.valueCoef = a.valueCoef;
        tcfg.gradClip = a.gradClip;
        tcfg.batchSize = a.batchSize;
        tcfg.augment = a.augment;
        torch_nn::Trainer trainer(net, tcfg, device);

        algo::ReplayBuffer buffer(a.bufferSize);

        for (const auto& opp : evalOpponents) {
            const bool hasData = std::filesystem::exists(opp.csvPath) &&
                                 std::filesystem::file_size(opp.csvPath) > 0;
            if (!hasData) {
                std::ofstream f(opp.csvPath);
                f << "update,games,wins,draws,losses,score,avg_plies\n";
            }
        }

        std::cout << "PerfectGomokuCPP train: updates=[" << startUpdate << ", "
                  << (startUpdate + a.updates - 1) << "] games=" << a.games
                  << " sims=" << a.sims << " arch=" << mcfg.channels << "x" << mcfg.blocks
                  << " value_hidden=" << mcfg.valueHidden << " device=" << a.backend
                  << " threads=" << a.torchThreads << " buffer=" << a.bufferSize
                  << (a.resume.empty() ? "" : (" resume=" + a.resume)) << std::endl;

        const int lastUpdate = startUpdate + a.updates - 1;
        int greedyPassStreak = 0;
        for (int update = startUpdate; update <= lastUpdate; ++update) {
            const auto t0 = std::chrono::steady_clock::now();

            algo::SelfPlayStats spStats;
            auto samples = runner.generate(neural, rng, &spStats);
            const int newPositions = static_cast<int>(samples.size());
            buffer.add(samples);

            int steps = a.trainSteps;
            if (steps <= 0) {
                steps = std::max(1, static_cast<int>(std::ceil(
                                        static_cast<double>(newPositions) * a.epochs / a.batchSize)));
            }
            double policyLoss = 0.0, valueLoss = 0.0, totalLoss = 0.0;
            for (int s = 0; s < steps; ++s) {
                const auto st = trainer.trainStep(buffer, rng);
                policyLoss += st.policyLoss;
                valueLoss += st.valueLoss;
                totalLoss += st.totalLoss;
            }
            policyLoss /= steps;
            valueLoss /= steps;
            totalLoss /= steps;

            const double secs =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "[u" << std::setw(5) << std::setfill('0') << update << std::setfill(' ')
                      << "] sp games=" << spStats.games << " pos=" << newPositions
                      << " B/W/D=" << spStats.blackWins << "/" << spStats.whiteWins << "/"
                      << spStats.draws << " plies=" << fmt(spStats.avgPlies, 1)
                      << " buf=" << buffer.size() << " steps=" << steps
                      << " loss(p=" << fmt(policyLoss, 3) << " v=" << fmt(valueLoss, 3)
                      << " tot=" << fmt(totalLoss, 3) << ") time=" << fmt(secs, 2) << "s ("
                      << fmt(newPositions / std::max(secs, 1e-6), 0) << " pos/s)" << std::endl;

            bool stopRequested = false;
            if (a.evalEvery > 0 && (update % a.evalEvery == 0 || update == lastUpdate)) {
                for (const auto& opp : evalOpponents) {
                    algo::ArenaConfig acfg;
                    acfg.games = a.evalGames;
                    acfg.maxPlies = a.maxPlies;
                    acfg.neuralMcts.simulations = a.evalSims;
                    acfg.neuralMcts.cPuct = a.cPuct;
                    acfg.neuralMcts.addRootNoise = false;
                    algo::Arena arena(acfg);
                    const auto res = arena.play(neural, nullptr, opp.kind, rng);
                    appendEvalCsv(opp.csvPath, update, res);
                    std::cout << "    [eval u" << update << "] vs " << opp.name
                              << " games=" << res.games << " W/D/L=" << res.wins << "/"
                              << res.draws << "/" << res.losses
                              << " score=" << fmt(res.score, 3)
                              << " avg_plies=" << fmt(res.avgPlies, 1) << std::endl;
                    if (opp.kind == algo::OpponentKind::Greedy &&
                        a.stopGreedyScore > 0.0f) {
                        if (res.score >= a.stopGreedyScore) {
                            ++greedyPassStreak;
                        } else {
                            greedyPassStreak = 0;
                        }
                        const int need = std::max(1, a.stopGreedyConfirm);
                        if (greedyPassStreak >= need) {
                            stopRequested = true;
                            std::cout << "    [stop] greedy score " << fmt(res.score, 3)
                                      << " >= " << fmt(a.stopGreedyScore, 3)
                                      << " for " << greedyPassStreak << "/" << need
                                      << " consecutive evals at update " << update
                                      << std::endl;
                            break;
                        }
                    }
                }
            }

            if (a.snapshotEvery > 0 && update % a.snapshotEvery == 0) {
                const std::string snapDir =
                    a.out + "/snapshots/u" + std::to_string(update);
                torch_nn::saveCheckpoint(net, snapDir, update, a.sims, a.seed);
            }

            torch_nn::saveCheckpoint(net, a.out, update, a.sims, a.seed);
            if (stopRequested) break;
        }
    } catch (const std::exception& e) {
        std::cerr << "fatal: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
