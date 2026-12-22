// AlphaGomokuCPP — 15x15 Gomoku AlphaZero-style self-play training entry.
//
// Loop per update:
//   1. Batched self-play / league games with the current network (MCTS visit
//      targets). A fraction of games faces frozen snapshots from a
//      hierarchical historical pool (recent ring + geometric archive) to
//      avoid cycling/collapse against a single evolving opponent.
//   2. Push positions into the replay buffer and run gradient steps on
//      policy cross-entropy + value MSE (with random D4 symmetry augmentation)
//   3. Periodic arena evaluation vs built-in baselines and an external strong
//      engine (low frequency)
//   4. Save model.pt + meta.txt + historical pool snapshots (optional
//      timestamped snapshots too)
//
// Example:
//   alphagomoku_train --updates 200 --games 64 --sims 128 --out ckpt_gomoku
#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "algo/arena.h"
#include "algo/external_engine.h"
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
    int snapshotEvery = 0;
    int poolSize = 16;          // recent rolling historical snapshots kept
    int archiveSize = 16;       // geometric long-term archive size
    int poolEvery = 20;         // add a snapshot every N updates
    float historicalProb = 0.2f;  // probability a self-play game faces the pool
    int externalEvalEvery = 0;  // 0 = disabled; e.g. 100 = every 100 updates
    int externalEvalGames = 10;
    int externalEvalSims = 96;
    int externalEvalTurnMs = 300;
    std::string externalEngineDir = ".external/rapfi_dist";
    std::string externalEngineExe = "pbrain-rapfi";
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
    a.snapshotEvery = argInt("--snapshot-every", a.snapshotEvery);
    a.poolSize = argInt("--pool-size", a.poolSize);
    a.archiveSize = argInt("--archive-size", a.archiveSize);
    a.poolEvery = argInt("--pool-every", a.poolEvery);
    a.historicalProb = argFloat("--historical-prob", a.historicalProb);
    a.externalEvalEvery = argInt("--external-eval-every", a.externalEvalEvery);
    a.externalEvalGames = argInt("--external-eval-games", a.externalEvalGames);
    a.externalEvalSims = argInt("--external-eval-sims", a.externalEvalSims);
    a.externalEvalTurnMs = argInt("--external-eval-turn-ms", a.externalEvalTurnMs);
    a.externalEngineDir = argStr("--external-engine-dir", a.externalEngineDir);
    a.externalEngineExe = argStr("--external-engine-exe", a.externalEngineExe);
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

struct PoolEntry {
    int update = 0;
    torch_nn::GomokuNet net{nullptr};
    std::shared_ptr<torch_nn::NeuralEvaluator> evaluator;
};

struct SnapshotPool {
    std::vector<PoolEntry> recent;
    std::vector<PoolEntry> archive;

    bool empty() const { return recent.empty() && archive.empty(); }
};

torch_nn::GomokuNet cloneNet(torch_nn::GomokuNet& src, const torch_nn::ModelConfig& cfg,
                             torch::Device device) {
    torch_nn::GomokuNet dst(cfg);
    std::unordered_map<std::string, torch::Tensor> targets;
    for (const auto& p : dst->named_parameters()) targets[p.key()] = p.value();
    for (const auto& b : dst->named_buffers()) targets[b.key()] = b.value();
    auto copyAll = [&](const auto& named) {
        torch::NoGradGuard no_grad;
        for (const auto& kv : named) {
            auto it = targets.find(kv.key());
            if (it != targets.end()) it->second.copy_(kv.value().detach());
        }
    };
    copyAll(src->named_parameters());
    copyAll(src->named_buffers());
    dst->to(device);
    dst->eval();
    return dst;
}

void pushPoolSnapshot(SnapshotPool& pool, torch_nn::GomokuNet& net,
                      const torch_nn::ModelConfig& cfg, torch::Device device, int update,
                      int poolSize, int archiveSize, int poolEvery) {
    PoolEntry e;
    e.update = update;
    e.net = cloneNet(net, cfg, device);
    e.evaluator = std::make_shared<torch_nn::NeuralEvaluator>(e.net, device);

    const int k = poolEvery > 0 ? (update / poolEvery) : 0;
    const bool isPowerOfTwo = (k > 0) && ((k & (k - 1)) == 0);
    const bool isCentennial = (update % 100 == 0);
    if (archiveSize > 0 && (isPowerOfTwo || isCentennial || pool.archive.empty())) {
        while (static_cast<int>(pool.archive.size()) >= archiveSize && !pool.archive.empty()) {
            if (pool.archive.size() > 2) {
                pool.archive.erase(pool.archive.begin() + 1);
            } else {
                pool.archive.erase(pool.archive.begin());
            }
        }
        pool.archive.push_back(e);
    }
    if (poolSize > 0) {
        while (static_cast<int>(pool.recent.size()) >= poolSize && !pool.recent.empty()) {
            pool.recent.erase(pool.recent.begin());
        }
        pool.recent.push_back(std::move(e));
    }
}

bool saveSnapshotPool(const std::string& outDir, const SnapshotPool& pool) {
    if (pool.empty()) return false;
    const std::string dir = outDir + "/hist_pool";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    std::ofstream meta(dir + "/pool_meta.txt");
    if (!meta.is_open()) return false;
    meta << "recent_count " << pool.recent.size() << "\n";
    for (size_t i = 0; i < pool.recent.size(); ++i) {
        meta << "recent " << i << " " << pool.recent[i].update << "\n";
        pool.recent[i].net->save(dir + "/recent_" + std::to_string(i) + ".pt");
    }
    meta << "archive_count " << pool.archive.size() << "\n";
    for (size_t i = 0; i < pool.archive.size(); ++i) {
        meta << "archive " << i << " " << pool.archive[i].update << "\n";
        pool.archive[i].net->save(dir + "/archive_" + std::to_string(i) + ".pt");
    }
    return true;
}

bool loadSnapshotPool(const std::string& resumeDir, const torch_nn::ModelConfig& cfg,
                      torch::Device device, SnapshotPool& pool) {
    const std::string dir = resumeDir + "/hist_pool";
    std::ifstream meta(dir + "/pool_meta.txt");
    if (!meta.is_open()) return false;
    std::string line;
    while (std::getline(meta, line)) {
        std::istringstream is(line);
        std::string kind;
        is >> kind;
        if (kind != "recent" && kind != "archive") continue;
        size_t idx = 0;
        int upd = 0;
        if (!(is >> idx >> upd)) continue;
        const std::string path =
            dir + "/" + kind + "_" + std::to_string(idx) + ".pt";
        if (!std::filesystem::exists(path)) continue;
        try {
            torch_nn::GomokuNet snap(cfg);
            snap->load(path);
            snap->to(device);
            snap->eval();
            PoolEntry e;
            e.update = upd;
            e.net = snap;
            e.evaluator = std::make_shared<torch_nn::NeuralEvaluator>(snap, device);
            if (kind == "recent") {
                pool.recent.push_back(std::move(e));
            } else {
                pool.archive.push_back(std::move(e));
            }
        } catch (const std::exception& ex) {
            std::cerr << "[warn] failed to load historical snapshot " << path << ": "
                      << ex.what() << std::endl;
        }
    }
    return !pool.empty();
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
        torch_nn::NeuralEvaluator neural(net, device);

        SnapshotPool pool;
        algo::HistoricalPool spPool;
        auto syncAlgoPool = [&]() {
            spPool.recent.clear();
            spPool.archive.clear();
            spPool.recent.reserve(pool.recent.size());
            spPool.archive.reserve(pool.archive.size());
            for (const auto& e : pool.recent) spPool.recent.push_back({e.update, e.evaluator});
            for (const auto& e : pool.archive) spPool.archive.push_back({e.update, e.evaluator});
        };
        if (!a.resume.empty() && loadSnapshotPool(a.resume, mcfg, device, pool)) {
            syncAlgoPool();
            std::cout << "  Restored historical pool: recent=" << pool.recent.size()
                      << " archive=" << pool.archive.size() << std::endl;
        }
        if (a.historicalProb > 0.0f && pool.empty()) {
            const int seedUpdate = std::max(1, startUpdate - 1);
            pushPoolSnapshot(pool, net, mcfg, device, seedUpdate, a.poolSize, a.archiveSize,
                             a.poolEvery);
            syncAlgoPool();
            saveSnapshotPool(a.out, pool);
            std::cout << "  Seeded historical pool from current network at u" << seedUpdate
                      << std::endl;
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
        spCfg.historicalProb = a.historicalProb;
        spCfg.historicalPool = &spPool;
        algo::SelfPlayRunner runner(spCfg);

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

        const std::string externalCsvPath = a.out + "/eval_vs_rapfi.csv";
        if (a.externalEvalEvery > 0) {
            const auto enginePath =
                std::filesystem::path(a.externalEngineDir) / a.externalEngineExe;
            if (!std::filesystem::exists(enginePath)) {
                std::cerr << "external engine not found: " << enginePath.string() << std::endl;
                return 1;
            }
            const bool hasData = std::filesystem::exists(externalCsvPath) &&
                                 std::filesystem::file_size(externalCsvPath) > 0;
            if (!hasData) {
                std::ofstream f(externalCsvPath);
                f << "update,games,wins,draws,losses,score,avg_plies\n";
            }
        }

        std::cout << "AlphaGomokuCPP train: updates=[" << startUpdate << ", "
                  << (startUpdate + a.updates - 1) << "] games=" << a.games
                  << " sims=" << a.sims << " arch=" << mcfg.channels << "x" << mcfg.blocks
                  << " value_hidden=" << mcfg.valueHidden << " device=" << a.backend
                  << " threads=" << a.torchThreads << " buffer=" << a.bufferSize
                  << " pool=" << a.poolSize << "/" << a.archiveSize << " every=" << a.poolEvery
                  << " hist_prob=" << fmt(a.historicalProb, 2)
                  << (a.externalEvalEvery > 0
                          ? (" ext_eval=" + a.externalEngineExe + " every=" +
                             std::to_string(a.externalEvalEvery) + " games=" +
                             std::to_string(a.externalEvalGames))
                          : "")
                  << (a.resume.empty() ? "" : (" resume=" + a.resume)) << std::endl;

        const int lastUpdate = startUpdate + a.updates - 1;
        for (int update = startUpdate; update <= lastUpdate; ++update) {
            const auto t0 = std::chrono::steady_clock::now();

            syncAlgoPool();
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
                      << "] sp games=" << spStats.games << " league=" << spStats.leagueGames
                      << " pos=" << newPositions
                      << " B/W/D=" << spStats.blackWins << "/" << spStats.whiteWins << "/"
                      << spStats.draws << " plies=" << fmt(spStats.avgPlies, 1)
                      << " buf=" << buffer.size() << " steps=" << steps
                      << " loss(p=" << fmt(policyLoss, 3) << " v=" << fmt(valueLoss, 3)
                      << " tot=" << fmt(totalLoss, 3) << ") time=" << fmt(secs, 2) << "s ("
                      << fmt(newPositions / std::max(secs, 1e-6), 0) << " pos/s)" << std::endl;

            if (a.poolEvery > 0 && a.historicalProb > 0.0f && update % a.poolEvery == 0) {
                pushPoolSnapshot(pool, net, mcfg, device, update, a.poolSize, a.archiveSize,
                                 a.poolEvery);
                syncAlgoPool();
                saveSnapshotPool(a.out, pool);
            }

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
                }
            }

            if (a.externalEvalEvery > 0 && update % a.externalEvalEvery == 0) {
                try {
                    algo::ExternalMatchConfig ecfg;
                    ecfg.engineDir = a.externalEngineDir;
                    ecfg.engineExe = a.externalEngineExe;
                    ecfg.turnMs = a.externalEvalTurnMs;
                    ecfg.maxPlies = a.maxPlies;
                    ecfg.neuralMcts.simulations =
                        a.externalEvalSims > 0 ? a.externalEvalSims : a.evalSims;
                    ecfg.neuralMcts.cPuct = a.cPuct;
                    ecfg.neuralMcts.addRootNoise = false;
                    const auto res = algo::playAgainstExternal(
                        neural, std::max(1, a.externalEvalGames), ecfg, rng);
                    appendEvalCsv(externalCsvPath, update, res);
                    std::cout << "    [eval u" << update << "] vs rapfi games=" << res.games
                              << " W/D/L=" << res.wins << "/" << res.draws << "/" << res.losses
                              << " score=" << fmt(res.score, 3)
                              << " avg_plies=" << fmt(res.avgPlies, 1) << std::endl;
                } catch (const std::exception& ex) {
                    std::cout << "    [eval u" << update << "] vs rapfi failed: " << ex.what()
                              << std::endl;
                }
            }

            if (a.snapshotEvery > 0 && update % a.snapshotEvery == 0) {
                const std::string snapDir =
                    a.out + "/snapshots/u" + std::to_string(update);
                torch_nn::saveCheckpoint(net, snapDir, update, a.sims, a.seed);
            }

            torch_nn::saveCheckpoint(net, a.out, update, a.sims, a.seed);
        }
    } catch (const std::exception& e) {
        std::cerr << "fatal: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
