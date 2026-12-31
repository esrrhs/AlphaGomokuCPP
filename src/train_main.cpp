// PerfectGomokuCPP — Gomoku self-play PPO training entry point.
//
// Algorithm and training details mirror the sibling PerfectPaoCPP project
// (PerfectDou lineage); only the model and the game differ:
//   1. Multi-threaded on-policy rollout with the shared Actor/Critic and a
//      hierarchical league (recent + geometric archive historical Actor
//      snapshots + greedy rule agent + optional MCTS search opponent).
//   2. Per-seat GAE (gamma=1, lambda=0.95), global advantage normalization,
//      PPO clipped surrogate + entropy bonus, clipped critic MSE, separate
//      Adam optimizers, fixed lr/ent with per-epoch KL early stopping.
//   3. Per-seat perfect-information oracle distance-to-five difference reward.
//   4. Periodic full checkpoints (actor/critic/optimizer/meta/hist_pool) and
//      low-frequency evaluation vs greedy rule agent and external Rapfi.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <torch/torch.h>
#include <torch/version.h>

#include "algo/eval_actor.h"
#include "algo/external_engine.h"
#include "algo/replay.h"
#include "algo/rollout.h"
#include "torch_nn/ppo_learner.h"
#include "torch_nn/ppo_models.h"
#include "torch_nn/tensor_bridge.h"

namespace {

struct Args {
    int updates = 100000;
    int startUpdate = 1;
    int games = 768;
    int threads = std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 16);
    int64_t channels = 64;
    int64_t blocks = 4;
    int64_t valueHidden = 128;
    int epochs = 2;
    int minibatch = 2048;
    int snapshotEvery = 50;
    float lr = 3e-4f;
    float clip = 0.2f;
    float ent = 0.01f;
    float gamma = 1.0f;
    float lambda = 0.95f;
    float targetKL = 0.03f;
    bool oracleReward = true;
    float oracleCoef = 0.02f;
    bool d4Augment = true;
    int mctsGames = 0;          // batched MCTS Expert Iteration games per update (0 = pure PPO)
    int mctsSims = 64;          // PUCT simulations per move during MCTS self-play
    size_t mctsReplaySize = 50000;
    int mctsDistillSteps = 0;   // 0 = auto from fresh MCTS samples
    int mctsDistillMb = 256;
    float mctsDistillCoef = 1.0f;
    int poolSize = 16;
    int archiveSize = 16;
    int poolEvery = 20;
    float histProb = 0.2f;
    float ruleOppProb = 0.15f;
    int randomOpenPlies = 4;
    float searchOppProb = 0.0f;
    int searchOppSims = 60;
    uint64_t seed = 1;
    std::string out = "ckpt_long";
    std::string resume;
    std::string backend = "cpu";
    int torchThreads = 1;
    int evalEvery = 50;  // greedy rule-agent comparison; external Rapfi stays low-frequency
    int evalGames = 100;
    std::string evalCsv;
    std::string evalSaveDir;
    int evalMaxSnapshots = 0;
    bool evalAsync = true;
    int externalEvalEvery = 500;
    int externalEvalGames = 30;
    int externalEvalTurnMs = 300;
    int externalEvalSims = 200;  // Actor+Critic PUCT MCTS sims vs Rapfi (0 = raw argmax)
    bool d4Eval = false;
    std::string externalCsv;
    std::string externalEngineDir = ".external/rapfi_dist";
    std::string externalEngineExe = "pbrain-rapfi";
    std::string metricsCsv;
};

const char* argValue(int argc, char** argv, const char* key, const char* def) {
    std::string k = key;
    for (int i = 1; i + 1 < argc; ++i)
        if (k == argv[i]) return argv[i + 1];
    return def;
}
bool hasFlag(int argc, char** argv, const char* key) {
    for (int i = 1; i < argc; ++i)
        if (key == std::string(argv[i])) return true;
    return false;
}

void parseArgs(int argc, char** argv, Args& a) {
    a.updates = std::atoi(argValue(argc, argv, "--updates", std::to_string(a.updates).c_str()));
    a.startUpdate = std::atoi(argValue(argc, argv, "--start-update", "1"));
    a.games = std::atoi(argValue(argc, argv, "--games", std::to_string(a.games).c_str()));
    a.threads = std::atoi(argValue(argc, argv, "--threads", std::to_string(a.threads).c_str()));
    a.channels = static_cast<int64_t>(
        std::atoll(argValue(argc, argv, "--channels", std::to_string(a.channels).c_str())));
    a.blocks = static_cast<int64_t>(
        std::atoll(argValue(argc, argv, "--blocks", std::to_string(a.blocks).c_str())));
    a.valueHidden = static_cast<int64_t>(
        std::atoll(argValue(argc, argv, "--value-hidden", std::to_string(a.valueHidden).c_str())));
    a.epochs = std::atoi(argValue(argc, argv, "--epochs", std::to_string(a.epochs).c_str()));
    a.minibatch = std::atoi(argValue(argc, argv, "--mb", std::to_string(a.minibatch).c_str()));
    a.snapshotEvery = std::atoi(
        argValue(argc, argv, "--snapshot-every", std::to_string(a.snapshotEvery).c_str()));
    a.lr = float(std::atof(argValue(argc, argv, "--lr", "3e-4")));
    a.clip = float(std::atof(argValue(argc, argv, "--clip", "0.2")));
    a.ent = float(std::atof(argValue(argc, argv, "--ent", "0.01")));
    a.gamma = float(std::atof(argValue(argc, argv, "--gamma", "1.0")));
    a.lambda = float(std::atof(argValue(argc, argv, "--lambda", "0.95")));
    a.targetKL = float(std::atof(argValue(argc, argv, "--target-kl", "0.03")));
    if (hasFlag(argc, argv, "--oracle-reward")) a.oracleReward = true;
    if (hasFlag(argc, argv, "--no-oracle-reward")) a.oracleReward = false;
    a.oracleCoef = float(std::atof(argValue(argc, argv, "--oracle-coef", "0.02")));
    if (hasFlag(argc, argv, "--no-d4-augment")) a.d4Augment = false;
    a.mctsGames = std::atoi(argValue(argc, argv, "--mcts-games", "0"));
    a.mctsSims = std::atoi(argValue(argc, argv, "--mcts-sims", "64"));
    a.mctsReplaySize = static_cast<size_t>(
        std::strtoull(argValue(argc, argv, "--mcts-replay-size", "50000"), nullptr, 10));
    a.mctsDistillSteps = std::atoi(argValue(argc, argv, "--mcts-distill-steps", "0"));
    a.mctsDistillMb = std::atoi(argValue(argc, argv, "--mcts-distill-mb", "256"));
    a.mctsDistillCoef = float(std::atof(argValue(argc, argv, "--mcts-distill-coef", "1.0")));
    a.poolSize = std::atoi(argValue(argc, argv, "--pool-size", "16"));
    a.archiveSize = std::atoi(argValue(argc, argv, "--archive-size", "16"));
    a.poolEvery = std::atoi(argValue(argc, argv, "--pool-every", "20"));
    a.histProb = float(std::atof(argValue(argc, argv, "--historical-prob", "0.2")));
    a.ruleOppProb =
        float(std::atof(argValue(argc, argv, "--rule-opponent-prob", "0.15")));
    a.randomOpenPlies = std::atoi(argValue(argc, argv, "--random-open-plies", "4"));
    a.searchOppProb = float(std::atof(argValue(argc, argv, "--search-opp-prob", "0")));
    a.searchOppSims = std::atoi(argValue(argc, argv, "--search-opp-sims", "60"));
    a.seed = std::strtoull(argValue(argc, argv, "--seed", "1"), nullptr, 10);
    a.out = argValue(argc, argv, "--out", a.out.c_str());
    a.backend = argValue(argc, argv, "--backend", a.backend.c_str());
    const char* res = argValue(argc, argv, "--resume", "");
    if (*res) a.resume = res;
    a.torchThreads = std::atoi(argValue(argc, argv, "--torch-threads", "1"));
    a.evalEvery = std::atoi(argValue(argc, argv, "--eval-every", std::to_string(a.evalEvery).c_str()));
    if (hasFlag(argc, argv, "--no-eval")) a.evalEvery = 0;
    a.evalGames = std::atoi(argValue(argc, argv, "--eval-games", std::to_string(a.evalGames).c_str()));
    a.evalCsv = argValue(argc, argv, "--eval-csv", "");
    a.evalSaveDir = argValue(argc, argv, "--eval-save-dir", "");
    a.evalMaxSnapshots = std::atoi(argValue(argc, argv, "--eval-max-snapshots", "0"));
    if (hasFlag(argc, argv, "--no-eval-async") || hasFlag(argc, argv, "--eval-sync")) {
        a.evalAsync = false;
    }
    a.externalEvalEvery = std::atoi(
        argValue(argc, argv, "--external-eval-every", std::to_string(a.externalEvalEvery).c_str()));
    if (hasFlag(argc, argv, "--no-external-eval")) a.externalEvalEvery = 0;
    a.externalEvalGames = std::atoi(
        argValue(argc, argv, "--external-eval-games", std::to_string(a.externalEvalGames).c_str()));
    a.externalEvalTurnMs = std::atoi(
        argValue(argc, argv, "--external-eval-turn-ms", std::to_string(a.externalEvalTurnMs).c_str()));
    a.externalEvalSims = std::atoi(
        argValue(argc, argv, "--external-eval-sims", std::to_string(a.externalEvalSims).c_str()));
    if (hasFlag(argc, argv, "--d4-eval")) a.d4Eval = true;
    a.externalCsv = argValue(argc, argv, "--external-eval-csv", "");
    a.externalEngineDir =
        argValue(argc, argv, "--external-engine-dir", a.externalEngineDir.c_str());
    a.externalEngineExe =
        argValue(argc, argv, "--external-engine-exe", a.externalEngineExe.c_str());
    a.metricsCsv = argValue(argc, argv, "--metrics-csv", "");
}

std::shared_ptr<algo::HistoricalActorSnapshot> makeActorSnapshot(torch_nn::Actor& src,
                                                                int update) {
    auto snap = std::make_shared<algo::HistoricalActorSnapshot>();
    snap->update = update;
    snap->actor = torch_nn::Actor(src->config);
    torch_nn::copyActorParameters(src, snap->actor);
    snap->actor->eval();
    return snap;
}

}  // namespace

int main(int argc, char** argv) {
    Args args;
    parseArgs(argc, argv, args);
    if (args.threads <= 0) args.threads = 1;

    torch::set_num_threads(std::max(1, args.torchThreads));

    torch::Device torchDevice = torch::kCPU;
    std::string deviceName = "CPU";
    if (args.backend == "cuda") {
        if (!torch::cuda::is_available()) {
            std::fprintf(stderr,
                         "Backend 'cuda' requested but CUDA is not available in this LibTorch build. "
                         "Pass --backend cpu explicitly.\n");
            return 1;
        }
        torchDevice = torch::kCUDA;
        deviceName = "GPU (CUDA)";
    } else if (args.backend == "mps") {
#if defined(__APPLE__) && defined(__aarch64__) && \
    (TORCH_VERSION_MAJOR > 1 || (TORCH_VERSION_MAJOR == 1 && TORCH_VERSION_MINOR >= 12))
        if (!torch::mps::is_available()) {
            std::fprintf(stderr, "Backend 'mps' is not available. Pass --backend cpu.\n");
            return 1;
        }
        torchDevice = torch::kMPS;
        deviceName = "GPU (MPS)";
#else
        std::fprintf(stderr, "Backend 'mps' is not supported on this platform/LibTorch build.\n");
        return 1;
#endif
    } else if (args.backend == "cpu") {
        torchDevice = torch::kCPU;
    } else {
        std::fprintf(stderr, "Unknown backend '%s'. Valid values: cuda | mps | cpu.\n",
                     args.backend.c_str());
        return 1;
    }

    // Read resume metadata (update counter; architecture keys if present).
    if (!args.resume.empty()) {
        std::ifstream metaFile(args.resume + "/meta.txt");
        if (metaFile.is_open()) {
            std::string key;
            while (metaFile >> key) {
                if (key == "update" || key == "updates") {
                    int val = 0;
                    metaFile >> val;
                    if (!hasFlag(argc, argv, "--start-update")) args.startUpdate = val + 1;
                } else if (key == "channels") {
                    int64_t val = 0;
                    metaFile >> val;
                    if (!hasFlag(argc, argv, "--channels")) args.channels = val;
                } else if (key == "blocks") {
                    int64_t val = 0;
                    metaFile >> val;
                    if (!hasFlag(argc, argv, "--blocks")) args.blocks = val;
                } else if (key == "value_hidden") {
                    int64_t val = 0;
                    metaFile >> val;
                    if (!hasFlag(argc, argv, "--value-hidden")) args.valueHidden = val;
                } else {
                    std::string dummy;
                    std::getline(metaFile, dummy);
                }
            }
        }
    }

    if (args.evalEvery > 0) {
        if (args.evalCsv.empty()) args.evalCsv = args.out + "/eval_vs_greedy.csv";
        if (args.evalSaveDir.empty()) args.evalSaveDir = args.out + "/eval_snapshots";
    }
    if (args.metricsCsv.empty()) args.metricsCsv = args.out + "/train_metrics.csv";
    if (args.externalEvalEvery > 0) {
        if (args.externalCsv.empty()) args.externalCsv = args.out + "/eval_vs_rapfi.csv";
        const auto enginePath =
            std::filesystem::path(args.externalEngineDir) / args.externalEngineExe;
        if (!std::filesystem::exists(enginePath)) {
            std::cerr << "external engine not found: " << enginePath.string() << std::endl;
            return 1;
        }
    }

    std::cout << "PerfectGomokuCPP train (Gomoku PPO actor-critic, aligned with PerfectPaoCPP)\n";
    std::cout << "  Compute Device: " << deviceName << " | torch_threads=" << args.torchThreads
              << "\n";
    std::cout << "  updates=" << args.updates
              << (args.startUpdate > 1 ? " (start=" + std::to_string(args.startUpdate) + ")" : "")
              << " games/chunk=" << args.games << " threads=" << args.threads
              << " mb=" << args.minibatch << " epochs=" << args.epochs
              << " arch=" << args.channels << "x" << args.blocks
              << " value_hidden=" << args.valueHidden
              << " lr=" << args.lr << " (fixed)"
              << " clip=" << args.clip << " ent=" << args.ent << " (fixed)"
              << " gae(gamma=" << args.gamma << ",lambda=" << args.lambda << ")"
              << " oracle=" << (args.oracleReward
                                    ? ("yes(coef=" + std::to_string(args.oracleCoef) + ")")
                                    : "no")
              << " targetKL=" << args.targetKL
              << " league(recent=" << args.poolSize << ",archive=" << args.archiveSize
              << ",every=" << args.poolEvery << ",hist=" << args.histProb
              << ",rule=" << args.ruleOppProb
              << ",openPlies=" << args.randomOpenPlies
              << ",search=" << args.searchOppProb
              << (args.searchOppProb > 0
                      ? ("(" + std::to_string(args.searchOppSims) + "sims)")
                      : "")
              << ")"
              << " seed=" << args.seed << std::endl;
    if (args.evalEvery > 0) {
        std::cout << "  eval vs greedy rule: every=" << args.evalEvery
                  << " games=" << args.evalGames << " csv=" << args.evalCsv
                  << " snapshots=" << args.evalSaveDir
                  << " mode=" << (args.evalAsync ? "async" : "sync") << std::endl;
    }
    if (args.externalEvalEvery > 0) {
        std::cout << "  eval vs external Rapfi: every=" << args.externalEvalEvery
                  << " games=" << args.externalEvalGames << " turn_ms=" << args.externalEvalTurnMs
                  << " sims=" << args.externalEvalSims
                  << (args.d4Eval ? " d4=on" : "")
                  << " csv=" << args.externalCsv << std::endl;
    }
    if (args.mctsGames > 0) {
        std::cout << "  MCTS Expert Iteration: mcts_games=" << args.mctsGames
                  << " sims=" << args.mctsSims << " replay=" << args.mctsReplaySize
                  << " distill_mb=" << args.mctsDistillMb
                  << " distill_coef=" << args.mctsDistillCoef << std::endl;
    }

    torch_nn::ModelConfig modelCfg;
    modelCfg.channels = args.channels;
    modelCfg.blocks = args.blocks;
    modelCfg.valueHidden = args.valueHidden;

    torch_nn::PPOConfig ppoCfg;
    ppoCfg.lr = args.lr;
    ppoCfg.clip = args.clip;
    ppoCfg.entCoef = args.ent;
    ppoCfg.vfCoef = 0.5f;
    ppoCfg.maxGradNorm = 0.5f;
    ppoCfg.criticMaxGradNorm = 5.0f;
    ppoCfg.epochs = args.epochs;
    ppoCfg.minibatch = args.minibatch;
    ppoCfg.targetKL = args.targetKL;

    torch_nn::Actor actor(modelCfg);
    torch_nn::Critic critic(modelCfg);
    torch_nn::Actor cpuActor(modelCfg);
    torch_nn::Critic cpuCritic(modelCfg);

    auto syncWeightsToCpu = [&]() {
        torch_nn::copyActorParameters(actor, cpuActor);
        torch_nn::copyCriticParameters(critic, cpuCritic);
        cpuActor->eval();
        cpuCritic->eval();
    };

    if (!args.resume.empty()) {
        const std::string actPath = args.resume + "/actor.pt";
        const std::string critPath = args.resume + "/critic.pt";
        if (!std::filesystem::exists(actPath) || !std::filesystem::exists(critPath)) {
            std::cerr << "resume checkpoint missing actor.pt/critic.pt in " << args.resume
                      << std::endl;
            return 1;
        }
        actor->load(actPath);
        critic->load(critPath);
    }

    auto learner = std::make_unique<torch_nn::PPOLearner>(actor, critic, ppoCfg, torchDevice);
    if (!args.resume.empty()) {
        const std::string optPath = args.resume + "/opt.pt";
        if (std::filesystem::exists(optPath)) learner->loadOptimizer(optPath);
    }
    syncWeightsToCpu();

    std::shared_ptr<algo::HistoricalPool> histPool = std::make_shared<algo::HistoricalPool>();

    auto pushHistPool = [&](torch_nn::Actor& srcActor, int currentUpdate) {
        auto snap = makeActorSnapshot(srcActor, currentUpdate);
        const int k = args.poolEvery > 0 ? (currentUpdate / args.poolEvery) : 0;
        const bool isPowerOfTwo = (k > 0) && ((k & (k - 1)) == 0);
        const bool isCentennial = (currentUpdate % 100 == 0);
        if (args.archiveSize > 0 && (isPowerOfTwo || isCentennial || histPool->archive.empty())) {
            while (static_cast<int>(histPool->archive.size()) >= args.archiveSize &&
                   !histPool->archive.empty()) {
                if (histPool->archive.size() > 2) {
                    histPool->archive.erase(histPool->archive.begin() + 1);
                } else {
                    histPool->archive.erase(histPool->archive.begin());
                }
            }
            histPool->archive.push_back(snap);
        }
        if (args.poolSize > 0) {
            while (static_cast<int>(histPool->recent.size()) >= args.poolSize &&
                   !histPool->recent.empty()) {
                histPool->recent.erase(histPool->recent.begin());
            }
            histPool->recent.push_back(std::move(snap));
        }
    };

    auto saveHistoricalPool = [&](const std::string& dir) {
        if (!histPool || histPool->empty()) return;
        const std::string poolDir = dir + "/hist_pool";
        std::error_code ec;
        std::filesystem::create_directories(poolDir, ec);
        std::ofstream meta(poolDir + "/pool_meta.txt");
        if (!meta.is_open()) return;
        meta << "recent_count " << histPool->recent.size() << "\n";
        for (size_t i = 0; i < histPool->recent.size(); ++i) {
            const auto& snap = histPool->recent[i];
            meta << "recent " << i << " " << snap->update << "\n";
            snap->actor->save(poolDir + "/recent_" + std::to_string(i) + "_actor.pt");
        }
        meta << "archive_count " << histPool->archive.size() << "\n";
        for (size_t i = 0; i < histPool->archive.size(); ++i) {
            const auto& snap = histPool->archive[i];
            meta << "archive " << i << " " << snap->update << "\n";
            snap->actor->save(poolDir + "/archive_" + std::to_string(i) + "_actor.pt");
        }
    };

    auto loadHistoricalPool = [&](const std::string& dir) {
        const std::string metaPath = dir + "/hist_pool/pool_meta.txt";
        std::ifstream meta(metaPath);
        if (!meta.is_open()) return;
        std::string tag;
        while (meta >> tag) {
            if (tag == "recent" || tag == "archive") {
                size_t idx = 0;
                int snapUpd = 0;
                meta >> idx >> snapUpd;
                auto snap = std::make_shared<algo::HistoricalActorSnapshot>();
                snap->update = snapUpd;
                snap->actor = torch_nn::Actor(modelCfg);
                const std::string actPath =
                    dir + "/hist_pool/" + tag + "_" + std::to_string(idx) + "_actor.pt";
                if (std::filesystem::exists(actPath)) snap->actor->load(actPath);
                snap->actor->eval();
                if (tag == "recent") {
                    histPool->recent.push_back(snap);
                } else {
                    histPool->archive.push_back(snap);
                }
            } else if (tag == "recent_count" || tag == "archive_count") {
                size_t cnt = 0;
                meta >> cnt;
            } else {
                std::string dummy;
                std::getline(meta, dummy);
            }
        }
        std::cout << "  Restored historical pool: recent=" << histPool->recent.size()
                  << " archive=" << histPool->archive.size() << std::endl;
    };

    if (!args.resume.empty()) loadHistoricalPool(args.resume);

    auto saveAll = [&](const std::string& dir, int currentUpd = 0) {
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        actor->save(dir + "/actor.pt");
        critic->save(dir + "/critic.pt");
        learner->saveOptimizer(dir + "/opt.pt");
        if (currentUpd > 0) {
            std::ofstream metaFile(dir + "/meta.txt");
            if (metaFile.is_open()) {
                metaFile << "update " << currentUpd << "\n"
                         << "seed " << args.seed << "\n"
                         << "lr " << args.lr << "\n"
                         << "ent " << args.ent << "\n"
                         << "oracle_reward " << (args.oracleReward ? 1 : 0) << "\n"
                         << "oracle_coef " << args.oracleCoef << "\n"
                         << "channels " << modelCfg.channels << "\n"
                         << "blocks " << modelCfg.blocks << "\n"
                         << "value_hidden " << modelCfg.valueHidden << "\n";
            }
            saveHistoricalPool(dir);
        }
    };

    std::filesystem::create_directories(args.out);
    {
        std::error_code ec;
        const bool fresh = !std::filesystem::exists(args.metricsCsv) ||
                           std::filesystem::file_size(args.metricsCsv, ec) == 0;
        std::ofstream mf(args.metricsCsv, std::ios::app);
        if (mf.is_open() && fresh) {
            mf << "update,wall_secs,learn_secs,games,train_samples,avg_plies,pure_games,"
                  "hist_games,rule_games,search_games,lr,entropy,vloss,approx_kl,clip_frac,"
                  "pg_loss,black_wins,white_wins,draws\n";
        }
    }
    saveAll(args.out, 0);

    std::thread evalThread;
    std::thread extEvalThread;
    algo::ReplayBuffer mctsReplay(std::max<size_t>(1024, args.mctsReplaySize));
    std::mt19937_64 mctsDistillRng(args.seed ^ 0x517cc1b727220a95ULL);
    const auto trainStart = std::chrono::steady_clock::now();

    for (int upd = args.startUpdate; upd <= args.updates; ++upd) {
        const auto wall0 = std::chrono::steady_clock::now();

        algo::RolloutConfig rc;
        rc.gamesPerUpdate = args.games;
        rc.threads = args.threads;
        rc.seed = args.seed + static_cast<uint64_t>(upd) * 7919ULL;
        rc.gamma = args.gamma;
        rc.historicalProb = args.histProb;
        rc.ruleOpponentProb = args.ruleOppProb;
        rc.randomOpenPlies = args.randomOpenPlies;
        rc.d4Augment = args.d4Augment;
        rc.searchOpponentProb = args.searchOppProb;
        rc.searchOppSims = args.searchOppSims;
        rc.historicalPool = histPool.get();
        rc.oracleReward = args.oracleReward;
        rc.oracleCoef = args.oracleCoef;

        std::array<std::vector<algo::Transition>, 2> streams;
        algo::RolloutStats rs;
        if (args.games > 0) {
            algo::collectRollout(cpuActor, cpuCritic, rc, streams, rs);
        }

        size_t actualSamples = 0;
        const auto tLearn0 = std::chrono::steady_clock::now();
        torch_nn::PPOStats ps{};
        {
            std::vector<algo::Transition> all;
            size_t total = streams[0].size() + streams[1].size();
            all.reserve(total);
            for (int s = 0; s < 2; ++s) {
                for (auto& t : streams[s]) all.push_back(std::move(t));
                streams[s].clear();
                streams[s].shrink_to_fit();
            }
            actualSamples = all.size();
            if (!all.empty()) {
                try {
                    auto batch = torch_nn::transitionsToBatch(all, args.gamma, args.lambda,
                                                              torchDevice);
                    learner->setLr(args.lr);
                    learner->setEntCoef(args.ent);
                    const auto torchStats = learner->update(batch);
                    ps.epochsCompleted = torchStats.epochsCompleted;
                    ps.entropy = torchStats.entropy;
                    ps.kl = torchStats.kl;
                    ps.clipFraction = torchStats.clipFraction;
                    ps.pgLoss = torchStats.pgLoss;
                    ps.vLoss = torchStats.vLoss;
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "Update error: %s\n", e.what());
                }
            }
        }

        // Optional MCTS Expert Iteration (ExIt): batched PUCT MCTS self-play
        // using Actor+Critic, followed by D4-augmented policy+value distillation.
        algo::MctsSelfPlayStats ms{};
        torch_nn::DistillStats ds{};
        if (args.mctsGames > 0) {
            algo::MctsSelfPlayConfig mcfg;
            mcfg.games = args.mctsGames;
            mcfg.simulations = std::max(1, args.mctsSims);
            mcfg.randomOpenPlies = args.randomOpenPlies;
            mcfg.seed = args.seed + static_cast<uint64_t>(upd) * 104729ULL + 17ULL;
            // Use GPU models directly for batched MCTS on CUDA/MPS, or CPU copies on CPU.
            torch_nn::Actor& mActor = (torchDevice != torch::kCPU) ? actor : cpuActor;
            torch_nn::Critic& mCritic = (torchDevice != torch::kCPU) ? critic : cpuCritic;
            if (torchDevice == torch::kCPU) syncWeightsToCpu();
            auto mSamples = algo::collectMctsSelfPlay(mActor, mCritic, mcfg, &ms);
            mctsReplay.add(mSamples);
            const int autoSteps = std::max(
                1, static_cast<int>((mSamples.size() * 2 + static_cast<size_t>(args.mctsDistillMb) - 1) /
                                    static_cast<size_t>(std::max(1, args.mctsDistillMb))));
            const int dSteps = args.mctsDistillSteps > 0 ? args.mctsDistillSteps : autoSteps;
            learner->setLr(args.lr);
            ds = learner->distillMcts(mctsReplay, mctsDistillRng, args.mctsDistillMb, dSteps,
                                      args.mctsDistillCoef);
        }

        const double learnSecs =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - tLearn0).count();

        syncWeightsToCpu();

        const double wallSecs =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
        const double totalMinutes =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - trainStart).count() /
            60.0;

        std::printf(
            "upd %4d | wall %.1fs learn %.2fs games %d mb %d ep %d/%d | "
            "B/W/D %lld/%lld/%lld plies %.1f | pure %d hist %lld rule %lld search %lld | "
            "lr %.2e ent %.3f vL %.3f kl %.4f cf %.2f pgL %.3f | train_n %zu",
            upd, wallSecs, learnSecs, rs.games, args.minibatch, ps.epochsCompleted, args.epochs,
            rs.blackWins, rs.whiteWins, rs.draws, rs.avgPlies, rs.pureSelfPlayGames,
            rs.historicalGames, rs.ruleGames, rs.searchGames, args.lr, ps.entropy, ps.vLoss,
            ps.kl, ps.clipFraction, ps.pgLoss, actualSamples);
        if (args.mctsGames > 0) {
            std::printf(" | mcts g=%d pos=%d dStep=%d dpL=%.3f dvL=%.3f", ms.games, ms.positions,
                        ds.steps, ds.policyLoss, ds.valueLoss);
        }
        std::printf("\n");
        std::fflush(stdout);
        {
            std::ofstream mf(args.metricsCsv, std::ios::app);
            if (mf.is_open()) {
                mf << upd << "," << wallSecs << "," << learnSecs << "," << rs.games << ","
                   << actualSamples << "," << rs.avgPlies << "," << rs.pureSelfPlayGames << ","
                   << rs.historicalGames << "," << rs.ruleGames << "," << rs.searchGames << ","
                   << args.lr << "," << ps.entropy << "," << ps.vLoss << "," << ps.kl << ","
                   << ps.clipFraction << "," << ps.pgLoss << "," << rs.blackWins << ","
                   << rs.whiteWins << "," << rs.draws << "\n";
            }
        }

        if (args.poolEvery > 0 && upd % args.poolEvery == 0) {
            pushHistPool(cpuActor, upd);
        }
        if (args.snapshotEvery > 0 &&
            (upd % args.snapshotEvery == 0 || upd == args.updates)) {
            saveAll(args.out, upd);
        }

        if (args.evalEvery > 0 &&
            (upd % args.evalEvery == 0 || upd == args.updates)) {
            if (evalThread.joinable()) evalThread.join();
            auto cloned = std::make_shared<torch_nn::Actor>(algo::cloneActor(cpuActor));
            algo::ActorEvalConfig evalCfg;
            evalCfg.games = args.evalGames;
            evalCfg.seed = static_cast<uint64_t>(upd) * 10007ULL + 1ULL;
            evalCfg.csvPath = args.evalCsv;
            evalCfg.label = "u" + std::to_string(upd);
            evalCfg.saveDir = args.evalSaveDir + "/" + evalCfg.label;
            evalCfg.maxSnapshots = args.evalMaxSnapshots;
            evalCfg.update = upd;
            evalCfg.elapsedMinutes = totalMinutes;

            auto runEval = [cloned, evalCfg]() {
                auto res = algo::evaluateActorAgainstGreedy(*cloned, evalCfg);
                if (res.ok) {
                    std::printf(
                        "[eval %s] vs RuleAgent games %d | score %.3f avg_plies %.1f W/D/L %d/%d/%d\n",
                        evalCfg.label.c_str(), res.games, res.score, res.avgPlies, res.wins,
                        res.draws, res.losses);
                } else {
                    std::printf("[eval %s] skipped: %s\n", evalCfg.label.c_str(),
                                res.error.c_str());
                }
                std::fflush(stdout);
            };
            if (args.evalAsync) {
                evalThread = std::thread(std::move(runEval));
            } else {
                runEval();
            }
        }

        if (args.externalEvalEvery > 0 &&
            (upd % args.externalEvalEvery == 0 || upd == args.updates)) {
            if (extEvalThread.joinable()) extEvalThread.join();
            auto clonedActor = std::make_shared<torch_nn::Actor>(algo::cloneActor(cpuActor));
            auto clonedCritic = std::make_shared<torch_nn::Critic>(algo::cloneCritic(cpuCritic));
            algo::ActorEvalConfig evalCfg;
            evalCfg.games = args.externalEvalGames;
            evalCfg.csvPath = args.externalCsv;
            evalCfg.label = "u" + std::to_string(upd);
            evalCfg.update = upd;
            evalCfg.elapsedMinutes = totalMinutes;

            algo::ExternalMatchConfig ecfg;
            ecfg.engineDir = args.externalEngineDir;
            ecfg.engineExe = args.externalEngineExe;
            ecfg.turnMs = args.externalEvalTurnMs;
            ecfg.maxPlies = gomoku::kCells;
            ecfg.neuralMcts.simulations = std::max(0, args.externalEvalSims);
            ecfg.neuralMcts.cPuct = 1.5f;
            ecfg.neuralMcts.fpuReduction = 0.2f;
            ecfg.neuralMcts.exactTactics = true;
            ecfg.neuralMcts.addRootNoise = false;
            ecfg.neuralMcts.candidateRadius = 2;
            const bool useD4 = args.d4Eval;
            const uint64_t evalSeed = static_cast<uint64_t>(upd) * 60013ULL + 7ULL;

            auto runExt = [clonedActor, clonedCritic, evalCfg, ecfg, useD4, evalSeed]() {
                // The engine subprocess occasionally fails to handshake or stalls
                // while the trainer saturates the CPU; retry with a fresh process.
                for (int attempt = 1; attempt <= 3; ++attempt) {
                    try {
                        std::mt19937_64 rng(evalSeed + static_cast<uint64_t>(attempt) * 977ULL);
                        algo::ArenaResult arenaRes;
                        if (ecfg.neuralMcts.simulations > 0) {
                            algo::ActorCriticEvaluator ev(*clonedActor, *clonedCritic, useD4);
                            arenaRes = algo::playAgainstExternal(ev, evalCfg.games, ecfg, rng);
                        } else {
                            auto moveFn = [clonedActor, useD4](const gomoku::Board& board) {
                                return useD4 ? algo::d4GreedyActorMove(*clonedActor, board)
                                             : algo::greedyActorMove(*clonedActor, board);
                            };
                            arenaRes = algo::playAgainstExternalWithPolicy(moveFn, evalCfg.games,
                                                                           ecfg, rng);
                        }
                        algo::ActorEvalResult er;
                        er.ok = true;
                        er.games = arenaRes.games;
                        er.wins = arenaRes.wins;
                        er.draws = arenaRes.draws;
                        er.losses = arenaRes.losses;
                        er.score = arenaRes.score;
                        er.avgPlies = arenaRes.avgPlies;
                        algo::appendActorEvalCsv(evalCfg, er);
                        std::printf(
                            "[ext %s] vs Rapfi (sims=%d) games %d | score %.3f avg_plies %.1f "
                            "W/D/L %d/%d/%d\n",
                            evalCfg.label.c_str(), ecfg.neuralMcts.simulations, er.games,
                            er.score, er.avgPlies, er.wins, er.draws, er.losses);
                        break;
                    } catch (const std::exception& ex) {
                        std::printf("[ext %s] attempt %d/3 failed: %s\n", evalCfg.label.c_str(),
                                    attempt, ex.what());
                    }
                }
                std::fflush(stdout);
            };
            if (args.evalAsync) {
                extEvalThread = std::thread(std::move(runExt));
            } else {
                runExt();
            }
        }
    }

    if (evalThread.joinable()) evalThread.join();
    if (extEvalThread.joinable()) extEvalThread.join();
    saveAll(args.out, args.updates);
    std::cout << "models saved to " << args.out << "/\n";
    return 0;
}
