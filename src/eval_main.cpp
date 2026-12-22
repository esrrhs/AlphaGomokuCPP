// AlphaGomokuCPP — standalone PPO Actor evaluation entry point.
//
// Loads <ckpt>/actor.pt and evaluates greedy argmax play against:
//   greedy  built-in window-scoring rule agent
//   ckpt    another actor checkpoint (--opp-ckpt)
//   rapfi   external strong Rapfi engine via Piskvork protocol
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <string>

#include <torch/torch.h>
#include <torch/version.h>

#include "algo/eval_actor.h"
#include "algo/external_engine.h"
#include "torch_nn/ppo_models.h"

namespace {

struct Args {
    std::string ckpt;
    std::string oppCkpt;
    std::string opponent = "greedy";  // greedy | ckpt | rapfi
    int games = 20;
    uint64_t seed = 1;
    std::string backend = "cpu";
    int torchThreads = 1;
    int64_t channels = 64;
    int64_t blocks = 4;
    int64_t valueHidden = 128;
    std::string csvPath;
    int update = 0;
    std::string engineDir = ".external/rapfi_dist";
    std::string engineExe = "pbrain-rapfi";
    int turnMs = 300;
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
    a.ckpt = argValue(argc, argv, "--ckpt", "");
    a.oppCkpt = argValue(argc, argv, "--opp-ckpt", "");
    a.opponent = argValue(argc, argv, "--opponent", "greedy");
    a.games = std::atoi(argValue(argc, argv, "--games", "20"));
    a.seed = std::strtoull(argValue(argc, argv, "--seed", "1"), nullptr, 10);
    a.backend = argValue(argc, argv, "--backend", "cpu");
    a.torchThreads = std::atoi(argValue(argc, argv, "--torch-threads", "1"));
    a.channels = static_cast<int64_t>(std::atoll(argValue(argc, argv, "--channels", "64")));
    a.blocks = static_cast<int64_t>(std::atoll(argValue(argc, argv, "--blocks", "4")));
    a.valueHidden =
        static_cast<int64_t>(std::atoll(argValue(argc, argv, "--value-hidden", "128")));
    a.csvPath = argValue(argc, argv, "--csv", "");
    a.update = std::atoi(argValue(argc, argv, "--update", "0"));
    a.engineDir = argValue(argc, argv, "--engine-dir", a.engineDir.c_str());
    a.engineExe = argValue(argc, argv, "--engine-exe", a.engineExe.c_str());
    a.turnMs = std::atoi(argValue(argc, argv, "--turn-ms", "300"));
}

torch::Device selectDevice(const std::string& backend) {
    if (backend == "cuda" && torch::cuda::is_available()) return torch::kCUDA;
#if defined(__APPLE__) && defined(__aarch64__) && \
    (TORCH_VERSION_MAJOR > 1 || (TORCH_VERSION_MAJOR == 1 && TORCH_VERSION_MINOR >= 12))
    if (backend == "mps" && torch::mps::is_available()) return torch::kMPS;
#endif
    return torch::kCPU;
}

bool loadMetaArchitecture(const std::string& dir, int argc, char** argv, Args& a) {
    std::ifstream meta(dir + "/meta.txt");
    if (!meta.is_open()) return false;
    std::string key;
    bool any = false;
    while (meta >> key) {
        if (key == "channels" || key == "blocks" || key == "value_hidden") {
            int64_t v = 0;
            meta >> v;
            if (key == "channels" && !hasFlag(argc, argv, "--channels")) {
                a.channels = v;
                any = true;
            } else if (key == "blocks" && !hasFlag(argc, argv, "--blocks")) {
                a.blocks = v;
                any = true;
            } else if (key == "value_hidden" && !hasFlag(argc, argv, "--value-hidden")) {
                a.valueHidden = v;
                any = true;
            }
        } else {
            std::string dummy;
            std::getline(meta, dummy);
        }
    }
    return any;
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    parseArgs(argc, argv, a);
    if (a.ckpt.empty()) {
        std::cerr << "usage: alphagomoku_eval --ckpt <dir> "
                     "[--opponent greedy|ckpt|rapfi] [--games N] [--csv path]"
                  << std::endl;
        return 1;
    }
    // Explicit CLI model flags take precedence over meta.txt.
    loadMetaArchitecture(a.ckpt, argc, argv, a);

    torch::set_num_threads(std::max(1, a.torchThreads));
    const torch::Device device = selectDevice(a.backend);
    (void)device;

    torch_nn::ModelConfig cfg;
    cfg.channels = a.channels;
    cfg.blocks = a.blocks;
    cfg.valueHidden = a.valueHidden;
    torch_nn::Actor actor(cfg);
    const std::string actPath = a.ckpt + "/actor.pt";
    if (!std::filesystem::exists(actPath)) {
        std::cerr << "actor checkpoint not found: " << actPath << std::endl;
        return 1;
    }
    actor->load(actPath);
    actor->eval();

    algo::ActorEvalConfig ecfg;
    ecfg.games = a.games;
    ecfg.seed = a.seed;
    ecfg.csvPath = a.csvPath;
    ecfg.update = a.update;

    if (a.opponent == "greedy" || a.opponent == "rule") {
        const auto res = algo::evaluateActorAgainstGreedy(actor, ecfg);
        if (!res.ok) {
            std::cerr << "eval failed: " << res.error << std::endl;
            return 1;
        }
        std::cout << "AlphaGomokuCPP eval: ckpt=" << a.ckpt << " vs greedy games="
                  << res.games << " W/D/L=" << res.wins << "/" << res.draws << "/"
                  << res.losses << " score=" << std::fixed << std::setprecision(4) << res.score
                  << " avg_plies=" << std::setprecision(1) << res.avgPlies << std::endl;
        return 0;
    }

    if (a.opponent == "ckpt") {
        if (a.oppCkpt.empty()) {
            std::cerr << "--opponent ckpt requires --opp-ckpt <dir>" << std::endl;
            return 1;
        }
        torch_nn::Actor other(cfg);
        const std::string oppPath = a.oppCkpt + "/actor.pt";
        if (!std::filesystem::exists(oppPath)) {
            std::cerr << "opponent actor checkpoint not found: " << oppPath << std::endl;
            return 1;
        }
        other->load(oppPath);
        other->eval();
        const auto res = algo::evaluateActorAgainstActor(actor, other, ecfg);
        if (!res.ok) {
            std::cerr << "eval failed: " << res.error << std::endl;
            return 1;
        }
        std::cout << "AlphaGomokuCPP eval: ckpt=" << a.ckpt << " vs ckpt=" << a.oppCkpt
                  << " games=" << res.games << " W/D/L=" << res.wins << "/" << res.draws
                  << "/" << res.losses << " score=" << std::fixed << std::setprecision(4)
                  << res.score << " avg_plies=" << std::setprecision(1) << res.avgPlies
                  << std::endl;
        return 0;
    }

    if (a.opponent == "rapfi" || a.opponent == "external") {
        algo::ExternalMatchConfig xcfg;
        xcfg.engineDir = a.engineDir;
        xcfg.engineExe = a.engineExe;
        xcfg.turnMs = a.turnMs;
        xcfg.maxPlies = gomoku::kCells;
        std::mt19937_64 rng(a.seed);
        auto moveFn = [&actor](const gomoku::Board& board) {
            return algo::greedyActorMove(actor, board);
        };
        const auto arena = algo::playAgainstExternalWithPolicy(moveFn, a.games, xcfg, rng);
        algo::ActorEvalResult res;
        res.ok = true;
        res.games = arena.games;
        res.wins = arena.wins;
        res.draws = arena.draws;
        res.losses = arena.losses;
        res.score = arena.score;
        res.avgPlies = arena.avgPlies;
        if (!a.csvPath.empty()) algo::appendActorEvalCsv(ecfg, res);
        std::cout << "AlphaGomokuCPP eval: ckpt=" << a.ckpt << " vs rapfi games=" << res.games
                  << " W/D/L=" << res.wins << "/" << res.draws << "/" << res.losses
                  << " score=" << std::fixed << std::setprecision(4) << res.score
                  << " avg_plies=" << std::setprecision(1) << res.avgPlies << std::endl;
        return 0;
    }

    std::cerr << "unknown opponent '" << a.opponent << "' (use greedy|ckpt|rapfi)"
              << std::endl;
    return 1;
}
