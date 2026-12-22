// PerfectGomokuCPP — checkpoint evaluation against built-in or neural opponents.
//
// Example:
//   perfectgomoku_eval --ckpt ckpt_gomoku --games 20 --sims 200 --opponent greedy
#include <torch/torch.h>

#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <string>

#include "algo/arena.h"
#include "torch_nn/batch_eval.h"
#include "torch_nn/checkpoint.h"
#include "torch_nn/model.h"

namespace {

struct Args {
    std::string ckpt;
    std::string opponent = "greedy";  // random | greedy | ckpt
    std::string oppCkpt;
    int games = 20;
    int sims = 200;
    int oppSims = 0;  // 0 = same as --sims
    float cPuct = 1.5f;
    int maxPlies = gomoku::kCells;
    uint64_t seed = 1;
    std::string backend = "cpu";
    int torchThreads = 1;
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
    a.ckpt = argStr("--ckpt", a.ckpt);
    a.opponent = argStr("--opponent", a.opponent);
    a.oppCkpt = argStr("--opp-ckpt", a.oppCkpt);
    a.games = argInt("--games", a.games);
    a.sims = argInt("--sims", a.sims);
    a.oppSims = argInt("--opp-sims", a.oppSims);
    a.cPuct = argFloat("--c-puct", a.cPuct);
    a.maxPlies = argInt("--max-plies", a.maxPlies);
    a.seed = std::stoull(argStr("--seed", std::to_string(a.seed)));
    a.backend = argStr("--backend", a.backend);
    a.torchThreads = argInt("--torch-threads", a.torchThreads);
}

bool loadNet(const std::string& dir, torch::Device device, torch_nn::GomokuNet& net) {
    torch_nn::CheckpointMeta meta;
    if (!torch_nn::readMeta(dir, meta)) {
        std::cerr << "cannot read " << dir << "/meta.txt" << std::endl;
        return false;
    }
    net = torch_nn::GomokuNet(meta.config);
    if (!torch_nn::loadCheckpoint(net, dir)) return false;
    net->to(device);
    net->eval();
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    parseArgs(argc, argv, a);
    if (a.ckpt.empty()) {
        std::cerr << "usage: perfectgomoku_eval --ckpt <dir> [--opponent random|greedy|ckpt] "
                     "[--games N] [--sims N]"
                  << std::endl;
        return 1;
    }

    try {
        torch::set_num_threads(std::max(1, a.torchThreads));
        torch::Device device(a.backend);

        torch_nn::GomokuNet net{nullptr};
        if (!loadNet(a.ckpt, device, net)) return 1;
        torch_nn::NeuralEvaluator neural(net, device);

        algo::OpponentKind kind = algo::OpponentKind::Greedy;
        torch_nn::GomokuNet oppNet{nullptr};
        std::unique_ptr<torch_nn::NeuralEvaluator> oppEval;
        if (a.opponent == "random") {
            kind = algo::OpponentKind::Random;
        } else if (a.opponent == "greedy") {
            kind = algo::OpponentKind::Greedy;
        } else if (a.opponent == "ckpt") {
            if (a.oppCkpt.empty()) {
                std::cerr << "--opponent ckpt requires --opp-ckpt <dir>" << std::endl;
                return 1;
            }
            if (!loadNet(a.oppCkpt, device, oppNet)) return 1;
            oppEval = std::make_unique<torch_nn::NeuralEvaluator>(oppNet, device);
            kind = algo::OpponentKind::Neural;
        } else {
            std::cerr << "unknown --opponent: " << a.opponent << std::endl;
            return 1;
        }

        algo::ArenaConfig acfg;
        acfg.games = a.games;
        acfg.maxPlies = a.maxPlies;
        acfg.neuralMcts.simulations = a.sims;
        acfg.neuralMcts.cPuct = a.cPuct;
        acfg.neuralMcts.addRootNoise = false;
        acfg.opponentMcts.simulations = a.oppSims > 0 ? a.oppSims : a.sims;
        acfg.opponentMcts.cPuct = a.cPuct;
        acfg.opponentMcts.addRootNoise = false;

        std::mt19937_64 rng(a.seed);
        algo::Arena arena(acfg);
        const auto res = arena.play(neural, oppEval.get(), kind, rng);

        std::cout << "PerfectGomokuCPP eval: ckpt=" << a.ckpt << " vs " << a.opponent
                  << (kind == algo::OpponentKind::Neural ? ("(" + a.oppCkpt + ")") : "")
                  << " sims=" << a.sims << " games=" << res.games << " W/D/L=" << res.wins << "/"
                  << res.draws << "/" << res.losses << " score=" << std::fixed
                  << std::setprecision(4) << res.score << " avg_plies=" << std::setprecision(1)
                  << res.avgPlies << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "fatal: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
