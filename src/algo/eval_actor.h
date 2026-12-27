#pragma once

#include <cstdint>
#include <random>
#include <string>

#include "algo/mcts.h"
#include "gomoku/board.h"
#include "torch_nn/ppo_models.h"

namespace algo {

struct ActorEvalConfig {
    int games = 100;
    uint64_t seed = 1;
    std::string csvPath;
    std::string label;
    std::string saveDir;
    int maxSnapshots = 0;
    int update = 0;
    double elapsedMinutes = 0.0;
    int maxPlies = gomoku::kCells;
    // Random opening plies per game so that deterministic argmax policies do not
    // produce 100 identical games (which makes score/avg_plies meaningless).
    int randomOpenPlies = 4;
};

struct ActorEvalResult {
    bool ok = false;
    std::string error;
    int games = 0;
    int wins = 0;
    int draws = 0;
    int losses = 0;
    double score = 0.0;
    double avgPlies = 0.0;
};

// Greedy-argmax move from a PPO Actor for one board.
int greedyActorMove(torch_nn::Actor& actor, const gomoku::Board& board);

// 8-fold D4 symmetry-averaged greedy-argmax move from a PPO Actor.
int d4GreedyActorMove(torch_nn::Actor& actor, const gomoku::Board& board);

// PUCT MCTS move using trained Actor (priors) + Critic (values).
int mctsActorCriticMove(torch_nn::Actor& actor, torch_nn::Critic& critic,
                        const gomoku::Board& board, const MCTSConfig& mctsCfg,
                        std::mt19937_64& rng, bool d4Average = false);

torch_nn::Actor cloneActor(torch_nn::Actor& src);
torch_nn::Critic cloneCritic(torch_nn::Critic& src);

ActorEvalResult evaluateActorAgainstGreedy(torch_nn::Actor& actor,
                                            const ActorEvalConfig& cfg);

ActorEvalResult evaluateActorAgainstActor(torch_nn::Actor& actorA,
                                          torch_nn::Actor& actorB,
                                          const ActorEvalConfig& cfg);

// Appends one row to the evaluation CSV (header written when the file is new).
void appendActorEvalCsv(const ActorEvalConfig& cfg, const ActorEvalResult& res);

}  // namespace algo
