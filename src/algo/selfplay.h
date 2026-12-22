#pragma once

#include <cstdint>
#include <random>
#include <vector>

#include "algo/mcts.h"
#include "gomoku/features.h"

namespace algo {

struct SelfPlayConfig {
    int games = 8;
    MCTSConfig mcts;
    int tempMoves = 12;       // moves played with tempFirst, afterwards tempAfter
    float tempFirst = 1.0f;
    float tempAfter = 0.0f;   // 0 = greedy visit argmax
    int maxPlies = gomoku::kCells;
};

struct SelfPlayStats {
    int games = 0;
    int positions = 0;
    int blackWins = 0;
    int whiteWins = 0;
    int draws = 0;
    float avgPlies = 0.0f;
};

// Generates self-play games with AlphaZero-style MCTS targets. All games in a
// batch advance in lockstep so leaf evaluations can be merged into a single
// forward pass.
class SelfPlayRunner {
public:
    explicit SelfPlayRunner(const SelfPlayConfig& cfg);

    std::vector<gomoku::Sample> generate(Evaluator& evaluator, std::mt19937_64& rng,
                                         SelfPlayStats* stats = nullptr);

    const SelfPlayConfig& config() const { return cfg_; }

private:
    SelfPlayConfig cfg_;
};

}  // namespace algo
