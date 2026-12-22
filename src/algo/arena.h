#pragma once

#include <cstdint>
#include <random>
#include <vector>

#include "algo/mcts.h"
#include "gomoku/agents.h"

namespace algo {

enum class OpponentKind { Random, Blocker, Greedy, Neural };

struct ArenaConfig {
    int games = 20;
    MCTSConfig neuralMcts;
    MCTSConfig opponentMcts;  // only used when OpponentKind::Neural
    int maxPlies = gomoku::kCells;
    // Even-indexed games give the neural side Black, odd-indexed games White.
    bool neuralFirstForEvenGames = true;
};

struct ArenaResult {
    int games = 0;
    int wins = 0;    // neural wins
    int draws = 0;
    int losses = 0;  // neural losses
    float score = 0.0f;  // (wins + 0.5 * draws) / games
    float avgPlies = 0.0f;
};

// Color-swapped match runner. Neural moves use batched PUCT MCTS across all
// games that need a neural move on the current ply.
class Arena {
public:
    explicit Arena(const ArenaConfig& cfg);

    ArenaResult play(Evaluator& neuralEvaluator,
                     Evaluator* opponentEvaluator,
                     OpponentKind opponent,
                     std::mt19937_64& rng) const;

    const ArenaConfig& config() const { return cfg_; }

private:
    ArenaConfig cfg_;
};

}  // namespace algo
