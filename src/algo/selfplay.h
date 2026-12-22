#pragma once

#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "algo/mcts.h"
#include "gomoku/features.h"

namespace algo {

// One frozen historical network usable as a league opponent.
struct PoolSnapshot {
    int update = 0;
    std::shared_ptr<Evaluator> evaluator;
};

// Hierarchical league pool: recent rolling snapshots + geometrically spaced
// long-term archive (same scheme as the sibling PerfectPaoCPP project).
struct HistoricalPool {
    std::vector<PoolSnapshot> recent;
    std::vector<PoolSnapshot> archive;

    bool empty() const { return recent.empty() && archive.empty(); }
};

struct SelfPlayConfig {
    int games = 8;
    MCTSConfig mcts;
    int tempMoves = 12;       // moves played with tempFirst, afterwards tempAfter
    float tempFirst = 1.0f;
    float tempAfter = 0.0f;   // 0 = greedy visit argmax
    int maxPlies = gomoku::kCells;
    // League mix: with this probability a game has one seat played by a frozen
    // historical snapshot (the current network still learns from its own seat).
    float historicalProb = 0.2f;
    const HistoricalPool* historicalPool = nullptr;
};

struct SelfPlayStats {
    int games = 0;
    int positions = 0;
    int blackWins = 0;
    int whiteWins = 0;
    int draws = 0;
    int leagueGames = 0;  // games with one historical-pool seat
    float avgPlies = 0.0f;
};

// Generates self-play / league games with AlphaZero-style MCTS targets. All
// games in a batch advance in lockstep so leaf evaluations can be merged into
// a single forward pass per network.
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
