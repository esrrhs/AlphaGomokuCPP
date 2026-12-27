#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "gomoku/features.h"
#include "torch_nn/ppo_models.h"

namespace algo {

constexpr int kObsSize = gomoku::kInputPlanes * gomoku::kCells;

// On-policy PPO transition (one decision by one seat).
struct Transition {
    std::array<float, kObsSize> obs{};  // [3, 15, 15] side-to-move planes
    int action = -1;
    int gameId = -1;  // unique per (game, seat) so GAE chains each seat stream
    bool terminal = false;
    float logp = 0.0f;
    float value = 0.0f;
    float reward = 0.0f;
    float adv = 0.0f;
    float ret = 0.0f;
};

struct RolloutStats {
    int games = 0;
    long long blackWins = 0;
    long long whiteWins = 0;
    long long draws = 0;
    long long moves = 0;
    int pureSelfPlayGames = 0;
    long long historicalGames = 0;
    long long ruleGames = 0;
    long long searchGames = 0;
    std::array<long long, 2> transitions{};
    float avgPlies = 0.0f;
};

// Frozen historical Actor used as a league opponent.
struct HistoricalActorSnapshot {
    torch_nn::Actor actor{nullptr};
    int update = 0;
};

// Hierarchical league pool: recent rolling snapshots + geometrically spaced
// long-term archive (same scheme as PerfectPaoCPP/PerfectDouCPP).
struct HistoricalPool {
    std::vector<std::shared_ptr<HistoricalActorSnapshot>> recent;
    std::vector<std::shared_ptr<HistoricalActorSnapshot>> archive;

    bool empty() const { return recent.empty() && archive.empty(); }
};

struct RolloutConfig {
    int gamesPerUpdate = 256;
    int threads = 2;
    uint64_t seed = 1;
    float historicalProb = 0.2f;
    const HistoricalPool* historicalPool = nullptr;
    float ruleOpponentProb = 0.15f;      // greedy heuristic rule agent seat
    float searchOpponentProb = 0.0f;     // MCTS search opponent seat (PIMC analog)
    int searchOppSims = 60;
    // Random opening plies played from the empty board before the policy takes
    // over. Keeps training from over-fitting one memorised opening line and
    // matches the randomised openings used by evaluation.
    int randomOpenPlies = 4;
    // Perfect-information oracle dense difference reward:
    // distance-to-five(seat) = min empty cells in any unblocked 5-window;
    // adv(seat) = distance(seat) - distance(opponent); acting seat earns
    // (lastAdv - curAdv) * oracleCoef.
    bool oracleReward = true;
    float oracleCoef = 0.2f;
};

// Runs synchronous batched self-play / league rollouts from the current Actor
// and Critic. Trajectories are split into two per-seat streams (Black=0,
// White=1); frozen league opponent seats do not produce training samples.
void collectRollout(torch_nn::Actor& actor, torch_nn::Critic& critic,
                    const RolloutConfig& cfg,
                    std::array<std::vector<Transition>, 2>& out,
                    RolloutStats& stats);

}  // namespace algo
