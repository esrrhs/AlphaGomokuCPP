#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "algo/mcts.h"
#include "gomoku/features.h"
#include "torch_nn/ppo_models.h"

namespace algo {

constexpr int kObsSize = gomoku::kInputPlanes * gomoku::kCells;

// On-policy PPO transition (one decision by one seat).
struct Transition {
    std::array<float, kObsSize> obs{};  // [3, 15, 15] side-to-move planes (under sampled D4 sym)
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
// long-term archive.
struct HistoricalPool {
    std::vector<std::shared_ptr<HistoricalActorSnapshot>> recent;
    std::vector<std::shared_ptr<HistoricalActorSnapshot>> archive;

    bool empty() const { return recent.empty() && archive.empty(); }
};

// MCTS Evaluator adapter backed by PPO Actor (policy priors) and Critic
// (leaf value clamped to [-1, 1]). Supports optional 8-fold D4 symmetry
// averaging for stronger evaluation.
class ActorCriticEvaluator : public Evaluator {
public:
    ActorCriticEvaluator(torch_nn::Actor& actor, torch_nn::Critic& critic,
                         bool d4Average = false);

    void evaluate(const std::vector<gomoku::Board>& boards,
                  std::vector<PolicyArray>& policies,
                  std::vector<float>& values) override;

private:
    torch_nn::Actor& actor_;
    torch_nn::Critic& critic_;
    bool d4Average_ = false;
};

struct RolloutConfig {
    int gamesPerUpdate = 256;
    int threads = 2;
    uint64_t seed = 1;
    float gamma = 1.0f;                  // discount factor used for exact PBRS shaping
    float historicalProb = 0.2f;
    const HistoricalPool* historicalPool = nullptr;
    float ruleOpponentProb = 0.15f;      // greedy heuristic rule agent seat
    float searchOpponentProb = 0.0f;     // batched MCTS search opponent seat
    int searchOppSims = 60;
    // Maximum random opening plies per game. Each game samples k in
    // [0, randomOpenPlies] (with ~25% empty-board starts when > 0) so the
    // policy trains on both empty/early openings (for Rapfi) and diverse
    // mid-opening positions.
    int randomOpenPlies = 4;
    // Enable random D4 dihedral symmetry augmentation per decision (exact logp).
    bool d4Augment = true;
    // Proper Ng-Harada-Russell Potential-Based Reward Shaping (PBRS):
    // phi(seat) = dist(opponent) - dist(seat), phi(terminal) = 0;
    // credited across the opponent's reply: (gamma * phi_next - phi_prev) * oracleCoef.
    // Provably telescopes to -phi(s_0) * oracleCoef with zero reward hacking.
    bool oracleReward = true;
    float oracleCoef = 0.02f;
};

// Runs synchronous batched self-play / league rollouts from the current Actor
// and Critic. Trajectories are split into two per-seat streams (Black=0,
// White=1); frozen league opponent seats do not produce training samples.
void collectRollout(torch_nn::Actor& actor, torch_nn::Critic& critic,
                    const RolloutConfig& cfg,
                    std::array<std::vector<Transition>, 2>& out,
                    RolloutStats& stats);

// Batched MCTS self-play generator using Actor+Critic for Expert Iteration
// (ExIt) policy+value distillation. Produces canonical Samples with MCTS visit
// distribution policies and exact game outcomes (-1 / 0 / +1).
struct MctsSelfPlayConfig {
    int games = 16;
    int simulations = 64;
    float cPuct = 1.5f;
    float fpuReduction = 0.2f;
    bool exactTactics = true;
    int tempMoves = 10;
    float tempFirst = 1.0f;
    float tempAfter = 0.1f;
    int randomOpenPlies = 4;
    uint64_t seed = 1;
};

struct MctsSelfPlayStats {
    int games = 0;
    int positions = 0;
    int blackWins = 0;
    int whiteWins = 0;
    int draws = 0;
    float avgPlies = 0.0f;
};

std::vector<gomoku::Sample> collectMctsSelfPlay(torch_nn::Actor& actor,
                                                torch_nn::Critic& critic,
                                                const MctsSelfPlayConfig& cfg,
                                                MctsSelfPlayStats* stats = nullptr);

}  // namespace algo
