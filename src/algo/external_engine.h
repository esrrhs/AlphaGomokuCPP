#pragma once

#include <functional>
#include <random>
#include <string>

#include "algo/arena.h"
#include "algo/mcts.h"
#include "gomoku/board.h"

namespace algo {

// Options for evaluating our network against an external Piskvork-protocol
// Gomoku engine (e.g. Rapfi with NNUE weights).
struct ExternalMatchConfig {
    std::string engineDir;                    // directory containing engine + config.toml + weights
    std::string engineExe = "pbrain-rapfi";   // executable name inside engineDir
    int turnMs = 300;                         // external engine time per move
    int maxPlies = gomoku::kCells;
    MCTSConfig neuralMcts;                    // our side's search budget
};

// Plays `games` sequential games (even index: our network is Black, odd
// index: White) against the external engine and returns the same score
// structure as Arena. Throws std::runtime_error if the engine cannot be
// started or produces an illegal move.
ArenaResult playAgainstExternal(Evaluator& neural, int games,
                                const ExternalMatchConfig& cfg, std::mt19937_64& rng);

// Same protocol match but with an arbitrary deterministic move chooser (used
// for PPO Actor greedy argmax evaluation, mirroring PerfectPaoCPP's PIMC eval).
ArenaResult playAgainstExternalWithPolicy(
    const std::function<int(const gomoku::Board&)>& chooseMove, int games,
    const ExternalMatchConfig& cfg, std::mt19937_64& rng);

}  // namespace algo
