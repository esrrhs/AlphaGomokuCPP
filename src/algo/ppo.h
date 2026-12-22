#pragma once

#include <vector>

#include "algo/rollout.h"

namespace algo {

// Game-agnostic GAE / episode-return computation (same scheme as
// PerfectPaoCPP / PerfectDouCPP). Chains transitions per gameId, which in
// Gomoku is unique per (game, seat).
void assignEpisodeReturns(std::vector<Transition>& tr, float gamma = 1.0f,
                          float lambda = 0.95f);

}  // namespace algo
