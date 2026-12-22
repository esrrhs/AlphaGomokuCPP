#pragma once

#include <cstdint>
#include <random>

#include "gomoku/board.h"

namespace gomoku {

enum class AgentType { Random, Greedy };

int chooseRandomMove(const Board& b, std::mt19937_64& rng);

// Pattern-scoring heuristic: prefers immediate wins, then blocks immediate
// losses, then open/closed windows weighted by stone count. Deterministic.
int chooseGreedyMove(const Board& b);

// Heuristic score for placing `player`'s stone at empty `pos`.
double pointScore(const Board& b, int pos, Cell player);

}  // namespace gomoku
