#include "gomoku/agents.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <vector>

namespace gomoku {
namespace {

// Window weights indexed by the number of own stones in a length-5 window.
// A window containing an opponent stone is dead and scores zero.
constexpr double kWindowWeight[6] = {0.0, 1.0, 12.0, 120.0, 12000.0, 10000000.0};
constexpr double kWinThreshold = 10000000.0;

}  // namespace

int chooseRandomMove(const Board& b, std::mt19937_64& rng) {
    std::vector<int> moves;
    b.legalMoves(moves);
    if (moves.empty()) return -1;
    std::uniform_int_distribution<size_t> dist(0, moves.size() - 1);
    return moves[dist(rng)];
}

double pointScore(const Board& b, int pos, Cell player) {
    const Cell opp = opponentCell(player);
    const int r0 = rowOf(pos);
    const int c0 = colOf(pos);
    double total = 0.0;
    for (int d = 0; d < kNumDirs; ++d) {
        const int dr = kDirs[d][0];
        const int dc = kDirs[d][1];
        // Every length-5 window containing `pos`.
        for (int start = -4; start <= 0; ++start) {
            int own = 1;  // the hypothetical stone at `pos`
            bool blocked = false;
            for (int k = 0; k < 5; ++k) {
                const int off = start + k;
                if (off == 0) continue;
                const int r = r0 + dr * off;
                const int c = c0 + dc * off;
                if (!inBounds(r, c)) {
                    blocked = true;  // window leaves the board: not a real five
                    break;
                }
                const Cell cell = b.at(r, c);
                if (cell == opp) {
                    blocked = true;
                    break;
                }
                if (cell == player) ++own;
            }
            if (!blocked) total += kWindowWeight[own];
        }
    }
    return total;
}

int chooseBlockerMove(const Board& b, std::mt19937_64& rng) {
    std::vector<int> candidates;
    b.candidateMoves(candidates, 2);
    if (candidates.empty()) {
        b.legalMoves(candidates);
        if (candidates.empty()) return -1;
    }
    const Cell me = b.toMove();
    const Cell opp = opponentCell(me);
    for (int pos : candidates) {
        if (pointScore(b, pos, me) >= kWinThreshold) return pos;
    }
    for (int pos : candidates) {
        if (pointScore(b, pos, opp) >= kWinThreshold) return pos;
    }
    std::uniform_int_distribution<size_t> dist(0, candidates.size() - 1);
    return candidates[dist(rng)];
}

int chooseGreedyMove(const Board& b) {
    std::vector<int> candidates;
    b.candidateMoves(candidates, 2);
    if (candidates.empty()) {
        b.legalMoves(candidates);
        if (candidates.empty()) return -1;
    }

    const Cell me = b.toMove();
    const Cell opp = opponentCell(me);
    const int center = kBoardSize / 2;

    int bestMove = candidates.front();
    double bestPriority = -1.0;
    double bestScore = -std::numeric_limits<double>::infinity();

    for (int pos : candidates) {
        const double attack = pointScore(b, pos, me);
        const double defense = pointScore(b, pos, opp);
        double priority = 0.0;
        double score = 0.0;
        if (attack >= kWinThreshold) {
            priority = 3.0;  // win now
            score = attack;
        } else if (defense >= kWinThreshold) {
            priority = 2.0;  // must block
            score = defense;
        } else {
            priority = 1.0;
            score = attack + 0.85 * defense;
            // Prefer the center when the position is quiet.
            const double dist =
                std::abs(rowOf(pos) - center) + std::abs(colOf(pos) - center);
            score += (kBoardSize * 2 - dist) * 0.5;
        }
        if (priority > bestPriority ||
            (priority == bestPriority && score > bestScore)) {
            bestPriority = priority;
            bestScore = score;
            bestMove = pos;
        }
    }
    return bestMove;
}

}  // namespace gomoku
