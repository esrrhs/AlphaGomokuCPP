#include "algo/arena.h"

#include <algorithm>

namespace algo {
namespace {

// Runs batched MCTS for a subset of games and returns greedy (visit argmax)
// moves aligned with `group`.
std::vector<int> searchGroup(const std::vector<int>& group,
                             const std::vector<gomoku::Board>& boards,
                             std::vector<MCTS>& trees,
                             const MCTSConfig& cfg,
                             Evaluator& evaluator,
                             std::mt19937_64& rng) {
    std::vector<int> moves(group.size(), -1);
    if (group.empty()) return moves;

    for (int g : group) trees[g].reset(boards[g], &rng);

    std::vector<SearchLeaf> leaves(group.size());
    std::vector<gomoku::Board> toEval;
    std::vector<PolicyArray> policies;
    std::vector<float> values;

    for (int sim = 0; sim < cfg.simulations; ++sim) {
        toEval.clear();
        for (size_t k = 0; k < group.size(); ++k) {
            leaves[k] = trees[group[k]].selectLeaf();
            if (leaves[k].needsEval) toEval.push_back(leaves[k].state);
        }
        policies.clear();
        values.clear();
        if (!toEval.empty()) evaluator.evaluate(toEval, policies, values);
        size_t e = 0;
        for (size_t k = 0; k < group.size(); ++k) {
            const int g = group[k];
            if (leaves[k].needsEval) {
                trees[g].applyEvaluation(leaves[k], policies[e], values[e]);
                ++e;
            } else {
                PolicyArray dummy{};
                trees[g].applyEvaluation(leaves[k], dummy, 0.0f);
            }
        }
    }

    for (size_t k = 0; k < group.size(); ++k) {
        moves[k] = trees[group[k]].sampleMove(0.0f, rng);
    }
    return moves;
}

}  // namespace

Arena::Arena(const ArenaConfig& cfg) : cfg_(cfg) {}

ArenaResult Arena::play(Evaluator& neuralEvaluator,
                        Evaluator* opponentEvaluator,
                        OpponentKind opponent,
                        std::mt19937_64& rng) const {
    const int G = std::max(1, cfg_.games);
    ArenaResult result;
    result.games = G;

    std::vector<gomoku::Board> boards(G);
    std::vector<gomoku::Cell> neuralColor(G, gomoku::kBlack);
    for (int g = 0; g < G; ++g) {
        const bool neuralIsBlack = ((g % 2 == 0) == cfg_.neuralFirstForEvenGames);
        neuralColor[g] = neuralIsBlack ? gomoku::kBlack : gomoku::kWhite;
    }

    std::vector<MCTS> neuralTrees;
    std::vector<MCTS> opponentTrees;
    neuralTrees.reserve(G);
    opponentTrees.reserve(G);
    for (int g = 0; g < G; ++g) {
        neuralTrees.emplace_back(cfg_.neuralMcts);
        opponentTrees.emplace_back(cfg_.opponentMcts);
    }

    std::vector<int> active;
    active.reserve(G);
    for (int g = 0; g < G; ++g) active.push_back(g);

    int totalPlies = 0;

    while (!active.empty()) {
        std::vector<int> neuralGroup;
        std::vector<int> opponentNeuralGroup;
        std::vector<int> neuralIndex(G, -1);
        std::vector<int> oppIndex(G, -1);

        for (int g : active) {
            const gomoku::Cell toMove = boards[g].toMove();
            if (toMove == neuralColor[g]) {
                neuralIndex[g] = static_cast<int>(neuralGroup.size());
                neuralGroup.push_back(g);
            } else if (opponent == OpponentKind::Neural) {
                oppIndex[g] = static_cast<int>(opponentNeuralGroup.size());
                opponentNeuralGroup.push_back(g);
            }
        }

        std::vector<int> neuralMoves;
        if (!neuralGroup.empty()) {
            neuralMoves = searchGroup(neuralGroup, boards, neuralTrees, cfg_.neuralMcts,
                                      neuralEvaluator, rng);
        }
        std::vector<int> oppMoves;
        if (opponent == OpponentKind::Neural && !opponentNeuralGroup.empty()) {
            if (!opponentEvaluator) {
                // No opponent evaluator supplied: behave as random to avoid
                // crashing a caller mistake.
                opponent = OpponentKind::Random;
            } else {
                oppMoves = searchGroup(opponentNeuralGroup, boards, opponentTrees,
                                       cfg_.opponentMcts, *opponentEvaluator, rng);
            }
        }

        std::vector<int> nextActive;
        nextActive.reserve(active.size());
        for (int g : active) {
            gomoku::Board& board = boards[g];
            const gomoku::Cell toMove = board.toMove();
            int move = -1;
            if (toMove == neuralColor[g]) {
                move = neuralMoves[neuralIndex[g]];
            } else if (opponent == OpponentKind::Neural) {
                move = oppMoves[oppIndex[g]];
            } else if (opponent == OpponentKind::Blocker) {
                move = gomoku::chooseBlockerMove(board, rng);
            } else if (opponent == OpponentKind::Greedy) {
                move = gomoku::chooseGreedyMove(board);
            } else {
                move = gomoku::chooseRandomMove(board, rng);
            }
            if (move >= 0) board.play(move);
            ++totalPlies;

            const bool cutoff = board.moveCount() >= cfg_.maxPlies;
            if (!board.isTerminal() && !cutoff) {
                nextActive.push_back(g);
                continue;
            }
            const gomoku::GameResult res =
                board.isTerminal() ? board.result() : gomoku::GameResult::Draw;
            const gomoku::Cell winner = gomoku::winnerCell(res);
            if (winner == gomoku::kEmpty) {
                ++result.draws;
            } else if (winner == neuralColor[g]) {
                ++result.wins;
            } else {
                ++result.losses;
            }
        }
        active.swap(nextActive);
    }

    result.score = (static_cast<float>(result.wins) + 0.5f * static_cast<float>(result.draws)) /
                   static_cast<float>(G);
    result.avgPlies = static_cast<float>(totalPlies) / static_cast<float>(G);
    return result;
}

}  // namespace algo
