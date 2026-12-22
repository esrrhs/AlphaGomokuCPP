#include "algo/selfplay.h"

#include <algorithm>
#include <cmath>

namespace algo {

SelfPlayRunner::SelfPlayRunner(const SelfPlayConfig& cfg) : cfg_(cfg) {}

std::vector<gomoku::Sample> SelfPlayRunner::generate(Evaluator& evaluator,
                                                     std::mt19937_64& rng,
                                                     SelfPlayStats* stats) {
    struct PendingGame {
        std::vector<gomoku::Sample> samples;
        std::vector<gomoku::Cell> players;
    };

    const int G = std::max(1, cfg_.games);
    const int maxPlies = std::max(1, cfg_.maxPlies);
    std::vector<gomoku::Board> boards(G);
    std::vector<MCTS> trees;
    trees.reserve(G);
    for (int g = 0; g < G; ++g) trees.emplace_back(cfg_.mcts);
    std::vector<PendingGame> pending(G);

    std::vector<int> active;
    active.reserve(G);
    for (int g = 0; g < G; ++g) active.push_back(g);

    std::vector<gomoku::Sample> allSamples;
    SelfPlayStats localStats;
    localStats.games = G;
    int totalPlies = 0;

    while (!active.empty()) {
        // Phase A: batched MCTS for the current move of every active game.
        for (int g : active) trees[g].reset(boards[g], &rng);

        std::vector<SearchLeaf> leaves(active.size());
        std::vector<gomoku::Board> toEval;
        std::vector<PolicyArray> policies;
        std::vector<float> values;

        for (int sim = 0; sim < cfg_.mcts.simulations; ++sim) {
            toEval.clear();
            for (size_t k = 0; k < active.size(); ++k) {
                leaves[k] = trees[active[k]].selectLeaf();
                if (leaves[k].needsEval) {
                    toEval.push_back(leaves[k].state);
                }
            }
            policies.clear();
            values.clear();
            if (!toEval.empty()) {
                evaluator.evaluate(toEval, policies, values);
            }
            size_t e = 0;
            for (size_t k = 0; k < active.size(); ++k) {
                const int g = active[k];
                if (leaves[k].needsEval) {
                    trees[g].applyEvaluation(leaves[k], policies[e], values[e]);
                    ++e;
                } else {
                    PolicyArray dummy{};
                    trees[g].applyEvaluation(leaves[k], dummy, 0.0f);
                }
            }
        }

        // Phase B: pick moves, record training targets, advance boards.
        std::vector<int> nextActive;
        nextActive.reserve(active.size());
        for (int g : active) {
            gomoku::Board& board = boards[g];
            const float temp = board.moveCount() < cfg_.tempMoves ? cfg_.tempFirst : cfg_.tempAfter;

            PolicyArray target = trees[g].rootPolicy(1.0f);
            double targetSum = 0.0;
            for (float p : target) targetSum += p;
            if (targetSum <= 0.0) {
                // Degenerate budget (e.g. simulations == 1): uniform target.
                std::vector<int> legal;
                board.legalMoves(legal);
                if (!legal.empty()) {
                    const float uni = 1.0f / static_cast<float>(legal.size());
                    for (int m : legal) target[m] = uni;
                }
            }

            const int move = trees[g].sampleMove(temp, rng);
            pending[g].samples.push_back(gomoku::makeSample(board, target, 0.0f));
            pending[g].players.push_back(board.toMove());
            if (move >= 0) board.play(move);

            const bool cutoff = board.moveCount() >= maxPlies;
            if (!board.isTerminal() && !cutoff) {
                nextActive.push_back(g);
                continue;
            }

            // Finalize the game: assign outcomes from each sample's player.
            const gomoku::GameResult result = board.isTerminal() ? board.result() : gomoku::GameResult::Draw;
            const gomoku::Cell winner = gomoku::winnerCell(result);
            for (size_t i = 0; i < pending[g].samples.size(); ++i) {
                float v = 0.0f;
                if (winner != gomoku::kEmpty) {
                    v = pending[g].players[i] == winner ? 1.0f : -1.0f;
                }
                pending[g].samples[i].value = v;
            }
            if (result == gomoku::GameResult::BlackWin) {
                ++localStats.blackWins;
            } else if (result == gomoku::GameResult::WhiteWin) {
                ++localStats.whiteWins;
            } else {
                ++localStats.draws;
            }
            totalPlies += board.moveCount();
            localStats.positions += static_cast<int>(pending[g].samples.size());
            for (const auto& s : pending[g].samples) allSamples.push_back(s);
            pending[g].samples.clear();
            pending[g].players.clear();
        }
        active.swap(nextActive);
    }

    localStats.avgPlies = G > 0 ? static_cast<float>(totalPlies) / static_cast<float>(G) : 0.0f;
    if (stats) *stats = localStats;
    return allSamples;
}

}  // namespace algo
