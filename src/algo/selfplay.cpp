#include "algo/selfplay.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace algo {

SelfPlayRunner::SelfPlayRunner(const SelfPlayConfig& cfg) : cfg_(cfg) {}

std::vector<gomoku::Sample> SelfPlayRunner::generate(Evaluator& evaluator,
                                                     std::mt19937_64& rng,
                                                     SelfPlayStats* stats) {
    struct PendingGame {
        std::vector<gomoku::Sample> samples;
        std::vector<gomoku::Cell> players;
    };

    struct GamePlan {
        gomoku::Cell oppColor = gomoku::kEmpty;  // kEmpty = pure self-play
        std::shared_ptr<Evaluator> oppEvaluator;
    };

    const int G = std::max(1, cfg_.games);
    const int maxPlies = std::max(1, cfg_.maxPlies);
    std::vector<gomoku::Board> boards(G);
    std::vector<MCTS> trees;
    trees.reserve(G);
    for (int g = 0; g < G; ++g) trees.emplace_back(cfg_.mcts);
    std::vector<PendingGame> pending(G);

    std::vector<GamePlan> plans(G);
    SelfPlayStats localStats;
    localStats.games = G;

    const bool hasPool =
        cfg_.historicalProb > 0.0f && cfg_.historicalPool && !cfg_.historicalPool->empty();
    if (hasPool) {
        const HistoricalPool& pool = *cfg_.historicalPool;
        const bool hasRecent = !pool.recent.empty();
        const bool hasArchive = !pool.archive.empty();
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        for (int g = 0; g < G; ++g) {
            if (unit(rng) >= static_cast<double>(cfg_.historicalProb)) continue;
            const auto* list = &pool.recent;
            if (hasRecent && hasArchive) {
                if (unit(rng) < 0.3) list = &pool.archive;
            } else if (hasArchive) {
                list = &pool.archive;
            }
            if (list->empty()) continue;
            const PoolSnapshot& snap = (*list)[rng() % list->size()];
            if (!snap.evaluator) continue;
            plans[g].oppEvaluator = snap.evaluator;
            plans[g].oppColor = (rng() & 1) ? gomoku::kBlack : gomoku::kWhite;
            ++localStats.leagueGames;
        }
    }

    std::vector<int> active;
    active.reserve(G);
    for (int g = 0; g < G; ++g) active.push_back(g);

    std::vector<gomoku::Sample> allSamples;
    int totalPlies = 0;

    while (!active.empty()) {
        // Phase A: batched MCTS for the current move of every active game.
        for (int g : active) trees[g].reset(boards[g], &rng);

        std::vector<SearchLeaf> leaves(active.size());

        for (int sim = 0; sim < cfg_.mcts.simulations; ++sim) {
            // Group leaf positions by which network needs to evaluate them.
            std::vector<std::pair<Evaluator*, std::vector<int>>> groups;
            groups.reserve(2);
            for (size_t k = 0; k < active.size(); ++k) {
                const int g = active[k];
                leaves[k] = trees[g].selectLeaf();
                if (!leaves[k].needsEval) continue;
                Evaluator* ev = &evaluator;
                if (plans[g].oppEvaluator && boards[g].toMove() == plans[g].oppColor) {
                    ev = plans[g].oppEvaluator.get();
                }
                auto it = std::find_if(groups.begin(), groups.end(),
                                       [&](const auto& kv) { return kv.first == ev; });
                if (it == groups.end()) {
                    groups.push_back({ev, {static_cast<int>(k)}});
                } else {
                    it->second.push_back(static_cast<int>(k));
                }
            }

            for (const auto& group : groups) {
                std::vector<gomoku::Board> toEval;
                toEval.reserve(group.second.size());
                for (int k : group.second) toEval.push_back(leaves[k].state);
                std::vector<PolicyArray> policies;
                std::vector<float> values;
                group.first->evaluate(toEval, policies, values);
                for (size_t j = 0; j < group.second.size(); ++j) {
                    const int k = group.second[j];
                    trees[active[k]].applyEvaluation(leaves[k], policies[j], values[j]);
                }
            }

            PolicyArray dummy{};
            for (size_t k = 0; k < active.size(); ++k) {
                if (!leaves[k].needsEval) {
                    trees[active[k]].applyEvaluation(leaves[k], dummy, 0.0f);
                }
            }
        }

        // Phase B: pick moves, record training targets, advance boards.
        std::vector<int> nextActive;
        nextActive.reserve(active.size());
        for (int g : active) {
            gomoku::Board& board = boards[g];
            const bool oppTurn =
                plans[g].oppEvaluator && board.toMove() == plans[g].oppColor;

            PolicyArray target = trees[g].rootPolicy(1.0f);
            if (!oppTurn) {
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
            }

            // Training seats use the usual temperature schedule; frozen league
            // opponents play greedily so their moves are stable and strong.
            const float temp = oppTurn
                                   ? 0.0f
                                   : (board.moveCount() < cfg_.tempMoves ? cfg_.tempFirst
                                                                         : cfg_.tempAfter);
            const int move = trees[g].sampleMove(temp, rng);
            if (!oppTurn) {
                pending[g].samples.push_back(gomoku::makeSample(board, target, 0.0f));
                pending[g].players.push_back(board.toMove());
            }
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
