#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "algo/arena.h"
#include "algo/mcts.h"
#include "algo/selfplay.h"

using namespace gomoku;

namespace {

// Uniform-policy / zero-value stub evaluator; records batching behaviour.
class UniformEvaluator : public algo::Evaluator {
public:
    int calls = 0;
    int maxBatch = 0;
    int totalBoards = 0;

    void evaluate(const std::vector<Board>& boards,
                  std::vector<algo::PolicyArray>& policies,
                  std::vector<float>& values) override {
        ++calls;
        maxBatch = std::max(maxBatch, static_cast<int>(boards.size()));
        totalBoards += static_cast<int>(boards.size());
        policies.assign(boards.size(), algo::PolicyArray{});
        values.assign(boards.size(), 0.0f);
        for (size_t i = 0; i < boards.size(); ++i) {
            policies[i].fill(0.0f);
            std::vector<int> legal;
            boards[i].legalMoves(legal);
            ASSERT_FALSE(legal.empty());
            const float uni = 1.0f / static_cast<float>(legal.size());
            for (int m : legal) policies[i][m] = uni;
        }
    }
};

Board makeBlackFourInRow() {
    Board b;
    // Black: (7,3..7,6); white stones are scattered and harmless.
    // The 8th (white) move leaves Black to move.
    const int moves[] = {cellIndex(7, 3), cellIndex(0, 0), cellIndex(7, 4),
                         cellIndex(0, 2), cellIndex(7, 5), cellIndex(2, 0),
                         cellIndex(7, 6), cellIndex(4, 0)};
    for (int m : moves) {
        EXPECT_TRUE(b.play(m));
    }
    EXPECT_EQ(b.toMove(), kBlack);
    return b;
}

Board makeWhiteWonBoard() {
    Board b;
    const int moves[] = {cellIndex(0, 0),  cellIndex(7, 3), cellIndex(0, 2),
                         cellIndex(7, 4),  cellIndex(2, 0), cellIndex(7, 5),
                         cellIndex(2, 2),  cellIndex(7, 6), cellIndex(4, 0),
                         cellIndex(7, 7)};
    for (int m : moves) {
        EXPECT_TRUE(b.play(m));
    }
    EXPECT_EQ(b.result(), GameResult::WhiteWin);
    return b;
}

}  // namespace

TEST(MCTSTest, FindsImmediateWin) {
    Board b = makeBlackFourInRow();
    algo::MCTSConfig cfg;
    cfg.simulations = 400;
    cfg.cPuct = 1.5f;
    cfg.addRootNoise = false;

    algo::MCTS mcts(cfg);
    mcts.reset(b);
    UniformEvaluator eval;
    mcts.search(eval);

    EXPECT_EQ(mcts.rootVisits(), 400);
    const int move = mcts.bestMove();
    ASSERT_GE(move, 0);
    Board after = b;
    ASSERT_TRUE(after.play(move));
    EXPECT_EQ(after.result(), GameResult::BlackWin) << "chosen move " << move;
    EXPECT_GT(mcts.rootValue(), 0.0f);
}

TEST(MCTSTest, TerminalRootIsHandled) {
    Board b = makeWhiteWonBoard();
    algo::MCTSConfig cfg;
    cfg.simulations = 4;
    cfg.addRootNoise = false;

    algo::MCTS mcts(cfg);
    mcts.reset(b);
    UniformEvaluator eval;
    mcts.search(eval);
    EXPECT_EQ(mcts.rootVisits(), 4);
    EXPECT_FLOAT_EQ(mcts.rootValue(), -1.0f);
    EXPECT_EQ(mcts.bestMove(), -1);
    std::mt19937_64 rng(1);
    EXPECT_EQ(mcts.sampleMove(0.0f, rng), -1);
    EXPECT_TRUE(mcts.rootTerminal());
}

TEST(MCTSTest, RootPolicyAndPriors) {
    Board b;
    b.play(cellIndex(7, 7));
    algo::MCTSConfig cfg;
    cfg.simulations = 60;
    cfg.addRootNoise = false;
    algo::MCTS mcts(cfg);
    mcts.reset(b);
    UniformEvaluator eval;
    mcts.search(eval);

    EXPECT_EQ(mcts.rootVisits(), 60);
    // Default candidateRadius = 2: 5x5 neighbourhood minus the center stone.
    EXPECT_EQ(mcts.numChildrenOfRoot(), 24);

    auto nearCenter = [](int pos) {
        return std::abs(rowOf(pos) - 7) <= 2 && std::abs(colOf(pos) - 7) <= 2;
    };

    const PolicyArray policy = mcts.rootPolicy(1.0f);
    double sum = 0.0;
    for (int pos = 0; pos < kCells; ++pos) {
        EXPECT_GE(policy[pos], 0.0f);
        if (pos == cellIndex(7, 7) || !nearCenter(pos)) {
            EXPECT_FLOAT_EQ(policy[pos], 0.0f);
        }
        sum += policy[pos];
    }
    EXPECT_NEAR(sum, 1.0, 1e-4);

    const PolicyArray greedy = mcts.rootPolicy(0.0f);
    int oneHot = 0;
    int oneHotPos = -1;
    for (int pos = 0; pos < kCells; ++pos) {
        if (greedy[pos] > 0.5f) {
            ++oneHot;
            oneHotPos = pos;
        }
    }
    EXPECT_EQ(oneHot, 1);
    EXPECT_TRUE(b.isLegal(oneHotPos));
    EXPECT_EQ(mcts.bestMove(), oneHotPos);

    const PolicyArray priors = mcts.rootPriors();
    double priorSum = 0.0;
    for (int pos = 0; pos < kCells; ++pos) {
        if (pos == cellIndex(7, 7) || !nearCenter(pos)) {
            EXPECT_FLOAT_EQ(priors[pos], 0.0f);
        } else {
            EXPECT_NEAR(priors[pos], 1.0f / 24.0f, 1e-5);
            priorSum += priors[pos];
        }
    }
    EXPECT_NEAR(priorSum, 1.0, 1e-4);
}

TEST(MCTSTest, CandidateRadiusZeroUsesAllLegalMoves) {
    Board b;
    b.play(cellIndex(7, 7));
    algo::MCTSConfig cfg;
    cfg.simulations = 4;
    cfg.addRootNoise = false;
    cfg.candidateRadius = 0;
    algo::MCTS mcts(cfg);
    mcts.reset(b);
    UniformEvaluator eval;
    mcts.search(eval);
    EXPECT_EQ(mcts.numChildrenOfRoot(), kCells - 1);

    const PolicyArray priors = mcts.rootPriors();
    EXPECT_FLOAT_EQ(priors[cellIndex(7, 7)], 0.0f);
    EXPECT_NEAR(priors[cellIndex(0, 0)], 1.0f / 224.0f, 1e-5);
}

TEST(MCTSTest, TemperatureSamplingIsLegal) {
    Board b = makeBlackFourInRow();
    algo::MCTSConfig cfg;
    cfg.simulations = 100;
    algo::MCTS mcts(cfg);
    mcts.reset(b);
    UniformEvaluator eval;
    mcts.search(eval);

    std::mt19937_64 rng(42);
    for (int i = 0; i < 20; ++i) {
        const int move = mcts.sampleMove(1.0f, rng);
        ASSERT_GE(move, 0);
        EXPECT_TRUE(b.isLegal(move));
    }
    const int greedyMove = mcts.sampleMove(0.0f, rng);
    EXPECT_EQ(greedyMove, mcts.bestMove());
    Board after = b;
    ASSERT_TRUE(after.play(greedyMove));
    EXPECT_EQ(after.result(), GameResult::BlackWin);
}

TEST(MCTSTest, DirichletNoiseMixesPriors) {
    Board b;
    const algo::PolicyArray noNoise = [&]() {
        algo::MCTSConfig cfg;
        cfg.simulations = 1;
        cfg.addRootNoise = false;
        cfg.candidateRadius = 0;  // test noise over all 225 moves on an empty board
        algo::MCTS mcts(cfg);
        mcts.reset(b, nullptr);
        UniformEvaluator eval;
        mcts.search(eval);
        return mcts.rootPriors();
    }();

    algo::MCTSConfig noiseCfg;
    noiseCfg.simulations = 1;
    noiseCfg.addRootNoise = true;
    noiseCfg.dirichletAlpha = 0.3f;
    noiseCfg.dirichletEps = 0.25f;
    noiseCfg.candidateRadius = 0;
    std::mt19937_64 rng(123);
    algo::MCTS noisy(noiseCfg);
    noisy.reset(b, &rng);
    UniformEvaluator eval;
    noisy.search(eval);
    const algo::PolicyArray priors = noisy.rootPriors();

    double sum = 0.0;
    int differing = 0;
    for (int pos = 0; pos < kCells; ++pos) {
        sum += priors[pos];
        // Mixed prior is at least (1 - eps) * uniform.
        EXPECT_GE(priors[pos], 0.75f / 225.0f - 1e-6f);
        if (std::fabs(priors[pos] - noNoise[pos]) > 1e-4f) ++differing;
    }
    EXPECT_NEAR(sum, 1.0, 1e-4);
    EXPECT_GT(differing, 10);
}

TEST(MCTSTest, SelfPlayRunnerBatchAndTargets) {
    algo::SelfPlayConfig cfg;
    cfg.games = 3;
    cfg.mcts.simulations = 6;
    cfg.mcts.addRootNoise = true;
    cfg.tempMoves = 4;
    cfg.maxPlies = 12;

    UniformEvaluator eval;
    algo::SelfPlayRunner runner(cfg);
    std::mt19937_64 rng(7);
    algo::SelfPlayStats stats;
    const auto samples = runner.generate(eval, rng, &stats);

    EXPECT_EQ(stats.games, 3);
    EXPECT_GT(stats.positions, 0);
    EXPECT_EQ(samples.size(), static_cast<size_t>(stats.positions));
    EXPECT_EQ(stats.blackWins + stats.whiteWins + stats.draws, 3);
    EXPECT_GT(eval.maxBatch, 1);
    for (const auto& s : samples) {
        EXPECT_TRUE(s.value == -1.0f || s.value == 0.0f || s.value == 1.0f);
        double sum = 0.0;
        for (float p : s.policy) {
            EXPECT_GE(p, 0.0f);
            sum += p;
        }
        EXPECT_NEAR(sum, 1.0, 1e-4);
    }
}

TEST(MCTSTest, SelfPlayLeagueUsesHistoricalPool) {
    auto hist = std::make_shared<UniformEvaluator>();
    algo::HistoricalPool pool;
    pool.recent.push_back(algo::PoolSnapshot{1, hist});

    algo::SelfPlayConfig cfg;
    cfg.games = 4;
    cfg.mcts.simulations = 4;
    cfg.tempMoves = 0;
    cfg.maxPlies = 6;
    cfg.historicalProb = 1.0f;
    cfg.historicalPool = &pool;

    UniformEvaluator current;
    algo::SelfPlayRunner runner(cfg);
    std::mt19937_64 rng(17);
    algo::SelfPlayStats stats;
    const auto samples = runner.generate(current, rng, &stats);

    EXPECT_EQ(stats.games, 4);
    EXPECT_EQ(stats.leagueGames, 4);
    EXPECT_EQ(samples.size(), static_cast<size_t>(stats.positions));
    EXPECT_GT(stats.positions, 0);
    // Only the current network's seat produces training samples, so league
    // games yield strictly fewer positions than recording both seats would.
    EXPECT_LT(stats.positions, stats.games * cfg.maxPlies);
    EXPECT_GT(hist->maxBatch, 0);
}

TEST(MCTSTest, ArenaColorSwappedMatches) {
    // Uniform-prior MCTS (neural stand-in) against the greedy heuristic and
    // against random: both games complete and results are consistent.
    algo::ArenaConfig acfg;
    acfg.games = 2;
    acfg.maxPlies = 30;
    acfg.neuralMcts.simulations = 4;
    acfg.neuralMcts.addRootNoise = false;

    UniformEvaluator eval;
    algo::Arena arena(acfg);
    std::mt19937_64 rng(11);

    const auto vsGreedy = arena.play(eval, nullptr, algo::OpponentKind::Greedy, rng);
    EXPECT_EQ(vsGreedy.games, 2);
    EXPECT_EQ(vsGreedy.wins + vsGreedy.draws + vsGreedy.losses, 2);
    EXPECT_NEAR(vsGreedy.score,
                (vsGreedy.wins + 0.5f * vsGreedy.draws) / 2.0f, 1e-6f);
    EXPECT_GT(vsGreedy.avgPlies, 0.0f);

    const auto vsRandom = arena.play(eval, nullptr, algo::OpponentKind::Random, rng);
    EXPECT_EQ(vsRandom.games, 2);
    EXPECT_EQ(vsRandom.wins + vsRandom.draws + vsRandom.losses, 2);

    const auto vsBlocker = arena.play(eval, nullptr, algo::OpponentKind::Blocker, rng);
    EXPECT_EQ(vsBlocker.games, 2);
    EXPECT_EQ(vsBlocker.wins + vsBlocker.draws + vsBlocker.losses, 2);
}

TEST(MCTSTest, ExactTacticsFindsWinAndForcedBlockInMinimalSims) {
    // 1. Immediate win for Black at (7,2) or (7,7).
    Board bWin = makeBlackFourInRow();
    algo::MCTSConfig cfg;
    cfg.simulations = 4;
    cfg.exactTactics = true;
    cfg.fpuReduction = 0.2f;
    cfg.addRootNoise = false;

    algo::MCTS mcts(cfg);
    mcts.reset(bWin);
    UniformEvaluator eval;
    mcts.search(eval);
    const int winMove = mcts.bestMove();
    ASSERT_GE(winMove, 0);
    Board afterWin = bWin;
    ASSERT_TRUE(afterWin.play(winMove));
    EXPECT_EQ(afterWin.result(), GameResult::BlackWin);

    // 2. Forced block: Black has closed-4 at (7,3..7,6) with White blocking (7,2);
    // White to move MUST play (7,7).
    Board bBlock;
    const int seq[] = {cellIndex(7, 3), cellIndex(7, 2), cellIndex(7, 4),
                       cellIndex(0, 0), cellIndex(7, 5), cellIndex(0, 2),
                       cellIndex(7, 6)};
    for (int m : seq) ASSERT_TRUE(bBlock.play(m));
    ASSERT_EQ(bBlock.toMove(), kWhite);
    mcts.reset(bBlock);
    mcts.search(eval);
    EXPECT_EQ(mcts.numChildrenOfRoot(), 1);
    EXPECT_EQ(mcts.bestMove(), cellIndex(7, 7));
}
