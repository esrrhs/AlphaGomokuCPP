#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <filesystem>
#include <memory>
#include <random>
#include <vector>

#include <torch/torch.h>

#include "algo/eval_actor.h"
#include "algo/ppo.h"
#include "algo/replay.h"
#include "algo/rollout.h"
#include "torch_nn/ppo_learner.h"
#include "torch_nn/ppo_models.h"
#include "torch_nn/tensor_bridge.h"

namespace {

torch_nn::ModelConfig tinyConfig() {
    torch_nn::ModelConfig cfg;
    cfg.channels = 8;
    cfg.blocks = 1;
    cfg.valueHidden = 8;
    return cfg;
}

}  // namespace

TEST(PPOTest, GaeChainsPerGameId) {
    std::vector<algo::Transition> tr(3);
    tr[0].gameId = 7;
    tr[0].reward = 0.0f;
    tr[0].value = 0.5f;
    tr[1].gameId = 7;
    tr[1].reward = 0.0f;
    tr[1].value = 1.0f;
    tr[2].gameId = 7;
    tr[2].reward = 1.0f;
    tr[2].value = 1.0f;
    tr[2].terminal = true;

    algo::assignEpisodeReturns(tr, 1.0f, 0.95f);
    // Terminal transition: adv = 1 - 1 = 0, ret = 1.
    EXPECT_NEAR(tr[2].adv, 0.0f, 1e-5f);
    EXPECT_NEAR(tr[2].ret, 1.0f, 1e-5f);
    // Middle: delta = 0 + 1 - 1 = 0, gae = 0.
    EXPECT_NEAR(tr[1].adv, 0.0f, 1e-5f);
    EXPECT_NEAR(tr[1].ret, 1.0f, 1e-5f);
    // First: delta = 0 + 1 - 0.5 = 0.5, gae = 0.5.
    EXPECT_NEAR(tr[0].adv, 0.5f, 1e-5f);
    EXPECT_NEAR(tr[0].ret, 1.0f, 1e-5f);
}

TEST(PPOTest, RolloutLeagueAndTransitions) {
    torch::set_num_threads(1);
    const auto cfgModel = tinyConfig();
    torch_nn::Actor actor(cfgModel);
    torch_nn::Critic critic(cfgModel);
    actor->eval();
    critic->eval();

    auto snap = std::make_shared<algo::HistoricalActorSnapshot>();
    snap->update = 1;
    snap->actor = torch_nn::Actor(cfgModel);
    torch_nn::copyActorParameters(actor, snap->actor);
    snap->actor->eval();
    auto pool = std::make_shared<algo::HistoricalPool>();
    pool->recent.push_back(snap);
    pool->archive.push_back(snap);

    algo::RolloutConfig rc;
    rc.gamesPerUpdate = 8;
    rc.threads = 1;
    rc.seed = 123;
    rc.historicalProb = 0.5f;
    rc.ruleOpponentProb = 0.25f;
    rc.searchOpponentProb = 0.0f;
    rc.historicalPool = pool.get();
    rc.oracleReward = true;
    rc.oracleCoef = 0.2f;

    std::array<std::vector<algo::Transition>, 2> streams;
    algo::RolloutStats stats;
    algo::collectRollout(actor, critic, rc, streams, stats);

    EXPECT_EQ(stats.games, 8);
    EXPECT_EQ(stats.pureSelfPlayGames + stats.historicalGames + stats.ruleGames, 8);
    EXPECT_GT(stats.moves, 0);
    const size_t total = streams[0].size() + streams[1].size();
    EXPECT_GT(total, 0u);
    EXPECT_EQ(static_cast<long long>(total),
              stats.transitions[0] + stats.transitions[1]);
    for (int s = 0; s < 2; ++s) {
        for (const auto& t : streams[s]) {
            EXPECT_GE(t.action, 0);
            EXPECT_LT(t.action, gomoku::kCells);
            EXPECT_TRUE(std::isfinite(t.logp));
            EXPECT_TRUE(std::isfinite(t.value));
        }
    }
}

TEST(PPOTest, LearnerUpdateAndActorEval) {
    torch::set_num_threads(1);
    const auto cfgModel = tinyConfig();
    torch_nn::Actor actor(cfgModel);
    torch_nn::Critic critic(cfgModel);
    actor->eval();
    critic->eval();

    algo::RolloutConfig rc;
    rc.gamesPerUpdate = 4;
    rc.threads = 1;
    rc.seed = 7;
    rc.historicalProb = 0.0f;
    rc.ruleOpponentProb = 0.0f;
    rc.searchOpponentProb = 0.0f;
    rc.oracleReward = true;
    std::array<std::vector<algo::Transition>, 2> streams;
    algo::RolloutStats stats;
    algo::collectRollout(actor, critic, rc, streams, stats);
    ASSERT_GT(streams[0].size() + streams[1].size(), 0u);

    std::vector<algo::Transition> all;
    all.insert(all.end(), streams[0].begin(), streams[0].end());
    all.insert(all.end(), streams[1].begin(), streams[1].end());
    auto batch = torch_nn::transitionsToBatch(all, 1.0f, 0.95f, torch::kCPU);
    ASSERT_EQ(batch.states.size(0), static_cast<int64_t>(all.size()));
    ASSERT_EQ(batch.states.size(1), gomoku::kInputPlanes);
    ASSERT_EQ(batch.states.size(2), gomoku::kBoardSize);
    ASSERT_EQ(batch.states.size(3), gomoku::kBoardSize);

    torch_nn::PPOConfig pcfg;
    pcfg.epochs = 1;
    pcfg.minibatch = 32;
    torch_nn::Actor a2(cfgModel);
    torch_nn::Critic c2(cfgModel);
    torch_nn::copyActorParameters(actor, a2);
    torch_nn::copyCriticParameters(critic, c2);
    torch_nn::PPOLearner learner(a2, c2, pcfg, torch::kCPU);
    const auto ps = learner.update(batch);
    EXPECT_EQ(ps.epochsCompleted, 1);
    EXPECT_TRUE(std::isfinite(ps.pgLoss));
    EXPECT_TRUE(std::isfinite(ps.vLoss));
    EXPECT_TRUE(std::isfinite(ps.entropy));

    const std::string tmp = "ppo_test_tmp";
    std::filesystem::create_directories(tmp);
    a2->save(tmp + "/actor.pt");
    algo::ActorEvalConfig ecfg;
    ecfg.games = 2;
    ecfg.seed = 3;
    const auto ev = algo::evaluateActorAgainstGreedy(a2, ecfg);
    EXPECT_TRUE(ev.ok);
    EXPECT_EQ(ev.games, 2);
    EXPECT_GE(ev.score, 0.0);
    EXPECT_LE(ev.score, 1.0);
    EXPECT_GT(ev.avgPlies, 0.0);
    std::filesystem::remove_all(tmp);
}

TEST(PPOTest, GroupNormExactRatioBeforeFirstStepAndCandidateMasking) {
    torch::set_num_threads(1);
    const auto cfgModel = tinyConfig();
    torch_nn::Actor actor(cfgModel);
    torch_nn::Critic critic(cfgModel);
    actor->eval();
    critic->eval();

    // Verify candidate-radius-2 masking on a non-empty board.
    gomoku::Board b;
    ASSERT_TRUE(b.play(gomoku::cellIndex(7, 7)));
    torch::Tensor state = torch::empty(
        {1, gomoku::kInputPlanes, gomoku::kBoardSize, gomoku::kBoardSize}, torch::kFloat32);
    gomoku::encodeBoard(b, 0, state.data_ptr<float>());
    torch::Tensor logits = actor->forward(state);
    const float* lp = logits.data_ptr<float>();
    EXPECT_LT(lp[gomoku::cellIndex(7, 7)], -1e8f);   // occupied
    EXPECT_LT(lp[gomoku::cellIndex(0, 0)], -1e8f);   // far outside radius-2
    EXPECT_GT(lp[gomoku::cellIndex(7, 8)], -1e5f);   // inside radius-2

    // Collect rollout in eval() mode, then evaluate curLogp in train() mode
    // before any gradient update: GroupNorm guarantees ratio == 1.0 exactly.
    algo::RolloutConfig rc;
    rc.gamesPerUpdate = 4;
    rc.threads = 1;
    rc.seed = 42;
    rc.historicalProb = 0.0f;
    rc.ruleOpponentProb = 0.0f;
    rc.d4Augment = true;
    rc.oracleReward = true;
    rc.oracleCoef = 0.02f;
    std::array<std::vector<algo::Transition>, 2> streams;
    algo::RolloutStats stats;
    algo::collectRollout(actor, critic, rc, streams, stats);

    std::vector<algo::Transition> all;
    all.insert(all.end(), streams[0].begin(), streams[0].end());
    all.insert(all.end(), streams[1].begin(), streams[1].end());
    ASSERT_GT(all.size(), 0u);
    auto batch = torch_nn::transitionsToBatch(all, 1.0f, 0.95f, torch::kCPU);

    actor->train();
    torch::NoGradGuard ng;
    auto trainLogits = actor->forward(batch.states);
    auto logProbs = torch::log_softmax(trainLogits, /*dim=*/1);
    auto curLogp = logProbs.gather(1, batch.actions.unsqueeze(1)).squeeze(1);
    const float maxDiff = torch::max(torch::abs(curLogp - batch.oldLogp)).item<float>();
    EXPECT_LT(maxDiff, 1e-4f);
}

TEST(PPOTest, PbrsOracleTelescopesWithoutRewardHacking) {
    torch::set_num_threads(1);
    const auto cfgModel = tinyConfig();
    torch_nn::Actor actor(cfgModel);
    torch_nn::Critic critic(cfgModel);
    actor->eval();
    critic->eval();

    algo::RolloutConfig rc;
    rc.gamesPerUpdate = 8;
    rc.threads = 1;
    rc.seed = 99;
    rc.gamma = 1.0f;
    rc.historicalProb = 0.0f;
    rc.ruleOpponentProb = 0.0f;
    rc.randomOpenPlies = 0;  // empty board start -> initial Phi(s_0) == 0
    rc.oracleReward = true;
    rc.oracleCoef = 0.1f;

    std::array<std::vector<algo::Transition>, 2> streams;
    algo::RolloutStats stats;
    algo::collectRollout(actor, critic, rc, streams, stats);

    // Sum rewards per gameId: with exact PBRS (gamma=1, Phi(terminal)=0),
    // every seat's total return equals payoff - Phi(s_0)*coef.
    // Since s_0 has at most 1 stone (Black ply 0 has Phi=0; White ply 1 has
    // |Phi| <= 1), total reward is strictly bounded within [-1.15, +1.15]
    // regardless of how many plies the game lasted!
    std::unordered_map<int, float> totalReward;
    for (int s = 0; s < 2; ++s) {
        for (const auto& t : streams[s]) {
            totalReward[t.gameId] += t.reward;
        }
    }
    ASSERT_FALSE(totalReward.empty());
    for (const auto& [gid, sumR] : totalReward) {
        EXPECT_LE(std::fabs(sumR), 1.15f)
            << "gameId " << gid << " reward sum " << sumR << " indicates non-telescoping leak";
    }
}

TEST(PPOTest, MctsSelfPlayAndDistillationAndEvalHelpers) {
    torch::set_num_threads(1);
    const auto cfgModel = tinyConfig();
    torch_nn::Actor actor(cfgModel);
    torch_nn::Critic critic(cfgModel);

    algo::MctsSelfPlayConfig mcfg;
    mcfg.games = 2;
    mcfg.simulations = 8;
    mcfg.randomOpenPlies = 2;
    mcfg.seed = 11;
    algo::MctsSelfPlayStats mstats;
    auto samples = algo::collectMctsSelfPlay(actor, critic, mcfg, &mstats);
    EXPECT_EQ(mstats.games, 2);
    EXPECT_GT(samples.size(), 0u);

    algo::ReplayBuffer replay(1024);
    replay.add(samples);

    torch_nn::PPOConfig pcfg;
    torch_nn::PPOLearner learner(actor, critic, pcfg, torch::kCPU);
    std::mt19937_64 rng(7);
    const auto ds = learner.distillMcts(replay, rng, /*batchSize=*/16, /*steps=*/2, 1.0f);
    EXPECT_EQ(ds.steps, 2);
    EXPECT_TRUE(std::isfinite(ds.policyLoss));
    EXPECT_TRUE(std::isfinite(ds.valueLoss));
    EXPECT_GE(ds.policyLoss, 0.0);
    EXPECT_GE(ds.valueLoss, 0.0);

    // Check D4 greedy and MCTS Actor+Critic move helpers on a mid-game board.
    gomoku::Board b;
    ASSERT_TRUE(b.play(gomoku::cellIndex(7, 7)));
    ASSERT_TRUE(b.play(gomoku::cellIndex(7, 8)));
    const int d4mv = algo::d4GreedyActorMove(actor, b);
    EXPECT_TRUE(b.isLegal(d4mv));

    algo::MCTSConfig evalMcts;
    evalMcts.simulations = 8;
    evalMcts.exactTactics = true;
    evalMcts.fpuReduction = 0.2f;
    const int mctsMv = algo::mctsActorCriticMove(actor, critic, b, evalMcts, rng, false);
    EXPECT_TRUE(b.isLegal(mctsMv));
}

