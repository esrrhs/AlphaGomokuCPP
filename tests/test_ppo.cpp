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

