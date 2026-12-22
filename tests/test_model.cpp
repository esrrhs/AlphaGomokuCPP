#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cmath>
#include <filesystem>
#include <random>
#include <vector>

#include "algo/replay.h"
#include "torch_nn/batch_eval.h"
#include "torch_nn/checkpoint.h"
#include "torch_nn/model.h"
#include "torch_nn/trainer.h"

namespace {

torch_nn::ModelConfig tinyConfig() {
    torch_nn::ModelConfig cfg;
    cfg.channels = 8;
    cfg.blocks = 1;
    cfg.valueHidden = 16;
    return cfg;
}

}  // namespace

TEST(ModelTest, ForwardShapesAndValueRange) {
    torch_nn::GomokuNet net(tinyConfig());
    net->eval();
    torch::manual_seed(3);
    auto x = torch::randn({4, gomoku::kInputPlanes, gomoku::kBoardSize, gomoku::kBoardSize});
    auto out = net->forward(x);

    ASSERT_EQ(out.first.dim(), 2);
    EXPECT_EQ(out.first.size(0), 4);
    EXPECT_EQ(out.first.size(1), gomoku::kCells);
    ASSERT_EQ(out.second.dim(), 1);
    EXPECT_EQ(out.second.size(0), 4);
    EXPECT_GE(torch::min(out.second).item<float>(), -1.0001f);
    EXPECT_LE(torch::max(out.second).item<float>(), 1.0001f);
}

TEST(ModelTest, SaveLoadRoundtrip) {
    const std::string path = "test_gomoku_model_rt.pt";
    torch_nn::ModelConfig cfg = tinyConfig();

    torch_nn::GomokuNet net1(cfg);
    net1->eval();
    torch::manual_seed(5);
    auto x = torch::randn({2, gomoku::kInputPlanes, gomoku::kBoardSize, gomoku::kBoardSize});
    auto out1 = net1->forward(x);
    net1->save(path);

    torch_nn::GomokuNet net2(cfg);
    net2->eval();
    net2->load(path);
    auto out2 = net2->forward(x);

    EXPECT_TRUE(torch::allclose(out1.first, out2.first));
    EXPECT_TRUE(torch::allclose(out1.second, out2.second));
    std::filesystem::remove(path);
}

TEST(ModelTest, NeuralEvaluatorMasksIllegalMoves) {
    torch_nn::GomokuNet net(tinyConfig());
    net->eval();
    torch_nn::NeuralEvaluator evaluator(net, torch::Device(torch::kCPU));

    gomoku::Board b0;
    gomoku::Board b1;
    ASSERT_TRUE(b1.play(gomoku::cellIndex(7, 7)));
    std::vector<gomoku::Board> boards{b0, b1};
    std::vector<algo::PolicyArray> policies;
    std::vector<float> values;
    evaluator.evaluate(boards, policies, values);

    ASSERT_EQ(policies.size(), 2u);
    ASSERT_EQ(values.size(), 2u);
    for (size_t i = 0; i < policies.size(); ++i) {
        double sum = 0.0;
        for (int pos = 0; pos < gomoku::kCells; ++pos) {
            EXPECT_GE(policies[i][pos], 0.0f);
            sum += policies[i][pos];
        }
        EXPECT_NEAR(sum, 1.0, 1e-4);
        EXPECT_GE(values[i], -1.0001f);
        EXPECT_LE(values[i], 1.0001f);
    }
    EXPECT_FLOAT_EQ(policies[1][gomoku::cellIndex(7, 7)], 0.0f);
}

TEST(ModelTest, TrainerStepAndCheckpointRoundtrip) {
    torch_nn::ModelConfig cfg = tinyConfig();
    torch_nn::GomokuNet net(cfg);

    algo::ReplayBuffer buffer(8);
    for (int i = 0; i < 8; ++i) {
        gomoku::Sample s;
        s.stones.fill(0);
        s.stones[gomoku::cellIndex(7, 7)] = 1;
        s.lastMove = static_cast<int16_t>(gomoku::cellIndex(7, 7));
        s.policy.fill(1.0f / gomoku::kCells);
        s.value = (i % 2 == 0) ? 1.0f : -1.0f;
        buffer.add(s);
    }

    torch_nn::TrainConfig tcfg;
    tcfg.lr = 1e-3f;
    tcfg.batchSize = 4;
    torch_nn::Trainer trainer(net, tcfg, torch::Device(torch::kCPU));
    std::mt19937_64 rng(9);
    const auto stats = trainer.trainStep(buffer, rng);
    EXPECT_EQ(stats.samples, 4);
    EXPECT_TRUE(std::isfinite(stats.policyLoss));
    EXPECT_TRUE(std::isfinite(stats.valueLoss));
    EXPECT_TRUE(std::isfinite(stats.totalLoss));
    EXPECT_GE(stats.policyLoss, 0.0f);
    EXPECT_GE(stats.valueLoss, 0.0f);

    const std::string dir = "test_gomoku_ckpt";
    torch_nn::saveCheckpoint(net, dir, /*update=*/7, /*sims=*/32, /*seed=*/99);
    EXPECT_TRUE(std::filesystem::exists(dir + "/model.pt"));
    EXPECT_TRUE(std::filesystem::exists(dir + "/meta.txt"));

    torch_nn::CheckpointMeta meta;
    ASSERT_TRUE(torch_nn::readMeta(dir, meta));
    EXPECT_EQ(meta.update, 7);
    EXPECT_EQ(meta.config.channels, 8);
    EXPECT_EQ(meta.config.blocks, 1);
    EXPECT_EQ(meta.config.valueHidden, 16);
    EXPECT_EQ(meta.sims, 32);
    EXPECT_EQ(meta.seed, 99u);

    torch_nn::GomokuNet loaded(meta.config);
    ASSERT_TRUE(torch_nn::loadCheckpoint(loaded, dir));
    net->eval();
    loaded->eval();
    torch::manual_seed(11);
    auto x = torch::randn({2, gomoku::kInputPlanes, gomoku::kBoardSize, gomoku::kBoardSize});
    EXPECT_TRUE(torch::allclose(net->forward(x).first, loaded->forward(x).first));
    EXPECT_TRUE(torch::allclose(net->forward(x).second, loaded->forward(x).second));

    std::filesystem::remove_all(dir);
}
