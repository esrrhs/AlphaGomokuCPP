#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <random>

#include "algo/replay.h"
#include "torch_nn/model.h"

namespace torch_nn {

struct TrainConfig {
    float lr = 1e-3f;
    float weightDecay = 1e-4f;
    float valueCoef = 1.0f;
    float gradClip = 5.0f;  // <= 0 disables clipping
    int batchSize = 256;
    bool augment = true;  // random D4 symmetry per training sample
};

struct TrainStats {
    float policyLoss = 0.0f;
    float valueLoss = 0.0f;
    float totalLoss = 0.0f;
    int samples = 0;
};

// AlphaZero-style supervised update on MCTS targets:
//   loss = cross_entropy(policy_logits, visit_policy) + valueCoef * MSE(value, z)
class Trainer {
public:
    Trainer(GomokuNet net, const TrainConfig& cfg, torch::Device device);

    TrainStats trainStep(const algo::ReplayBuffer& buffer, std::mt19937_64& rng);
    void setLr(float lr);

    const TrainConfig& config() const { return cfg_; }

private:
    GomokuNet net_;
    TrainConfig cfg_;
    torch::Device device_;
    std::unique_ptr<torch::optim::Adam> optimizer_;
};

}  // namespace torch_nn
