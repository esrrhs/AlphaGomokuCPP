#pragma once

#include <torch/torch.h>

#include <memory>
#include <string>

#include "torch_nn/ppo_models.h"

namespace torch_nn {

struct PPOConfig {
    float lr = 3e-4f;
    float clip = 0.2f;
    float entCoef = 0.03f;
    float vfCoef = 0.5f;
    float maxGradNorm = 0.5f;
    float criticMaxGradNorm = 5.0f;
    int epochs = 2;
    int minibatch = 2048;
    float targetKL = 0.03f;
};

struct BatchTensors {
    torch::Tensor states;     // [B, 3, 15, 15]
    torch::Tensor actions;    // [B] (int64)
    torch::Tensor oldLogp;    // [B] (float32)
    torch::Tensor adv;        // [B] (float32)
    torch::Tensor ret;        // [B] (float32)
    torch::Tensor oldValue;   // [B] (float32)
};

struct PPOStats {
    double pgLoss = 0;
    double vLoss = 0;
    double entropy = 0;
    double kl = 0;
    double clipFraction = 0;
    int epochsCompleted = 0;
};

// PPO actor-critic learner mirroring PerfectPaoCPP/PerfectDouCPP:
// separate Adam optimizers for Actor and Critic, clipped surrogate policy
// loss + entropy bonus, clipped critic MSE, gradient clipping, fixed lr/ent
// with per-epoch KL early stopping.
class PPOLearner {
public:
    PPOLearner(Actor actor, Critic critic, const PPOConfig& cfg, torch::Device device = torch::kCPU);

    void setLr(float lr);
    void setEntCoef(float entCoef);

    PPOStats update(BatchTensors& batch);

    void saveOptimizer(const std::string& path) const;
    void loadOptimizer(const std::string& path);
    void saveOptimizer(const std::string& actorOptPath, const std::string& criticOptPath) const;
    void loadOptimizer(const std::string& actorOptPath, const std::string& criticOptPath);

    Actor actor;
    Critic critic;
    PPOConfig config;
    torch::Device device;
    std::unique_ptr<torch::optim::Adam> actorOpt;
    std::unique_ptr<torch::optim::Adam> criticOpt;
};

}  // namespace torch_nn
