#pragma once

#include <torch/torch.h>

#include <string>
#include <vector>

#include "torch_nn/model.h"

namespace torch_nn {

// Actor (policy network) for PPO. Same residual CNN trunk as the Gomoku
// network, but only a policy head. The final linear layer is zero-initialized
// (uniform over legal moves at start), matching the sibling PerfectPaoCPP
// Actor.
// Input:  states [B, 3, 15, 15] (own stones, opponent stones, last move)
// Output: logits [B, 225] with illegal (occupied) cells masked to -1e9.
class ActorImpl : public torch::nn::Module {
public:
    explicit ActorImpl(const ModelConfig& cfg = ModelConfig{});

    torch::Tensor forward(torch::Tensor states);

    void save(const std::string& path) const;
    void load(const std::string& path);

    ModelConfig config;
    torch::nn::Conv2d convIn{nullptr};
    torch::nn::BatchNorm2d bnIn{nullptr};
    std::vector<ResBlock> blocks;
    torch::nn::Conv2d policyConv{nullptr};
    torch::nn::BatchNorm2d policyBn{nullptr};
    torch::nn::Linear policyFc{nullptr};
};
TORCH_MODULE(Actor);

// Critic (perfect-information value network) for PPO. For fully observable
// Gomoku it consumes the same board planes as Actor, but is a separate network
// and optimizer. Linear value output, final layer zero-initialized.
// Input:  states [B, 3, 15, 15]
// Output: value [B, 1]
class CriticImpl : public torch::nn::Module {
public:
    explicit CriticImpl(const ModelConfig& cfg = ModelConfig{});

    torch::Tensor forward(torch::Tensor states);

    void save(const std::string& path) const;
    void load(const std::string& path);

    ModelConfig config;
    torch::nn::Conv2d convIn{nullptr};
    torch::nn::BatchNorm2d bnIn{nullptr};
    std::vector<ResBlock> blocks;
    torch::nn::Conv2d valueConv{nullptr};
    torch::nn::BatchNorm2d valueBn{nullptr};
    torch::nn::Linear valueFc1{nullptr};
    torch::nn::Linear valueFc2{nullptr};
};
TORCH_MODULE(Critic);

// Copy parameters and buffers (including BatchNorm stats) between modules.
void copyActorParameters(Actor& src, Actor& dst);
void copyCriticParameters(Critic& src, Critic& dst);

}  // namespace torch_nn
