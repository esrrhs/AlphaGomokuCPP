#pragma once

#include <torch/torch.h>

#include <string>
#include <vector>

#include "torch_nn/model.h"

namespace torch_nn {

// GroupNorm + KataGo-style Global-Pooling Residual Block for PPO.
// Uses GroupNorm (identical in train() and eval(), zero batch-size dependence)
// so PPO's importance ratio exp(curLogp - oldLogp) is exact and free of
// BatchNorm train/eval drift. A lightweight channel mean+max global pooling
// broadcast gives every cell immediate board-wide threat awareness.
struct PpoResBlockImpl : torch::nn::Module {
    explicit PpoResBlockImpl(int64_t channels);
    torch::Tensor forward(torch::Tensor x);

    torch::nn::Conv2d conv1{nullptr};
    torch::nn::GroupNorm gn1{nullptr};
    torch::nn::Conv2d conv2{nullptr};
    torch::nn::GroupNorm gn2{nullptr};
    torch::nn::Linear gpoolFc{nullptr};
};
TORCH_MODULE(PpoResBlock);

// Translation- and D4-equivariant Actor (policy network) for 15x15 Gomoku.
// Input:  states [B, 3, 15, 15] (own stones, opponent stones, last move)
//         Internally expanded via fixed D4-equivariant 5-window convs into
//         12 planes (raw stones + on-board border indicator + immediate 5/4/3
//         threat counts for both sides).
// Output: logits [B, 225] with illegal (occupied or outside radius-2
//         candidates when stones exist) cells masked to -1e9.
// Policy head is fully convolutional (no position-specific 450->225 dense
// layer) with global-pooling context, so tactical patterns learned anywhere
// generalize immediately across all 225 cells.
class ActorImpl : public torch::nn::Module {
public:
    explicit ActorImpl(const ModelConfig& cfg = ModelConfig{});

    torch::Tensor forward(torch::Tensor states);

    void save(const std::string& path) const;
    void load(const std::string& path);

    ModelConfig config;
    torch::Tensor winKernel;  // non-trainable [4, 1, 5, 5] directional 5-window buffer
    torch::nn::Conv2d convIn{nullptr};
    torch::nn::GroupNorm gnIn{nullptr};
    std::vector<PpoResBlock> blocks;
    torch::nn::Conv2d policyConv1{nullptr};
    torch::nn::GroupNorm policyGn{nullptr};
    torch::nn::Linear policyGpoolFc{nullptr};
    torch::nn::Conv2d policyConv2{nullptr};
};
TORCH_MODULE(Actor);

// Translation- and D4-invariant Critic (value network) for 15x15 Gomoku.
// Uses the same 12-plane tactical stem, GroupNorm + GlobalPool residual trunk,
// and a global mean+max pooling value head (linear output, final layer
// zero-initialized).
// Input:  states [B, 3, 15, 15]
// Output: value [B, 1]
class CriticImpl : public torch::nn::Module {
public:
    explicit CriticImpl(const ModelConfig& cfg = ModelConfig{});

    torch::Tensor forward(torch::Tensor states);

    void save(const std::string& path) const;
    void load(const std::string& path);

    ModelConfig config;
    torch::Tensor winKernel;  // non-trainable [4, 1, 5, 5] directional 5-window buffer
    torch::nn::Conv2d convIn{nullptr};
    torch::nn::GroupNorm gnIn{nullptr};
    std::vector<PpoResBlock> blocks;
    torch::nn::Conv2d valueConv{nullptr};
    torch::nn::GroupNorm valueGn{nullptr};
    torch::nn::Linear valueFc1{nullptr};
    torch::nn::Linear valueFc2{nullptr};
};
TORCH_MODULE(Critic);

// Copy parameters and buffers between modules.
void copyActorParameters(Actor& src, Actor& dst);
void copyCriticParameters(Critic& src, Critic& dst);

}  // namespace torch_nn
