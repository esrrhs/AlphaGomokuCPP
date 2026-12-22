#pragma once

#include <torch/torch.h>

#include <string>
#include <utility>
#include <vector>

#include "gomoku/board.h"
#include "gomoku/features.h"

namespace torch_nn {

struct ModelConfig {
    int64_t channels = 64;
    int64_t blocks = 4;
    int64_t valueHidden = 128;
};

struct ResBlockImpl : torch::nn::Module {
    explicit ResBlockImpl(int64_t channels);
    torch::Tensor forward(torch::Tensor x);

    torch::nn::Conv2d conv1{nullptr};
    torch::nn::Conv2d conv2{nullptr};
    torch::nn::BatchNorm2d bn1{nullptr};
    torch::nn::BatchNorm2d bn2{nullptr};
};
TORCH_MODULE(ResBlock);

// AlphaZero-style residual policy+value network for 15x15 Gomoku.
// Input:  [B, 3, 15, 15] planes (own stones, opponent stones, last move)
// Output: policy logits [B, 225] and tanh value [B] (side-to-move view).
class GomokuNetImpl : public torch::nn::Module {
public:
    explicit GomokuNetImpl(const ModelConfig& cfg);

    std::pair<torch::Tensor, torch::Tensor> forward(const torch::Tensor& x);

    void save(const std::string& path) const;
    void load(const std::string& path);

    ModelConfig config;
    torch::nn::Conv2d convIn{nullptr};
    torch::nn::BatchNorm2d bnIn{nullptr};
    std::vector<ResBlock> blocks;
    torch::nn::Conv2d policyConv{nullptr};
    torch::nn::BatchNorm2d policyBn{nullptr};
    torch::nn::Linear policyFc{nullptr};
    torch::nn::Conv2d valueConv{nullptr};
    torch::nn::BatchNorm2d valueBn{nullptr};
    torch::nn::Linear valueFc1{nullptr};
    torch::nn::Linear valueFc2{nullptr};
};
TORCH_MODULE(GomokuNet);

}  // namespace torch_nn
