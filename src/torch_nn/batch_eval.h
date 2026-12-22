#pragma once

#include <torch/torch.h>

#include <vector>

#include "algo/mcts.h"
#include "torch_nn/model.h"

namespace torch_nn {

// Evaluator backed by a LibTorch network. Masks illegal cells before softmax
// so the returned policies are proper distributions over legal moves.
class NeuralEvaluator : public algo::Evaluator {
public:
    NeuralEvaluator(GomokuNet net, torch::Device device);

    void evaluate(const std::vector<gomoku::Board>& boards,
                  std::vector<algo::PolicyArray>& policies,
                  std::vector<float>& values) override;

private:
    GomokuNet net_;
    torch::Device device_;
};

}  // namespace torch_nn
