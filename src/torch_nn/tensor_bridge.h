#pragma once

#include <torch/torch.h>

#include <vector>

#include "algo/rollout.h"
#include "torch_nn/ppo_learner.h"

namespace torch_nn {

// Converts merged transitions into PPO tensors: computes GAE per gameId
// (per-seat stream), normalizes advantages, and stacks observation planes.
BatchTensors transitionsToBatch(const std::vector<algo::Transition>& trInput,
                                float gamma, float lambda,
                                torch::Device device);

}  // namespace torch_nn
