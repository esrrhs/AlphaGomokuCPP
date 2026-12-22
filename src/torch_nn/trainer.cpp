#include "torch_nn/trainer.h"

#include <algorithm>

namespace torch_nn {

Trainer::Trainer(GomokuNet net, const TrainConfig& cfg, torch::Device device)
    : net_(std::move(net)), cfg_(cfg), device_(device) {
    torch::optim::AdamOptions opts(cfg_.lr);
    opts.betas(std::make_tuple(0.9, 0.999)).eps(1e-8);
    opts.weight_decay(cfg_.weightDecay);
    optimizer_ = std::make_unique<torch::optim::Adam>(net_->parameters(), opts);
}

void Trainer::setLr(float lr) {
    cfg_.lr = lr;
    for (auto& group : optimizer_->param_groups()) {
        static_cast<torch::optim::AdamOptions&>(group.options()).lr(lr);
    }
}

TrainStats Trainer::trainStep(const algo::ReplayBuffer& buffer, std::mt19937_64& rng) {
    TrainStats stats;
    const size_t n = buffer.size();
    if (n == 0) return stats;

    const int64_t B =
        std::min<int64_t>(static_cast<int64_t>(std::max(1, cfg_.batchSize)), static_cast<int64_t>(n));
    const int64_t perBoard = gomoku::kInputPlanes * gomoku::kCells;

    auto opts = torch::TensorOptions().dtype(torch::kFloat32);
    torch::Tensor x = torch::empty(
        {B, gomoku::kInputPlanes, gomoku::kBoardSize, gomoku::kBoardSize}, opts);
    torch::Tensor targetPolicy = torch::zeros({B, gomoku::kCells}, opts);
    torch::Tensor targetValue = torch::empty({B}, opts);

    float* px = x.data_ptr<float>();
    float* pp = targetPolicy.data_ptr<float>();
    float* pv = targetValue.data_ptr<float>();

    std::uniform_int_distribution<size_t> sampleDist(0, n - 1);
    std::uniform_int_distribution<int> symDist(0, gomoku::kNumSymmetries - 1);
    for (int64_t i = 0; i < B; ++i) {
        const gomoku::Sample& s = buffer.sampleAt(sampleDist(rng));
        const int sym = cfg_.augment ? symDist(rng) : 0;
        gomoku::encodeSample(s, sym, px + i * perBoard);
        float* row = pp + i * gomoku::kCells;
        for (int pos = 0; pos < gomoku::kCells; ++pos) {
            row[gomoku::transformPos(pos, sym)] = s.policy[static_cast<size_t>(pos)];
        }
        pv[i] = s.value;
    }

    x = x.to(device_);
    targetPolicy = targetPolicy.to(device_);
    targetValue = targetValue.to(device_);

    net_->train();
    auto out = net_->forward(x);
    auto logProbs = torch::log_softmax(out.first, /*dim=*/1);
    auto policyLoss = -(targetPolicy * logProbs).sum(/*dim=*/1).mean();
    auto valueLoss = torch::mse_loss(out.second, targetValue);
    auto totalLoss = policyLoss + cfg_.valueCoef * valueLoss;

    optimizer_->zero_grad();
    totalLoss.backward();
    if (cfg_.gradClip > 0.0f) {
        torch::nn::utils::clip_grad_norm_(net_->parameters(), cfg_.gradClip);
    }
    optimizer_->step();

    stats.policyLoss = policyLoss.item<float>();
    stats.valueLoss = valueLoss.item<float>();
    stats.totalLoss = totalLoss.item<float>();
    stats.samples = static_cast<int>(B);
    return stats;
}

}  // namespace torch_nn
