#include "torch_nn/batch_eval.h"

#include <cstring>

namespace torch_nn {

NeuralEvaluator::NeuralEvaluator(GomokuNet net, torch::Device device)
    : net_(std::move(net)), device_(device) {}

void NeuralEvaluator::evaluate(const std::vector<gomoku::Board>& boards,
                               std::vector<algo::PolicyArray>& policies,
                               std::vector<float>& values) {
    const int64_t B = static_cast<int64_t>(boards.size());
    policies.assign(boards.size(), algo::PolicyArray{});
    values.assign(boards.size(), 0.0f);
    if (B == 0) return;

    const int64_t perBoard = gomoku::kInputPlanes * gomoku::kCells;
    auto opts = torch::TensorOptions().dtype(torch::kFloat32);
    torch::Tensor x = torch::empty(
        {B, gomoku::kInputPlanes, gomoku::kBoardSize, gomoku::kBoardSize}, opts);
    torch::Tensor mask = torch::empty({B, gomoku::kCells}, opts);

    float* px = x.data_ptr<float>();
    float* pm = mask.data_ptr<float>();
    for (int64_t i = 0; i < B; ++i) {
        gomoku::encodeBoard(boards[i], 0, px + i * perBoard);
        for (int pos = 0; pos < gomoku::kCells; ++pos) {
            pm[i * gomoku::kCells + pos] = boards[i].at(pos) == gomoku::kEmpty ? 1.0f : 0.0f;
        }
    }

    x = x.to(device_);
    mask = mask.to(device_);

    torch::NoGradGuard no_grad;
    net_->eval();
    auto out = net_->forward(x);
    auto logits = out.first;
    auto maskedLogits = logits.masked_fill(mask < 0.5f, -1e9f);
    auto probs = torch::softmax(maskedLogits, /*dim=*/1);

    auto probsCpu = probs.to(torch::kCPU).contiguous();
    auto valuesCpu = out.second.to(torch::kCPU).contiguous();
    const float* pp = probsCpu.data_ptr<float>();
    const float* pv = valuesCpu.data_ptr<float>();
    for (int64_t i = 0; i < B; ++i) {
        std::memcpy(policies[static_cast<size_t>(i)].data(), pp + i * gomoku::kCells,
                    static_cast<size_t>(gomoku::kCells) * sizeof(float));
        values[static_cast<size_t>(i)] = pv[i];
    }
}

}  // namespace torch_nn
