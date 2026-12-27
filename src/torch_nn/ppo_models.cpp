#include "torch_nn/ppo_models.h"

#include <algorithm>
#include <unordered_map>

namespace torch_nn {
namespace {

constexpr int64_t kStemPlanes = 12;

int64_t chooseNormGroups(int64_t ch) {
    if (ch % 8 == 0) return 8;
    if (ch % 4 == 0) return 4;
    if (ch % 2 == 0) return 2;
    return 1;
}

// Four point-symmetric 5x5 directional line kernels (horizontal, vertical,
// main diagonal, anti-diagonal) used to extract exact D4-equivariant 5-window
// tactical features directly from the 3-plane board tensor.
torch::Tensor makeWindowKernel() {
    auto k = torch::zeros({4, 1, 5, 5}, torch::kFloat32);
    auto a = k.accessor<float, 4>();
    for (int i = 0; i < 5; ++i) {
        a[0][0][2][i] = 1.0f;      // horizontal
        a[1][0][i][2] = 1.0f;      // vertical
        a[2][0][i][i] = 1.0f;      // main diagonal
        a[3][0][i][4 - i] = 1.0f;  // anti-diagonal
    }
    return k;
}

// Expands [B, 3, 15, 15] -> [B, 12, 15, 15]:
//   0: own stones
//   1: opponent stones
//   2: last move
//   3: on-board indicator (constant 1.0, gives border/center signal via padding)
//   4: ownMake5    (empty cells that immediately complete 5-in-a-row)
//   5: oppMake5    (empty cells that block opponent's immediate 5-in-a-row)
//   6: ownWin4     (empty cells creating open-4 or double-4: >=2 live 4-windows)
//   7: oppWin4     (empty cells blocking opponent's open-4 or double-4)
//   8: ownMake4Cnt (scaled count of live 4-windows created)
//   9: oppMake4Cnt (scaled count of opponent live 4-windows blocked)
//  10: ownMake3Cnt (scaled count of live 3-windows created: highlights open-3/double-3)
//  11: oppMake3Cnt (scaled count of opponent live 3-windows blocked)
torch::Tensor buildTacticalStem(const torch::Tensor& states, const torch::Tensor& winKernel) {
    torch::NoGradGuard no_grad;
    auto own = states.slice(1, 0, 1);  // [B, 1, 15, 15]
    auto opp = states.slice(1, 1, 2);  // [B, 1, 15, 15]
    auto onBoard = torch::ones_like(own);
    auto empty = torch::clamp(1.0f - own - opp, 0.0f, 1.0f);

    namespace F = torch::nn::functional;
    auto convOpts = F::Conv2dFuncOptions().padding(2);
    auto spreadOpts = F::Conv2dFuncOptions().padding(2).groups(4);

    auto wOwn = F::conv2d(own, winKernel, convOpts);      // [B, 4, 15, 15]
    auto wOpp = F::conv2d(opp, winKernel, convOpts);      // [B, 4, 15, 15]
    auto wValid = F::conv2d(onBoard, winKernel, convOpts);  // [B, 4, 15, 15]

    auto validWin = (wValid > 4.5f);
    auto liveOwn = validWin & (wOpp < 0.5f);
    auto liveOpp = validWin & (wOwn < 0.5f);

    auto own4w = (liveOwn & (wOwn > 3.5f)).to(torch::kFloat32);
    auto own3w = (liveOwn & (wOwn > 2.5f) & (wOwn < 3.5f)).to(torch::kFloat32);
    auto own2w = (liveOwn & (wOwn > 1.5f) & (wOwn < 2.5f)).to(torch::kFloat32);

    auto opp4w = (liveOpp & (wOpp > 3.5f)).to(torch::kFloat32);
    auto opp3w = (liveOpp & (wOpp > 2.5f) & (wOpp < 3.5f)).to(torch::kFloat32);
    auto opp2w = (liveOpp & (wOpp > 1.5f) & (wOpp < 2.5f)).to(torch::kFloat32);

    auto ownMake5Raw = F::conv2d(own4w, winKernel, spreadOpts).sum(1, /*keepdim=*/true);
    auto ownMake4Raw = F::conv2d(own3w, winKernel, spreadOpts).sum(1, /*keepdim=*/true);
    auto ownMake3Raw = F::conv2d(own2w, winKernel, spreadOpts).sum(1, /*keepdim=*/true);

    auto oppMake5Raw = F::conv2d(opp4w, winKernel, spreadOpts).sum(1, /*keepdim=*/true);
    auto oppMake4Raw = F::conv2d(opp3w, winKernel, spreadOpts).sum(1, /*keepdim=*/true);
    auto oppMake3Raw = F::conv2d(opp2w, winKernel, spreadOpts).sum(1, /*keepdim=*/true);

    auto ownMake5 = (ownMake5Raw > 0.5f).to(torch::kFloat32) * empty;
    auto oppMake5 = (oppMake5Raw > 0.5f).to(torch::kFloat32) * empty;
    auto ownWin4 = (ownMake4Raw > 1.5f).to(torch::kFloat32) * empty;
    auto oppWin4 = (oppMake4Raw > 1.5f).to(torch::kFloat32) * empty;
    auto ownMake4Cnt = torch::clamp(ownMake4Raw * 0.25f, 0.0f, 1.0f) * empty;
    auto oppMake4Cnt = torch::clamp(oppMake4Raw * 0.25f, 0.0f, 1.0f) * empty;
    auto ownMake3Cnt = torch::clamp(ownMake3Raw * (1.0f / 6.0f), 0.0f, 1.0f) * empty;
    auto oppMake3Cnt = torch::clamp(oppMake3Raw * (1.0f / 6.0f), 0.0f, 1.0f) * empty;

    return torch::cat({states, onBoard, ownMake5, oppMake5, ownWin4, oppWin4, ownMake4Cnt,
                       oppMake4Cnt, ownMake3Cnt, oppMake3Cnt},
                      /*dim=*/1);
}

template <typename Holder>
void copyAllWeights(Holder& src, Holder& dst) {
    torch::NoGradGuard no_grad;
    std::unordered_map<std::string, torch::Tensor> targets;
    for (const auto& p : dst->named_parameters()) targets[p.key()] = p.value();
    for (const auto& b : dst->named_buffers()) targets[b.key()] = b.value();
    auto copyOne = [&](const auto& named) {
        for (const auto& kv : named) {
            auto it = targets.find(kv.key());
            if (it != targets.end()) it->second.copy_(kv.value().detach());
        }
    };
    copyOne(src->named_parameters());
    copyOne(src->named_buffers());
}

}  // namespace

PpoResBlockImpl::PpoResBlockImpl(int64_t channels) {
    const int64_t g = chooseNormGroups(channels);
    conv1 = register_module(
        "conv1", torch::nn::Conv2d(torch::nn::Conv2dOptions(channels, channels, 3)
                                       .padding(1)
                                       .bias(false)));
    gn1 = register_module("gn1", torch::nn::GroupNorm(g, channels));
    conv2 = register_module(
        "conv2", torch::nn::Conv2d(torch::nn::Conv2dOptions(channels, channels, 3)
                                       .padding(1)
                                       .bias(false)));
    gn2 = register_module("gn2", torch::nn::GroupNorm(g, channels));
    gpoolFc = register_module("gpool_fc", torch::nn::Linear(2 * channels, channels));
}

torch::Tensor PpoResBlockImpl::forward(torch::Tensor x) {
    auto y = torch::relu(gn1->forward(conv1->forward(x)));
    // KataGo-style global mean+max pooling bias: propagates global board-wide
    // threat context to every cell while remaining 100% D4-equivariant.
    auto gMean = y.mean({2, 3});
    auto gMax = y.amax({2, 3});
    auto gBias = gpoolFc->forward(torch::cat({gMean, gMax}, /*dim=*/1))
                     .unsqueeze(2)
                     .unsqueeze(3);
    y = y + gBias;
    y = gn2->forward(conv2->forward(y));
    return torch::relu(x + y);
}

ActorImpl::ActorImpl(const ModelConfig& cfg) : config(cfg) {
    const int64_t ch = cfg.channels;
    const int64_t policyCh = std::max<int64_t>(8, ch / 2);

    winKernel = register_buffer("win_kernel", makeWindowKernel());
    convIn = register_module(
        "conv_in", torch::nn::Conv2d(torch::nn::Conv2dOptions(kStemPlanes, ch, 3)
                                         .padding(1)
                                         .bias(false)));
    gnIn = register_module("gn_in", torch::nn::GroupNorm(chooseNormGroups(ch), ch));
    blocks.reserve(static_cast<size_t>(cfg.blocks));
    for (int64_t i = 0; i < cfg.blocks; ++i) {
        blocks.push_back(PpoResBlock(ch));
        register_module("block_" + std::to_string(i), blocks.back());
    }
    policyConv1 = register_module(
        "policy_conv1",
        torch::nn::Conv2d(torch::nn::Conv2dOptions(ch, policyCh, 1).bias(false)));
    policyGn = register_module(
        "policy_gn", torch::nn::GroupNorm(chooseNormGroups(policyCh), policyCh));
    policyGpoolFc = register_module("policy_gpool_fc", torch::nn::Linear(2 * ch, policyCh));
    policyConv2 = register_module(
        "policy_conv2", torch::nn::Conv2d(torch::nn::Conv2dOptions(policyCh, 1, 1).bias(true)));
    // Zero-init final 1x1 conv so initial policy is uniform over valid moves.
    torch::nn::init::zeros_(policyConv2->weight);
    torch::nn::init::zeros_(policyConv2->bias);
}

torch::Tensor ActorImpl::forward(torch::Tensor states) {
    auto stem = buildTacticalStem(states, winKernel);
    auto y = torch::relu(gnIn->forward(convIn->forward(stem)));
    for (auto& block : blocks) {
        y = block->forward(y);
    }

    auto p = policyGn->forward(policyConv1->forward(y));
    auto gContext = policyGpoolFc->forward(torch::cat({y.mean({2, 3}), y.amax({2, 3})}, /*dim=*/1))
                        .unsqueeze(2)
                        .unsqueeze(3);
    p = torch::relu(p + gContext);
    auto logits = policyConv2->forward(p).flatten(1);

    // Mask occupied cells and (when stones exist) cells beyond Chebyshev
    // radius 2 of all stones, matching Board::candidateMoves(out, 2).
    auto occupied = states.select(1, 0) + states.select(1, 1);  // [B, 15, 15]
    auto empty = occupied < 0.5f;
    auto near = torch::max_pool2d(occupied.unsqueeze(1), /*kernel_size=*/5, /*stride=*/1,
                                  /*padding=*/2)
                    .squeeze(1) > 0.5f;
    auto cand = empty & near;
    auto hasCand = cand.flatten(1).any(1).unsqueeze(1).unsqueeze(2);
    auto valid = torch::where(hasCand, cand, empty).flatten(1);
    return logits.masked_fill(valid.logical_not(), -1e9f);
}

void ActorImpl::save(const std::string& path) const {
    torch::serialize::OutputArchive archive;
    torch::nn::Module::save(archive);
    archive.save_to(path);
}

void ActorImpl::load(const std::string& path) {
    torch::serialize::InputArchive archive;
    archive.load_from(path);
    torch::nn::Module::load(archive);
}

CriticImpl::CriticImpl(const ModelConfig& cfg) : config(cfg) {
    const int64_t ch = cfg.channels;
    const int64_t valueCh = std::max<int64_t>(8, ch / 2);

    winKernel = register_buffer("win_kernel", makeWindowKernel());
    convIn = register_module(
        "conv_in", torch::nn::Conv2d(torch::nn::Conv2dOptions(kStemPlanes, ch, 3)
                                         .padding(1)
                                         .bias(false)));
    gnIn = register_module("gn_in", torch::nn::GroupNorm(chooseNormGroups(ch), ch));
    blocks.reserve(static_cast<size_t>(cfg.blocks));
    for (int64_t i = 0; i < cfg.blocks; ++i) {
        blocks.push_back(PpoResBlock(ch));
        register_module("block_" + std::to_string(i), blocks.back());
    }
    valueConv = register_module(
        "value_conv",
        torch::nn::Conv2d(torch::nn::Conv2dOptions(ch, valueCh, 1).bias(false)));
    valueGn = register_module(
        "value_gn", torch::nn::GroupNorm(chooseNormGroups(valueCh), valueCh));
    valueFc1 = register_module("value_fc1", torch::nn::Linear(2 * valueCh, cfg.valueHidden));
    valueFc2 = register_module("value_fc2", torch::nn::Linear(cfg.valueHidden, 1));
    torch::nn::init::zeros_(valueFc2->weight);
    torch::nn::init::zeros_(valueFc2->bias);
}

torch::Tensor CriticImpl::forward(torch::Tensor states) {
    auto stem = buildTacticalStem(states, winKernel);
    auto y = torch::relu(gnIn->forward(convIn->forward(stem)));
    for (auto& block : blocks) {
        y = block->forward(y);
    }
    auto v = torch::relu(valueGn->forward(valueConv->forward(y)));
    auto pooled = torch::cat({v.mean({2, 3}), v.amax({2, 3})}, /*dim=*/1);
    auto h = torch::relu(valueFc1->forward(pooled));
    return valueFc2->forward(h);
}

void CriticImpl::save(const std::string& path) const {
    torch::serialize::OutputArchive archive;
    torch::nn::Module::save(archive);
    archive.save_to(path);
}

void CriticImpl::load(const std::string& path) {
    torch::serialize::InputArchive archive;
    archive.load_from(path);
    torch::nn::Module::load(archive);
}

void copyActorParameters(Actor& src, Actor& dst) { copyAllWeights(src, dst); }
void copyCriticParameters(Critic& src, Critic& dst) { copyAllWeights(src, dst); }

}  // namespace torch_nn
