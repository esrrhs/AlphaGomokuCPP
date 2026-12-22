#include "torch_nn/ppo_models.h"

#include <unordered_map>

namespace torch_nn {
namespace {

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

ActorImpl::ActorImpl(const ModelConfig& cfg) : config(cfg) {
    const int64_t ch = cfg.channels;
    convIn = register_module(
        "conv_in", torch::nn::Conv2d(torch::nn::Conv2dOptions(gomoku::kInputPlanes, ch, 3)
                                         .padding(1)
                                         .bias(false)));
    bnIn = register_module("bn_in", torch::nn::BatchNorm2d(ch));
    blocks.reserve(static_cast<size_t>(cfg.blocks));
    for (int64_t i = 0; i < cfg.blocks; ++i) {
        blocks.push_back(ResBlock(ch));
        register_module("block_" + std::to_string(i), blocks.back());
    }
    policyConv = register_module(
        "policy_conv", torch::nn::Conv2d(torch::nn::Conv2dOptions(ch, 2, 1).bias(false)));
    policyBn = register_module("policy_bn", torch::nn::BatchNorm2d(2));
    policyFc = register_module(
        "policy_fc", torch::nn::Linear(2 * gomoku::kCells, gomoku::kCells));
    // Zero-init final scoring layer (uniform over legal moves initially).
    torch::nn::init::zeros_(policyFc->weight);
    torch::nn::init::zeros_(policyFc->bias);
}

torch::Tensor ActorImpl::forward(torch::Tensor states) {
    auto y = torch::relu(bnIn->forward(convIn->forward(states)));
    for (auto& block : blocks) {
        y = block->forward(y);
    }
    auto p = torch::relu(policyBn->forward(policyConv->forward(y)));
    p = p.flatten(1);
    auto logits = policyFc->forward(p);

    // Illegal cells = either player's stone already there.
    auto occupied = states.select(1, 0) + states.select(1, 1);
    auto legal = (occupied < 0.5).flatten(1);
    return logits.masked_fill(legal.logical_not(), -1e9f);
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
    convIn = register_module(
        "conv_in", torch::nn::Conv2d(torch::nn::Conv2dOptions(gomoku::kInputPlanes, ch, 3)
                                         .padding(1)
                                         .bias(false)));
    bnIn = register_module("bn_in", torch::nn::BatchNorm2d(ch));
    blocks.reserve(static_cast<size_t>(cfg.blocks));
    for (int64_t i = 0; i < cfg.blocks; ++i) {
        blocks.push_back(ResBlock(ch));
        register_module("block_" + std::to_string(i), blocks.back());
    }
    valueConv = register_module(
        "value_conv", torch::nn::Conv2d(torch::nn::Conv2dOptions(ch, 1, 1).bias(false)));
    valueBn = register_module("value_bn", torch::nn::BatchNorm2d(1));
    valueFc1 = register_module(
        "value_fc1", torch::nn::Linear(gomoku::kCells, cfg.valueHidden));
    valueFc2 = register_module(
        "value_fc2", torch::nn::Linear(cfg.valueHidden, 1));
    torch::nn::init::zeros_(valueFc2->weight);
    torch::nn::init::zeros_(valueFc2->bias);
}

torch::Tensor CriticImpl::forward(torch::Tensor states) {
    auto y = torch::relu(bnIn->forward(convIn->forward(states)));
    for (auto& block : blocks) {
        y = block->forward(y);
    }
    auto v = torch::relu(valueBn->forward(valueConv->forward(y)));
    v = v.flatten(1);
    v = torch::relu(valueFc1->forward(v));
    return valueFc2->forward(v);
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
