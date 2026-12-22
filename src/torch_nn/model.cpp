#include "torch_nn/model.h"

namespace torch_nn {

ResBlockImpl::ResBlockImpl(int64_t channels) {
    conv1 = register_module(
        "conv1", torch::nn::Conv2d(torch::nn::Conv2dOptions(channels, channels, 3)
                                       .padding(1)
                                       .bias(false)));
    bn1 = register_module("bn1", torch::nn::BatchNorm2d(channels));
    conv2 = register_module(
        "conv2", torch::nn::Conv2d(torch::nn::Conv2dOptions(channels, channels, 3)
                                       .padding(1)
                                       .bias(false)));
    bn2 = register_module("bn2", torch::nn::BatchNorm2d(channels));
}

torch::Tensor ResBlockImpl::forward(torch::Tensor x) {
    auto y = torch::relu(bn1->forward(conv1->forward(x)));
    y = bn2->forward(conv2->forward(y));
    return torch::relu(x + y);
}

GomokuNetImpl::GomokuNetImpl(const ModelConfig& cfg) : config(cfg) {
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

    valueConv = register_module(
        "value_conv", torch::nn::Conv2d(torch::nn::Conv2dOptions(ch, 1, 1).bias(false)));
    valueBn = register_module("value_bn", torch::nn::BatchNorm2d(1));
    valueFc1 = register_module("value_fc1", torch::nn::Linear(gomoku::kCells, cfg.valueHidden));
    valueFc2 = register_module("value_fc2", torch::nn::Linear(cfg.valueHidden, 1));
}

std::pair<torch::Tensor, torch::Tensor> GomokuNetImpl::forward(const torch::Tensor& x) {
    auto y = torch::relu(bnIn->forward(convIn->forward(x)));
    for (auto& block : blocks) {
        y = block->forward(y);
    }

    auto p = torch::relu(policyBn->forward(policyConv->forward(y)));
    p = p.flatten(1);
    auto logits = policyFc->forward(p);

    auto v = torch::relu(valueBn->forward(valueConv->forward(y)));
    v = v.flatten(1);
    v = torch::relu(valueFc1->forward(v));
    v = torch::tanh(valueFc2->forward(v)).squeeze(1);

    return {logits, v};
}

void GomokuNetImpl::save(const std::string& path) const {
    torch::serialize::OutputArchive archive;
    torch::nn::Module::save(archive);
    archive.save_to(path);
}

void GomokuNetImpl::load(const std::string& path) {
    torch::serialize::InputArchive archive;
    archive.load_from(path);
    torch::nn::Module::load(archive);
}

}  // namespace torch_nn
