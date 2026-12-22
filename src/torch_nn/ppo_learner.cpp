#include "torch_nn/ppo_learner.h"

#include <algorithm>
#include <cmath>
#include <filesystem>

namespace torch_nn {

PPOLearner::PPOLearner(Actor actor_, Critic critic_, const PPOConfig& cfg,
                       torch::Device device_)
    : actor(actor_), critic(critic_), config(cfg), device(device_) {
    actor->to(device);
    critic->to(device);

    torch::optim::AdamOptions aOpts(config.lr);
    aOpts.betas(std::make_tuple(0.9, 0.999)).eps(1e-5);
    actorOpt = std::make_unique<torch::optim::Adam>(actor->parameters(), aOpts);

    torch::optim::AdamOptions cOpts(config.lr);
    cOpts.betas(std::make_tuple(0.9, 0.999)).eps(1e-5);
    criticOpt = std::make_unique<torch::optim::Adam>(critic->parameters(), cOpts);
}

void PPOLearner::setLr(float lr) {
    config.lr = lr;
    for (auto& param_group : actorOpt->param_groups()) {
        static_cast<torch::optim::AdamOptions&>(param_group.options()).lr(lr);
    }
    for (auto& param_group : criticOpt->param_groups()) {
        static_cast<torch::optim::AdamOptions&>(param_group.options()).lr(lr);
    }
}

void PPOLearner::setEntCoef(float entCoef) { config.entCoef = entCoef; }

PPOStats PPOLearner::update(BatchTensors& batch) {
    const int64_t N = batch.states.size(0);
    PPOStats stats;
    if (N == 0) return stats;

    actor->train();
    critic->train();

    const int64_t mbSize = std::min<int64_t>(config.minibatch, N);
    const int64_t nBatches = (N + mbSize - 1) / mbSize;

    double pgLossSum = 0.0, vLossSum = 0.0, entSum = 0.0;
    double klSum = 0.0, clipCountSum = 0.0;
    int64_t totalSamples = 0;

    for (int epoch = 0; epoch < config.epochs; ++epoch) {
        torch::Tensor indices = torch::randperm(N, torch::TensorOptions().dtype(torch::kLong));
        double epochKL = 0.0;
        int64_t epochSamples = 0;

        for (int64_t b = 0; b < nBatches; ++b) {
            const int64_t start = b * mbSize;
            const int64_t end = std::min(start + mbSize, N);
            const int64_t curB = end - start;
            torch::Tensor mbIndices = indices.slice(0, start, end);

            torch::Tensor statesMb = batch.states.index_select(0, mbIndices).to(device);
            torch::Tensor actMb = batch.actions.index_select(0, mbIndices).to(device);
            torch::Tensor oldLogpMb = batch.oldLogp.index_select(0, mbIndices).to(device);
            torch::Tensor advMb = batch.adv.index_select(0, mbIndices).to(device);
            torch::Tensor retMb = batch.ret.index_select(0, mbIndices).to(device);

            // 1. Actor forward
            torch::Tensor logits = actor->forward(statesMb);
            torch::Tensor logProbs = torch::log_softmax(logits, /*dim=*/1);
            torch::Tensor probs = torch::softmax(logits, /*dim=*/1);

            torch::Tensor curLogp = logProbs.gather(1, actMb.unsqueeze(1)).squeeze(1);

            torch::Tensor logRatio = curLogp - oldLogpMb;
            torch::Tensor ratio = torch::exp(logRatio);

            torch::Tensor approxKL = (ratio - 1.0f) - logRatio;
            approxKL = torch::nan_to_num(approxKL, /*nan=*/0.0);
            const double mbKL = approxKL.mean().item<double>();
            epochKL += mbKL * curB;
            epochSamples += curB;

            torch::Tensor surr1 = ratio * advMb;
            torch::Tensor surr2 =
                torch::clamp(ratio, 1.0f - config.clip, 1.0f + config.clip) * advMb;
            torch::Tensor pgLoss = -torch::min(surr1, surr2).mean();

            torch::Tensor entropy =
                -(probs * torch::nan_to_num(logProbs, /*nan=*/0.0)).sum(/*dim=*/1).mean();
            torch::Tensor totalActorLoss = pgLoss - config.entCoef * entropy;

            actorOpt->zero_grad();
            totalActorLoss.backward();
            torch::nn::utils::clip_grad_norm_(actor->parameters(), config.maxGradNorm);
            actorOpt->step();

            // 2. Critic forward & loss
            torch::Tensor values = critic->forward(statesMb).squeeze(-1);
            torch::Tensor vLoss = config.vfCoef * 0.5f * (values - retMb).pow(2).mean();

            criticOpt->zero_grad();
            vLoss.backward();
            torch::nn::utils::clip_grad_norm_(critic->parameters(), config.criticMaxGradNorm);
            criticOpt->step();

            pgLossSum += pgLoss.item<double>() * curB;
            vLossSum += vLoss.item<double>() * curB;
            entSum += entropy.item<double>() * curB;
            klSum += mbKL * curB;
            torch::Tensor clipped =
                ((ratio > 1.0f + config.clip) | (ratio < 1.0f - config.clip))
                    .to(torch::kFloat32);
            clipCountSum += clipped.sum().item<double>();
            totalSamples += curB;
        }

        stats.epochsCompleted = epoch + 1;
        if (epochSamples > 0 && (epochKL / static_cast<double>(epochSamples)) >
                                    static_cast<double>(config.targetKL) * 1.5) {
            break;
        }
    }

    if (totalSamples > 0) {
        stats.pgLoss = pgLossSum / static_cast<double>(totalSamples);
        stats.vLoss = vLossSum / static_cast<double>(totalSamples);
        stats.entropy = entSum / static_cast<double>(totalSamples);
        stats.kl = klSum / static_cast<double>(totalSamples);
        stats.clipFraction = clipCountSum / static_cast<double>(totalSamples);
    }
    return stats;
}

void PPOLearner::saveOptimizer(const std::string& path) const {
    torch::serialize::OutputArchive archive;
    torch::serialize::OutputArchive aArchive;
    actorOpt->save(aArchive);
    archive.write("actor_opt", aArchive);
    torch::serialize::OutputArchive cArchive;
    criticOpt->save(cArchive);
    archive.write("critic_opt", cArchive);
    archive.save_to(path);
}

void PPOLearner::loadOptimizer(const std::string& path) {
    if (!std::filesystem::exists(path)) return;
    torch::serialize::InputArchive archive;
    archive.load_from(path);
    torch::serialize::InputArchive aArchive;
    if (archive.try_read("actor_opt", aArchive)) actorOpt->load(aArchive);
    torch::serialize::InputArchive cArchive;
    if (archive.try_read("critic_opt", cArchive)) criticOpt->load(cArchive);
}

void PPOLearner::saveOptimizer(const std::string& actorOptPath,
                               const std::string& criticOptPath) const {
    torch::serialize::OutputArchive aArchive;
    actorOpt->save(aArchive);
    aArchive.save_to(actorOptPath);
    torch::serialize::OutputArchive cArchive;
    criticOpt->save(cArchive);
    cArchive.save_to(criticOptPath);
}

void PPOLearner::loadOptimizer(const std::string& actorOptPath,
                               const std::string& criticOptPath) {
    if (std::filesystem::exists(actorOptPath)) {
        torch::serialize::InputArchive aArchive;
        aArchive.load_from(actorOptPath);
        actorOpt->load(aArchive);
    }
    if (std::filesystem::exists(criticOptPath)) {
        torch::serialize::InputArchive cArchive;
        cArchive.load_from(criticOptPath);
        criticOpt->load(cArchive);
    }
}

}  // namespace torch_nn
