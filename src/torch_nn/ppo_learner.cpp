#include "torch_nn/ppo_learner.h"

#include <algorithm>
#include <cmath>
#include <filesystem>

#include "gomoku/features.h"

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
    bool klExceeded = false;

    const double epochKlLimit = static_cast<double>(config.targetKL) * 1.5;
    const double mbKlLimit = static_cast<double>(config.targetKL) * 3.0;

    for (int epoch = 0; epoch < config.epochs && !klExceeded; ++epoch) {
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
            torch::Tensor probs = torch::exp(logProbs);

            torch::Tensor curLogp = logProbs.gather(1, actMb.unsqueeze(1)).squeeze(1);

            torch::Tensor logRatio = torch::clamp(curLogp - oldLogpMb, -20.0f, 20.0f);
            torch::Tensor ratio = torch::exp(logRatio);

            torch::Tensor approxKL = (ratio - 1.0f) - logRatio;
            approxKL = torch::nan_to_num(approxKL, /*nan=*/0.0);
            const double mbKL = approxKL.mean().item<double>();

            // Per-minibatch KL guard: abort remaining actor steps if KL spikes
            // mid-epoch (avoids 10+ runaway steps before the epoch boundary).
            if (config.targetKL > 0.0f && (epoch > 0 || b > 0) && mbKL > mbKlLimit) {
                klExceeded = true;
                break;
            }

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

            if (config.targetKL > 0.0f && epochSamples > 0 && (epoch > 0 || b >= 1) &&
                (epochKL / static_cast<double>(epochSamples)) > epochKlLimit) {
                klExceeded = true;
                break;
            }
        }

        stats.epochsCompleted = epoch + 1;
        if (config.targetKL > 0.0f && epochSamples > 0 &&
            (epochKL / static_cast<double>(epochSamples)) > epochKlLimit) {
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

DistillStats PPOLearner::distillMcts(const algo::ReplayBuffer& buffer, std::mt19937_64& rng,
                                     int batchSize, int steps, float weight) {
    DistillStats stats;
    const size_t n = buffer.size();
    if (n == 0 || steps <= 0 || batchSize <= 0 || weight <= 0.0f) return stats;

    actor->train();
    critic->train();

    const int64_t B = std::min<int64_t>(static_cast<int64_t>(batchSize), static_cast<int64_t>(n));
    const int64_t perBoard = gomoku::kInputPlanes * gomoku::kCells;
    auto f32 = torch::TensorOptions().dtype(torch::kFloat32);
    std::uniform_int_distribution<size_t> sampleDist(0, n - 1);
    std::uniform_int_distribution<int> symDist(0, gomoku::kNumSymmetries - 1);

    double pLossSum = 0.0;
    double vLossSum = 0.0;

    for (int step = 0; step < steps; ++step) {
        torch::Tensor states = torch::empty(
            {B, gomoku::kInputPlanes, gomoku::kBoardSize, gomoku::kBoardSize}, f32);
        torch::Tensor targetPolicy = torch::zeros({B, gomoku::kCells}, f32);
        torch::Tensor targetValue = torch::empty({B}, f32);

        float* px = states.data_ptr<float>();
        float* pp = targetPolicy.data_ptr<float>();
        float* pv = targetValue.data_ptr<float>();

        for (int64_t i = 0; i < B; ++i) {
            const gomoku::Sample& s = buffer.sampleAt(sampleDist(rng));
            const int sym = symDist(rng);
            gomoku::encodeSample(s, sym, px + i * perBoard);
            float* row = pp + i * gomoku::kCells;
            for (int pos = 0; pos < gomoku::kCells; ++pos) {
                row[gomoku::transformPos(pos, sym)] = s.policy[static_cast<size_t>(pos)];
            }
            pv[i] = s.value;
        }

        if (device != torch::kCPU) {
            states = states.to(device, /*non_blocking=*/true);
            targetPolicy = targetPolicy.to(device, /*non_blocking=*/true);
            targetValue = targetValue.to(device, /*non_blocking=*/true);
        }

        // Actor cross-entropy against MCTS visit distribution (masked logits
        // match the candidate move set; re-normalize target onto unmasked cells
        // for numerical cleanliness).
        torch::Tensor logits = actor->forward(states);
        torch::Tensor validMask = (logits > -1e8f).to(torch::kFloat32);
        torch::Tensor maskedTarget = targetPolicy * validMask;
        torch::Tensor targetSum = maskedTarget.sum(/*dim=*/1, /*keepdim=*/true);
        maskedTarget = torch::where(targetSum > 1e-6f,
                                    maskedTarget / torch::clamp_min(targetSum, 1e-6f),
                                    targetPolicy);
        torch::Tensor logProbs = torch::log_softmax(logits, /*dim=*/1);
        torch::Tensor pLoss =
            -(maskedTarget * torch::nan_to_num(logProbs, /*nan=*/0.0)).sum(/*dim=*/1).mean();
        torch::Tensor actorLoss = weight * pLoss;

        actorOpt->zero_grad();
        actorLoss.backward();
        torch::nn::utils::clip_grad_norm_(actor->parameters(), config.maxGradNorm);
        actorOpt->step();

        // Critic MSE against exact game outcome from MCTS self-play.
        torch::Tensor values = critic->forward(states).squeeze(-1);
        torch::Tensor vLoss = weight * config.vfCoef * 0.5f * (values - targetValue).pow(2).mean();

        criticOpt->zero_grad();
        vLoss.backward();
        torch::nn::utils::clip_grad_norm_(critic->parameters(), config.criticMaxGradNorm);
        criticOpt->step();

        pLossSum += pLoss.item<double>();
        vLossSum += vLoss.item<double>();
        ++stats.steps;
    }

    if (stats.steps > 0) {
        stats.policyLoss = pLossSum / static_cast<double>(stats.steps);
        stats.valueLoss = vLossSum / static_cast<double>(stats.steps);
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
