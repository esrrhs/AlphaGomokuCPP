#include "torch_nn/tensor_bridge.h"

#include <cmath>
#include <cstring>

#include "algo/ppo.h"

namespace torch_nn {

BatchTensors transitionsToBatch(const std::vector<algo::Transition>& trInput,
                                float gamma, float lambda,
                                torch::Device device) {
    const int64_t B = static_cast<int64_t>(trInput.size());
    BatchTensors bt;
    if (B == 0) return bt;

    std::vector<algo::Transition> tr = trInput;
    algo::assignEpisodeReturns(tr, gamma, lambda);

    // Global advantage normalization (same as PerfectPaoCPP).
    double meanAdv = 0.0;
    for (const auto& t : tr) meanAdv += t.adv;
    meanAdv /= static_cast<double>(B);
    double varAdv = 0.0;
    for (const auto& t : tr) {
        const double d = static_cast<double>(t.adv) - meanAdv;
        varAdv += d * d;
    }
    const float stdAdv =
        static_cast<float>(std::sqrt(varAdv / static_cast<double>(B) + 1e-8));
    for (auto& t : tr) {
        t.adv = (t.adv - static_cast<float>(meanAdv)) / stdAdv;
    }

    bt.states = torch::empty(
        {B, gomoku::kInputPlanes, gomoku::kBoardSize, gomoku::kBoardSize},
        torch::kFloat32);
    bt.actions = torch::empty({B}, torch::kLong);
    bt.oldLogp = torch::empty({B}, torch::kFloat32);
    bt.adv = torch::empty({B}, torch::kFloat32);
    bt.ret = torch::empty({B}, torch::kFloat32);
    bt.oldValue = torch::empty({B}, torch::kFloat32);

    float* pStates = bt.states.data_ptr<float>();
    int64_t* pActions = bt.actions.data_ptr<int64_t>();
    float* pOldLogp = bt.oldLogp.data_ptr<float>();
    float* pAdv = bt.adv.data_ptr<float>();
    float* pRet = bt.ret.data_ptr<float>();
    float* pOldValue = bt.oldValue.data_ptr<float>();

    for (int64_t i = 0; i < B; ++i) {
        const auto& t = tr[i];
        std::memcpy(pStates + i * algo::kObsSize, t.obs.data(),
                    sizeof(float) * algo::kObsSize);
        pActions[i] = t.action;
        pOldLogp[i] = t.logp;
        pAdv[i] = t.adv;
        pRet[i] = t.ret;
        pOldValue[i] = t.value;
    }

    if (device != torch::kCPU) {
        bt.states = bt.states.to(device, /*non_blocking=*/true);
        bt.actions = bt.actions.to(device, /*non_blocking=*/true);
        bt.oldLogp = bt.oldLogp.to(device, /*non_blocking=*/true);
        bt.adv = bt.adv.to(device, /*non_blocking=*/true);
        bt.ret = bt.ret.to(device, /*non_blocking=*/true);
        bt.oldValue = bt.oldValue.to(device, /*non_blocking=*/true);
    }
    return bt;
}

}  // namespace torch_nn
