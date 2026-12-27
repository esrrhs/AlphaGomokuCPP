#include "algo/ppo.h"

#include <unordered_map>
#include <vector>

namespace algo {

void assignEpisodeReturns(std::vector<Transition>& tr, float gamma, float lambda) {
    const int N = static_cast<int>(tr.size());
    if (N == 0) return;
    std::unordered_map<int, int> gidMap;
    std::vector<int> localGid(N, -1);
    int numGames = 0;
    for (int i = 0; i < N; ++i) {
        const int gid = tr[i].gameId;
        if (gid >= 0) {
            auto [it, inserted] = gidMap.try_emplace(gid, numGames);
            if (inserted) ++numGames;
            localGid[i] = it->second;
        }
    }

    std::vector<int> head(numGames, -1);
    std::vector<int> nextTr(N, -1);
    for (int i = 0; i < N; ++i) {
        const int g = localGid[i];
        if (g >= 0) {
            nextTr[i] = head[g];
            head[g] = i;
        }
    }

    const float gaeFactor = gamma * lambda;
    for (int g = 0; g < numGames; ++g) {
        int curr = head[g];
        if (curr < 0) continue;
        float gae = 0.0f;
        float nextValue = 0.0f;
        bool isFirstInBackward = true;
        while (curr >= 0) {
            const float vNext = (isFirstInBackward || tr[curr].terminal) ? 0.0f : nextValue;
            const float delta = tr[curr].reward + gamma * vNext - tr[curr].value;
            gae = delta + (tr[curr].terminal ? 0.0f : gaeFactor * gae);
            tr[curr].adv = gae;
            tr[curr].ret = tr[curr].adv + tr[curr].value;
            nextValue = tr[curr].value;
            isFirstInBackward = false;
            curr = nextTr[curr];
        }
    }
}

}  // namespace algo
