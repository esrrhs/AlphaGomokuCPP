#include "algo/rollout.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>
#include <utility>

#include "algo/mcts.h"
#include "gomoku/agents.h"

namespace algo {
namespace {

constexpr int kSeats = 2;

inline int seatOf(gomoku::Cell c) { return c == gomoku::kBlack ? 0 : 1; }

void gatherLegal(const gomoku::Board& b, std::vector<int>& out) {
    out.clear();
    for (int pos = 0; pos < gomoku::kCells; ++pos) {
        if (b.at(pos) == gomoku::kEmpty) out.push_back(pos);
    }
}

// Perfect-information oracle metric for Gomoku: minimum number of additional
// stones needed to complete any unblocked 5-cell window (ignoring whose turn
// it is and opponent replies). This is the Gomoku analogue of PerfectDou's
// min-steps oracle for a hand.
int minMovesToFive(const gomoku::Board& b, gomoku::Cell player) {
    static const int kDr[4] = {0, 1, 1, 1};
    static const int kDc[4] = {1, 0, 1, -1};
    int best = 99;
    for (int r = 0; r < gomoku::kBoardSize; ++r) {
        for (int c = 0; c < gomoku::kBoardSize; ++c) {
            for (int d = 0; d < 4; ++d) {
                const int rEnd = r + 4 * kDr[d];
                const int cEnd = c + 4 * kDc[d];
                if (rEnd < 0 || rEnd >= gomoku::kBoardSize || cEnd < 0 ||
                    cEnd >= gomoku::kBoardSize) {
                    continue;
                }
                int own = 0;
                bool blocked = false;
                for (int k = 0; k < 5; ++k) {
                    const auto cell = b.at(gomoku::cellIndex(r + k * kDr[d], c + k * kDc[d]));
                    if (cell == gomoku::kEmpty) continue;
                    if (cell == player) {
                        ++own;
                    } else {
                        blocked = true;
                        break;
                    }
                }
                if (blocked) continue;
                const int need = 5 - own;
                if (need == 0) return 0;
                best = std::min(best, need);
            }
        }
    }
    return best == 99 ? 5 : best;
}

// Per-seat oracle advantage: dist(seat) - dist(other); lower is better.
std::array<int, kSeats> oracleAdvantage(const gomoku::Board& b) {
    const int nb = minMovesToFive(b, gomoku::kBlack);
    const int nw = minMovesToFive(b, gomoku::kWhite);
    return {nb - nw, nw - nb};
}

std::pair<int, float> chooseAction(const float* logitsRow, const std::vector<int>& legal,
                                   std::mt19937_64& rng) {
    if (legal.empty()) return {-1, 0.0f};
    float mx = -1e30f;
    for (int m : legal) mx = std::max(mx, logitsRow[m]);
    double sum = 0.0;
    for (int m : legal) {
        const float l = logitsRow[m];
        if (std::isfinite(l)) sum += std::exp(static_cast<double>(l - mx));
    }
    const double draw = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        const size_t k = std::min(static_cast<size_t>(draw * legal.size()), legal.size() - 1);
        return {legal[k], -std::log(static_cast<float>(legal.size()))};
    }
    int chosenId = legal.front();
    double acc = 0.0;
    for (int m : legal) {
        const double p = std::exp(static_cast<double>(logitsRow[m] - mx)) / sum;
        acc += p;
        chosenId = m;
        if (acc >= draw) break;
    }
    const double pChosen = std::exp(static_cast<double>(logitsRow[chosenId] - mx)) / sum;
    const float logp = std::log(std::max(static_cast<float>(pChosen), 1e-12f));
    return {chosenId, logp};
}

enum PlayerType : uint8_t {
    PLAYER_LATEST = 0,
    PLAYER_HISTORICAL = 1,
    PLAYER_RULE = 2,
    PLAYER_SEARCH = 3
};

struct HistModelRef {
    bool isArchive = false;
    int index = -1;
    bool operator<(const HistModelRef& o) const {
        if (isArchive != o.isArchive) return isArchive < o.isArchive;
        return index < o.index;
    }
    bool operator==(const HistModelRef& o) const {
        return isArchive == o.isArchive && index == o.index;
    }
};

struct SeatAssignment {
    PlayerType type = PLAYER_LATEST;
    HistModelRef histRef;
};

struct WorkerResult {
    std::array<std::vector<Transition>, kSeats> seats;
    RolloutStats stats;
};

// MCTS evaluator adapter using the current PPO Actor/Critic (used only for
// the optional search-opponent league seats).
class ActorCriticEvaluator : public Evaluator {
public:
    ActorCriticEvaluator(torch_nn::Actor& actor, torch_nn::Critic& critic)
        : actor_(actor), critic_(critic) {}

    void evaluate(const std::vector<gomoku::Board>& boards,
                  std::vector<PolicyArray>& policies,
                  std::vector<float>& values) override {
        const int64_t B = static_cast<int64_t>(boards.size());
        if (B == 0) return;
        torch::Tensor states = torch::empty(
            {B, gomoku::kInputPlanes, gomoku::kBoardSize, gomoku::kBoardSize},
            torch::kFloat32);
        float* p = states.data_ptr<float>();
        for (int64_t i = 0; i < B; ++i) {
            gomoku::encodeBoard(boards[i], 0, p + i * kObsSize);
        }
        torch::Tensor logits = actor_->forward(states);
        torch::Tensor vals = critic_->forward(states).squeeze(-1);
        torch::Tensor probs = torch::softmax(logits, /*dim=*/1).to(torch::kCPU).contiguous();
        torch::Tensor v = vals.to(torch::kCPU).contiguous();
        const float* pp = probs.data_ptr<float>();
        const float* vp = v.data_ptr<float>();
        policies.resize(static_cast<size_t>(B));
        values.resize(static_cast<size_t>(B));
        for (int64_t i = 0; i < B; ++i) {
            std::copy(pp + i * gomoku::kCells, pp + (i + 1) * gomoku::kCells,
                      policies[i].begin());
            const float val = vp[i];
            values[i] = std::isfinite(val) ? val : 0.0f;
        }
    }

private:
    torch_nn::Actor& actor_;
    torch_nn::Critic& critic_;
};

void runWorker(torch_nn::Actor& actor, torch_nn::Critic& critic, const RolloutConfig& cfg,
               int nGames, uint64_t seed, int gameIdBase, WorkerResult& res) {
    torch::NoGradGuard no_grad;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unit(0.0, 1.0);

    std::vector<gomoku::Board> boards(nGames);
    std::vector<char> active(nGames, 1);
    std::vector<std::array<SeatAssignment, kSeats>> gameSeats(nGames);
    std::array<std::vector<int>, kSeats> lastIdx;
    for (int s = 0; s < kSeats; ++s) lastIdx[s].assign(nGames, -1);

    const bool hasRecent = cfg.historicalPool && !cfg.historicalPool->recent.empty();
    const bool hasArchive = cfg.historicalPool && !cfg.historicalPool->archive.empty();
    const bool hasHistPool = hasRecent || hasArchive;

    for (int gi = 0; gi < nGames; ++gi) {
        for (int s = 0; s < kSeats; ++s) {
            gameSeats[gi][s].type = PLAYER_LATEST;
            gameSeats[gi][s].histRef = HistModelRef{};
        }
        const double r = unit(rng);
        const double ruleEnd = cfg.historicalProb + cfg.ruleOpponentProb;
        const double searchEnd = ruleEnd + cfg.searchOpponentProb;
        if (r >= searchEnd) {
            ++res.stats.pureSelfPlayGames;
            continue;
        }
        const int oppSeat = static_cast<int>(rng() % kSeats);
        if (hasHistPool && r < cfg.historicalProb) {
            bool pickArchive = false;
            if (hasRecent && hasArchive) {
                pickArchive = unit(rng) < 0.3;
            } else if (hasArchive) {
                pickArchive = true;
            }
            HistModelRef ref;
            if (pickArchive) {
                ref = HistModelRef{true, static_cast<int>(
                                              rng() % cfg.historicalPool->archive.size())};
            } else {
                ref = HistModelRef{false, static_cast<int>(
                                              rng() % cfg.historicalPool->recent.size())};
            }
            gameSeats[gi][oppSeat].type = PLAYER_HISTORICAL;
            gameSeats[gi][oppSeat].histRef = ref;
            ++res.stats.historicalGames;
        } else if (r < ruleEnd) {
            gameSeats[gi][oppSeat].type = PLAYER_RULE;
            gameSeats[gi][oppSeat].histRef = HistModelRef{};
            ++res.stats.ruleGames;
        } else if (r < ruleEnd || cfg.searchOpponentProb <= 0.0) {
            gameSeats[gi][oppSeat].type = PLAYER_RULE;
            gameSeats[gi][oppSeat].histRef = HistModelRef{};
            ++res.stats.ruleGames;
        } else {
            gameSeats[gi][oppSeat].type = PLAYER_SEARCH;
            gameSeats[gi][oppSeat].histRef = HistModelRef{};
            ++res.stats.searchGames;
        }
    }

    std::vector<std::array<int, kSeats>> lastAdv(nGames);
    if (cfg.oracleReward) {
        for (int gi = 0; gi < nGames; ++gi) lastAdv[gi] = oracleAdvantage(boards[gi]);
    }

    std::vector<Transition> trPool(nGames);
    std::vector<std::vector<int>> legalPool(nGames);
    std::vector<int> latestGis;
    std::vector<std::pair<int, HistModelRef>> histGis;
    latestGis.reserve(nGames);
    histGis.reserve(nGames);
    int remaining = nGames;

    auto finishGame = [&](int gi) {
        active[gi] = 0;
        --remaining;
        ++res.stats.games;
        const gomoku::GameResult r = boards[gi].result();
        float payoff[kSeats] = {0.0f, 0.0f};
        if (r == gomoku::GameResult::BlackWin) {
            payoff[0] = 1.0f;
            payoff[1] = -1.0f;
            ++res.stats.blackWins;
        } else if (r == gomoku::GameResult::WhiteWin) {
            payoff[0] = -1.0f;
            payoff[1] = 1.0f;
            ++res.stats.whiteWins;
        } else {
            ++res.stats.draws;
        }
        for (int s = 0; s < kSeats; ++s) {
            const int idx = lastIdx[s][gi];
            if (idx >= 0) {
                auto& t = res.seats[s][idx];
                t.reward += payoff[s];
                t.terminal = true;
            }
        }
    };

    // Random opening plies: played before any seat policy acts, producing no
    // training samples. Diversifies the positions the policy is trained on.
    if (cfg.randomOpenPlies > 0) {
        std::vector<int> openCand;
        for (int gi = 0; gi < nGames; ++gi) {
            if (!active[gi]) continue;
            gomoku::Board& b = boards[gi];
            for (int k = 0; k < cfg.randomOpenPlies && !b.isTerminal(); ++k) {
                openCand.clear();
                b.candidateMoves(openCand, 2);
                if (openCand.empty()) b.legalMoves(openCand);
                if (openCand.empty()) break;
                std::uniform_int_distribution<size_t> pick(0, openCand.size() - 1);
                b.play(openCand[pick(rng)]);
                ++res.stats.moves;
            }
            if (b.isTerminal()) finishGame(gi);
            if (cfg.oracleReward) lastAdv[gi] = oracleAdvantage(b);
        }
    }

    ActorCriticEvaluator searchEvaluator(actor, critic);

    while (remaining > 0) {
        latestGis.clear();
        histGis.clear();
        for (int gi = 0; gi < nGames; ++gi) {
            if (!active[gi]) continue;
            const int seat = seatOf(boards[gi].toMove());
            const SeatAssignment& sa = gameSeats[gi][seat];
            if (sa.type == PLAYER_LATEST) {
                latestGis.push_back(gi);
            } else if (sa.type == PLAYER_HISTORICAL) {
                histGis.emplace_back(gi, sa.histRef);
            }
        }

        // 0. Rule-agent seats act deterministically without any forward pass.
        for (int gi = 0; gi < nGames; ++gi) {
            if (!active[gi]) continue;
            const int seat = seatOf(boards[gi].toMove());
            if (gameSeats[gi][seat].type != PLAYER_RULE) continue;
            gomoku::Board& b = boards[gi];
            int mv = gomoku::chooseGreedyMove(b);
            if (mv < 0 || !b.isLegal(mv)) {
                gatherLegal(b, legalPool[0]);
                mv = legalPool[0].empty() ? -1 : legalPool[0].front();
            }
            if (mv < 0) {
                finishGame(gi);
                continue;
            }
            b.play(mv);
            ++res.stats.moves;
            if (cfg.oracleReward) lastAdv[gi] = oracleAdvantage(b);
            if (b.isTerminal()) finishGame(gi);
        }

        // 1. Latest-policy seats: batched Actor + Critic forward.
        if (!latestGis.empty()) {
            const int64_t B = static_cast<int64_t>(latestGis.size());
            torch::Tensor states = torch::empty(
                {B, gomoku::kInputPlanes, gomoku::kBoardSize, gomoku::kBoardSize},
                torch::kFloat32);
            float* pStates = states.data_ptr<float>();
            int64_t totalLegal = 0;
            for (int64_t i = 0; i < B; ++i) {
                const int gi = latestGis[i];
                const gomoku::Board& b = boards[gi];
                trPool[i] = Transition{};
                trPool[i].gameId = gameIdBase + gi * kSeats + seatOf(b.toMove());
                gomoku::encodeBoard(b, 0, pStates + i * kObsSize);
                std::memcpy(trPool[i].obs.data(), pStates + i * kObsSize,
                            sizeof(float) * kObsSize);
                gatherLegal(b, legalPool[i]);
                totalLegal += static_cast<int64_t>(legalPool[i].size());
            }

            torch::Tensor logits = actor->forward(states);
            torch::Tensor values = critic->forward(states).squeeze(-1);
            const float* pLogits = logits.data_ptr<float>();
            const float* pValues = values.data_ptr<float>();

            for (int64_t i = 0; i < B; ++i) {
                const int gi = latestGis[i];
                gomoku::Board& b = boards[gi];
                const int seat = seatOf(b.toMove());
                auto [chosen, logp] = chooseAction(pLogits + i * gomoku::kCells,
                                                   legalPool[i], rng);
                if (chosen < 0) {
                    finishGame(gi);
                    continue;
                }
                trPool[i].action = chosen;
                trPool[i].logp = logp;
                const float v = pValues[i];
                trPool[i].value = std::isfinite(v) ? v : 0.0f;
                const int storedIdx = static_cast<int>(res.seats[seat].size());
                res.seats[seat].push_back(trPool[i]);
                lastIdx[seat][gi] = storedIdx;

                b.play(chosen);
                ++res.stats.moves;
                if (cfg.oracleReward) {
                    const auto cur = oracleAdvantage(b);
                    const float stepR =
                        static_cast<float>(lastAdv[gi][seat] - cur[seat]) * cfg.oracleCoef;
                    lastAdv[gi] = cur;
                    res.seats[seat][storedIdx].reward += stepR;
                }
                if (b.isTerminal()) finishGame(gi);
            }
        }

        // 2. Historical-snapshot seats: group by snapshot, batched Actor forward.
        if (!histGis.empty()) {
            std::sort(histGis.begin(), histGis.end(),
                      [](const auto& a, const auto& b) { return a.second < b.second; });
            size_t start = 0;
            while (start < histGis.size()) {
                size_t end = start + 1;
                while (end < histGis.size() && histGis[end].second == histGis[start].second) {
                    ++end;
                }
                const HistModelRef& mRef = histGis[start].second;
                const int64_t subB = static_cast<int64_t>(end - start);
                torch_nn::Actor& histActor =
                    mRef.isArchive
                        ? cfg.historicalPool->archive[mRef.index]->actor
                        : cfg.historicalPool->recent[mRef.index]->actor;

                torch::Tensor states = torch::empty(
                    {subB, gomoku::kInputPlanes, gomoku::kBoardSize, gomoku::kBoardSize},
                    torch::kFloat32);
                float* pStates = states.data_ptr<float>();
                std::vector<std::vector<int>> opts(subB);
                for (int64_t i = 0; i < subB; ++i) {
                    const int gi = histGis[start + i].first;
                    gomoku::encodeBoard(boards[gi], 0, pStates + i * kObsSize);
                    gatherLegal(boards[gi], opts[i]);
                }
                torch::Tensor logits = histActor->forward(states);
                const float* pLogits = logits.data_ptr<float>();
                for (int64_t i = 0; i < subB; ++i) {
                    const int gi = histGis[start + i].first;
                    gomoku::Board& b = boards[gi];
                    auto [chosen, logp] = chooseAction(pLogits + i * gomoku::kCells, opts[i], rng);
                    (void)logp;
                    if (chosen < 0) {
                        finishGame(gi);
                        continue;
                    }
                    b.play(chosen);
                    ++res.stats.moves;
                    if (cfg.oracleReward) lastAdv[gi] = oracleAdvantage(b);
                    if (b.isTerminal()) finishGame(gi);
                }
                start = end;
            }
        }

        // 3. Optional MCTS search-opponent seats (analogous to PIMC seats).
        if (cfg.searchOpponentProb > 0.0) {
            for (int gi = 0; gi < nGames; ++gi) {
                if (!active[gi]) continue;
                const int seat = seatOf(boards[gi].toMove());
                if (gameSeats[gi][seat].type != PLAYER_SEARCH) continue;
                gomoku::Board& b = boards[gi];
                MCTSConfig sc;
                sc.simulations = std::max(1, cfg.searchOppSims);
                sc.cPuct = 1.5f;
                sc.addRootNoise = false;
                sc.candidateRadius = 2;
                MCTS mcts(sc);
                mcts.reset(b, &rng);
                mcts.search(searchEvaluator);
                int mv = mcts.bestMove();
                if (mv < 0 || !b.isLegal(mv)) {
                    gatherLegal(b, legalPool[0]);
                    mv = legalPool[0].empty() ? -1 : legalPool[0].front();
                }
                if (mv < 0) {
                    finishGame(gi);
                    continue;
                }
                b.play(mv);
                ++res.stats.moves;
                if (cfg.oracleReward) lastAdv[gi] = oracleAdvantage(b);
                if (b.isTerminal()) finishGame(gi);
            }
        }
    }

    for (int s = 0; s < kSeats; ++s) {
        res.stats.transitions[s] = static_cast<long long>(res.seats[s].size());
    }
    res.stats.avgPlies =
        res.stats.games > 0 ? static_cast<float>(res.stats.moves) / res.stats.games : 0.0f;
}

}  // namespace

void collectRollout(torch_nn::Actor& actor, torch_nn::Critic& critic,
                    const RolloutConfig& cfg, std::array<std::vector<Transition>, 2>& out,
                    RolloutStats& stats) {
    out[0].clear();
    out[1].clear();
    stats = RolloutStats{};

    const int games = std::max(1, cfg.gamesPerUpdate);
    const int threads = std::clamp(cfg.threads, 1, games);
    std::vector<int> split(threads, games / threads);
    for (int i = 0; i < games % threads; ++i) ++split[i];

    actor->eval();
    critic->eval();

    std::vector<WorkerResult> results(threads);

    // Persistent worker pool: threads are created once and reused across
    // updates (same scheme as PerfectDouCPP), instead of spawn/join per update.
    struct PoolState {
        std::mutex mu;
        std::condition_variable cv;
        std::mutex api;
        int generation = 0;
        int finished = 0;
        int active = 0;
        torch_nn::Actor* actor = nullptr;
        torch_nn::Critic* critic = nullptr;
        const RolloutConfig* cfg = nullptr;
        const std::vector<int>* split = nullptr;
        const std::vector<int>* gameIdBases = nullptr;
        std::vector<WorkerResult>* results = nullptr;
        std::vector<std::thread> threads;
    };
    static PoolState* st = new PoolState;
    const int T = threads;
    std::lock_guard<std::mutex> apiLock(st->api);
    {
        std::lock_guard<std::mutex> lk(st->mu);
        while (static_cast<int>(st->threads.size()) < T) {
            const int index = static_cast<int>(st->threads.size());
            st->threads.emplace_back([index] {
                int seen = 0;
                for (;;) {
                    int n = 0;
                    int gen = 0;
                    {
                        std::unique_lock<std::mutex> lk(st->mu);
                        st->cv.wait(lk, [&] { return st->generation != seen; });
                        gen = st->generation;
                        if (index < st->active) n = (*st->split)[index];
                    }
                    if (n > 0) {
                        const uint64_t workerSeed =
                            st->cfg->seed + 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(index + 1);
                        runWorker(*st->actor, *st->critic, *st->cfg, n, workerSeed,
                                  (*st->gameIdBases)[index], (*st->results)[index]);
                    }
                    {
                        std::lock_guard<std::mutex> lk(st->mu);
                        if (index < st->active && st->generation == gen) {
                            if (++st->finished == st->active) st->cv.notify_all();
                        }
                        seen = gen;
                    }
                }
            });
        }
    }

    std::vector<int> gameIdBases(threads, 0);
    {
        int gamesBefore = 0;
        for (int t = 0; t < threads; ++t) {
            gameIdBases[t] = gamesBefore * kSeats;
            gamesBefore += split[t];
        }
    }
    {
        std::unique_lock<std::mutex> lk(st->mu);
        st->actor = &actor;
        st->critic = &critic;
        st->cfg = &cfg;
        st->split = &split;
        st->gameIdBases = &gameIdBases;
        st->results = &results;
        st->finished = 0;
        st->active = T;
        ++st->generation;
        st->cv.notify_all();
        st->cv.wait(lk, [&] { return st->finished == T; });
    }

    for (int t = 0; t < threads; ++t) {
        const auto& r = results[t];
        stats.games += r.stats.games;
        stats.blackWins += r.stats.blackWins;
        stats.whiteWins += r.stats.whiteWins;
        stats.draws += r.stats.draws;
        stats.moves += r.stats.moves;
        stats.pureSelfPlayGames += r.stats.pureSelfPlayGames;
        stats.historicalGames += r.stats.historicalGames;
        stats.ruleGames += r.stats.ruleGames;
        stats.searchGames += r.stats.searchGames;
        stats.transitions[0] += r.stats.transitions[0];
        stats.transitions[1] += r.stats.transitions[1];
        out[0].insert(out[0].end(), r.seats[0].begin(), r.seats[0].end());
        out[1].insert(out[1].end(), r.seats[1].begin(), r.seats[1].end());
    }
    stats.avgPlies =
        stats.games > 0 ? static_cast<float>(stats.moves) / static_cast<float>(stats.games)
                        : 0.0f;
}

}  // namespace algo
