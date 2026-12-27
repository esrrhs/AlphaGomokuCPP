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

// Candidate moves matching ActorImpl::forward bit-for-bit:
// empty board -> all legal cells; non-empty -> Chebyshev radius-2 candidates
// (fallback to all empty cells if none).
void gatherCandidates(const gomoku::Board& b, std::vector<int>& out) {
    if (b.moveCount() == 0) {
        b.legalMoves(out);
        return;
    }
    b.candidateMoves(out, 2);
    if (out.empty()) b.legalMoves(out);
}

// Random opening move near the center (3x3 box on empty board, radius-2 near
// stones afterwards), consistent with eval_actor.cpp.
int randomOpeningMove(const gomoku::Board& b, std::mt19937_64& rng, std::vector<int>& cand) {
    cand.clear();
    if (b.moveCount() == 0) {
        const int center = gomoku::kBoardSize / 2;
        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                cand.push_back(gomoku::cellIndex(center + dr, center + dc));
            }
        }
    } else {
        b.candidateMoves(cand, 2);
        if (cand.empty()) b.legalMoves(cand);
    }
    if (cand.empty()) return -1;
    std::uniform_int_distribution<size_t> pick(0, cand.size() - 1);
    return cand[pick(rng)];
}

// Minimum number of additional stones needed to complete any unblocked 5-cell
// window for `player`.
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

// Potential function Phi_seat(b) = dist(opponent) - dist(seat). Higher is
// better for `seat`, bounded in [-5, +5], zero-sum between seats.
float oraclePotential(const gomoku::Board& b, int seat) {
    const int nb = minMovesToFive(b, gomoku::kBlack);
    const int nw = minMovesToFive(b, gomoku::kWhite);
    return seat == 0 ? static_cast<float>(nw - nb) : static_cast<float>(nb - nw);
}

std::pair<int, float> chooseAction(const float* logitsRow, const std::vector<int>& legalSym,
                                   std::mt19937_64& rng) {
    if (legalSym.empty()) return {-1, 0.0f};
    float mx = -1e30f;
    for (int m : legalSym) mx = std::max(mx, logitsRow[m]);
    double sum = 0.0;
    for (int m : legalSym) {
        const float l = logitsRow[m];
        if (std::isfinite(l)) sum += std::exp(static_cast<double>(l - mx));
    }
    const double draw = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        const size_t k = std::min(static_cast<size_t>(draw * legalSym.size()), legalSym.size() - 1);
        return {legalSym[k], -std::log(static_cast<float>(legalSym.size()))};
    }
    int chosenId = legalSym.front();
    double acc = 0.0;
    for (int m : legalSym) {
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

void runWorker(torch_nn::Actor& actor, torch_nn::Critic& critic, const RolloutConfig& cfg,
               int nGames, uint64_t seed, int gameIdBase, WorkerResult& res) {
    torch::NoGradGuard no_grad;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unit(0.0, 1.0);

    std::vector<gomoku::Board> boards(nGames);
    std::vector<char> active(nGames, 1);
    std::vector<std::array<SeatAssignment, kSeats>> gameSeats(nGames);
    std::array<std::vector<int>, kSeats> lastIdx;
    std::array<std::vector<float>, kSeats> lastPhi;
    for (int s = 0; s < kSeats; ++s) {
        lastIdx[s].assign(nGames, -1);
        lastPhi[s].assign(nGames, 0.0f);
    }

    const bool hasRecent = cfg.historicalPool && !cfg.historicalPool->recent.empty();
    const bool hasArchive = cfg.historicalPool && !cfg.historicalPool->archive.empty();
    const bool hasHistPool = hasRecent || hasArchive;

    for (int gi = 0; gi < nGames; ++gi) {
        for (int s = 0; s < kSeats; ++s) {
            gameSeats[gi][s].type = PLAYER_LATEST;
            gameSeats[gi][s].histRef = HistModelRef{};
        }
        const double r = unit(rng);
        const double histEnd = cfg.historicalProb;
        const double ruleEnd = histEnd + cfg.ruleOpponentProb;
        const double searchEnd = ruleEnd + cfg.searchOpponentProb;
        if (r >= searchEnd) {
            ++res.stats.pureSelfPlayGames;
            continue;
        }
        const int oppSeat = static_cast<int>(rng() % kSeats);
        if (r < histEnd) {
            if (!hasHistPool) {
                // Fall back to pure self-play before the historical pool is
                // populated instead of inflating the rule-opponent share.
                ++res.stats.pureSelfPlayGames;
                continue;
            }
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
        } else {
            gameSeats[gi][oppSeat].type = PLAYER_SEARCH;
            gameSeats[gi][oppSeat].histRef = HistModelRef{};
            ++res.stats.searchGames;
        }
    }

    std::vector<Transition> trPool(nGames);
    std::vector<std::vector<int>> legalSymPool(nGames);
    std::vector<int> latestSyms(nGames, 0);
    std::vector<int> latestGis;
    std::vector<std::pair<int, HistModelRef>> histGis;
    std::vector<int> searchGis;
    latestGis.reserve(nGames);
    histGis.reserve(nGames);
    searchGis.reserve(nGames);
    std::vector<int> tmpLegal;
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
                if (cfg.oracleReward) {
                    // Terminal state has Phi(s_T) = 0, so final PBRS term is
                    // (0 - lastPhi) * oracleCoef. Sum across the episode
                    // telescopes exactly to -Phi(s_0) * oracleCoef.
                    t.reward += (0.0f - lastPhi[s][gi]) * cfg.oracleCoef;
                }
                t.reward += payoff[s];
                t.terminal = true;
            }
        }
    };

    // Mixed random opening plies: sample k in [0, randomOpenPlies] per game
    // (~25% empty-board starts when randomOpenPlies > 0) so the model learns
    // both ply 0..3 openings (for Rapfi) and diverse randomized positions.
    if (cfg.randomOpenPlies > 0) {
        std::vector<int> openCand;
        std::uniform_int_distribution<int> plyDist(1, cfg.randomOpenPlies);
        for (int gi = 0; gi < nGames; ++gi) {
            if (!active[gi]) continue;
            const int openK = (unit(rng) < 0.25) ? 0 : plyDist(rng);
            gomoku::Board& b = boards[gi];
            for (int k = 0; k < openK && !b.isTerminal(); ++k) {
                const int mv = randomOpeningMove(b, rng, openCand);
                if (mv < 0) break;
                b.play(mv);
                ++res.stats.moves;
            }
            if (b.isTerminal()) finishGame(gi);
        }
    }

    ActorCriticEvaluator searchEvaluator(actor, critic);

    while (remaining > 0) {
        latestGis.clear();
        histGis.clear();
        searchGis.clear();
        for (int gi = 0; gi < nGames; ++gi) {
            if (!active[gi]) continue;
            const int seat = seatOf(boards[gi].toMove());
            const SeatAssignment& sa = gameSeats[gi][seat];
            if (sa.type == PLAYER_LATEST) {
                latestGis.push_back(gi);
            } else if (sa.type == PLAYER_HISTORICAL) {
                histGis.emplace_back(gi, sa.histRef);
            } else if (sa.type == PLAYER_SEARCH) {
                searchGis.push_back(gi);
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
                b.legalMoves(tmpLegal);
                mv = tmpLegal.empty() ? -1 : tmpLegal.front();
            }
            if (mv < 0) {
                finishGame(gi);
                continue;
            }
            b.play(mv);
            ++res.stats.moves;
            if (b.isTerminal()) finishGame(gi);
        }

        // 1. Latest-policy seats: batched Actor + Critic forward with D4 symmetry.
        if (!latestGis.empty()) {
            const int64_t B = static_cast<int64_t>(latestGis.size());
            torch::Tensor states = torch::empty(
                {B, gomoku::kInputPlanes, gomoku::kBoardSize, gomoku::kBoardSize},
                torch::kFloat32);
            float* pStates = states.data_ptr<float>();
            for (int64_t i = 0; i < B; ++i) {
                const int gi = latestGis[i];
                const gomoku::Board& b = boards[gi];
                const int seat = seatOf(b.toMove());
                const int sym = cfg.d4Augment
                                    ? static_cast<int>(rng() % gomoku::kNumSymmetries)
                                    : 0;
                latestSyms[i] = sym;

                // Exact Ng-Harada-Russell PBRS: credit the previous turn of
                // `seat` AFTER the opponent's reply.
                if (cfg.oracleReward) {
                    const float curPhi = oraclePotential(b, seat);
                    const int prevIdx = lastIdx[seat][gi];
                    if (prevIdx >= 0) {
                        res.seats[seat][prevIdx].reward +=
                            (cfg.gamma * curPhi - lastPhi[seat][gi]) * cfg.oracleCoef;
                    }
                    lastPhi[seat][gi] = curPhi;
                }

                trPool[i] = Transition{};
                trPool[i].gameId = gameIdBase + gi * kSeats + seat;
                gomoku::encodeBoard(b, sym, pStates + i * kObsSize);
                std::memcpy(trPool[i].obs.data(), pStates + i * kObsSize,
                            sizeof(float) * kObsSize);

                gatherCandidates(b, tmpLegal);
                legalSymPool[i].clear();
                legalSymPool[i].reserve(tmpLegal.size());
                for (int m : tmpLegal) {
                    legalSymPool[i].push_back(gomoku::transformPos(m, sym));
                }
            }

            torch::Tensor logits = actor->forward(states);
            torch::Tensor values = critic->forward(states).squeeze(-1);
            const float* pLogits = logits.data_ptr<float>();
            const float* pValues = values.data_ptr<float>();

            for (int64_t i = 0; i < B; ++i) {
                const int gi = latestGis[i];
                gomoku::Board& b = boards[gi];
                const int seat = seatOf(b.toMove());
                auto [chosenSym, logp] = chooseAction(pLogits + i * gomoku::kCells,
                                                      legalSymPool[i], rng);
                if (chosenSym < 0) {
                    finishGame(gi);
                    continue;
                }
                const int realMove = gomoku::inverseTransformPos(chosenSym, latestSyms[i]);
                trPool[i].action = chosenSym;
                trPool[i].logp = logp;
                const float v = pValues[i];
                trPool[i].value = std::isfinite(v) ? v : 0.0f;
                const int storedIdx = static_cast<int>(res.seats[seat].size());
                res.seats[seat].push_back(trPool[i]);
                lastIdx[seat][gi] = storedIdx;

                b.play(realMove);
                ++res.stats.moves;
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
                std::vector<int> syms(subB, 0);
                for (int64_t i = 0; i < subB; ++i) {
                    const int gi = histGis[start + i].first;
                    const int sym = cfg.d4Augment
                                        ? static_cast<int>(rng() % gomoku::kNumSymmetries)
                                        : 0;
                    syms[i] = sym;
                    gomoku::encodeBoard(boards[gi], sym, pStates + i * kObsSize);
                    gatherCandidates(boards[gi], tmpLegal);
                    opts[i].reserve(tmpLegal.size());
                    for (int m : tmpLegal) opts[i].push_back(gomoku::transformPos(m, sym));
                }
                torch::Tensor logits = histActor->forward(states);
                const float* pLogits = logits.data_ptr<float>();
                for (int64_t i = 0; i < subB; ++i) {
                    const int gi = histGis[start + i].first;
                    gomoku::Board& b = boards[gi];
                    auto [chosenSym, logp] =
                        chooseAction(pLogits + i * gomoku::kCells, opts[i], rng);
                    (void)logp;
                    if (chosenSym < 0) {
                        finishGame(gi);
                        continue;
                    }
                    b.play(gomoku::inverseTransformPos(chosenSym, syms[i]));
                    ++res.stats.moves;
                    if (b.isTerminal()) finishGame(gi);
                }
                start = end;
            }
        }

        // 3. Optional MCTS search-opponent seats: batched across all active
        // search games instead of running one B=1 forward per leaf.
        if (!searchGis.empty()) {
            MCTSConfig sc;
            sc.simulations = std::max(1, cfg.searchOppSims);
            sc.cPuct = 1.5f;
            sc.fpuReduction = 0.2f;
            sc.exactTactics = true;
            sc.addRootNoise = false;
            sc.candidateRadius = 2;

            const size_t S = searchGis.size();
            std::vector<MCTS> trees;
            trees.reserve(S);
            for (size_t k = 0; k < S; ++k) {
                trees.emplace_back(sc);
                trees.back().reset(boards[searchGis[k]], &rng);
            }
            std::vector<SearchLeaf> leaves(S);
            std::vector<gomoku::Board> toEval;
            std::vector<PolicyArray> policies;
            std::vector<float> values;
            for (int sim = 0; sim < sc.simulations; ++sim) {
                toEval.clear();
                for (size_t k = 0; k < S; ++k) {
                    leaves[k] = trees[k].selectLeaf();
                    if (leaves[k].needsEval) toEval.push_back(leaves[k].state);
                }
                policies.clear();
                values.clear();
                if (!toEval.empty()) searchEvaluator.evaluate(toEval, policies, values);
                size_t e = 0;
                for (size_t k = 0; k < S; ++k) {
                    if (leaves[k].needsEval) {
                        trees[k].applyEvaluation(leaves[k], policies[e], values[e]);
                        ++e;
                    } else {
                        PolicyArray dummy{};
                        trees[k].applyEvaluation(leaves[k], dummy, 0.0f);
                    }
                }
            }
            for (size_t k = 0; k < S; ++k) {
                const int gi = searchGis[k];
                if (!active[gi]) continue;
                gomoku::Board& b = boards[gi];
                int mv = trees[k].bestMove();
                if (mv < 0 || !b.isLegal(mv)) {
                    b.legalMoves(tmpLegal);
                    mv = tmpLegal.empty() ? -1 : tmpLegal.front();
                }
                if (mv < 0) {
                    finishGame(gi);
                    continue;
                }
                b.play(mv);
                ++res.stats.moves;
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

ActorCriticEvaluator::ActorCriticEvaluator(torch_nn::Actor& actor, torch_nn::Critic& critic,
                                           bool d4Average)
    : actor_(actor), critic_(critic), d4Average_(d4Average) {}

void ActorCriticEvaluator::evaluate(const std::vector<gomoku::Board>& boards,
                                    std::vector<PolicyArray>& policies,
                                    std::vector<float>& values) {
    torch::NoGradGuard no_grad;
    const int64_t B = static_cast<int64_t>(boards.size());
    policies.resize(static_cast<size_t>(B));
    values.resize(static_cast<size_t>(B));
    if (B == 0) return;

    const auto device = actor_->parameters().empty() ? torch::Device(torch::kCPU)
                                                     : actor_->parameters().front().device();

    if (!d4Average_) {
        torch::Tensor states = torch::empty(
            {B, gomoku::kInputPlanes, gomoku::kBoardSize, gomoku::kBoardSize},
            torch::kFloat32);
        float* p = states.data_ptr<float>();
        for (int64_t i = 0; i < B; ++i) {
            gomoku::encodeBoard(boards[static_cast<size_t>(i)], 0, p + i * kObsSize);
        }
        if (device != torch::kCPU) states = states.to(device);
        torch::Tensor logits = actor_->forward(states);
        torch::Tensor vals = critic_->forward(states).squeeze(-1);
        torch::Tensor probs = torch::softmax(logits, /*dim=*/1).to(torch::kCPU).contiguous();
        torch::Tensor v = vals.to(torch::kCPU).contiguous();
        const float* pp = probs.data_ptr<float>();
        const float* vp = v.data_ptr<float>();
        for (int64_t i = 0; i < B; ++i) {
            std::copy(pp + i * gomoku::kCells, pp + (i + 1) * gomoku::kCells,
                      policies[static_cast<size_t>(i)].begin());
            const float val = vp[i];
            values[static_cast<size_t>(i)] =
                std::isfinite(val) ? std::clamp(val, -1.0f, 1.0f) : 0.0f;
        }
        return;
    }

    // 8-fold D4 symmetry-averaged policy and value evaluation.
    const int64_t totalB = B * gomoku::kNumSymmetries;
    torch::Tensor states = torch::empty(
        {totalB, gomoku::kInputPlanes, gomoku::kBoardSize, gomoku::kBoardSize},
        torch::kFloat32);
    float* p = states.data_ptr<float>();
    for (int64_t i = 0; i < B; ++i) {
        for (int s = 0; s < gomoku::kNumSymmetries; ++s) {
            gomoku::encodeBoard(boards[static_cast<size_t>(i)], s,
                                p + (i * gomoku::kNumSymmetries + s) * kObsSize);
        }
    }
    if (device != torch::kCPU) states = states.to(device);
    torch::Tensor logits = actor_->forward(states);
    torch::Tensor vals = critic_->forward(states).squeeze(-1);
    torch::Tensor probs = torch::softmax(logits, /*dim=*/1).to(torch::kCPU).contiguous();
    torch::Tensor v = vals.to(torch::kCPU).contiguous();
    const float* pp = probs.data_ptr<float>();
    const float* vp = v.data_ptr<float>();
    const float invSym = 1.0f / static_cast<float>(gomoku::kNumSymmetries);
    for (int64_t i = 0; i < B; ++i) {
        PolicyArray& dstP = policies[static_cast<size_t>(i)];
        dstP.fill(0.0f);
        float vSum = 0.0f;
        for (int s = 0; s < gomoku::kNumSymmetries; ++s) {
            const int64_t rowIdx = i * gomoku::kNumSymmetries + s;
            const float* rowP = pp + rowIdx * gomoku::kCells;
            for (int posSym = 0; posSym < gomoku::kCells; ++posSym) {
                const int orig = gomoku::inverseTransformPos(posSym, s);
                dstP[static_cast<size_t>(orig)] += rowP[posSym] * invSym;
            }
            const float val = vp[rowIdx];
            if (std::isfinite(val)) vSum += std::clamp(val, -1.0f, 1.0f);
        }
        values[static_cast<size_t>(i)] = std::clamp(vSum * invSym, -1.0f, 1.0f);
    }
}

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
    // updates instead of spawn/join per update.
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
                            st->cfg->seed +
                            0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(index + 1);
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

std::vector<gomoku::Sample> collectMctsSelfPlay(torch_nn::Actor& actor,
                                                torch_nn::Critic& critic,
                                                const MctsSelfPlayConfig& cfg,
                                                MctsSelfPlayStats* stats) {
    std::vector<gomoku::Sample> allSamples;
    MctsSelfPlayStats localStats;
    if (cfg.games <= 0) {
        if (stats) *stats = localStats;
        return allSamples;
    }

    actor->eval();
    critic->eval();
    ActorCriticEvaluator evaluator(actor, critic);
    std::mt19937_64 rng(cfg.seed);
    std::uniform_real_distribution<double> unit(0.0, 1.0);

    const int G = cfg.games;
    localStats.games = G;

    MCTSConfig mcfg;
    mcfg.simulations = std::max(1, cfg.simulations);
    mcfg.cPuct = cfg.cPuct;
    mcfg.fpuReduction = cfg.fpuReduction;
    mcfg.exactTactics = cfg.exactTactics;
    mcfg.addRootNoise = true;
    mcfg.dirichletAlpha = 0.3f;
    mcfg.dirichletEps = 0.25f;
    mcfg.candidateRadius = 2;

    std::vector<gomoku::Board> boards(G);
    std::vector<MCTS> trees;
    trees.reserve(G);
    for (int g = 0; g < G; ++g) trees.emplace_back(mcfg);

    struct Pending {
        std::vector<gomoku::Sample> samples;
        std::vector<gomoku::Cell> players;
    };
    std::vector<Pending> pending(G);

    std::vector<int> active;
    active.reserve(G);
    int totalPlies = 0;

    // Mixed random openings (25% empty board, 75% uniform 1..randomOpenPlies).
    std::vector<int> openCand;
    std::uniform_int_distribution<int> plyDist(1, std::max(1, cfg.randomOpenPlies));
    for (int g = 0; g < G; ++g) {
        if (cfg.randomOpenPlies > 0) {
            const int openK = (unit(rng) < 0.25) ? 0 : plyDist(rng);
            for (int k = 0; k < openK && !boards[g].isTerminal(); ++k) {
                const int mv = randomOpeningMove(boards[g], rng, openCand);
                if (mv < 0) break;
                boards[g].play(mv);
            }
        }
        if (boards[g].isTerminal()) {
            const auto r = boards[g].result();
            if (r == gomoku::GameResult::BlackWin) ++localStats.blackWins;
            else if (r == gomoku::GameResult::WhiteWin) ++localStats.whiteWins;
            else ++localStats.draws;
            totalPlies += boards[g].moveCount();
        } else {
            active.push_back(g);
        }
    }

    std::vector<SearchLeaf> leaves;
    std::vector<gomoku::Board> toEval;
    std::vector<PolicyArray> policies;
    std::vector<float> values;

    while (!active.empty()) {
        for (int g : active) trees[g].reset(boards[g], &rng);
        leaves.resize(active.size());

        for (int sim = 0; sim < mcfg.simulations; ++sim) {
            toEval.clear();
            for (size_t k = 0; k < active.size(); ++k) {
                leaves[k] = trees[active[k]].selectLeaf();
                if (leaves[k].needsEval) toEval.push_back(leaves[k].state);
            }
            policies.clear();
            values.clear();
            if (!toEval.empty()) evaluator.evaluate(toEval, policies, values);
            size_t e = 0;
            for (size_t k = 0; k < active.size(); ++k) {
                const int g = active[k];
                if (leaves[k].needsEval) {
                    trees[g].applyEvaluation(leaves[k], policies[e], values[e]);
                    ++e;
                } else {
                    PolicyArray dummy{};
                    trees[g].applyEvaluation(leaves[k], dummy, 0.0f);
                }
            }
        }

        std::vector<int> nextActive;
        nextActive.reserve(active.size());
        for (int g : active) {
            gomoku::Board& b = boards[g];
            PolicyArray target = trees[g].rootPolicy(1.0f);
            double targetSum = 0.0;
            for (float p : target) targetSum += p;
            if (targetSum <= 0.0) {
                gatherCandidates(b, openCand);
                if (!openCand.empty()) {
                    const float uni = 1.0f / static_cast<float>(openCand.size());
                    for (int m : openCand) target[m] = uni;
                }
            }

            const float temp = (b.moveCount() < cfg.tempMoves) ? cfg.tempFirst : cfg.tempAfter;
            const int mv = trees[g].sampleMove(temp, rng);
            pending[g].samples.push_back(gomoku::makeSample(b, target, 0.0f));
            pending[g].players.push_back(b.toMove());
            if (mv >= 0) b.play(mv);

            if (!b.isTerminal() && b.moveCount() < gomoku::kCells) {
                nextActive.push_back(g);
                continue;
            }

            const auto res = b.isTerminal() ? b.result() : gomoku::GameResult::Draw;
            const auto winner = gomoku::winnerCell(res);
            for (size_t i = 0; i < pending[g].samples.size(); ++i) {
                float v = 0.0f;
                if (winner != gomoku::kEmpty) {
                    v = (pending[g].players[i] == winner) ? 1.0f : -1.0f;
                }
                pending[g].samples[i].value = v;
            }
            if (res == gomoku::GameResult::BlackWin) ++localStats.blackWins;
            else if (res == gomoku::GameResult::WhiteWin) ++localStats.whiteWins;
            else ++localStats.draws;
            totalPlies += b.moveCount();
            localStats.positions += static_cast<int>(pending[g].samples.size());
            for (auto& s : pending[g].samples) allSamples.push_back(std::move(s));
            pending[g].samples.clear();
            pending[g].players.clear();
        }
        active.swap(nextActive);
    }

    localStats.avgPlies = G > 0 ? static_cast<float>(totalPlies) / static_cast<float>(G) : 0.0f;
    if (stats) *stats = localStats;
    return allSamples;
}

}  // namespace algo
