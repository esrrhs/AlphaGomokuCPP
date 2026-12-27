#include "algo/eval_actor.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <random>
#include <vector>

#include "algo/rollout.h"
#include "gomoku/agents.h"
#include "gomoku/features.h"

namespace algo {
namespace {

void gatherLegal(const gomoku::Board& b, std::vector<int>& out) {
    out.clear();
    for (int pos = 0; pos < gomoku::kCells; ++pos) {
        if (b.at(pos) == gomoku::kEmpty) out.push_back(pos);
    }
}

// Uniform random legal move near existing stones (or near the center on an
// empty board). Used for the opening plies of evaluation games so that a
// deterministic argmax policy does not replay one identical game N times.
int randomOpeningMove(const gomoku::Board& b, std::mt19937_64& rng,
                      std::vector<int>& cand) {
    cand.clear();
    const int center = gomoku::kBoardSize / 2;
    if (b.moveCount() == 0) {
        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                cand.push_back(gomoku::cellIndex(center + dr, center + dc));
            }
        }
    } else {
        for (int pos = 0; pos < gomoku::kCells; ++pos) {
            if (b.at(pos) != gomoku::kEmpty) continue;
            const int r = gomoku::rowOf(pos);
            const int c = gomoku::colOf(pos);
            bool near = false;
            for (int dr = -2; dr <= 2 && !near; ++dr) {
                for (int dc = -2; dc <= 2 && !near; ++dc) {
                    const int rr = r + dr;
                    const int cc = c + dc;
                    if (rr < 0 || cc < 0 || rr >= gomoku::kBoardSize || cc >= gomoku::kBoardSize)
                        continue;
                    if (b.at(gomoku::cellIndex(rr, cc)) != gomoku::kEmpty) near = true;
                }
            }
            if (near) cand.push_back(pos);
        }
    }
    if (cand.empty()) return -1;
    std::uniform_int_distribution<size_t> dist(0, cand.size() - 1);
    return cand[dist(rng)];
}

int argmaxLegal(const float* logits, const gomoku::Board& b) {
    int best = -1;
    float bestVal = -1e30f;
    int firstLegal = -1;
    for (int pos = 0; pos < gomoku::kCells; ++pos) {
        if (b.at(pos) != gomoku::kEmpty) continue;
        if (firstLegal < 0) firstLegal = pos;
        const float v = logits[pos];
        if (std::isfinite(v) && v > bestVal) {
            bestVal = v;
            best = pos;
        }
    }
    return best >= 0 ? best : firstLegal;
}

void pruneSnapshots(const std::string& saveRoot, int maxSnapshots) {
    if (maxSnapshots <= 0 || saveRoot.empty()) return;
    std::error_code ec;
    if (!std::filesystem::exists(saveRoot, ec)) return;
    std::vector<std::pair<long long, std::filesystem::path>> dirs;
    for (const auto& entry : std::filesystem::directory_iterator(saveRoot, ec)) {
        if (!entry.is_directory()) continue;
        const std::string name = entry.path().filename().string();
        if (name.size() < 2 || name[0] != 'u') continue;
        long long upd = 0;
        try {
            upd = std::stoll(name.substr(1));
        } catch (...) {
            continue;
        }
        dirs.emplace_back(upd, entry.path());
    }
    if (static_cast<int>(dirs.size()) > maxSnapshots) {
        std::sort(dirs.begin(), dirs.end());
        const int toRemove = static_cast<int>(dirs.size()) - maxSnapshots;
        for (int i = 0; i < toRemove; ++i) {
            std::filesystem::remove_all(dirs[i].second, ec);
        }
    }
}

void saveEvalSnapshot(torch_nn::Actor& actor, const ActorEvalConfig& cfg,
                      const ActorEvalResult& res) {
    if (cfg.saveDir.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories(cfg.saveDir, ec);
    actor->save(cfg.saveDir + "/actor.pt");
    if (FILE* mf = std::fopen((cfg.saveDir + "/meta.txt").c_str(), "a")) {
        std::fprintf(mf, "update %d\ngames %d\nscore %.4f\navg_plies %.1f\n", cfg.update,
                     res.games, res.score, res.avgPlies);
        std::fclose(mf);
    }
    const std::filesystem::path root(cfg.saveDir);
    if (root.has_parent_path()) {
        pruneSnapshots(root.parent_path().string(), cfg.maxSnapshots);
    }
}

struct EvalGame {
    gomoku::Board board;
    gomoku::Cell policyColor = gomoku::kBlack;
    bool done = false;
};

}  // namespace

int greedyActorMove(torch_nn::Actor& actor, const gomoku::Board& board) {
    torch::NoGradGuard no_grad;
    torch::Tensor states = torch::empty(
        {1, gomoku::kInputPlanes, gomoku::kBoardSize, gomoku::kBoardSize}, torch::kFloat32);
    gomoku::encodeBoard(board, 0, states.data_ptr<float>());
    torch::Tensor logits = actor->forward(states).to(torch::kCPU).contiguous();
    return argmaxLegal(logits.data_ptr<float>(), board);
}

int d4GreedyActorMove(torch_nn::Actor& actor, const gomoku::Board& board) {
    torch::NoGradGuard no_grad;
    torch::Tensor states = torch::empty(
        {gomoku::kNumSymmetries, gomoku::kInputPlanes, gomoku::kBoardSize, gomoku::kBoardSize},
        torch::kFloat32);
    float* p = states.data_ptr<float>();
    for (int s = 0; s < gomoku::kNumSymmetries; ++s) {
        gomoku::encodeBoard(board, s, p + s * gomoku::kInputPlanes * gomoku::kCells);
    }
    torch::Tensor probs =
        torch::softmax(actor->forward(states), /*dim=*/1).to(torch::kCPU).contiguous();
    const float* pp = probs.data_ptr<float>();
    std::array<float, gomoku::kCells> avg{};
    avg.fill(0.0f);
    for (int s = 0; s < gomoku::kNumSymmetries; ++s) {
        const float* row = pp + s * gomoku::kCells;
        for (int posSym = 0; posSym < gomoku::kCells; ++posSym) {
            const int orig = gomoku::inverseTransformPos(posSym, s);
            avg[static_cast<size_t>(orig)] += row[posSym];
        }
    }
    return argmaxLegal(avg.data(), board);
}

int mctsActorCriticMove(torch_nn::Actor& actor, torch_nn::Critic& critic,
                        const gomoku::Board& board, const MCTSConfig& mctsCfg,
                        std::mt19937_64& rng, bool d4Average) {
    if (board.isTerminal()) return -1;
    actor->eval();
    critic->eval();
    ActorCriticEvaluator evaluator(actor, critic, d4Average);
    MCTS mcts(mctsCfg);
    mcts.reset(board, &rng);
    mcts.search(evaluator);
    int mv = mcts.bestMove();
    if (mv < 0 || !board.isLegal(mv)) mv = greedyActorMove(actor, board);
    return mv;
}

torch_nn::Actor cloneActor(torch_nn::Actor& src) {
    torch_nn::Actor dst(src->config);
    copyActorParameters(src, dst);
    dst->eval();
    return dst;
}

torch_nn::Critic cloneCritic(torch_nn::Critic& src) {
    torch_nn::Critic dst(src->config);
    copyCriticParameters(src, dst);
    dst->eval();
    return dst;
}

ActorEvalResult evaluateActorAgainstGreedy(torch_nn::Actor& actor,
                                            const ActorEvalConfig& cfg) {
    ActorEvalResult res;
    if (cfg.games <= 0) {
        res.error = "games must be positive";
        return res;
    }
    std::vector<EvalGame> games;
    games.reserve(static_cast<size_t>(cfg.games));
    std::vector<int> openTmp;
    for (int g = 0; g < cfg.games; ++g) {
        EvalGame eg;
        eg.policyColor = (g % 2 == 0) ? gomoku::kBlack : gomoku::kWhite;
        if (g % 2 == 1 && !games.empty()) {
            // Duplicate matching: replay the exact same opening with the seats
            // swapped, so colour/first-move advantage cancels inside each pair.
            eg.board = games[static_cast<size_t>(g - 1)].board;
        } else {
            std::mt19937_64 rng(cfg.seed * 7919ULL + static_cast<uint64_t>(g / 2));
            for (int k = 0; k < cfg.randomOpenPlies && !eg.board.isTerminal(); ++k) {
                const int mv = randomOpeningMove(eg.board, rng, openTmp);
                if (mv < 0) break;
                eg.board.play(mv);
            }
        }
        games.push_back(eg);
    }

    actor->eval();
    torch::NoGradGuard no_grad;
    int done = 0;
    int wins = 0, draws = 0, losses = 0;
    int totalPlies = 0;
    std::vector<int> batchGi;
    std::vector<std::vector<int>> legalPool;
    std::vector<int> legalTmp;

    auto finish = [&](EvalGame& eg) {
        eg.done = true;
        ++done;
        totalPlies += eg.board.moveCount();
        const gomoku::GameResult r = eg.board.result();
        const gomoku::Cell winner = gomoku::winnerCell(r);
        if (winner == gomoku::kEmpty) {
            ++draws;
        } else if (winner == eg.policyColor) {
            ++wins;
        } else {
            ++losses;
        }
    };

    while (done < static_cast<int>(games.size())) {
        // Greedy heuristic opponent moves inline.
        for (auto& eg : games) {
            if (eg.done || eg.board.toMove() == eg.policyColor) continue;
            int mv = gomoku::chooseGreedyMove(eg.board);
            if (mv < 0 || !eg.board.isLegal(mv)) {
                gatherLegal(eg.board, legalTmp);
                mv = legalTmp.empty() ? -1 : legalTmp.front();
            }
            if (mv < 0) {
                finish(eg);
                continue;
            }
            eg.board.play(mv);
            if (eg.board.isTerminal() || eg.board.moveCount() >= cfg.maxPlies) finish(eg);
        }

        // Policy moves batched, greedy argmax over legal moves.
        batchGi.clear();
        for (int gi = 0; gi < static_cast<int>(games.size()); ++gi) {
            auto& eg = games[gi];
            if (eg.done || eg.board.toMove() != eg.policyColor) continue;
            batchGi.push_back(gi);
        }
        if (batchGi.empty()) continue;

        const int64_t B = static_cast<int64_t>(batchGi.size());
        torch::Tensor states = torch::empty(
            {B, gomoku::kInputPlanes, gomoku::kBoardSize, gomoku::kBoardSize}, torch::kFloat32);
        float* pStates = states.data_ptr<float>();
        for (int64_t i = 0; i < B; ++i) {
            gomoku::encodeBoard(games[batchGi[i]].board, 0, pStates + i * gomoku::kCells * 3);
        }
        torch::Tensor logits = actor->forward(states).to(torch::kCPU).contiguous();
        const float* pLogits = logits.data_ptr<float>();
        for (int64_t i = 0; i < B; ++i) {
            EvalGame& eg = games[batchGi[i]];
            const int mv = argmaxLegal(pLogits + i * gomoku::kCells, eg.board);
            if (mv < 0) {
                finish(eg);
                continue;
            }
            eg.board.play(mv);
            if (eg.board.isTerminal() || eg.board.moveCount() >= cfg.maxPlies) finish(eg);
        }
    }

    res.games = static_cast<int>(games.size());
    res.wins = wins;
    res.draws = draws;
    res.losses = losses;
    res.score = (static_cast<double>(wins) + 0.5 * static_cast<double>(draws)) /
                static_cast<double>(res.games);
    res.avgPlies = static_cast<double>(totalPlies) / static_cast<double>(res.games);
    res.ok = true;

    if (!cfg.csvPath.empty()) appendActorEvalCsv(cfg, res);
    saveEvalSnapshot(actor, cfg, res);
    return res;
}

ActorEvalResult evaluateActorAgainstActor(torch_nn::Actor& actorA,
                                          torch_nn::Actor& actorB,
                                          const ActorEvalConfig& cfg) {
    ActorEvalResult res;
    if (cfg.games <= 0) {
        res.error = "games must be positive";
        return res;
    }
    struct PairGame {
        gomoku::Board board;
        gomoku::Cell aColor = gomoku::kBlack;
        bool done = false;
    };
    std::vector<PairGame> games;
    games.reserve(static_cast<size_t>(cfg.games));
    std::vector<int> openTmp;
    for (int g = 0; g < cfg.games; ++g) {
        PairGame pg;
        pg.aColor = (g % 2 == 0) ? gomoku::kBlack : gomoku::kWhite;
        if (g % 2 == 1 && !games.empty()) {
            // Duplicate matching: identical opening, seats swapped.
            pg.board = games[static_cast<size_t>(g - 1)].board;
        } else {
            std::mt19937_64 rng(cfg.seed * 7919ULL + static_cast<uint64_t>(g / 2));
            for (int k = 0; k < cfg.randomOpenPlies && !pg.board.isTerminal(); ++k) {
                const int mv = randomOpeningMove(pg.board, rng, openTmp);
                if (mv < 0) break;
                pg.board.play(mv);
            }
        }
        games.push_back(pg);
    }

    actorA->eval();
    actorB->eval();
    torch::NoGradGuard no_grad;
    int done = 0, wins = 0, draws = 0, losses = 0, totalPlies = 0;

    auto finish = [&](PairGame& pg) {
        pg.done = true;
        ++done;
        totalPlies += pg.board.moveCount();
        const gomoku::GameResult r = pg.board.result();
        const gomoku::Cell winner = gomoku::winnerCell(r);
        if (winner == gomoku::kEmpty) {
            ++draws;
        } else if (winner == pg.aColor) {
            ++wins;
        } else {
            ++losses;
        }
    };

    while (done < static_cast<int>(games.size())) {
        for (int side = 0; side < 2; ++side) {
            std::vector<int> batch;
            for (int gi = 0; gi < static_cast<int>(games.size()); ++gi) {
                auto& pg = games[gi];
                if (pg.done) continue;
                const bool aTurn = pg.board.toMove() == pg.aColor;
                if ((side == 0) != aTurn) continue;
                batch.push_back(gi);
            }
            if (batch.empty()) continue;
            const int64_t B = static_cast<int64_t>(batch.size());
            torch::Tensor states = torch::empty(
                {B, gomoku::kInputPlanes, gomoku::kBoardSize, gomoku::kBoardSize},
                torch::kFloat32);
            float* pStates = states.data_ptr<float>();
            for (int64_t i = 0; i < B; ++i) {
                gomoku::encodeBoard(games[batch[i]].board, 0,
                                    pStates + i * gomoku::kCells * 3);
            }
            torch_nn::Actor& who = (side == 0) ? actorA : actorB;
            torch::Tensor logits = who->forward(states).to(torch::kCPU).contiguous();
            const float* pLogits = logits.data_ptr<float>();
            for (int64_t i = 0; i < B; ++i) {
                auto& pg = games[batch[i]];
                const int mv = argmaxLegal(pLogits + i * gomoku::kCells, pg.board);
                if (mv < 0) {
                    finish(pg);
                    continue;
                }
                pg.board.play(mv);
                if (pg.board.isTerminal() || pg.board.moveCount() >= cfg.maxPlies) finish(pg);
            }
        }
    }

    res.games = static_cast<int>(games.size());
    res.wins = wins;
    res.draws = draws;
    res.losses = losses;
    res.score = (static_cast<double>(wins) + 0.5 * static_cast<double>(draws)) /
                static_cast<double>(res.games);
    res.avgPlies = static_cast<double>(totalPlies) / static_cast<double>(res.games);
    res.ok = true;
    if (!cfg.csvPath.empty()) appendActorEvalCsv(cfg, res);
    return res;
}

void appendActorEvalCsv(const ActorEvalConfig& cfg, const ActorEvalResult& res) {
    std::filesystem::path p(cfg.csvPath);
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    bool needHeader = true;
    if (FILE* probe = std::fopen(cfg.csvPath.c_str(), "rb")) {
        std::fseek(probe, 0, SEEK_END);
        needHeader = (std::ftell(probe) <= 0);
        std::fclose(probe);
    }
    FILE* f = std::fopen(cfg.csvPath.c_str(), "ab");
    if (!f) return;
    if (needHeader) {
        std::fprintf(f,
                     "update,minutes,timestamp,label,games,wins,draws,losses,score,avg_plies\n");
    }
    auto now = std::chrono::system_clock::now();
    std::time_t t = std::chrono::system_clock::to_time_t(now);
    char timeBuf[32] = {};
    std::tm tmNow{};
#if defined(_WIN32)
    localtime_s(&tmNow, &t);
#else
    localtime_r(&t, &tmNow);
#endif
    std::strftime(timeBuf, sizeof(timeBuf), "%Y-%m-%d %H:%M:%S", &tmNow);
    const std::string label =
        cfg.label.empty() ? ("u" + std::to_string(cfg.update)) : cfg.label;
    std::fprintf(f, "%d,%.2f,%s,%s,%d,%d,%d,%d,%.4f,%.1f\n", cfg.update, cfg.elapsedMinutes,
                 timeBuf, label.c_str(), res.games, res.wins, res.draws, res.losses,
                 res.score, res.avgPlies);
    std::fclose(f);
}

}  // namespace algo
