#include "algo/mcts.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace algo {
namespace {

bool makesFive(const gomoku::Board& b, int pos, gomoku::Cell player) {
    const int r0 = gomoku::rowOf(pos);
    const int c0 = gomoku::colOf(pos);
    for (int d = 0; d < gomoku::kNumDirs; ++d) {
        const int dr = gomoku::kDirs[d][0];
        const int dc = gomoku::kDirs[d][1];
        int count = 1;
        for (int s = 1; s <= 4; ++s) {
            const int r = r0 + dr * s;
            const int c = c0 + dc * s;
            if (!gomoku::inBounds(r, c) || b.at(r, c) != player) break;
            ++count;
        }
        for (int s = 1; s <= 4; ++s) {
            const int r = r0 - dr * s;
            const int c = c0 - dc * s;
            if (!gomoku::inBounds(r, c) || b.at(r, c) != player) break;
            ++count;
        }
        if (count >= 5) return true;
    }
    return false;
}

}  // namespace

MCTS::MCTS(const MCTSConfig& cfg) : cfg_(cfg) {}

void MCTS::reset(const gomoku::Board& root, std::mt19937_64* rng) {
    root_ = root;
    nodes_.clear();
    if (rng) {
        rng_ = rng;
    } else {
        ownRng_.seed(0x9e3779b97f4a7c15ULL * (resetCounter_++));
        rng_ = &ownRng_;
    }
    Node rootNode;
    rootNode.parent = -1;
    rootNode.action = -1;
    rootNode.prior = 1.0f;
    rootNode.expanded = false;
    nodes_.push_back(std::move(rootNode));
}

float MCTS::nextRand() {
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    return dist(*rng_);
}

int MCTS::addNode(int parent, int action, float prior) {
    Node n;
    n.parent = parent;
    n.action = action;
    n.prior = prior;
    nodes_.push_back(std::move(n));
    return static_cast<int>(nodes_.size()) - 1;
}

int MCTS::selectChild(int parentIndex) {
    const Node& parent = nodes_[parentIndex];
    const float sqrtN = std::sqrt(static_cast<float>(std::max(1, parent.visits)));
    const float parentQ =
        parent.visits > 0 ? parent.valueSum / static_cast<float>(parent.visits) : 0.0f;
    // Note: child.valueSum is from the child's side-to-move perspective, so
    // from the parent's perspective the value is -q. When fpuReduction > 0,
    // unvisited non-root children start slightly below parentQ instead of 0.0.
    const float unvisitedNegQ =
        (cfg_.fpuReduction > 0.0f && parentIndex != 0)
            ? std::clamp(parentQ - cfg_.fpuReduction, -1.0f, 1.0f)
            : 0.0f;
    int best = -1;
    float bestScore = -std::numeric_limits<float>::infinity();
    int ties = 0;
    for (int idx : parent.children) {
        const Node& c = nodes_[idx];
        const float negQ =
            c.visits > 0 ? -(c.valueSum / static_cast<float>(c.visits)) : unvisitedNegQ;
        const float u = cfg_.cPuct * c.prior * sqrtN / (1.0f + static_cast<float>(c.visits));
        const float score = negQ + u;
        if (score > bestScore + 1e-6f) {
            bestScore = score;
            best = idx;
            ties = 1;
        } else if (score >= bestScore - 1e-6f) {
            ++ties;
            if (nextRand() < 1.0f / static_cast<float>(ties)) best = idx;
        }
    }
    return best;
}

SearchLeaf MCTS::selectLeaf() {
    SearchLeaf leaf;
    gomoku::Board b = root_;
    int cur = 0;
    leaf.path.push_back(cur);
    while (true) {
        if (b.isTerminal()) {
            leaf.needsEval = false;
            leaf.state = b;
            leaf.node = cur;
            return leaf;
        }
        if (!nodes_[cur].expanded) {
            leaf.needsEval = true;
            leaf.state = b;
            leaf.node = cur;
            return leaf;
        }
        const int chosen = selectChild(cur);
        if (chosen < 0) {
            // Should not happen for an expanded non-terminal node, but guard
            // against a malformed tree.
            leaf.needsEval = true;
            leaf.state = b;
            leaf.node = cur;
            return leaf;
        }
        b.play(nodes_[chosen].action);
        cur = chosen;
        leaf.path.push_back(cur);
    }
}

void MCTS::applyEvaluation(const SearchLeaf& leaf, const PolicyArray& policy, float value) {
    if (leaf.node < 0 || leaf.path.empty()) return;

    if (leaf.state.isTerminal()) {
        nodes_[leaf.node].expanded = true;
        nodes_[leaf.node].terminal = true;
        const float terminalValue =
            leaf.state.result() == gomoku::GameResult::Draw ? 0.0f : -1.0f;
        backup(leaf.path, terminalValue);
        return;
    }

    std::vector<int> moves;
    if (cfg_.candidateRadius > 0) {
        leaf.state.candidateMoves(moves, cfg_.candidateRadius);
    } else {
        leaf.state.legalMoves(moves);
    }
    if (moves.empty()) {
        nodes_[leaf.node].expanded = true;
        nodes_[leaf.node].terminal = true;
        backup(leaf.path, 0.0f);
        return;
    }

    float evalValue = std::clamp(value, -1.0f, 1.0f);
    if (cfg_.exactTactics && leaf.state.moveCount() >= 7) {
        const gomoku::Cell me = leaf.state.toMove();
        const gomoku::Cell opp = gomoku::opponentCell(me);
        std::vector<int> winMoves;
        for (int m : moves) {
            if (makesFive(leaf.state, m, me)) winMoves.push_back(m);
        }
        if (!winMoves.empty()) {
            moves = std::move(winMoves);
            evalValue = 1.0f;
        } else {
            std::vector<int> blockMoves;
            for (int m : moves) {
                if (makesFive(leaf.state, m, opp)) blockMoves.push_back(m);
            }
            if (!blockMoves.empty()) {
                if (blockMoves.size() >= 2) {
                    // Opponent has at least two immediate winning spots
                    // (open-4 or double-4); side to move cannot stop both.
                    evalValue = -1.0f;
                }
                moves = std::move(blockMoves);
            }
        }
    }

    std::vector<float> priors(moves.size(), 0.0f);
    double sum = 0.0;
    for (size_t i = 0; i < moves.size(); ++i) {
        const float p = policy[moves[i]];
        if (std::isfinite(p) && p > 0.0f) {
            priors[i] = p;
            sum += p;
        }
    }
    if (sum > 0.0) {
        for (float& p : priors) p = static_cast<float>(p / sum);
    } else {
        const float uni = 1.0f / static_cast<float>(moves.size());
        std::fill(priors.begin(), priors.end(), uni);
    }

    if (leaf.node == 0 && cfg_.addRootNoise && moves.size() > 1 && cfg_.dirichletAlpha > 0.0f) {
        std::gamma_distribution<float> gamma(cfg_.dirichletAlpha, 1.0f);
        std::vector<float> noise(moves.size(), 0.0f);
        double noiseSum = 0.0;
        for (float& n : noise) {
            n = gamma(*rng_);
            noiseSum += n;
        }
        if (noiseSum > 0.0) {
            const float eps = std::clamp(cfg_.dirichletEps, 0.0f, 1.0f);
            for (size_t i = 0; i < priors.size(); ++i) {
                const float dir = static_cast<float>(noise[i] / noiseSum);
                priors[i] = (1.0f - eps) * priors[i] + eps * dir;
            }
        }
    }

    const int leafIndex = leaf.node;
    nodes_[leafIndex].expanded = true;
    std::vector<int> children;
    children.reserve(moves.size());
    for (size_t i = 0; i < moves.size(); ++i) {
        children.push_back(addNode(leafIndex, moves[i], priors[i]));
    }
    nodes_[leafIndex].children = std::move(children);

    backup(leaf.path, evalValue);
}

void MCTS::backup(const std::vector<int>& path, float value) {
    float v = value;
    for (int i = static_cast<int>(path.size()) - 1; i >= 0; --i) {
        Node& n = nodes_[path[static_cast<size_t>(i)]];
        n.visits += 1;
        n.valueSum += v;
        v = -v;
    }
}

void MCTS::search(Evaluator& evaluator) {
    if (nodes_.empty()) return;
    for (int sim = 0; sim < cfg_.simulations; ++sim) {
        SearchLeaf leaf = selectLeaf();
        if (leaf.needsEval) {
            std::vector<gomoku::Board> boards{leaf.state};
            std::vector<PolicyArray> policies;
            std::vector<float> values;
            evaluator.evaluate(boards, policies, values);
            applyEvaluation(leaf, policies[0], values[0]);
        } else {
            PolicyArray dummy{};
            applyEvaluation(leaf, dummy, 0.0f);
        }
    }
}

int MCTS::rootVisits() const {
    return nodes_.empty() ? 0 : nodes_[0].visits;
}

float MCTS::rootValue() const {
    if (nodes_.empty() || nodes_[0].visits == 0) return 0.0f;
    return nodes_[0].valueSum / static_cast<float>(nodes_[0].visits);
}

int MCTS::numChildrenOfRoot() const {
    return nodes_.empty() ? 0 : static_cast<int>(nodes_[0].children.size());
}

PolicyArray MCTS::rootPolicy(float temperature) const {
    PolicyArray out{};
    out.fill(0.0f);
    if (nodes_.empty()) return out;
    const Node& root = nodes_[0];
    if (root.children.empty()) return out;

    if (temperature <= 0.0f) {
        int best = -1;
        int bestVisits = -1;
        for (int idx : root.children) {
            const Node& c = nodes_[idx];
            if (c.visits > bestVisits) {
                bestVisits = c.visits;
                best = idx;
            }
        }
        if (best >= 0 && bestVisits > 0) out[nodes_[best].action] = 1.0f;
        return out;
    }

    double sum = 0.0;
    for (int idx : root.children) {
        const Node& c = nodes_[idx];
        if (c.visits <= 0) continue;
        const float w = std::pow(static_cast<float>(c.visits), 1.0f / temperature);
        out[c.action] = w;
        sum += w;
    }
    if (sum > 0.0) {
        const float inv = static_cast<float>(1.0 / sum);
        for (float& v : out) v *= inv;
    } else {
        out.fill(0.0f);
    }
    return out;
}

PolicyArray MCTS::rootPriors() const {
    PolicyArray out{};
    out.fill(0.0f);
    if (nodes_.empty()) return out;
    for (int idx : nodes_[0].children) {
        const Node& c = nodes_[idx];
        out[c.action] = c.prior;
    }
    return out;
}

int MCTS::sampleMove(float temperature, std::mt19937_64& rng) const {
    if (nodes_.empty() || root_.isTerminal()) return -1;
    const Node& root = nodes_[0];

    if (temperature <= 0.0f) {
        if (!root.children.empty()) {
            const PolicyArray dist = rootPolicy(0.0f);
            for (int pos = 0; pos < gomoku::kCells; ++pos) {
                if (dist[pos] > 0.0f) return pos;
            }
            // No child was visited (e.g. simulations == 1): use the best prior.
            int best = -1;
            float bestPrior = -1.0f;
            for (int idx : root.children) {
                if (nodes_[idx].prior > bestPrior) {
                    bestPrior = nodes_[idx].prior;
                    best = nodes_[idx].action;
                }
            }
            if (best >= 0) return best;
        }
        std::vector<int> moves;
        root_.legalMoves(moves);
        if (moves.empty()) return -1;
        std::uniform_int_distribution<size_t> d(0, moves.size() - 1);
        return moves[d(rng)];
    }

    std::vector<double> weights(gomoku::kCells, 0.0);
    for (int idx : root.children) {
        const Node& c = nodes_[idx];
        if (c.visits > 0) weights[c.action] = std::pow(static_cast<double>(c.visits), 1.0 / temperature);
    }
    double total = 0.0;
    for (double w : weights) total += w;
    if (total <= 0.0) {
        // Degenerate search: fall back to prior, then uniform legal moves.
        if (!root.children.empty()) {
            double priorSum = 0.0;
            for (int idx : root.children) priorSum += std::max(0.0f, nodes_[idx].prior);
            if (priorSum > 0.0) {
                std::uniform_real_distribution<double> u(0.0, priorSum);
                double r = u(rng);
                for (int idx : root.children) {
                    const double p = std::max(0.0f, nodes_[idx].prior);
                    if (r < p) return nodes_[idx].action;
                    r -= p;
                }
            }
        }
        std::vector<int> moves;
        root_.legalMoves(moves);
        if (moves.empty()) return -1;
        std::uniform_int_distribution<size_t> d(0, moves.size() - 1);
        return moves[d(rng)];
    }
    std::uniform_real_distribution<double> u(0.0, total);
    double r = u(rng);
    for (int pos = 0; pos < gomoku::kCells; ++pos) {
        if (weights[pos] <= 0.0) continue;
        if (r < weights[pos]) return pos;
        r -= weights[pos];
    }
    for (int pos = gomoku::kCells - 1; pos >= 0; --pos) {
        if (weights[pos] > 0.0) return pos;
    }
    return -1;
}

int MCTS::bestMove() const {
    std::mt19937_64 rng(12345);
    return sampleMove(0.0f, rng);
}

}  // namespace algo
