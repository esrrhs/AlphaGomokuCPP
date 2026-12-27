#pragma once

#include <array>
#include <cstdint>
#include <random>
#include <vector>

#include "gomoku/board.h"
#include "gomoku/features.h"

namespace algo {

using PolicyArray = gomoku::PolicyArray;

// Batch state evaluator: returns a probability distribution over the 225 cells
// for each non-terminal board and a value in [-1, 1] from the side-to-move's
// perspective.
class Evaluator {
public:
    virtual ~Evaluator() = default;
    virtual void evaluate(const std::vector<gomoku::Board>& boards,
                          std::vector<PolicyArray>& policies,
                          std::vector<float>& values) = 0;
};

struct MCTSConfig {
    int simulations = 200;
    float cPuct = 1.5f;
    // Root Dirichlet noise (only applied when addRootNoise is true).
    float dirichletAlpha = 0.3f;
    float dirichletEps = 0.25f;
    bool addRootNoise = false;
    // Restrict MCTS expansion to empty cells within this Chebyshev radius of
    // an existing stone (0 = all legal empty cells). Radius 2 is the standard
    // Gomoku candidate filter: it focuses a small simulation budget on
    // locally relevant moves and avoids allocating ~225 children per node.
    int candidateRadius = 2;
    // First-Play Urgency (FPU) reduction for unvisited children at non-root
    // nodes (0.0 = standard AlphaZero FPU=0; >0 = KataGo-style parentQ - fpu).
    float fpuReduction = 0.0f;
    // Exact 1-ply win / forced 1-ply block pruning during tree expansion
    // (pure game-theoretic minimax cut, zero heuristic scoring).
    bool exactTactics = false;
};

// Two-phase PUCT node returned by selectLeaf(). The two-phase interface lets
// callers batch network evaluations across many independent games:
//   leaf = selectLeaf();            // for each game
//   evaluator->evaluate(states...); // one batched forward
//   applyEvaluation(leaf, ...);     // for each game
struct SearchLeaf {
    bool needsEval = false;
    gomoku::Board state;
    int node = -1;
    std::vector<int> path;  // node indices, root -> leaf
};

class MCTS {
public:
    explicit MCTS(const MCTSConfig& cfg = MCTSConfig());

    // Prepare a fresh tree rooted at `root`. If rng is null an internal RNG is
    // used (reseeded on each reset).
    void reset(const gomoku::Board& root, std::mt19937_64* rng = nullptr);

    SearchLeaf selectLeaf();
    // `policy` is a probability distribution over cells (invalid entries are
    // ignored); `value` is from the side-to-move perspective at the leaf.
    // For terminal leaves both arguments are ignored.
    void applyEvaluation(const SearchLeaf& leaf, const PolicyArray& policy, float value);

    // Convenience single-game search (batch of one).
    void search(Evaluator& evaluator);

    const gomoku::Board& rootBoard() const { return root_; }
    bool rootTerminal() const { return root_.isTerminal(); }
    int rootVisits() const;
    float rootValue() const;
    int numNodes() const { return static_cast<int>(nodes_.size()); }
    int numChildrenOfRoot() const;

    // Visit distribution over all cells. temperature <= 0 gives the argmax.
    PolicyArray rootPolicy(float temperature = 1.0f) const;
    // Priors of the root's children (all zeros if the root is unexpanded).
    PolicyArray rootPriors() const;

    // Sample a move from root visit counts (falls back to priors/uniform for
    // degenerate search budgets). Returns -1 when the root is terminal.
    int sampleMove(float temperature, std::mt19937_64& rng) const;
    int bestMove() const;

    const MCTSConfig& config() const { return cfg_; }

private:
    struct Node {
        int parent = -1;
        int action = -1;
        float prior = 0.0f;
        float valueSum = 0.0f;
        int visits = 0;
        bool expanded = false;
        bool terminal = false;
        std::vector<int> children;
    };

    int selectChild(int parentIndex);
    int addNode(int parent, int action, float prior);
    void backup(const std::vector<int>& path, float value);
    float nextRand();

    MCTSConfig cfg_;
    gomoku::Board root_;
    std::vector<Node> nodes_;
    std::mt19937_64* rng_ = nullptr;
    std::mt19937_64 ownRng_{0x9e3779b97f4a7c15ULL};
    uint64_t resetCounter_ = 1;
};

}  // namespace algo
