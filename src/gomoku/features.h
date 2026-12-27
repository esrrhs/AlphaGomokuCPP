#pragma once

#include <array>
#include <cstdint>

#include "gomoku/board.h"

namespace gomoku {

constexpr int kNumSymmetries = 8;
constexpr int kInputPlanes = 3;
constexpr int kPolicySize = kCells;

using PolicyArray = std::array<float, kCells>;

// D4 dihedral group transform (4 rotations x optional mirror).
// sym 0 is the identity.
int transformPos(int pos, int sym);
// Exact inverse of transformPos: inverseTransformPos(transformPos(pos, sym), sym) == pos.
int inverseTransformPos(int pos, int sym);

// Encode the board from the side-to-move's perspective, then apply symmetry.
// Layout: [kInputPlanes][kBoardSize][kBoardSize], flattened.
//   plane 0: stones of the side to move
//   plane 1: stones of the opponent
//   plane 2: last move (one-hot; all zeros when there is none)
void encodeBoard(const Board& b, int sym, float* out);

// Apply symmetry to a dense 225-cell policy: dst[transformPos(i, sym)] = src[i].
void transformPolicy(const float* src, float* dst, int sym);

// Compact replay state (no rules state needed for training).
struct Sample {
    // Canonical from the perspective of the side to move:
    // 1 = own stone, 2 = opponent stone, 0 = empty. Coordinates untransformed.
    std::array<int8_t, kCells> stones{};
    int16_t lastMove = -1;
    PolicyArray policy{};
    float value = 0.0f;
};

// Convert a live board position into a canonical Sample (policy/value filled by
// the caller).
Sample makeSample(const Board& b, const PolicyArray& policy, float value);

// Encode a Sample into planes under symmetry sym (same layout as encodeBoard).
void encodeSample(const Sample& s, int sym, float* out);

}  // namespace gomoku
