#include "gomoku/features.h"

#include <algorithm>
#include <cstring>

namespace gomoku {

int transformPos(int pos, int sym) {
    const int s = ((sym % kNumSymmetries) + kNumSymmetries) % kNumSymmetries;
    int r = rowOf(pos);
    int c = colOf(pos);
    if (s >= 4) c = kBoardSize - 1 - c;  // mirror
    const int rot = s % 4;
    for (int i = 0; i < rot; ++i) {
        const int nr = c;
        const int nc = kBoardSize - 1 - r;
        r = nr;
        c = nc;
    }
    return cellIndex(r, c);
}

int inverseTransformPos(int pos, int sym) {
    const int s = ((sym % kNumSymmetries) + kNumSymmetries) % kNumSymmetries;
    int r = rowOf(pos);
    int c = colOf(pos);
    const int invRot = (4 - (s % 4)) % 4;
    for (int i = 0; i < invRot; ++i) {
        const int nr = c;
        const int nc = kBoardSize - 1 - r;
        r = nr;
        c = nc;
    }
    if (s >= 4) c = kBoardSize - 1 - c;  // undo mirror
    return cellIndex(r, c);
}

void encodeBoard(const Board& b, int sym, float* out) {
    std::fill(out, out + kInputPlanes * kCells, 0.0f);
    const Cell me = b.toMove();
    const Cell opp = opponentCell(me);
    for (int pos = 0; pos < kCells; ++pos) {
        const Cell cell = b.at(pos);
        if (cell == kEmpty) continue;
        const int dst = transformPos(pos, sym);
        const int plane = (cell == me) ? 0 : 1;
        out[plane * kCells + dst] = 1.0f;
    }
    if (opp != kEmpty && b.lastMove() >= 0) {
        out[2 * kCells + transformPos(b.lastMove(), sym)] = 1.0f;
    }
}

void transformPolicy(const float* src, float* dst, int sym) {
    for (int pos = 0; pos < kCells; ++pos) {
        dst[transformPos(pos, sym)] = src[pos];
    }
}

Sample makeSample(const Board& b, const PolicyArray& policy, float value) {
    Sample s;
    const Cell me = b.toMove();
    const Cell opp = opponentCell(me);
    for (int pos = 0; pos < kCells; ++pos) {
        const Cell cell = b.at(pos);
        s.stones[pos] = cell == me ? 1 : (cell == opp ? 2 : 0);
    }
    s.lastMove = static_cast<int16_t>(b.lastMove());
    s.policy = policy;
    s.value = value;
    return s;
}

void encodeSample(const Sample& s, int sym, float* out) {
    std::fill(out, out + kInputPlanes * kCells, 0.0f);
    for (int pos = 0; pos < kCells; ++pos) {
        if (s.stones[pos] == 0) continue;
        const int dst = transformPos(pos, sym);
        const int plane = s.stones[pos] == 1 ? 0 : 1;
        out[plane * kCells + dst] = 1.0f;
    }
    if (s.lastMove >= 0) {
        out[2 * kCells + transformPos(s.lastMove, sym)] = 1.0f;
    }
}

}  // namespace gomoku
