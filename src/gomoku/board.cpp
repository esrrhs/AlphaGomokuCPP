#include "gomoku/board.h"

#include <algorithm>
#include <sstream>

namespace gomoku {

const int kDirs[kNumDirs][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};

const char* cellChar(Cell c) {
    switch (c) {
        case kBlack: return "X";
        case kWhite: return "O";
        default: return ".";
    }
}

void Board::reset() {
    cells_.fill(kEmpty);
    moveStack_.clear();
    toMove_ = kBlack;
    lastMove_ = -1;
    moveCount_ = 0;
    result_ = GameResult::Ongoing;
    winLine_.clear();
}

bool Board::isLegal(int pos) const {
    return result_ == GameResult::Ongoing && pos >= 0 && pos < kCells && cells_[pos] == kEmpty;
}

bool Board::play(int pos) {
    if (!isLegal(pos)) return false;

    const Cell mover = toMove_;
    cells_[pos] = mover;
    moveStack_.push_back(pos);
    lastMove_ = pos;
    ++moveCount_;
    // Terminal positions keep the loser as the nominal side to move, so a
    // terminal leaf value is simply -1 from the side-to-move perspective.
    toMove_ = opponentCell(mover);

    const int r0 = rowOf(pos);
    const int c0 = colOf(pos);
    for (int d = 0; d < kNumDirs; ++d) {
        const int dr = kDirs[d][0];
        const int dc = kDirs[d][1];
        int count = 1;
        int negEnd = -1;
        int posEnd = -1;
        for (int s = 1; s <= 4; ++s) {
            const int r = r0 + dr * s;
            const int c = c0 + dc * s;
            if (!inBounds(r, c) || at(r, c) != mover) break;
            ++count;
            posEnd = s;
        }
        for (int s = 1; s <= 4; ++s) {
            const int r = r0 - dr * s;
            const int c = c0 - dc * s;
            if (!inBounds(r, c) || at(r, c) != mover) break;
            ++count;
            negEnd = -s;
        }
        if (count >= 5) {
            result_ = mover == kBlack ? GameResult::BlackWin : GameResult::WhiteWin;
            winLine_.clear();
            // Collect from the negative end through to the positive end.
            const int start = (negEnd == -1) ? 0 : negEnd;
            const int end = (posEnd == -1) ? 0 : posEnd;
            for (int s = start; s <= end; ++s) {
                winLine_.push_back(cellIndex(r0 + dr * s, c0 + dc * s));
            }
            return true;
        }
    }

    if (moveCount_ == kCells) {
        result_ = GameResult::Draw;
    }
    return true;
}

bool Board::undo() {
    if (moveStack_.empty()) return false;
    const int pos = moveStack_.back();
    moveStack_.pop_back();
    const Cell mover = cells_[pos];
    cells_[pos] = kEmpty;
    --moveCount_;
    toMove_ = mover;
    lastMove_ = moveStack_.empty() ? -1 : moveStack_.back();
    result_ = GameResult::Ongoing;
    winLine_.clear();
    return true;
}

void Board::legalMoves(std::vector<int>& out) const {
    out.clear();
    if (result_ != GameResult::Ongoing) return;
    out.reserve(kCells - moveCount_);
    for (int pos = 0; pos < kCells; ++pos) {
        if (cells_[pos] == kEmpty) out.push_back(pos);
    }
}

void Board::candidateMoves(std::vector<int>& out, int radius) const {
    out.clear();
    if (result_ != GameResult::Ongoing) return;
    if (moveCount_ == 0) {
        out.push_back(cellIndex(kBoardSize / 2, kBoardSize / 2));
        return;
    }
    std::array<uint8_t, kCells> marked{};
    for (int pos = 0; pos < kCells; ++pos) {
        if (cells_[pos] == kEmpty) continue;
        const int r0 = rowOf(pos);
        const int c0 = colOf(pos);
        for (int dr = -radius; dr <= radius; ++dr) {
            for (int dc = -radius; dc <= radius; ++dc) {
                if (dr == 0 && dc == 0) continue;
                const int r = r0 + dr;
                const int c = c0 + dc;
                if (!inBounds(r, c)) continue;
                const int q = cellIndex(r, c);
                if (cells_[q] == kEmpty) marked[q] = 1;
            }
        }
    }
    for (int pos = 0; pos < kCells; ++pos) {
        if (marked[pos]) out.push_back(pos);
    }
}

std::string Board::toString() const {
    std::ostringstream os;
    os << "   ";
    for (int c = 0; c < kBoardSize; ++c) {
        os << static_cast<char>('A' + c) << ' ';
    }
    os << '\n';
    for (int r = 0; r < kBoardSize; ++r) {
        os << (r < 9 ? " " : "") << (r + 1) << ' ';
        for (int c = 0; c < kBoardSize; ++c) {
            os << cellChar(at(r, c)) << ' ';
        }
        os << '\n';
    }
    return os.str();
}

}  // namespace gomoku
