#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace gomoku {

constexpr int kBoardSize = 15;
constexpr int kCells = kBoardSize * kBoardSize;

enum Cell : int8_t { kEmpty = 0, kBlack = 1, kWhite = 2 };

enum class GameResult : int8_t {
    Ongoing = 0,
    BlackWin = 1,
    WhiteWin = 2,
    Draw = 3,
};

inline int rowOf(int pos) { return pos / kBoardSize; }
inline int colOf(int pos) { return pos % kBoardSize; }
inline int cellIndex(int r, int c) { return r * kBoardSize + c; }
inline bool inBounds(int r, int c) {
    return r >= 0 && r < kBoardSize && c >= 0 && c < kBoardSize;
}
inline Cell opponentCell(Cell c) {
    return c == kBlack ? kWhite : (c == kWhite ? kBlack : kEmpty);
}
inline Cell winnerCell(GameResult r) {
    return r == GameResult::BlackWin ? kBlack : (r == GameResult::WhiteWin ? kWhite : kEmpty);
}
const char* cellChar(Cell c);

constexpr int kNumDirs = 4;
extern const int kDirs[kNumDirs][2];

// Freestyle Gomoku (15x15, five or more in a row wins), with incremental
// win detection and undo support.
class Board {
public:
    Board() { reset(); }

    void reset();

    Cell at(int pos) const { return cells_[pos]; }
    Cell at(int r, int c) const { return cells_[cellIndex(r, c)]; }
    const std::array<Cell, kCells>& cells() const { return cells_; }

    Cell toMove() const { return toMove_; }
    int lastMove() const { return lastMove_; }
    int moveCount() const { return moveCount_; }
    GameResult result() const { return result_; }
    bool isTerminal() const { return result_ != GameResult::Ongoing; }
    bool isFull() const { return moveCount_ == kCells; }

    bool isLegal(int pos) const;
    bool play(int pos);
    bool undo();

    const std::vector<int>& winningLine() const { return winLine_; }

    // All empty cells.
    void legalMoves(std::vector<int>& out) const;
    // Empty cells within Chebyshev distance `radius` of any existing stone.
    // Empty board -> only the center cell.
    void candidateMoves(std::vector<int>& out, int radius = 2) const;

    std::string toString() const;

private:
    std::array<Cell, kCells> cells_{};
    std::vector<int> moveStack_;
    Cell toMove_ = kBlack;
    int lastMove_ = -1;
    int moveCount_ = 0;
    GameResult result_ = GameResult::Ongoing;
    std::vector<int> winLine_;
};

}  // namespace gomoku
