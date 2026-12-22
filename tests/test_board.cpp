#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <vector>

#include "gomoku/board.h"

using namespace gomoku;

TEST(BoardTest, InitialState) {
    Board b;
    EXPECT_EQ(b.toMove(), kBlack);
    EXPECT_EQ(b.moveCount(), 0);
    EXPECT_EQ(b.lastMove(), -1);
    EXPECT_FALSE(b.isTerminal());
    EXPECT_EQ(b.result(), GameResult::Ongoing);

    std::vector<int> legal;
    b.legalMoves(legal);
    EXPECT_EQ(legal.size(), static_cast<size_t>(kCells));

    std::vector<int> candidates;
    b.candidateMoves(candidates);
    ASSERT_EQ(candidates.size(), 1u);
    EXPECT_EQ(candidates[0], cellIndex(kBoardSize / 2, kBoardSize / 2));
}

TEST(BoardTest, PlayAndUndo) {
    Board b;
    const int p = cellIndex(7, 7);
    EXPECT_TRUE(b.play(p));
    EXPECT_EQ(b.at(p), kBlack);
    EXPECT_EQ(b.lastMove(), p);
    EXPECT_EQ(b.toMove(), kWhite);
    EXPECT_EQ(b.moveCount(), 1);
    EXPECT_FALSE(b.isLegal(p));
    EXPECT_FALSE(b.play(p));
    EXPECT_FALSE(b.play(-1));
    EXPECT_FALSE(b.play(kCells));

    const int q = cellIndex(7, 8);
    EXPECT_TRUE(b.play(q));
    EXPECT_EQ(b.at(q), kWhite);
    EXPECT_EQ(b.toMove(), kBlack);
    EXPECT_EQ(b.moveCount(), 2);

    EXPECT_TRUE(b.undo());
    EXPECT_EQ(b.at(q), kEmpty);
    EXPECT_EQ(b.toMove(), kWhite);
    EXPECT_EQ(b.lastMove(), p);
    EXPECT_EQ(b.moveCount(), 1);

    EXPECT_TRUE(b.undo());
    EXPECT_EQ(b.at(p), kEmpty);
    EXPECT_EQ(b.toMove(), kBlack);
    EXPECT_EQ(b.lastMove(), -1);
    EXPECT_EQ(b.moveCount(), 0);

    EXPECT_FALSE(b.undo());
}

TEST(BoardTest, HorizontalWinAndUndo) {
    Board b;
    const int moves[] = {cellIndex(7, 3), cellIndex(0, 0), cellIndex(7, 4), cellIndex(0, 2),
                         cellIndex(7, 5), cellIndex(2, 0), cellIndex(7, 6), cellIndex(2, 2),
                         cellIndex(7, 7)};
    for (int i = 0; i < 9; ++i) {
        ASSERT_FALSE(b.isTerminal());
        ASSERT_TRUE(b.play(moves[i])) << "move " << i;
    }
    EXPECT_EQ(b.result(), GameResult::BlackWin);
    EXPECT_TRUE(b.isTerminal());
    // The loser is the nominal side to move at a terminal position.
    EXPECT_EQ(b.toMove(), kWhite);
    EXPECT_EQ(b.winningLine().size(), 5u);
    EXPECT_FALSE(b.play(cellIndex(9, 9)));

    std::vector<int> legal;
    b.legalMoves(legal);
    EXPECT_TRUE(legal.empty());

    ASSERT_TRUE(b.undo());
    EXPECT_EQ(b.result(), GameResult::Ongoing);
    EXPECT_FALSE(b.isTerminal());
    EXPECT_EQ(b.toMove(), kBlack);
    EXPECT_EQ(b.at(cellIndex(7, 7)), kEmpty);
    EXPECT_TRUE(b.winningLine().empty());
    EXPECT_TRUE(b.isLegal(cellIndex(7, 7)));
}

TEST(BoardTest, VerticalWhiteWin) {
    Board b;
    const int moves[] = {cellIndex(0, 0), cellIndex(5, 3), cellIndex(0, 2), cellIndex(6, 3),
                         cellIndex(0, 4), cellIndex(7, 3), cellIndex(1, 0), cellIndex(8, 3),
                         cellIndex(1, 2), cellIndex(9, 3)};
    for (int i = 0; i < 10; ++i) {
        ASSERT_FALSE(b.isTerminal());
        ASSERT_TRUE(b.play(moves[i])) << "move " << i;
    }
    EXPECT_EQ(b.result(), GameResult::WhiteWin);
    EXPECT_EQ(b.toMove(), kBlack);
    EXPECT_EQ(b.winningLine().size(), 5u);
}

TEST(BoardTest, DiagonalWins) {
    {
        Board b;
        const int moves[] = {cellIndex(2, 2), cellIndex(0, 0), cellIndex(3, 3),
                             cellIndex(0, 2), cellIndex(4, 4), cellIndex(2, 0),
                             cellIndex(5, 5), cellIndex(4, 0), cellIndex(6, 6)};
        for (int i = 0; i < 9; ++i) {
            ASSERT_FALSE(b.isTerminal());
            ASSERT_TRUE(b.play(moves[i])) << "move " << i;
        }
        EXPECT_EQ(b.result(), GameResult::BlackWin);
    }
    {
        Board b;
        const int moves[] = {cellIndex(0, 0), cellIndex(2, 12), cellIndex(0, 2),
                             cellIndex(3, 11), cellIndex(2, 0), cellIndex(4, 10),
                             cellIndex(4, 0), cellIndex(5, 9), cellIndex(6, 0),
                             cellIndex(6, 8)};
        for (int i = 0; i < 10; ++i) {
            ASSERT_FALSE(b.isTerminal());
            ASSERT_TRUE(b.play(moves[i])) << "move " << i;
        }
        EXPECT_EQ(b.result(), GameResult::WhiteWin);
    }
}

TEST(BoardTest, FourInRowIsNotAWin) {
    Board b;
    const int moves[] = {cellIndex(7, 3), cellIndex(0, 0), cellIndex(7, 4),
                         cellIndex(0, 2), cellIndex(7, 5), cellIndex(2, 0),
                         cellIndex(7, 6)};
    for (int i = 0; i < 7; ++i) {
        ASSERT_TRUE(b.play(moves[i])) << "move " << i;
    }
    EXPECT_FALSE(b.isTerminal());
    EXPECT_EQ(b.result(), GameResult::Ongoing);
    EXPECT_EQ(b.toMove(), kWhite);
}

TEST(BoardTest, CandidateMovesAroundStones) {
    Board b;
    ASSERT_TRUE(b.play(cellIndex(7, 7)));
    std::vector<int> c1;
    b.candidateMoves(c1, 1);
    EXPECT_EQ(c1.size(), 8u);
    for (int pos : c1) {
        EXPECT_EQ(b.at(pos), kEmpty);
        EXPECT_LE(std::abs(rowOf(pos) - 7), 1);
        EXPECT_LE(std::abs(colOf(pos) - 7), 1);
    }
    std::vector<int> c2;
    b.candidateMoves(c2, 2);
    EXPECT_EQ(c2.size(), 24u);  // 5x5 minus the center stone
    for (int pos : c2) {
        EXPECT_EQ(b.at(pos), kEmpty);
    }
    // Far corner is not a candidate.
    auto it = std::find(c2.begin(), c2.end(), cellIndex(0, 14));
    EXPECT_EQ(it, c2.end());
}

TEST(BoardTest, FullBoardDraw) {
    // Coloring pattern (r + 2c) mod 4 < 2 yields 113 black and 112 white cells
    // with no run longer than 2 in any direction.
    std::vector<int> blackCells;
    std::vector<int> whiteCells;
    for (int r = 0; r < kBoardSize; ++r) {
        for (int c = 0; c < kBoardSize; ++c) {
            if (((r + 2 * c) % 4) < 2) {
                blackCells.push_back(cellIndex(r, c));
            } else {
                whiteCells.push_back(cellIndex(r, c));
            }
        }
    }
    ASSERT_EQ(blackCells.size(), 113u);
    ASSERT_EQ(whiteCells.size(), 112u);

    Board b;
    for (size_t i = 0; i < whiteCells.size(); ++i) {
        ASSERT_TRUE(b.play(blackCells[i]));
        EXPECT_FALSE(b.isTerminal());
        ASSERT_TRUE(b.play(whiteCells[i]));
        EXPECT_FALSE(b.isTerminal());
    }
    ASSERT_TRUE(b.play(blackCells.back()));
    EXPECT_EQ(b.result(), GameResult::Draw);
    EXPECT_TRUE(b.isTerminal());
    EXPECT_TRUE(b.isFull());
    EXPECT_EQ(b.moveCount(), kCells);
    std::vector<int> legal;
    b.legalMoves(legal);
    EXPECT_TRUE(legal.empty());
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
