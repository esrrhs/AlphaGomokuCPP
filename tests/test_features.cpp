#include <gtest/gtest.h>

#include <vector>

#include "gomoku/features.h"

using namespace gomoku;

TEST(FeaturesTest, SymmetriesAreBijections) {
    for (int sym = 0; sym < kNumSymmetries; ++sym) {
        std::vector<int> seen(kCells, 0);
        for (int pos = 0; pos < kCells; ++pos) {
            const int dst = transformPos(pos, sym);
            ASSERT_GE(dst, 0);
            ASSERT_LT(dst, kCells);
            ASSERT_EQ(seen[dst], 0) << "sym " << sym << " maps two cells to " << dst;
            seen[dst] = 1;
        }
    }
    for (int pos = 0; pos < kCells; ++pos) {
        EXPECT_EQ(transformPos(pos, 0), pos);
        // Four 90-degree rotations return to the identity.
        int p = pos;
        for (int i = 0; i < 4; ++i) p = transformPos(p, 1);
        EXPECT_EQ(p, pos);
        // Mirroring twice is the identity.
        EXPECT_EQ(transformPos(transformPos(pos, 4), 4), pos);
        for (int sym = 0; sym < kNumSymmetries; ++sym) {
            EXPECT_EQ(inverseTransformPos(transformPos(pos, sym), sym), pos);
            EXPECT_EQ(transformPos(inverseTransformPos(pos, sym), sym), pos);
        }
    }
}

TEST(FeaturesTest, EncodeBoardPerspectives) {
    // Black center, white neighbor -> black to move.
    Board b;
    ASSERT_TRUE(b.play(cellIndex(7, 7)));
    ASSERT_TRUE(b.play(cellIndex(7, 8)));

    std::array<float, kInputPlanes * kCells> out{};
    encodeBoard(b, 0, out.data());
    for (int pos = 0; pos < kCells; ++pos) {
        if (pos == cellIndex(7, 7)) {
            EXPECT_FLOAT_EQ(out[0 * kCells + pos], 1.0f);
            EXPECT_FLOAT_EQ(out[1 * kCells + pos], 0.0f);
        } else if (pos == cellIndex(7, 8)) {
            EXPECT_FLOAT_EQ(out[0 * kCells + pos], 0.0f);
            EXPECT_FLOAT_EQ(out[1 * kCells + pos], 1.0f);
        } else {
            EXPECT_FLOAT_EQ(out[0 * kCells + pos], 0.0f);
            EXPECT_FLOAT_EQ(out[1 * kCells + pos], 0.0f);
        }
        const float expectLast = (pos == cellIndex(7, 8)) ? 1.0f : 0.0f;
        EXPECT_FLOAT_EQ(out[2 * kCells + pos], expectLast);
    }

    // Only a black stone -> white to move: planes swap.
    Board b2;
    ASSERT_TRUE(b2.play(cellIndex(3, 4)));
    encodeBoard(b2, 0, out.data());
    for (int pos = 0; pos < kCells; ++pos) {
        const float expectOpp = (pos == cellIndex(3, 4)) ? 1.0f : 0.0f;
        EXPECT_FLOAT_EQ(out[0 * kCells + pos], 0.0f);
        EXPECT_FLOAT_EQ(out[1 * kCells + pos], expectOpp);
        EXPECT_FLOAT_EQ(out[2 * kCells + pos], expectOpp);
    }
}

TEST(FeaturesTest, LastMovePlaneEmptyOnFreshBoard) {
    Board b;
    std::array<float, kInputPlanes * kCells> out{};
    encodeBoard(b, 0, out.data());
    for (float v : out) EXPECT_FLOAT_EQ(v, 0.0f);
}

TEST(FeaturesTest, EncodeBoardWithSymmetryMatchesTransform) {
    Board b;
    ASSERT_TRUE(b.play(cellIndex(7, 7)));
    ASSERT_TRUE(b.play(cellIndex(7, 8)));
    ASSERT_TRUE(b.play(cellIndex(8, 8)));

    std::array<float, kInputPlanes * kCells> ident{};
    encodeBoard(b, 0, ident.data());
    for (int sym = 0; sym < kNumSymmetries; ++sym) {
        std::array<float, kInputPlanes * kCells> transformed{};
        encodeBoard(b, sym, transformed.data());
        for (int plane = 0; plane < kInputPlanes; ++plane) {
            for (int pos = 0; pos < kCells; ++pos) {
                EXPECT_FLOAT_EQ(transformed[plane * kCells + transformPos(pos, sym)],
                                ident[plane * kCells + pos])
                    << "sym " << sym << " plane " << plane << " pos " << pos;
            }
        }
    }
}

TEST(FeaturesTest, TransformPolicyMatchesPositions) {
    PolicyArray src{};
    for (int pos = 0; pos < kCells; ++pos) src[pos] = static_cast<float>(pos + 1);
    for (int sym = 0; sym < kNumSymmetries; ++sym) {
        PolicyArray dst{};
        dst.fill(-1.0f);
        transformPolicy(src.data(), dst.data(), sym);
        double sum = 0.0;
        for (int pos = 0; pos < kCells; ++pos) {
            EXPECT_FLOAT_EQ(dst[transformPos(pos, sym)], src[pos]);
            sum += dst[pos];
        }
        EXPECT_DOUBLE_EQ(sum, 225.0 * 226.0 / 2.0);
    }
}

TEST(FeaturesTest, SampleEncodingMatchesBoardEncoding) {
    Board b;
    ASSERT_TRUE(b.play(cellIndex(7, 7)));
    ASSERT_TRUE(b.play(cellIndex(7, 8)));
    ASSERT_TRUE(b.play(cellIndex(8, 8)));
    ASSERT_TRUE(b.play(cellIndex(6, 6)));

    PolicyArray policy{};
    policy.fill(0.0f);
    policy[cellIndex(9, 9)] = 1.0f;
    const Sample s = makeSample(b, policy, -1.0f);

    EXPECT_EQ(s.stones[cellIndex(8, 8)], 1);   // black to move (own)
    EXPECT_EQ(s.stones[cellIndex(7, 7)], 1);   // own
    EXPECT_EQ(s.stones[cellIndex(7, 8)], 2);   // white (opponent)
    EXPECT_EQ(s.stones[cellIndex(6, 6)], 2);   // white (opponent)
    EXPECT_EQ(s.lastMove, cellIndex(6, 6));
    EXPECT_FLOAT_EQ(s.value, -1.0f);

    std::array<float, kInputPlanes * kCells> fromBoard{};
    std::array<float, kInputPlanes * kCells> fromSample{};
    for (int sym = 0; sym < kNumSymmetries; ++sym) {
        encodeBoard(b, sym, fromBoard.data());
        encodeSample(s, sym, fromSample.data());
        for (int i = 0; i < kInputPlanes * kCells; ++i) {
            EXPECT_FLOAT_EQ(fromBoard[i], fromSample[i]) << "sym " << sym << " idx " << i;
        }
    }
}
