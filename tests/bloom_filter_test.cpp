#include "flex_kv/bloom_filter.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace flex_kv {
namespace {

TEST(BloomFilterTest, InvalidArgumentsThrow) {
    EXPECT_THROW(BloomFilter(0, 0.01), std::invalid_argument);
    EXPECT_THROW(BloomFilter(100, 0.0), std::invalid_argument);
    EXPECT_THROW(BloomFilter(100, -0.05), std::invalid_argument);
    EXPECT_THROW(BloomFilter(100, 1.0), std::invalid_argument);
    EXPECT_THROW(BloomFilter(100, 1.5), std::invalid_argument);
}

TEST(BloomFilterTest, OptimalParametersSizing) {
    // 极小规模应满足比特数下限 >= 64、哈希次数 >= 1
    BloomFilter tiny(1, 0.5);
    EXPECT_GE(tiny.BitCount(), 64u);
    EXPECT_GE(tiny.HashCount(), 1u);
    EXPECT_EQ(tiny.ByteSize(), (tiny.BitCount() + 7u) / 8u);

    // 1000 个元素、1% 误判率：理论 m ≈ 9586 bits，k ≈ 7
    BloomFilter standard(1000, 0.01);
    EXPECT_GE(standard.BitCount(), 9500u);
    EXPECT_LE(standard.BitCount(), 9700u);
    EXPECT_EQ(standard.HashCount(), 7u);
    EXPECT_EQ(standard.ByteSize(), (standard.BitCount() + 7u) / 8u);

    // 更低的误判率应分配更多的比特数与哈希次数
    BloomFilter strict(1000, 0.001);
    EXPECT_GT(strict.BitCount(), standard.BitCount());
    EXPECT_GT(strict.HashCount(), standard.HashCount());
    EXPECT_EQ(strict.ByteSize(), (strict.BitCount() + 7u) / 8u);
}

TEST(BloomFilterTest, ZeroFalseNegativeForInsertedKeys) {
    constexpr size_t kNumKeys = 1000;
    BloomFilter bf(kNumKeys, 0.01);

    for (size_t i = 0; i < kNumKeys; ++i) {
        bf.Add("kvblk:inserted_" + std::to_string(i));
    }

    // 布隆过滤器核心不变量：已插入的键必须 100% 命中，绝对零漏报
    for (size_t i = 0; i < kNumKeys; ++i) {
        EXPECT_TRUE(bf.MightContain("kvblk:inserted_" + std::to_string(i)));
    }
}

TEST(BloomFilterTest, FalsePositiveRateWithinBound) {
    constexpr size_t kInsertedKeys = 2000;
    constexpr size_t kProbeKeys = 5000;
    BloomFilter bf(kInsertedKeys, 0.01);

    for (size_t i = 0; i < kInsertedKeys; ++i) {
        bf.Add("present_key_" + std::to_string(i));
    }

    size_t false_positives = 0;
    for (size_t i = 0; i < kProbeKeys; ++i) {
        if (bf.MightContain("absent_key_" + std::to_string(i))) {
            ++false_positives;
        }
    }

    const double observed_fpr =
        static_cast<double>(false_positives) / static_cast<double>(kProbeKeys);
    EXPECT_LT(observed_fpr, 0.03);
}

TEST(BloomFilterTest, ClearResetsAllBits) {
    constexpr size_t kNumKeys = 200;
    BloomFilter bf(kNumKeys, 0.01);

    const size_t expected_bits = bf.BitCount();
    const size_t expected_hashes = bf.HashCount();
    const size_t expected_bytes = bf.ByteSize();

    for (size_t i = 0; i < kNumKeys; ++i) {
        bf.Add("clear_test_key_" + std::to_string(i));
    }
    for (size_t i = 0; i < kNumKeys; ++i) {
        ASSERT_TRUE(bf.MightContain("clear_test_key_" + std::to_string(i)));
    }

    bf.Clear();

    EXPECT_EQ(bf.BitCount(), expected_bits);
    EXPECT_EQ(bf.HashCount(), expected_hashes);
    EXPECT_EQ(bf.ByteSize(), expected_bytes);
    for (size_t i = 0; i < kNumKeys; ++i) {
        EXPECT_FALSE(bf.MightContain("clear_test_key_" + std::to_string(i)));
    }
}

}  // namespace
}  // namespace flex_kv