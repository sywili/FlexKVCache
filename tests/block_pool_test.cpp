#include "flex_kv/block_pool.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <vector>

namespace flex_kv {
namespace {

TEST(BlockPoolTest, InvalidArgumentsThrow) {
    EXPECT_THROW(BlockPool(0, 10), std::invalid_argument);
    EXPECT_THROW(BlockPool(64, 0), std::invalid_argument);
}

TEST(BlockPoolTest, AlignmentAndBlockSize) {
    // 100 字节应向上对齐到 128 字节（64 字节缓存行对齐）
    BlockPool pool(100, 8);
    EXPECT_EQ(pool.BlockSize(), 100u);
    EXPECT_EQ(pool.AlignedBlockSize(), 128u);
    EXPECT_EQ(pool.Capacity(), 8u);
    EXPECT_EQ(pool.FreeCount(), 8u);
    EXPECT_EQ(pool.UsedCount(), 0u);

    for (BlockId id = 0; id < 8; ++id) {
        uint8_t* ptr = pool.GetBlockPtr(id);
        ASSERT_NE(ptr, nullptr);
        EXPECT_EQ(reinterpret_cast<uintptr_t>(ptr) % kCacheLineSize, 0u);
        if (id > 0) {
            EXPECT_EQ(ptr - pool.GetBlockPtr(id - 1),
                      static_cast<std::ptrdiff_t>(pool.AlignedBlockSize()));
        }
    }
    EXPECT_EQ(pool.GetBlockPtr(8), nullptr);
    EXPECT_EQ(pool.GetBlockPtr(kInvalidBlockId), nullptr);
}

TEST(BlockPoolTest, AllocateExhaustAndReuse) {
    constexpr size_t kCount = 4;
    BlockPool pool(256, kCount);

    std::unordered_set<BlockId> seen;
    for (size_t i = 0; i < kCount; ++i) {
        auto id = pool.Allocate();
        ASSERT_TRUE(id.has_value());
        EXPECT_LT(*id, kCount);
        EXPECT_TRUE(seen.insert(*id).second) << "Duplicate BlockId allocated!";
    }

    EXPECT_EQ(pool.FreeCount(), 0u);
    EXPECT_EQ(pool.UsedCount(), kCount);
    // 池已满，再次申请必须返回 std::nullopt
    EXPECT_FALSE(pool.Allocate().has_value());

    // 归还其中一块后，应该能再次申请到
    BlockId freed_id = *seen.begin();
    EXPECT_TRUE(pool.Deallocate(freed_id));
    EXPECT_EQ(pool.FreeCount(), 1u);
    EXPECT_EQ(pool.UsedCount(), kCount - 1);

    auto reused = pool.Allocate();
    ASSERT_TRUE(reused.has_value());
    EXPECT_EQ(*reused, freed_id);
}

TEST(BlockPoolTest, DoubleFreeAndOutOfRangeRejected) {
    BlockPool pool(64, 2);

    // 还没分配就释放，应返回 false
    EXPECT_FALSE(pool.Deallocate(0));
    EXPECT_FALSE(pool.Deallocate(2));
    EXPECT_FALSE(pool.Deallocate(kInvalidBlockId));

    auto id = pool.Allocate();
    ASSERT_TRUE(id.has_value());
    EXPECT_TRUE(pool.Deallocate(*id));
    // 第二次重复释放同一块，必须拒绝！
    EXPECT_FALSE(pool.Deallocate(*id));
    EXPECT_EQ(pool.FreeCount(), 2u);
}

TEST(BlockPoolTest, DataIsolationAcrossBlocks) {
    constexpr size_t kBlockSize = 100;  // 故意测非 64 倍数
    constexpr size_t kCount = 16;
    BlockPool pool(kBlockSize, kCount);

    std::vector<BlockId> ids;
    for (size_t i = 0; i < kCount; ++i) {
        auto id = pool.Allocate();
        ASSERT_TRUE(id.has_value());
        ids.push_back(*id);
        std::memset(pool.GetBlockPtr(*id), static_cast<int>(i + 1), kBlockSize);
    }

    // 逐块校验，确保写入相邻块没有互相踩踏
    for (size_t i = 0; i < kCount; ++i) {
        const uint8_t* ptr = pool.GetBlockPtr(ids[i]);
        for (size_t b = 0; b < kBlockSize; ++b) {
            ASSERT_EQ(ptr[b], static_cast<uint8_t>(i + 1));
        }
    }
}

TEST(BlockPoolTest, ConcurrentStressTest) {
    constexpr size_t kBlockSize = 128;
    constexpr size_t kBlockCount = 64;
    constexpr int kNumThreads = 8;
    constexpr int kItersPerThread = 2000;

    BlockPool pool(kBlockSize, kBlockCount);
    std::atomic<bool> corruption_detected{false};

    std::vector<std::thread> threads;
    threads.reserve(kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
        threads.emplace_back([&, t]() {
            const uint8_t pattern = static_cast<uint8_t>(t + 1);
            for (int iter = 0; iter < kItersPerThread; ++iter) {
                auto id = pool.Allocate();
                if (!id.has_value()) {
                    std::this_thread::yield();
                    continue;
                }
                uint8_t* ptr = pool.GetBlockPtr(*id);
                std::memset(ptr, pattern, kBlockSize);
                // 校验写入的数据没有被其他线程同时拿到同一块并覆盖
                for (size_t i = 0; i < kBlockSize; ++i) {
                    if (ptr[i] != pattern) {
                        corruption_detected.store(true, std::memory_order_relaxed);
                        break;
                    }
                }
                EXPECT_TRUE(pool.Deallocate(*id));
            }
        });
    }

    for (auto& th : threads) {
        th.join();
    }

    EXPECT_FALSE(corruption_detected.load());
    EXPECT_EQ(pool.FreeCount(), kBlockCount);
    EXPECT_EQ(pool.UsedCount(), 0u);
}

}  // namespace
}  // namespace flex_kv
