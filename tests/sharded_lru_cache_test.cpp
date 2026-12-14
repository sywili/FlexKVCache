#include "flex_kv/sharded_lru_cache.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace flex_kv {
namespace {

TEST(ShardedLRUCacheTest, InvalidArgsAndShardCacheLineAlignment) {
    EXPECT_THROW(ShardedLRUCache(64, 16, 0), std::invalid_argument);
    EXPECT_THROW(ShardedLRUCache(0, 16, 4), std::invalid_argument);

    ShardedLRUCache cache(64, 16, 8);
    EXPECT_EQ(cache.NumShards(), 8u);
    EXPECT_EQ(cache.Capacity(), 16u);
    EXPECT_EQ(cache.BlockSize(), 64u);
    EXPECT_EQ(cache.Size(), 0u);
    EXPECT_DOUBLE_EQ(cache.HitRate(), 0.0);

    // 验证每个 Shard 起始地址都是 64 字节对齐，杜绝相邻锁伪共享
    for (size_t i = 0; i < cache.NumShards(); ++i) {
        const void* addr = cache.ShardAddressForTest(i);
        ASSERT_NE(addr, nullptr);
        EXPECT_EQ(reinterpret_cast<uintptr_t>(addr) % kCacheLineSize, 0u);
    }
}

TEST(ShardedLRUCacheTest, BasicPutGetUpdateAndRemove) {
    ShardedLRUCache cache(64, 8, 4);

    EXPECT_FALSE(cache.Get("missing").Valid());
    EXPECT_EQ(cache.MissCount(), 1u);
    EXPECT_EQ(cache.HitCount(), 0u);

    // 写入与读取
    EXPECT_TRUE(cache.Put("k1", "hello_kv"));
    EXPECT_EQ(cache.Size(), 1u);

    {
        auto res = cache.Get("k1");
        ASSERT_TRUE(res.Valid());
        EXPECT_EQ(res.AsStringView(), "hello_kv");
        // 正在被 Pin 读取时，禁止原地覆写或删除
        EXPECT_FALSE(cache.Put("k1", "new_val"));
        EXPECT_FALSE(cache.Remove("k1"));
    }

    // 离开作用域自动 Unpin 后，允许原地更新和删除
    EXPECT_TRUE(cache.Put("k1", "updated_val"));
    {
        auto res = cache.Get("k1");
        ASSERT_TRUE(res.Valid());
        EXPECT_EQ(res.AsStringView(), "updated_val");
    }

    // 超出单块大小必须拒绝
    std::string too_big(65, 'x');
    EXPECT_FALSE(cache.Put("big", too_big));

    EXPECT_TRUE(cache.Remove("k1"));
    EXPECT_EQ(cache.Size(), 0u);
    EXPECT_FALSE(cache.Get("k1").Valid());
}

TEST(ShardedLRUCacheTest, StrictLRUOrderEvictionInSingleShard) {
    // 故意用 1 个分片、容量 3，严格验证“书桌 5 步演示”的 LRU 顺序
    ShardedLRUCache cache(64, 3, 1);

    EXPECT_TRUE(cache.Put("A", "valA"));
    EXPECT_TRUE(cache.Put("B", "valB"));
    EXPECT_TRUE(cache.Put("C", "valC"));  // 链表：[C, B, A]

    // 读一次 A，A 变最热 -> 链表：[A, C, B]
    {
        auto res = cache.Get("A");
        ASSERT_TRUE(res.Valid());
        EXPECT_EQ(res.AsStringView(), "valA");
    }

    // 写入 D -> 必须淘汰最冷的 B -> 链表：[D, A, C]
    EXPECT_TRUE(cache.Put("D", "valD"));
    EXPECT_EQ(cache.Size(), 3u);
    EXPECT_FALSE(cache.Get("B").Valid());
    EXPECT_TRUE(cache.Get("A").Valid());
    EXPECT_TRUE(cache.Get("C").Valid());
    EXPECT_TRUE(cache.Get("D").Valid());
}

TEST(ShardedLRUCacheTest, EvictionSkipsPinnedBlockAndFiresCallback) {
    ShardedLRUCache cache(64, 2, 1);

    std::vector<std::string> evicted_keys;
    cache.SetEvictCallback([&](const std::string& key, const uint8_t* /*data*/, size_t /*sz*/) {
        evicted_keys.push_back(key);
    });

    EXPECT_TRUE(cache.Put("A", "valA"));
    EXPECT_TRUE(cache.Put("B", "valB"));  // 链表：[B, A]（A 最冷）

    // 钉住最冷的 A！
    auto guard_a = cache.Get("A");  // 注意：Get 会把 A 挪热，链表变 [A, B]
    ASSERT_TRUE(guard_a.Valid());
    // 再摸一次 B，让 A 重新退回表尾（最冷），同时 A 仍然被 guard_a 钉住！
    {
        auto tmp_b = cache.Get("B");
        ASSERT_TRUE(tmp_b.Valid());
    }
    // 现在链表：[B(未Pin), A(最冷但被Pin!)]
    // 写入 C：必须跳过被 Pin 的 A，淘汰掉 B，并触发一次回调！
    EXPECT_TRUE(cache.Put("C", "valC"));
    ASSERT_EQ(evicted_keys.size(), 1u);
    EXPECT_EQ(evicted_keys[0], "B");
    EXPECT_FALSE(cache.Get("B").Valid());
    EXPECT_EQ(guard_a.AsStringView(), "valA");

    // 现在如果同时把 C 也钉住，整池 2 块全被 Pin，写入 D 必须安全返回 false！
    auto guard_c = cache.Get("C");
    ASSERT_TRUE(guard_c.Valid());
    EXPECT_FALSE(cache.Put("D", "valD"));
}

TEST(ShardedLRUCacheTest, CrossShardEvictionWithoutDeadlock) {
    // 8 个分片，但总物理块只有 4 块：必然触发跨分片借淘！
    ShardedLRUCache cache(64, 4, 8);

    for (int i = 0; i < 20; ++i) {
        std::string key = "key_" + std::to_string(i);
        std::string val = "val_" + std::to_string(i);
        EXPECT_TRUE(cache.Put(key, val));
    }

    EXPECT_EQ(cache.Size(), 4u);
    // 刚刚最后写入的 key_19 一定还在缓存里
    auto last = cache.Get("key_19");
    ASSERT_TRUE(last.Valid());
    EXPECT_EQ(last.AsStringView(), "val_19");
}

TEST(ShardedLRUCacheTest, HitRateCalculation) {
    ShardedLRUCache cache(64, 8, 4);
    EXPECT_TRUE(cache.Put("k1", "v1"));

    EXPECT_TRUE(cache.Get("k1").Valid());   // hit 1
    EXPECT_TRUE(cache.Get("k1").Valid());   // hit 2
    EXPECT_TRUE(cache.Get("k1").Valid());   // hit 3
    EXPECT_FALSE(cache.Get("k2").Valid());  // miss 1

    EXPECT_EQ(cache.HitCount(), 3u);
    EXPECT_EQ(cache.MissCount(), 1u);
    EXPECT_NEAR(cache.HitRate(), 0.75, 1e-9);
}

TEST(ShardedLRUCacheTest, SixteenThreadsConcurrentStressTest) {
    constexpr size_t kBlockSize = 128;
    constexpr size_t kTotalBlocks = 64;
    constexpr size_t kNumShards = 16;
    constexpr int kNumThreads = 16;
    constexpr int kOpsPerThread = 500;

    ShardedLRUCache cache(kBlockSize, kTotalBlocks, kNumShards);
    std::atomic<bool> data_corrupted{false};

    std::vector<std::thread> threads;
    threads.reserve(kNumThreads);

    for (int t = 0; t < kNumThreads; ++t) {
        threads.emplace_back([&, t]() {
            for (int i = 0; i < kOpsPerThread; ++i) {
                // 构造 128 个热点/温点 key（> 总容量 64，持续触发激烈淘汰 + 跨分片借淘）
                int key_id = (t * 31 + i) % 128;
                std::string key = "k_" + std::to_string(key_id);
                std::string expected_val = "payload_for_" + std::to_string(key_id);

                if (i % 3 == 0) {
                    cache.Put(key, expected_val);
                } else {
                    auto res = cache.Get(key);
                    if (res.Valid()) {
                        // 只要拿到 BlockGuard，读期间数据绝对不能被并发覆写破坏！
                        if (res.AsStringView() != expected_val) {
                            data_corrupted.store(true, std::memory_order_relaxed);
                        }
                    }
                }
            }
        });
    }

    for (auto& th : threads) {
        th.join();
    }

    EXPECT_FALSE(data_corrupted.load());
    EXPECT_LE(cache.Size(), kTotalBlocks);
    EXPECT_GT(cache.HitCount() + cache.MissCount(), 0u);
}

}  // namespace
}  // namespace flex_kv
