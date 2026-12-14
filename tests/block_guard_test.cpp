#include "flex_kv/block_guard.h"

#include <gtest/gtest.h>

#include <cstring>
#include <thread>
#include <utility>
#include <vector>

namespace flex_kv {
namespace {

TEST(BlockGuardTest, PinUnpinAndUnderflowProtection) {
    BlockPool pool(128, 4);

    EXPECT_EQ(pool.PinCount(0), 0u);
    // 计数为 0 时直接 Unpin，必须拒绝且不能下溢成 UINT32_MAX
    EXPECT_FALSE(pool.Unpin(0));
    EXPECT_EQ(pool.PinCount(0), 0u);

    // 越界 ID 必须安全拒绝
    EXPECT_FALSE(pool.Pin(4));
    EXPECT_FALSE(pool.Unpin(4));
    EXPECT_EQ(pool.PinCount(4), 0u);

    EXPECT_TRUE(pool.Pin(1));
    EXPECT_TRUE(pool.Pin(1));
    EXPECT_EQ(pool.PinCount(1), 2u);

    EXPECT_TRUE(pool.Unpin(1));
    EXPECT_EQ(pool.PinCount(1), 1u);
    EXPECT_TRUE(pool.Unpin(1));
    EXPECT_EQ(pool.PinCount(1), 0u);
    EXPECT_FALSE(pool.Unpin(1));
}

TEST(BlockGuardTest, DeallocateBlockedWhilePinned) {
    BlockPool pool(128, 2);
    auto id = pool.Allocate();
    ASSERT_TRUE(id.has_value());

    {
        BlockGuard guard(&pool, *id);
        ASSERT_TRUE(guard.Valid());
        EXPECT_TRUE(static_cast<bool>(guard));
        EXPECT_EQ(guard.Id(), *id);
        EXPECT_EQ(guard.Size(), 128u);
        EXPECT_EQ(guard.Data(), pool.GetBlockPtr(*id));
        EXPECT_EQ(pool.PinCount(*id), 1u);

        // 正在被 guard Pin 住，Deallocate 必须被安检拦下！
        EXPECT_FALSE(pool.Deallocate(*id));
        EXPECT_EQ(pool.UsedCount(), 1u);
    }

    // 离开大括号 guard 自动析构 Unpin，此时计数归零，允许安全释放
    EXPECT_EQ(pool.PinCount(*id), 0u);
    EXPECT_TRUE(pool.Deallocate(*id));
    EXPECT_EQ(pool.UsedCount(), 0u);
}

TEST(BlockGuardTest, ResetIsIdempotentAndInvalidConstructSafe) {
    BlockPool pool(64, 2);
    BlockGuard empty;
    EXPECT_FALSE(empty.Valid());
    EXPECT_EQ(empty.Data(), nullptr);
    EXPECT_EQ(empty.Size(), 0u);
    empty.Reset();  // 对空卡反复 Reset 应完全安全

    BlockGuard bad_null(nullptr, 0);
    EXPECT_FALSE(bad_null.Valid());

    BlockGuard bad_id(&pool, 99);
    EXPECT_FALSE(bad_id.Valid());

    auto id = pool.Allocate();
    ASSERT_TRUE(id.has_value());
    BlockGuard g(&pool, *id);
    EXPECT_EQ(pool.PinCount(*id), 1u);

    g.Reset();
    EXPECT_FALSE(g.Valid());
    EXPECT_EQ(pool.PinCount(*id), 0u);
    g.Reset();  // 第二次 Reset 不应再次 Unpin
    EXPECT_EQ(pool.PinCount(*id), 0u);

    EXPECT_TRUE(pool.Deallocate(*id));
}

TEST(BlockGuardTest, CopySemanticsAndSelfAssignment) {
    BlockPool pool(64, 4);
    auto id1 = pool.Allocate();
    auto id2 = pool.Allocate();
    ASSERT_TRUE(id1.has_value() && id2.has_value());

    {
        BlockGuard g1(&pool, *id1);
        EXPECT_EQ(pool.PinCount(*id1), 1u);

        // 拷贝构造：共享同一块，pin_count -> 2
        BlockGuard g2(g1);
        EXPECT_TRUE(g2.Valid());
        EXPECT_EQ(g2.Id(), *id1);
        EXPECT_EQ(pool.PinCount(*id1), 2u);

        // 拷贝赋值：先退掉旧块 id2，再绑定新块 id1
        BlockGuard g3(&pool, *id2);
        EXPECT_EQ(pool.PinCount(*id2), 1u);
        g3 = g1;
        EXPECT_EQ(pool.PinCount(*id2), 0u);
        EXPECT_EQ(pool.PinCount(*id1), 3u);

        // 自赋值保护：计数必须保持 3，不能误 Unpin
        BlockGuard& self_ref = g3;
        g3 = self_ref;
        EXPECT_TRUE(g3.Valid());
        EXPECT_EQ(pool.PinCount(*id1), 3u);
    }

    EXPECT_EQ(pool.PinCount(*id1), 0u);
    EXPECT_EQ(pool.PinCount(*id2), 0u);
    EXPECT_TRUE(pool.Deallocate(*id1));
    EXPECT_TRUE(pool.Deallocate(*id2));
}

TEST(BlockGuardTest, MoveSemanticsAndVectorStorage) {
    BlockPool pool(64, 4);
    auto id1 = pool.Allocate();
    auto id2 = pool.Allocate();
    ASSERT_TRUE(id1.has_value() && id2.has_value());

    {
        BlockGuard g1(&pool, *id1);
        EXPECT_EQ(pool.PinCount(*id1), 1u);

        // 移动构造：所有权转移，pin_count 仍为 1，g1 被置空
        BlockGuard g2(std::move(g1));
        EXPECT_FALSE(g1.Valid());
        EXPECT_TRUE(g2.Valid());
        EXPECT_EQ(g2.Id(), *id1);
        EXPECT_EQ(pool.PinCount(*id1), 1u);

        // 移动赋值：先退掉 id2，再接管 id1
        BlockGuard g3(&pool, *id2);
        EXPECT_EQ(pool.PinCount(*id2), 1u);
        g3 = std::move(g2);
        EXPECT_FALSE(g2.Valid());
        EXPECT_TRUE(g3.Valid());
        EXPECT_EQ(g3.Id(), *id1);
        EXPECT_EQ(pool.PinCount(*id2), 0u);
        EXPECT_EQ(pool.PinCount(*id1), 1u);

        // 放入 std::vector 并触发扩容移动
        std::vector<BlockGuard> guards;
        guards.push_back(std::move(g3));
        EXPECT_FALSE(g3.Valid());
        EXPECT_EQ(pool.PinCount(*id1), 1u);
    }

    EXPECT_EQ(pool.PinCount(*id1), 0u);
    EXPECT_EQ(pool.PinCount(*id2), 0u);
    EXPECT_TRUE(pool.Deallocate(*id1));
    EXPECT_TRUE(pool.Deallocate(*id2));
}

TEST(BlockGuardTest, ConcurrentPinUnpinAndEvictionProtection) {
    BlockPool pool(128, 4);
    auto id = pool.Allocate();
    ASSERT_TRUE(id.has_value());

    // 先写入一段固定内容
    std::memset(pool.GetBlockPtr(*id), 0xAB, 128);

    // 主线程持有一张基准守卫，确保并发期间这块始终处于被 Pin 状态
    BlockGuard base_guard(&pool, *id);

    constexpr int kReaderThreads = 6;
    constexpr int kIters = 1000;
    std::vector<std::thread> threads;

    // 6 个读者线程疯狂拷贝/销毁 BlockGuard 并校验数据
    for (int t = 0; t < kReaderThreads; ++t) {
        threads.emplace_back([&]() {
            for (int i = 0; i < kIters; ++i) {
                BlockGuard local_copy = base_guard;
                ASSERT_TRUE(local_copy.Valid());
                EXPECT_EQ(local_copy.Data()[0], 0xAB);
                EXPECT_EQ(local_copy.Data()[127], 0xAB);
            }
        });
    }

    // 2 个“坏蛋淘汰线程”疯狂尝试偷删这块内存，必须 100% 失败
    for (int t = 0; t < 2; ++t) {
        threads.emplace_back([&]() {
            for (int i = 0; i < kIters; ++i) {
                EXPECT_FALSE(pool.Deallocate(*id));
            }
        });
    }

    for (auto& th : threads) {
        th.join();
    }

    EXPECT_EQ(pool.PinCount(*id), 1u);
    base_guard.Reset();
    EXPECT_EQ(pool.PinCount(*id), 0u);
    EXPECT_TRUE(pool.Deallocate(*id));
}

}  // namespace
}  // namespace flex_kv
