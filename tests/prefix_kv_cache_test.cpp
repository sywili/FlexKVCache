#include "flex_kv/prefix_kv_cache.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <thread>
#include <vector>

namespace flex_kv {
namespace {

// 辅助工具：构造一块填满固定字节的模拟 KV 张量数据
std::vector<uint8_t> MakeDummyKvBlock(size_t bytes, uint8_t fill) {
    return std::vector<uint8_t>(bytes, fill);
}

TEST(PrefixKVCacheTest, InvalidArgsAndLlmBlockSizeFormula) {
    EXPECT_THROW(PrefixKVCache(0, 64, 10), std::invalid_argument);
    EXPECT_THROW(PrefixKVCache(4, 0, 10), std::invalid_argument);

    // 验证真实 Llama-3-8B 规格的单块 KV Cache 大小计算：
    // 32 层 * 8 KV头(GQA) * 128 维度 * 16 tokens/块 * 2(K和V) * 2字节(FP16) = 2 MB
    constexpr size_t llama3_8b_block =
        PrefixKVCache::EstimateKvBlockBytes(/*num_layers=*/32,
                                            /*num_kv_heads=*/8,
                                            /*head_dim=*/128,
                                            /*tokens_per_block=*/16,
                                            /*dtype_bytes=*/2);
    EXPECT_EQ(llama3_8b_block, 2u * 1024u * 1024u);
}

TEST(PrefixKVCacheTest, ChainedHashDependsOnPrefixContext) {
    // 每 4 个 Token 切成 1 块
    PrefixKVCache kv(4, 64, 16, 4);

    // Prompt A: [医生提示 1,2,3,4] + [问题 10,11,12,13] + [零头 99,100]（零头不足 4 个不入块）
    std::vector<TokenId> prompt_a = {1, 2, 3, 4, 10, 11, 12, 13, 99, 100};
    // Prompt B: [厨师提示 5,6,7,8] + [完全相同的问题 10,11,12,13]
    std::vector<TokenId> prompt_b = {5, 6, 7, 8, 10, 11, 12, 13};
    // Prompt A2: 与 A 共享前 4 个 Token（块 0），块 1 分叉成不同问题
    std::vector<TokenId> prompt_a2 = {1, 2, 3, 4, 20, 21, 22, 23};

    auto hashes_a = kv.ComputeChunkHashes(prompt_a);
    auto hashes_b = kv.ComputeChunkHashes(prompt_b);
    auto hashes_a2 = kv.ComputeChunkHashes(prompt_a2);

    // 10 个 Token 每块 4 个 -> 2 个完整块（末尾 2 个零头忽略）
    ASSERT_EQ(hashes_a.size(), 2u);
    ASSERT_EQ(hashes_b.size(), 2u);
    ASSERT_EQ(hashes_a2.size(), 2u);

    // 核心验证 1：虽然 A 和 B 的第 1 块都是 [10,11,12,13]，但因为第 0 块前缀不同，
    // 链式哈希 hashes_a[1] 和 hashes_b[1] 必须不同，绝对不能误命中！
    EXPECT_NE(hashes_a[0], hashes_b[0]);
    EXPECT_NE(hashes_a[1], hashes_b[1]);

    // 核心验证 2：A 和 A2 第 0 块完全相同 -> hashes_a[0] == hashes_a2[0]，第 1 块分叉 -> 不同
    EXPECT_EQ(hashes_a[0], hashes_a2[0]);
    EXPECT_NE(hashes_a[1], hashes_a2[1]);
}

TEST(PrefixKVCacheTest, InsertAndMultiTurnPrefixReuse) {
    PrefixKVCache kv(/*tokens_per_block=*/4, /*kv_block_bytes=*/64, /*total_blocks=*/16, 4);

    // 第 1 轮对话：[System Prompt: 1..4] + [User Q1: 5..8] + [Assistant A1: 9..12]
    std::vector<TokenId> turn1 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    std::vector<std::vector<uint8_t>> turn1_kvs = {
        MakeDummyKvBlock(64, 0x11),
        MakeDummyKvBlock(64, 0x22),
        MakeDummyKvBlock(64, 0x33),
    };

    // 第 1 轮之前全未命中
    auto before = kv.MatchPrefix(turn1);
    EXPECT_EQ(before.matched_blocks, 0u);
    EXPECT_EQ(before.matched_tokens, 0u);

    // 插入第 1 轮的 3 个 KV 块
    EXPECT_EQ(kv.InsertPrefix(turn1, turn1_kvs), 3u);
    EXPECT_EQ(kv.CachedBlocks(), 3u);

    // 第 2 轮追问：沿用整个第 1 轮历史，后面新增 [User Q2: 13..16]
    std::vector<TokenId> turn2 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    auto match2 = kv.MatchPrefix(turn2);

    // 前 3 块（12 个 Token）必须全部命中！只有最后 4 个新 Token 需要重新计算！
    ASSERT_EQ(match2.matched_blocks, 3u);
    EXPECT_EQ(match2.matched_tokens, 12u);
    ASSERT_EQ(match2.blocks.size(), 3u);
    EXPECT_EQ(match2.blocks[0].Data()[0], 0x11);
    EXPECT_EQ(match2.blocks[1].Data()[0], 0x22);
    EXPECT_EQ(match2.blocks[2].Data()[0], 0x33);

    // 复用率统计验证：总查询 12 + 16 = 28 tokens，复用 0 + 12 = 12 tokens
    EXPECT_EQ(kv.TotalTokensQueried(), 28u);
    EXPECT_EQ(kv.TotalTokensReused(), 12u);
    EXPECT_NEAR(kv.TokenReuseRate(), 12.0 / 28.0, 1e-9);
}

TEST(PrefixKVCacheTest, ContiguousBreakWhenMiddleBlockEvicted) {
    PrefixKVCache kv(4, 64, 16, 4);

    // 写入 3 块：[块0, 块1, 块2]
    std::vector<TokenId> seq = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    std::vector<std::vector<uint8_t>> kvs = {
        MakeDummyKvBlock(64, 0xA1),
        MakeDummyKvBlock(64, 0xA2),
        MakeDummyKvBlock(64, 0xA3),
    };
    EXPECT_EQ(kv.InsertPrefix(seq, kvs), 3u);

    // 人为从底层缓存删掉中间的【块 1】（模拟块 1 被淘汰）
    auto hashes = kv.ComputeChunkHashes(seq);
    ASSERT_EQ(hashes.size(), 3u);
    EXPECT_TRUE(kv.UnderlyingCache().Remove("kvblk:" + std::to_string(hashes[1])));

    // 虽然【块 0】和【块 2】都还在缓存里，但因为【块 1】缺了，
    // 因果注意力不允许跳过块 1 直接用块 2，必须只命中块 0（1 块 / 4 Token）！
    auto match = kv.MatchPrefix(seq);
    EXPECT_EQ(match.matched_blocks, 1u);
    EXPECT_EQ(match.matched_tokens, 4u);
    ASSERT_EQ(match.blocks.size(), 1u);
    EXPECT_EQ(match.blocks[0].Data()[0], 0xA1);
}

TEST(PrefixKVCacheTest, RagSharedHotDocumentZeroCopySharing) {
    // 模拟 RAG 场景：8 个并发用户查询同一份热点知识库文档（前 8 个 Token 相同），各自问不同问题（后 4 个不同）
    PrefixKVCache kv(4, 64, 32, 8);

    std::vector<TokenId> hot_doc_prefix = {100, 101, 102, 103, 104, 105, 106, 107};
    std::vector<std::vector<uint8_t>> doc_kvs = {
        MakeDummyKvBlock(64, 0x5A),
        MakeDummyKvBlock(64, 0x5B),
    };
    EXPECT_EQ(kv.InsertPrefix(hot_doc_prefix, doc_kvs), 2u);

    // 两个用户同时命中同一份热点文档前缀，验证底层零拷贝共享同一批 BlockId！
    std::vector<TokenId> user1 = {100, 101, 102, 103, 104, 105, 106, 107, 1, 2, 3, 4};
    std::vector<TokenId> user2 = {100, 101, 102, 103, 104, 105, 106, 107, 9, 8, 7, 6};

    auto res1 = kv.MatchPrefix(user1);
    auto res2 = kv.MatchPrefix(user2);

    ASSERT_EQ(res1.matched_blocks, 2u);
    ASSERT_EQ(res2.matched_blocks, 2u);
    // 两个用户的门禁卡指向的必须是底层完全相同的物理块地址（零拷贝共享！）
    EXPECT_EQ(res1.blocks[0].guard.Id(), res2.blocks[0].guard.Id());
    EXPECT_EQ(res1.blocks[1].guard.Id(), res2.blocks[1].guard.Id());
    EXPECT_EQ(res1.blocks[0].Data(), res2.blocks[0].Data());
}

TEST(PrefixKVCacheTest, ConcurrentRagQueriesStressTest) {
    PrefixKVCache kv(4, 64, 64, 16);

    // 预热一份共享系统提示词 + 热门文档（前 2 块 = 8 tokens）
    std::vector<TokenId> shared_prefix = {10, 20, 30, 40, 50, 60, 70, 80};
    kv.InsertPrefix(shared_prefix, {MakeDummyKvBlock(64, 0x77), MakeDummyKvBlock(64, 0x88)});

    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t]() {
            for (int i = 0; i < 200; ++i) {
                std::vector<TokenId> req = {10, 20, 30, 40, 50, 60, 70, 80, t * 1000 + i, 1, 2, 3};
                auto m = kv.MatchPrefix(req);
                ASSERT_EQ(m.matched_blocks, 2u);
                EXPECT_EQ(m.blocks[0].Data()[0], 0x77);
                EXPECT_EQ(m.blocks[1].Data()[0], 0x88);
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }

    // 每条请求 12 tokens，复用前 8 tokens -> 复用率精确等于 8/12 = 66.7%
    EXPECT_NEAR(kv.TokenReuseRate(), 8.0 / 12.0, 1e-9);
}

}  // namespace
}  // namespace flex_kv
