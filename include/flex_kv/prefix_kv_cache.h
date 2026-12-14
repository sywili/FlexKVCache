#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "flex_kv/sharded_lru_cache.h"

namespace flex_kv {

// 大模型分词后的单个词元编号（例如 GPT / Qwen / Llama 的 Token ID）
using TokenId = int32_t;

// 链式哈希的初始种子（第 0 块没有前驱块，使用该固定种子起步，采用 FNV-1a 64位标准偏置）
inline constexpr uint64_t kPrefixHashSeed = 14695981039346656037ULL;

// =============================================================================
// 前缀匹配结果结构体：返回本次请求连续命中的物理块门禁卡列表
// =============================================================================
struct PrefixMatchResult {
    size_t matched_blocks = 0;         // 从第 0 块开始连续命中的完整块数量
    size_t matched_tokens = 0;         // 连续命中的 Token 总数（= matched_blocks * tokens_per_block）
    std::vector<CacheResult> blocks;   // 按块顺序存放的门禁卡（每块都已 Pin+1，析构自动 Unpin）
};

// =============================================================================
// 第 4 关核心类：支持大模型前缀复用的 KV 缓存层 (PrefixKVCache)
// 职责（对标 vLLM Automatic Prefix Caching）：
//   1. 将 Token 序列按固定长度 tokens_per_block 切成完整块（末尾不足一块的零头暂不缓存）；
//   2. 为每块计算【上下文依赖的链式哈希】：H_i = Hash(H_{i-1}, Chunk_i)，防止“前缀不同但后缀碰巧相同”误命中；
//   3. 底层直接复用第 3 关的 ShardedLRUCache 存储与淘汰，命中时零拷贝共享同一批物理块；
//   4. 统计全局 Token 复用率（TokenReuseRate），衡量 RAG / 多轮对话场景跳过 Prefill 计算的比例。
// =============================================================================
class PrefixKVCache {
public:
    // 【作用】构造前缀 KV 缓存层：初始化每个块包含的 Token 数与底层 64 分片 LRU 缓存。
    // 【入参】tokens_per_block: 每块包含多少个 Token(如 16，必须>0)；
    //         kv_block_bytes: 单个 KV 物理块最大字节数(>0)；
    //         total_blocks: 底层物理块总数(>0)；num_shards: 分片数(默认64，必须>0)。
    // 【返回】无（非法参数抛出 std::invalid_argument）。
    PrefixKVCache(size_t tokens_per_block,
                  size_t kv_block_bytes,
                  size_t total_blocks,
                  size_t num_shards = 64);

    // 内部持有不可拷贝的 ShardedLRUCache，禁止拷贝和移动
    PrefixKVCache(const PrefixKVCache&) = delete;
    PrefixKVCache& operator=(const PrefixKVCache&) = delete;
    PrefixKVCache(PrefixKVCache&&) = delete;
    PrefixKVCache& operator=(PrefixKVCache&&) = delete;

    // 【作用】按真实大模型结构估算单个 KV Block 占用的字节数（面试/建模展示神器）。
    // 【入参】num_layers: 模型层数；num_kv_heads: KV 注意力头数(GQA)；head_dim: 单头维度；
    //         tokens_per_block: 每块 Token 数；dtype_bytes: 精度字节数(FP16=2, FP32=4, INT8=1)。
    // 【返回】单块字节数 = 2(K和V) * num_layers * num_kv_heads * head_dim * tokens_per_block * dtype_bytes。
    static constexpr size_t EstimateKvBlockBytes(size_t num_layers,
                                                 size_t num_kv_heads,
                                                 size_t head_dim,
                                                 size_t tokens_per_block,
                                                 size_t dtype_bytes = 2) noexcept {
        return 2u * num_layers * num_kv_heads * head_dim * tokens_per_block * dtype_bytes;
    }

    // 【作用】计算单个 Token 块的 64 位链式哈希值：把前一块哈希 prev_hash 与当前块所有 Token 混合。
    // 【入参】prev_hash: 上一块的哈希值（第 0 块传 kPrefixHashSeed）；tokens: 当前块起始指针；count: Token 数量。
    // 【返回】融合了历史前缀上下文的 64 位哈希值。
    static uint64_t ComputeBlockHash(uint64_t prev_hash,
                                     const TokenId* tokens,
                                     size_t count) noexcept;

    // 【作用】将一整条 Token 序列切分为若干完整块，依次算出上下文依赖的链式哈希数组 [H_0, H_1, ...]。
    // 【入参】tokens: 完整的输入 Token ID 序列（末尾不足 tokens_per_block 的零头不纳入）。
    // 【返回】长度等于 tokens.size() / tokens_per_block_ 的哈希值数组。
    std::vector<uint64_t> ComputeChunkHashes(const std::vector<TokenId>& tokens) const;

    // 【作用】为新请求匹配最长公共前缀：从第 0 块开始顺序查询底层缓存，遇到第 1 个未命中立刻停止(break)。
    // 【入参】tokens: 请求的完整 Token ID 序列。
    // 【返回】PrefixMatchResult，包含连续命中的块数、Token 数，以及自动 Pin 住的门禁卡列表。
    PrefixMatchResult MatchPrefix(const std::vector<TokenId>& tokens);

    // 【作用】将一条 Token 序列对应的多个完整 KV 块批量写入底层缓存（每个块用链式哈希作为 Key）。
    // 【入参】tokens: 完整 Token 序列；kv_blocks: 每个完整块对应的字节数据（数量不得超过完整块数）。
    // 【返回】成功写入底层缓存的块数量。
    size_t InsertPrefix(const std::vector<TokenId>& tokens,
                        const std::vector<std::vector<uint8_t>>& kv_blocks);

    // 【作用】查询每块切分的 Token 长度。
    // 【入参】无。
    // 【返回】tokens_per_block_。
    size_t TokensPerBlock() const noexcept { return tokens_per_block_; }

    // 【作用】查询底层分片缓存中当前存储的 KV 块总数。
    // 【入参】无。
    // 【返回】cache_.Size()。
    size_t CachedBlocks() const { return cache_.Size(); }

    // 【作用】读取累计通过 MatchPrefix 查询过的 Token 总数（无锁原子读）。
    // 【入参】无。
    // 【返回】累计查询 Token 数。
    uint64_t TotalTokensQueried() const noexcept {
        return total_tokens_queried_.load(std::memory_order_relaxed);
    }

    // 【作用】读取累计命中复用（跳过重复 Prefill 计算）的 Token 总数（无锁原子读）。
    // 【入参】无。
    // 【返回】累计复用 Token 数。
    uint64_t TotalTokensReused() const noexcept {
        return total_tokens_reused_.load(std::memory_order_relaxed);
    }

    // 【作用】计算全局 Token 复用率（TotalTokensReused / TotalTokensQueried）。
    // 【入参】无。
    // 【返回】0.0 ~ 1.0 之间的复用率；若查询总数为 0 返回 0.0。
    double TokenReuseRate() const noexcept;

    // 【作用】获取底层 ShardedLRUCache 的引用（供测试检查底层命中率或第 5 关挂载磁盘淘汰回调）。
    // 【入参】无。
    // 【返回】底层缓存引用。
    ShardedLRUCache& UnderlyingCache() noexcept { return cache_; }
    const ShardedLRUCache& UnderlyingCache() const noexcept { return cache_; }

private:
    // 【作用】把 64 位块哈希值转成底层 ShardedLRUCache 使用的字符串键名（如 "kvblk:<hash>"）。
    // 【入参】block_hash: 64 位链式哈希值。
    // 【返回】格式化后的唯一字符串 Key。
    static std::string MakeBlockKey(uint64_t block_hash);

    size_t tokens_per_block_ = 0;                 // 每个物理块对应的 Token 数量（例如 16）
    ShardedLRUCache cache_;                       // 第 3 关亲手写的 64 分片高并发 LRU 缓存底座
    std::atomic<uint64_t> total_tokens_queried_{0};  // 无锁统计：累计查询的 Token 总数
    std::atomic<uint64_t> total_tokens_reused_{0};   // 无锁统计：累计通过前缀命中复用的 Token 总数
};

}  // namespace flex_kv
