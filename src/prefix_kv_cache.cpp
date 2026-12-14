#include "flex_kv/prefix_kv_cache.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace flex_kv {

namespace {

// FNV-1a 64 位哈希专用大质数（业界经典非加密高速哈希常量）
inline constexpr uint64_t kFnvPrime64 = 1099511628211ULL;

// 【作用】将一个 64 位整数按字节混入当前哈希状态 h（FNV-1a 算法核心步骤）。
// 【入参】h: 当前哈希值；value: 待混入的 64 位无符号整数。
// 【返回】混合后的新哈希值。
inline uint64_t MixUint64(uint64_t h, uint64_t value) noexcept {
    for (int i = 0; i < 8; ++i) {
        const uint8_t byte = static_cast<uint8_t>((value >> (i * 8)) & 0xFFu);
        h ^= byte;
        h *= kFnvPrime64;
    }
    return h;
}

}  // namespace

// 【作用】构造前缀 KV 缓存层：校验 tokens_per_block > 0 并初始化底层 ShardedLRUCache。
// 【入参】tokens_per_block: 每块 Token 数；kv_block_bytes: 单块最大字节数；total_blocks: 总块数；num_shards: 分片数。
// 【返回】无（tokens_per_block == 0 时抛出 std::invalid_argument）。
PrefixKVCache::PrefixKVCache(size_t tokens_per_block,
                             size_t kv_block_bytes,
                             size_t total_blocks,
                             size_t num_shards)
    : tokens_per_block_(tokens_per_block),
      cache_(kv_block_bytes, total_blocks, num_shards) {
    if (tokens_per_block == 0) {
        throw std::invalid_argument("tokens_per_block must be > 0");
    }
}

// 【作用】把 64 位块哈希值转成底层 ShardedLRUCache 使用的字符串键名。
// 【入参】block_hash: 64 位链式哈希值。
// 【返回】格式如 "kvblk:<数字>" 的唯一字符串 Key。
std::string PrefixKVCache::MakeBlockKey(uint64_t block_hash) {
    return "kvblk:" + std::to_string(block_hash);
}

// 【作用】计算单个 Token 块的 64 位链式哈希值：把前一块哈希 prev_hash 与当前块内所有 Token 混合。
// 【入参】prev_hash: 上一块哈希（第 0 块传 kPrefixHashSeed）；tokens: 当前块首指针；count: Token 个数。
// 【返回】融合了历史前缀上下文的 64 位哈希值。
uint64_t PrefixKVCache::ComputeBlockHash(uint64_t prev_hash,
                                         const TokenId* tokens,
                                         size_t count) noexcept {
    uint64_t h = MixUint64(kPrefixHashSeed, prev_hash);
    if (tokens != nullptr) {
        for (size_t i = 0; i < count; ++i) {
            h = MixUint64(h, static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])));
        }
    }
    return h;
}

// 【作用】将一条 Token 序列按 tokens_per_block_ 切分成若干完整块，依次算出链式哈希数组 [H_0, H_1, ...]。
// 【入参】tokens: 完整输入 Token ID 序列（末尾不足一整块的零头忽略不算）。
// 【返回】长度等于 tokens.size() / tokens_per_block_ 的链式哈希数组。
std::vector<uint64_t> PrefixKVCache::ComputeChunkHashes(const std::vector<TokenId>& tokens) const {
    const size_t full_blocks = tokens.size() / tokens_per_block_;
    std::vector<uint64_t> hashes;
    hashes.reserve(full_blocks);

    uint64_t prev = kPrefixHashSeed;
    for (size_t i = 0; i < full_blocks; ++i) {
        prev = ComputeBlockHash(prev, tokens.data() + i * tokens_per_block_, tokens_per_block_);
        hashes.push_back(prev);
    }
    return hashes;
}

// 【作用】为新请求匹配最长公共前缀：从第 0 块开始按链式哈希顺序查底层缓存，遇到第 1 个未命中立刻停止(break)。
// 【入参】tokens: 请求的完整 Token 序列。
// 【返回】PrefixMatchResult（连续命中的块数、Token 数、以及已自动 Pin 住的门禁卡列表）。
PrefixMatchResult PrefixKVCache::MatchPrefix(const std::vector<TokenId>& tokens) {
    total_tokens_queried_.fetch_add(tokens.size(), std::memory_order_relaxed);
    const auto hashes = ComputeChunkHashes(tokens);

    PrefixMatchResult result;
    result.blocks.reserve(hashes.size());
    for (uint64_t block_hash : hashes) {
        auto res = cache_.Get(MakeBlockKey(block_hash));
        if (!res.Valid()) {
            // 因果注意力铁律：第 i 块缺失后，后续块全部依赖第 i 块，必须立刻中断
            break;
        }
        result.blocks.push_back(std::move(res));
    }

    result.matched_blocks = result.blocks.size();
    result.matched_tokens = result.matched_blocks * tokens_per_block_;
    total_tokens_reused_.fetch_add(result.matched_tokens, std::memory_order_relaxed);
    return result;
}

// 【作用】将一条 Token 序列对应的多个完整 KV 块批量写入底层缓存（每块以链式哈希为 Key）。
// 【入参】tokens: 完整 Token 序列；kv_blocks: 每个完整块对应的字节数组（kv_blocks[i] 对应第 i 块）。
// 【返回】实际成功写入底层缓存的块数量。
size_t PrefixKVCache::InsertPrefix(const std::vector<TokenId>& tokens,
                                   const std::vector<std::vector<uint8_t>>& kv_blocks) {
    const auto hashes = ComputeChunkHashes(tokens);
    const size_t count = std::min(hashes.size(), kv_blocks.size());
    size_t inserted = 0;
    for (size_t i = 0; i < count; ++i) {
        if (cache_.Put(MakeBlockKey(hashes[i]), kv_blocks[i].data(), kv_blocks[i].size())) {
            ++inserted;
        }
    }
    return inserted;
}

// 【作用】计算全局 Token 复用率（TotalTokensReused / TotalTokensQueried）。
// 【入参】无。
// 【返回】0.0 ~ 1.0；若查询总数为 0 返回 0.0。
double PrefixKVCache::TokenReuseRate() const noexcept {
    const uint64_t total = TotalTokensQueried();
    const uint64_t hits = TotalTokensReused();
    return total == 0 ? 0.0 : static_cast<double>(hits) / static_cast<double>(total);
}

}  // namespace flex_kv
