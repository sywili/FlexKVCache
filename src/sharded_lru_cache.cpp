#include "flex_kv/sharded_lru_cache.h"

#include <cstring>
#include <stdexcept>
#include <utility>

namespace flex_kv {

// 【作用】构造分片 LRU 缓存：初始化底层 BlockPool 与 num_shards 个 64 字节对齐分片。
// 【入参】block_size: 单块最大字节数(>0)；total_blocks: 总块数(>0)；num_shards: 分片数(>0)。
// 【返回】无（num_shards == 0 时抛出 std::invalid_argument）。
ShardedLRUCache::ShardedLRUCache(size_t block_size, size_t total_blocks, size_t num_shards)
    : pool_(block_size, total_blocks), num_shards_(num_shards) {
    if (num_shards == 0) {
        throw std::invalid_argument("分片数不能设置为0");
    }
    shards_ = std::make_unique<Shard[]>(num_shards_);
}

// 【作用】按 Key 计算目标分片下标（0 ~ num_shards_-1）。
// 【入参】key: 键名。
// 【返回】分片下标。
size_t ShardedLRUCache::ShardIndex(const std::string& key) const noexcept {
    return std::hash<std::string>{}(key) % num_shards_;
}

// 【作用】在已锁住 shard.mutex 的前提下，从链表尾（最冷）往前扫，淘汰第 1 个未 Pin 的冷块。
// 【入参】shard: 已加锁的目标分片引用。
// 【返回】成功淘汰 1 块返回 true；若分片为空或全部块都在被 Pin 返回 false。
bool ShardedLRUCache::EvictOneLocked(Shard& shard) {
    for (auto i = shard.lru_list.end(); i != shard.lru_list.begin();) {
        --i;
        const BlockId id = i->block_id;
        if (pool_.PinCount(id) == 0) {
            if (on_evict_) {
                // 名字叫 A 的数据，存在地址 B，一共 C 字节
                on_evict_(i->key, pool_.GetBlockPtr(id), i->data_size);
            }
            shard.index.erase(i->key);
            shard.lru_list.erase(i);
            pool_.Deallocate(id);
            return true;
        }
    }
    return false;
}

// 【作用】当本分片无块可淘时，逐个临时加锁扫描其他分片借淘 1 块（绝不同时持双锁防死锁）。
// 【入参】skip_shard: 跳过当前分片下标（调用前必须已解开本分片锁！）。
// 【返回】成功借淘 1 块返回 true；全缓存无块可淘返回 false。
bool ShardedLRUCache::EvictFromOtherShards(size_t skip_shard) {
    for (size_t i = 1; i < num_shards_; ++i) {
        const size_t idx = (i + skip_shard) % num_shards_;
        std::lock_guard<std::mutex> lock(shards_[idx].mutex);
        // 将加锁的 idx 的可用冷块释放回全局 pool_
        if (EvictOneLocked(shards_[idx])) {
            return true;
        }
    }
    return false;
}

// 【作用】按 Key 查找缓存：命中时 O(1) 将节点挪至表头，并在锁内构造 BlockGuard(Pin+1) 返回。
// 【入参】key: 要查找的键名。
// 【返回】命中返回有效 CacheResult；未命中返回空 CacheResult。
CacheResult ShardedLRUCache::Get(const std::string& key) {
    Shard& shard = shards_[ShardIndex(key)];
    std::lock_guard<std::mutex> lock(shard.mutex);

    auto map_it = shard.index.find(key);
    if (map_it == shard.index.end()) {
        shard.miss_count_.store(
        shard.miss_count_.load(std::memory_order_relaxed) + 1,
    std::memory_order_relaxed);
        return CacheResult{};
    }

    auto list_it = map_it->second;
    shard.lru_list.splice(shard.lru_list.begin(), shard.lru_list, list_it);

    BlockGuard guard(&pool_, list_it->block_id);
    const size_t sz = list_it->data_size;

        shard.hit_count_.store(
        shard.hit_count_.load(std::memory_order_relaxed) + 1,
        std::memory_order_relaxed);
    return CacheResult{std::move(guard), sz};
}

// 【作用】写入或更新缓存：池满时先本分片淘汰、不行再解锁跨分片借淘；若 key 已存在且未 Pin 则原地更新。
// 【入参】key: 键名；data: 数据源首地址；size: 字节数（必须 <= BlockSize）。
// 【返回】写入成功返回 true；超长、目标正被 Pin、或整池全被 Pin 满无法腾位时返回 false。
bool ShardedLRUCache::Put(const std::string& key, const uint8_t* data, size_t size) {
    if (size > pool_.BlockSize() || (size > 0 && data == nullptr)) {
        return false;
    }

    const size_t shard_idx = ShardIndex(key);
    Shard& shard = shards_[shard_idx];
    std::unique_lock<std::mutex> lock(shard.mutex);

    auto map_it = shard.index.find(key);
    if (map_it != shard.index.end()) {
        auto list_it = map_it->second;
        if (pool_.PinCount(list_it->block_id) > 0) {
            return false;
        }
        if (size > 0) {
            std::memcpy(pool_.GetBlockPtr(list_it->block_id), data, size);
        }
        shard.lru_list.splice(shard.lru_list.begin(), shard.lru_list, list_it);
        list_it->data_size = size;
        return true;
    }

    auto new_id = pool_.Allocate();
    if (!new_id.has_value() && EvictOneLocked(shard)) {
        new_id = pool_.Allocate();
    }
    if (!new_id.has_value()) {
        lock.unlock();
        EvictFromOtherShards(shard_idx);
        lock.lock();
        if (shard.index.find(key) != shard.index.end()) {
            return false;
        }
        new_id = pool_.Allocate();
    }
    if (!new_id.has_value()) {
        return false;
    }

    if (size > 0) {
        std::memcpy(pool_.GetBlockPtr(new_id.value()), data, size);
    }
    // 把新节点插到最前面（表头最热，表尾最冷淘汰）
    shard.lru_list.push_front(CacheEntry{key, new_id.value(), size});
    // 让哈希表里该 key 指向新表头节点
    shard.index[key] = shard.lru_list.begin();
    return true;
}

// 【作用】主动删除指定 Key 并归还物理块；若该块正被 Pin 使用中则拒绝删除。
// 【入参】key: 待删除键名。
// 【返回】删除成功返回 true；不存在或正被 Pin 返回 false。
bool ShardedLRUCache::Remove(const std::string& key) {
    const size_t shard_idx = ShardIndex(key);
    Shard& shard = shards_[shard_idx];
    std::lock_guard<std::mutex> lock(shard.mutex);

    auto map_it = shard.index.find(key);
    if (map_it == shard.index.end()) {
        return false;
    }
    if (pool_.PinCount(map_it->second->block_id) > 0) {
        return false;
    }

    const BlockId old_id = map_it->second->block_id;
    auto list_it = map_it->second;

    shard.index.erase(map_it);
    shard.lru_list.erase(list_it);
    pool_.Deallocate(old_id);
    return true;
}

// 【作用】统计当前所有分片内缓存的条目总数。
// 【入参】无。
// 【返回】总条目数。
size_t ShardedLRUCache::Size() const {
    size_t all_size = 0;
    for (size_t i = 0; i < num_shards_; ++i) {
        std::lock_guard<std::mutex> lock(shards_[i].mutex);
        all_size += shards_[i].index.size();
    }
    return all_size;
}

// 【作用】汇总读取所有分片的累计缓存命中次数（无锁原子读）。
// 【入参】无。
// 【返回】命中总次数。
uint64_t ShardedLRUCache::HitCount() const noexcept {
    uint64_t total = 0;
    for (size_t i = 0; i < num_shards_; ++i) {
        total += shards_[i].hit_count_.load(std::memory_order_relaxed);
    }
    return total;
}

// 【作用】汇总读取所有分片的累计缓存未命中次数（无锁原子读）。
// 【入参】无。
// 【返回】未命中总次数。
uint64_t ShardedLRUCache::MissCount() const noexcept {
    uint64_t total = 0;
    for (size_t i = 0; i < num_shards_; ++i) {
        total += shards_[i].miss_count_.load(std::memory_order_relaxed);
    }
    return total;
}

// 【作用】计算累计缓存命中率（Hit / (Hit + Miss)）。
// 【入参】无。
// 【返回】0.0 ~ 1.0；若总请求数为 0 返回 0.0。
double ShardedLRUCache::HitRate() const noexcept {
    const uint64_t hits = HitCount();
    const uint64_t total = hits + MissCount();
    return total == 0 ? 0.0 : static_cast<double>(hits) / static_cast<double>(total);
}

// 【作用】获取第 idx 号分片起始地址（仅用于单元测试验证 alignas(64) 缓存行对齐）。
// 【入参】idx: 分片下标。
// 【返回】合法返回 &shards_[idx]；越界返回 nullptr。
const void* ShardedLRUCache::ShardAddressForTest(size_t idx) const noexcept {
    if (idx >= num_shards_ || !shards_) {
        return nullptr;
    }
    return &shards_[idx];
}

}  // namespace flex_kv
