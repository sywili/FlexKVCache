#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

#include "flex_kv/block_guard.h"
#include "flex_kv/block_pool.h"

namespace flex_kv {

// =============================================================================
// Get() 查询结果句柄：打包 RAII 门禁卡 (BlockGuard) + 实际写入的有效字节数
// =============================================================================
struct CacheResult {
    BlockGuard guard;      // 自动管理该物理块的 Pin(+1) / Unpin(-1)
    size_t data_size = 0;  // 实际有效数据长度（<= BlockPool::BlockSize()）

    // 【作用】判断本次 Get 是否命中且持有有效物理块。
    // 【入参】无。
    // 【返回】命中有效返回 true，未命中返回 false。
    bool Valid() const noexcept { return guard.Valid(); }

    // 【作用】语法糖：允许直接 if (auto res = cache.Get("k1")) 判断是否命中。
    // 【入参】无。
    // 【返回】等同于 Valid()。
    explicit operator bool() const noexcept { return Valid(); }

    // 【作用】获取命中数据的只读首地址。
    // 【入参】无。
    // 【返回】有效返回只读字节指针；未命中返回 nullptr。
    const uint8_t* Data() const noexcept { return guard.Data(); }

    // 【作用】把命中数据快捷包装成 std::string_view（零拷贝只读视图，方便测试与字符串场景）。
    // 【入参】无。
    // 【返回】指向有效字节范围的 string_view；未命中返回空视图。
    std::string_view AsStringView() const noexcept {
        if (!Valid() || data_size == 0) {
            return {};
        }
        return std::string_view(reinterpret_cast<const char*>(guard.Data()), data_size);
    }
};

// =============================================================================
// 第 3 关核心类：64 分片高并发 LRU 缓存 (ShardedLRUCache)
// 职责：
//   1. 将 Key 空间按哈希打散到 num_shards 个 64 字节对齐的独立 Shard，消除全局锁竞争与伪共享；
//   2. 每个 Shard 内部用 unordered_map + std::list + splice 实现 O(1) 查找与 LRU 热度更新；
//   3. 内存池满时从链表尾往前淘汰未 Pin 的冷块（支持本分片快路径 + 跨分片无死锁借淘）；
//   4. 预留淘汰回调 EvictCallback，为第 5 关 DiskTier 异步落盘无缝对接。
// =============================================================================
class ShardedLRUCache {
public:
    // 淘汰回调类型：冷块被驱逐、归还 BlockPool 前触发（第 5 关用于异步写盘）
    using EvictCallback =
        std::function<void(const std::string& key, const uint8_t* data, size_t size)>;

    // 【作用】构造分片 LRU 缓存：初始化底层 BlockPool 与 num_shards 个 64 字节对齐分片。
    // 【入参】block_size: 单块最大字节数(>0)；total_blocks: 物理块总数(>0)；num_shards: 分片数(默认64，必须>0)。
    // 【返回】无（非法参数抛出 std::invalid_argument）。
    ShardedLRUCache(size_t block_size, size_t total_blocks, size_t num_shards = 64);

    // 内部持有不可拷贝的 BlockPool 与分片互斥锁，禁止拷贝和移动
    ShardedLRUCache(const ShardedLRUCache&) = delete;
    ShardedLRUCache& operator=(const ShardedLRUCache&) = delete;
    ShardedLRUCache(ShardedLRUCache&&) = delete;
    ShardedLRUCache& operator=(ShardedLRUCache&&) = delete;

    // 【作用】按 Key 查找缓存：命中时 O(1) 移至 LRU 表头并在锁内构造 BlockGuard(Pin+1) 返回。
    // 【入参】key: 要查找的键名。
    // 【返回】命中返回有效 CacheResult；未命中返回空 CacheResult（Valid()==false）。
    CacheResult Get(const std::string& key);

    // 【作用】写入或更新一条缓存：池满时自动淘汰未 Pin 的冷块；若 key 已存在且未被 Pin 则原地覆写。
    // 【入参】key: 键名；data: 数据源首地址；size: 数据字节数（不得超过 BlockSize）。
    // 【返回】写入成功返回 true；超长、目标键正被 Pin、或整池全被 Pin 满无法腾位时返回 false。
    bool Put(const std::string& key, const uint8_t* data, size_t size);

    // 【作用】Put 的字符串便捷重载，直接写入 std::string_view（如 "hello"）。
    // 【入参】key: 键名；data: 字符串只读视图。
    // 【返回】等同于 Put(key, ptr, size)。
    bool Put(const std::string& key, std::string_view data) {
        return Put(key, reinterpret_cast<const uint8_t*>(data.data()), data.size());
    }

    // 【作用】主动删除指定 Key 的缓存条目并归还物理块（若该块正被 Pin 使用则拒绝删除）。
    // 【入参】key: 待删除的键名。
    // 【返回】删除成功返回 true；Key 不存在或正被 Pin 返回 false。
    bool Remove(const std::string& key);

    // 【作用】注册淘汰回调函数（冷块驱逐前调用，供第 5 关 DiskTier 监听冷数据落盘）。
    // 【入参】cb: 回调函数对象（建议在启动多线程读写前配置）。
    // 【返回】无。
    void SetEvictCallback(EvictCallback cb) { on_evict_ = std::move(cb); }

    // 【作用】统计当前所有分片中缓存的条目总数。
    // 【入参】无。
    // 【返回】总条目数。
    size_t Size() const;

    // 【作用】查询底层单个物理块的最大可用字节数。
    // 【入参】无。
    // 【返回】pool_.BlockSize()。
    size_t BlockSize() const noexcept { return pool_.BlockSize(); }

    // 【作用】查询底层物理块总容量上限。
    // 【入参】无。
    // 【返回】pool_.Capacity()。
    size_t Capacity() const noexcept { return pool_.Capacity(); }

    // 【作用】查询当前分片数量。
    // 【入参】无。
    // 【返回】num_shards_。
    size_t NumShards() const noexcept { return num_shards_; }

    // 【作用】读取累计缓存命中次数（无锁原子读）。
    // 【入参】无。
    // 【返回】命中总次数。
    uint64_t HitCount() const noexcept { return hit_count_.load(std::memory_order_relaxed); }

    // 【作用】读取累计缓存未命中次数（无锁原子读）。
    // 【入参】无。
    // 【返回】未命中总次数。
    uint64_t MissCount() const noexcept { return miss_count_.load(std::memory_order_relaxed); }

    // 【作用】计算累计缓存命中率（Hit / (Hit + Miss)）。
    // 【入参】无。
    // 【返回】0.0 ~ 1.0 之间的浮点数；总请求数为 0 时返回 0.0。
    double HitRate() const noexcept;

    // 【作用】获取第 idx 号分片的地址（仅用于单元测试验证 alignas(64) 缓存行对齐）。
    // 【入参】idx: 分片下标。
    // 【返回】分片起始地址；越界返回 nullptr。
    const void* ShardAddressForTest(size_t idx) const noexcept;

private:
    // 双向链表节点：既存物理块编号和有效长度，也存一份 key 方便淘汰时反向删哈希表
    struct CacheEntry {
        std::string key;                      // 缓存键名（淘汰时靠它反查去删 shard.index）
        BlockId block_id = kInvalidBlockId;   // 数据存在全局 BlockPool 里的物理块编号
        size_t data_size = 0;                 // 实际写入的有效字节数（<= BlockPool::BlockSize()）
    };

    // 单个独立分片：alignas(64) 确保相邻分片的 mutex 绝不落在同一条 CPU 缓存行引发伪共享！
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)  // 刻意使用 alignas(64) 填充防伪共享，关闭 MSVC 提示警告
#endif
    struct alignas(kCacheLineSize) Shard {
        mutable std::mutex mutex;             // 只保护当前这一个分片的独立互斥锁
        std::list<CacheEntry> lru_list;       // 本分片双向链表：表头(begin)=最热，表尾(end前)=最冷
        std::unordered_map<std::string, std::list<CacheEntry>::iterator> index;  // 哈希表：key -> 链表节点迭代器
        std::atomic<uint64_t> hit_count_{0};   // 无锁原子统计：累计缓存命中次数（纯统计用 relaxed）
        std::atomic<uint64_t> miss_count_{0};  // 无锁原子统计：累计缓存未命中次数（纯统计用 relaxed）
    };
#ifdef _MSC_VER
#pragma warning(pop)
#endif

    // 【作用】计算指定 key 路由到哪一个分片下标（0 ~ num_shards_-1）。
    // 【入参】key: 键名。
    // 【返回】分片下标。
    size_t ShardIndex(const std::string& key) const noexcept;

    // 【作用】在【已持有 shard.mutex 锁】的前提下，从该分片链表尾往前淘汰 1 个未 Pin 的冷块。
    // 【入参】shard: 目标分片引用（调用者必须已锁住 shard.mutex！）。
    // 【返回】成功淘汰并归还 1 块返回 true；若该分片为空或全部块都在被 Pin 返回 false。
    bool EvictOneLocked(Shard& shard);

    // 【作用】当本分片无冷块可淘时，逐个临时加锁扫描其他分片借淘 1 块（绝不嵌套持双锁防死锁）。
    // 【入参】skip_shard: 跳过当前分片下标（调用前必须已解开本分片锁！）。
    // 【返回】成功从其他分片淘汰 1 块返回 true；全缓存无块可淘返回 false。
    bool EvictFromOtherShards(size_t skip_shard);

    BlockPool pool_;                   // 所有分片共用的全局物理块停车场（负责借块/还块/Pin计数）
    size_t num_shards_ = 0;            // 分片房间总数（构造函数默认 64）
    std::unique_ptr<Shard[]> shards_;  // 装着 num_shards_ 个独立 Shard 房间的定长数组（含不可移动的 mutex）
    EvictCallback on_evict_;           // 淘汰冷块前触发的回调函数（为空则跳过，第 5 关接硬盘卸载）
    std::atomic<uint64_t> hit_count_;   // 无锁原子统计：累计缓存命中次数（纯统计用 relaxed）
    std::atomic<uint64_t> miss_count_;  // 无锁原子统计：累计缓存未命中次数（纯统计用 relaxed）

};

}  // namespace flex_kv
