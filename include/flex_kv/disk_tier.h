#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "flex_kv/bloom_filter.h"
#include "flex_kv/sharded_lru_cache.h"

namespace flex_kv {

// 记录在数据文件中的物理定位信息
struct DiskLocation {
    uint64_t offset = 0;      // 整条记录（含 16 字节头部）在文件中的起始字节偏移
    uint32_t value_len = 0;   // 有效载荷 value 的字节长度
    uint32_t total_len = 0;   // 整条记录的总字节长度（16 + key_len + value_len）
};

// 第 5B 关：冷热分层异步落盘层（追加写数据文件 + 内存索引 + 布隆过滤器防无效读盘 + CRC32 校验）
class DiskTier {
public:
    // 【作用】构造异步落盘层：打开或创建数据文件、扫描恢复历史索引与布隆过滤器，并启动后台写盘线程。
    // 【入参】file_path: 数据文件路径；expected_keys: 预期落盘键数(默认10000)；bloom_fpr: 布隆目标误判率(默认0.01)。
    // 【返回】无（路径非法或文件打开失败时抛出异常）。
    explicit DiskTier(const std::string& file_path,
                      size_t expected_keys = 10000,
                      double bloom_fpr = 0.01);

    // 【作用】优雅停机：通知后台线程把剩余队列全部刷盘后退出并 join，释放文件句柄。
    // 【入参】无。
    // 【返回】无。
    ~DiskTier();

    DiskTier(const DiskTier&) = delete;
    DiskTier& operator=(const DiskTier&) = delete;
    DiskTier(DiskTier&&) = delete;
    DiskTier& operator=(DiskTier&&) = delete;

    // 【作用】提交一条异步落盘任务：立即写入在途缓冲 inflight_ 供立刻读回，并入队唤醒后台写盘线程。
    // 【入参】key: 缓存键名；value: 待落盘的原始字节数组。
    // 【返回】无。
    void AsyncPut(std::string key, std::vector<uint8_t> value);

    // 【作用】按 Key 读取冷数据：依次检查在途缓冲、布隆过滤器、磁盘索引，并在锁外读盘完成 CRC32 校验。
    // 【入参】key: 待查询的键名。
    // 【返回】命中且校验通过返回字节数组；不存在或检测到磁盘数据损坏返回 std::nullopt。
    std::optional<std::vector<uint8_t>> Get(const std::string& key);

    // 【作用】阻塞等待当前所有已入队与正在写入的异步任务全部落盘完成。
    // 【入参】无。
    // 【返回】无。
    void Flush();

    // 【作用】将当前 DiskTier 挂载到 ShardedLRUCache 的淘汰回调上，冷块被驱逐时自动异步落盘。
    // 【入参】cache: 需要挂载 L2 磁盘层的分片 LRU 缓存引用。
    // 【返回】无。
    void AttachToCache(ShardedLRUCache& cache);

    // 【作用】查询当前已成功落盘并建有索引的键总数。
    // 【入参】无。
    // 【返回】disk_index_ 中的条目数量。
    size_t DiskKeyCount() const;

    // 【作用】读取累计被布隆过滤器直接拦截（零磁盘 I/O）的查询次数。
    // 【入参】无。
    // 【返回】布隆过滤器拦截总次数。
    uint64_t BloomRejectCount() const noexcept;

    // 【作用】读取累计读盘时因魔数、键不匹配或 CRC32 校验失败而被拒收的损坏次数。
    // 【入参】无。
    // 【返回】磁盘损坏拒收总次数。
    uint64_t CorruptReadCount() const noexcept;

    // 【作用】读取启动阶段从已有数据文件中成功扫描恢复的记录条数。
    // 【入参】无。
    // 【返回】启动恢复的记录总数。
    uint64_t RecoveredKeyCount() const noexcept;

private:
    class PlatformFile;

    // 后台写盘队列中的单个异步写入任务
    struct WriteTask {
        std::string key;             // 待落盘的键名
        std::vector<uint8_t> value;  // 待落盘的值字节数组
        uint64_t seq = 0;            // 单调递增的任务序号（用于判断 inflight_ 是否已被更新的任务覆盖）
    };

    // 【作用】后台消费者线程主循环：从队列取任务、锁外打包写盘，再加锁更新索引与布隆过滤器。
    // 【入参】无。
    // 【返回】无。
    void WorkerLoop();

    // 【作用】启动时从偏移 0 顺序扫描数据文件，重建 disk_index_ 与 bloom_，并截断尾部断电残缺数据。
    // 【入参】无。
    // 【返回】无。
    void RecoverFromDisk();

    // 【作用】计算给定字节区间的标准 IEEE 802.3 CRC32 校验码。
    // 【入参】data: 待校验数据首指针；len: 待校验字节数。
    // 【返回】32 位无符号 CRC32 校验值。
    static uint32_t ComputeCrc32(const uint8_t* data, size_t len) noexcept;

    std::string file_path_;                                         // 底层数据文件的磁盘路径
    std::unique_ptr<PlatformFile> file_;                            // 跨平台随机读/追加写文件句柄封装
    mutable std::mutex mutex_;                                      // 保护队列、在途映射、磁盘索引与布隆过滤器的互斥锁
    std::condition_variable cv_;                                    // 通知后台工作线程有新任务或停机的条件变量
    std::condition_variable flush_cv_;                              // 通知 Flush() 等待方所有任务均已落盘的条件变量
    std::queue<WriteTask> queue_;                                   // 待后台线程消费落盘的异步写任务队列
    std::unordered_map<std::string, std::vector<uint8_t>> inflight_;  // 尚未落盘完成的最新在途键值缓冲
    std::unordered_map<std::string, uint64_t> inflight_seq_;        // 记录每个在途键对应的最新任务序号
    std::unordered_map<std::string, DiskLocation> disk_index_;      // 内存哈希索引：键名到文件物理位置的映射
    BloomFilter bloom_;                                             // 拦截不存在键的布隆过滤器（由 mutex_ 保护）
    std::thread worker_;                                            // 后台异步顺序追加写盘工作线程
    bool stopping_ = false;                                         // 停机标志（为 true 且队列空时后台线程退出）
    size_t active_writes_ = 0;                                      // 正在锁外执行写盘的在途任务数量
    uint64_t next_seq_ = 0;                                         // 递增分配给异步写任务的单调序号
    std::atomic<uint64_t> bloom_rejects_{0};                        // 无锁原子统计：布隆过滤器拦截次数
    std::atomic<uint64_t> corrupt_reads_{0};                        // 无锁原子统计：读盘检测到数据损坏的次数
    std::atomic<uint64_t> recovered_keys_{0};                       // 无锁原子统计：重启扫描恢复的完好记录数
};

}  // namespace flex_kv