#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace flex_kv {

using BlockId = uint32_t;
inline constexpr BlockId kInvalidBlockId = UINT32_MAX;
inline constexpr size_t kCacheLineSize = 64;

// 【作用】将 size 向上对齐到 alignment（必须是 2 的幂，如 64）的整数倍，避免相邻块落入同一 CPU 缓存行引发伪共享。
// 【入参】size: 期望字节数；alignment: 对齐字节数（如 64）。
// 【返回】对齐后的字节数（例如 AlignUp(100, 64) == 128）。
inline constexpr size_t AlignUp(size_t size, size_t alignment) noexcept {
    return (size + alignment - 1) & ~(alignment - 1);
}

// =============================================================================
// 第 1 关核心类：定长内存池 (BlockPool)
// 职责：启动时一次性预分配一块连续对齐的大内存 (Arena)，按固定步长切分为
//       block_count 个物理块，以 O(1) 时间复杂度提供线程安全的分配与归还。
// =============================================================================
class BlockPool {
public:
    // 【作用】构造定长内存池：一次性申请连续且 64 字节对齐的大块内存，并初始化空闲块栈与占用表。
    // 【入参】block_size: 每块期望可用字节数（必须 > 0）；block_count: 物理块总数（必须 > 0）。
    // 【返回】无（若任一参数为 0，抛出 std::invalid_argument 异常）。
    BlockPool(size_t block_size, size_t block_count);

    // 【作用】析构内存池：使用与申请时配对的对齐释放函数归还整块 Arena 内存。
    // 【入参】无。
    // 【返回】无。
    ~BlockPool();

    // 独占底层 Arena 内存与互斥锁，禁止拷贝和移动
    BlockPool(const BlockPool&) = delete;
    BlockPool& operator=(const BlockPool&) = delete;
    BlockPool(BlockPool&&) = delete;
    BlockPool& operator=(BlockPool&&) = delete;

    // 【作用】线程安全地从池中借出一个空闲物理块的编号。
    // 【入参】无。
    // 【返回】成功返回空闲块的 BlockId；若内存池已满则返回 std::nullopt。
    std::optional<BlockId> Allocate();

    // 【作用】线程安全地归还一个已借出的物理块编号，同时拦截越界归还、重复归还，以及“仍被 Pin 使用中”的块。
    // 【入参】id: 待归还的物理块编号。
    // 【返回】归还成功返回 true；若 id 越界、本来就空闲、或当前 pin_count > 0 返回 false。
    bool Deallocate(BlockId id);

    // 【作用】给指定物理块加一根“钉子”（原子引用计数 +1），防止它在使用期间被后台淘汰/释放。
    // 【入参】id: 物理块编号。
    // 【返回】成功返回 true；若 id 越界或 pin_counts_ 未初始化返回 false。
    bool Pin(BlockId id) noexcept;

    // 【作用】拔掉指定物理块的一根“钉子”（原子引用计数 -1），内部防下溢（计数为 0 时拒绝再减）。
    // 【入参】id: 物理块编号。
    // 【返回】成功减 1 返回 true；若 id 越界或当前计数已经为 0 返回 false。
    bool Unpin(BlockId id) noexcept;

    // 【作用】查询指定物理块当前正被多少个持有者 Pin 住（引用计数值）。
    // 【入参】id: 物理块编号。
    // 【返回】当前 pin_count 值；若 id 越界或未初始化返回 0。
    uint32_t PinCount(BlockId id) const noexcept;

    // 【作用】把物理块编号 id 翻译成“第 id 号块自己”的可读写内存起始地址（非整块 Arena 首地址）。
    // 【入参】id: 物理块编号。
    // 【返回】合法时返回该块首地址；若 id 越界或内存未初始化返回 nullptr。
    uint8_t* GetBlockPtr(BlockId id) noexcept;

    // 【作用】GetBlockPtr 的只读版本，供 const BlockPool 引用调用，防止误修改块内数据。
    // 【入参】id: 物理块编号。
    // 【返回】合法时返回该块只读首地址；若 id 越界或内存未初始化返回 nullptr。
    const uint8_t* GetBlockPtr(BlockId id) const noexcept;

    // 【作用】查询创建时用户请求的单个块可用字节数（对齐前）。
    // 【入参】无。
    // 【返回】requested_block_size_。
    size_t BlockSize() const noexcept { return requested_block_size_; }

    // 【作用】查询 64 字节对齐后单个块在 Arena 中实际占用的步长字节数。
    // 【入参】无。
    // 【返回】aligned_block_size_。
    size_t AlignedBlockSize() const noexcept { return aligned_block_size_; }

    // 【作用】查询内存池总共管理的物理块数量上限。
    // 【入参】无。
    // 【返回】block_count_。
    size_t Capacity() const noexcept { return block_count_; }

    // 【作用】线程安全地查询当前还剩多少个空闲块可借。
    // 【入参】无。
    // 【返回】空闲块数量。
    size_t FreeCount() const;

    // 【作用】线程安全地查询当前已经被借出了多少个块。
    // 【入参】无。
    // 【返回】已使用块数量。
    size_t UsedCount() const;

private:
    size_t requested_block_size_;     // 创建时用户请求的单个块可用字节数（对齐前，如 100）
    size_t aligned_block_size_;       // 64 字节对齐后的单块实际步长（如 128，算总内存和偏移都用它）
    size_t block_count_;              // 内存池管理的物理块总数上限（编号 0 ~ block_count_-1）
    uint8_t* arena_ = nullptr;        // 整块 64 字节对齐连续大内存的首地址（唯一手动申请的裸指针）

    mutable std::mutex mutex_;        // 保护 free_list_ 和 allocated_ 的互斥锁（mutable 允许 const 函数加锁）
    std::vector<BlockId> free_list_;  // 空闲块 ID 栈（O(1) 弹出/压入）
    std::vector<uint8_t> allocated_;  // 占用登记表：0 = 空闲，1 = 已借出（防 Double Free）
    std::unique_ptr<std::atomic<uint32_t>[]> pin_counts_;  // 每块的原子引用计数数组（>0 时禁止释放）
};

}  // namespace flex_kv
