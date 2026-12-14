#include "flex_kv/block_pool.h"

#include <new>
#include <stdexcept>

namespace flex_kv {

// 【作用】构造定长内存池：校验参数 -> 一次性申请 64 字节对齐的大块连续内存 -> 初始化空闲栈与占用表。
// 【入参】block_size: 单块期望可用字节数；block_count: 总块数。
// 【返回】无（非法参数抛出 std::invalid_argument）。
BlockPool::BlockPool(size_t block_size, size_t block_count)
    : requested_block_size_(block_size),
      aligned_block_size_(AlignUp(block_size, kCacheLineSize)),
      block_count_(block_count) {
    if (block_size == 0 || block_count == 0) {
        throw std::invalid_argument("调用参数异常，大小不得小于等于0");
    }

    const size_t total = block_count_ * aligned_block_size_;
    // 一次性申请到所需要的 64 字节对齐连续内存
    arena_ = static_cast<uint8_t*>(
        ::operator new(total, std::align_val_t{kCacheLineSize}));

    free_list_.reserve(block_count_);
    for (size_t i = 0; i < block_count_; ++i) {
        free_list_.push_back(static_cast<BlockId>(i));
    }

    allocated_.assign(block_count_, 0);

    pin_counts_ = std::make_unique<std::atomic<uint32_t>[]>(block_count_);
    for (size_t i = 0; i < block_count_; ++i) {
        pin_counts_[i].store(0, std::memory_order_relaxed);
    }
}

// 【作用】析构内存池：将构造时通过对齐通道申请的 Arena 内存配对归还给系统。
// 【入参】无。
// 【返回】无。
BlockPool::~BlockPool() {
    if (arena_ != nullptr) {
        ::operator delete(arena_, std::align_val_t{kCacheLineSize});
        arena_ = nullptr;
    }
}

// 【作用】线程安全地从空闲栈弹出一个可用物理块，并在占用登记表中标记为已借出。
// 【入参】无。
// 【返回】成功返回借出的 BlockId；池满时返回 std::nullopt。
std::optional<BlockId> BlockPool::Allocate() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!free_list_.empty()) {
        BlockId id = free_list_.back();
        free_list_.pop_back();
        allocated_[id] = 1;
        return id;
    }
    return std::nullopt;
}

// 【作用】线程安全地回收指定物理块：先拦截越界和重复释放，再清空标记并压回空闲栈。
// 【入参】id: 要归还的物理块编号。
// 【返回】成功归还返回 true；越界或重复释放返回 false。
bool BlockPool::Deallocate(BlockId id) {
    if (id >= block_count_) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (allocated_[id] == 0) {
        return false;
    }
    if (pin_counts_ && pin_counts_[id].load(std::memory_order_acquire) > 0) {
        return false;
    }
    allocated_[id] = 0;
    free_list_.push_back(id);
    return true;
}

// 【作用】给指定物理块加一根“钉子”（原子引用计数 +1），防止使用期间被释放。
// 【入参】id: 物理块编号。
// 【返回】成功返回 true；若 id 越界或 pin_counts_ 为空返回 false。
bool BlockPool::Pin(BlockId id) noexcept {
    if (id >= block_count_ || !pin_counts_) {
        return false;
    }
    pin_counts_[id].fetch_add(1, std::memory_order_acq_rel);
    return true;
}

// 【作用】拔掉指定物理块的一根“钉子”（原子引用计数安全 -1，防止从 0 下溢成 42 亿）。
// 【入参】id: 物理块编号。
// 【返回】成功减 1 返回 true；若 id 越界、未初始化或计数本来就是 0 返回 false。
bool BlockPool::Unpin(BlockId id) noexcept {
    if (id >= block_count_ || !pin_counts_) {
        return false;
    }
    uint32_t cur = pin_counts_[id].load(std::memory_order_relaxed);
    while (cur > 0) {
        if (pin_counts_[id].compare_exchange_weak(
                cur, cur - 1, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}

// 【作用】读取指定物理块当前的原子引用计数。
// 【入参】id: 物理块编号。
// 【返回】当前 pin_count 值；越界或未初始化返回 0。
uint32_t BlockPool::PinCount(BlockId id) const noexcept {
    if (id >= block_count_ || !pin_counts_) {
        return 0;
    }
    return pin_counts_[id].load(std::memory_order_acquire);
}

// 【作用】根据块编号 id 计算第 id 号块自己在 Arena 中的起始地址（可读写）。
// 【入参】id: 物理块编号。
// 【返回】合法返回该块首地址；越界或 arena_ 为空返回 nullptr。
uint8_t* BlockPool::GetBlockPtr(BlockId id) noexcept {
    if (id >= block_count_ || arena_ == nullptr) {
        return nullptr;
    }
    // block_size 是指单块有效大小，aligned_block_size_ 是做完 64 字节对齐后的步长
    return arena_ + static_cast<size_t>(id) * aligned_block_size_;
}

// 【作用】GetBlockPtr 的 const 只读重载版本，返回只读指针。
// 【入参】id: 物理块编号。
// 【返回】合法返回该块只读首地址；越界或 arena_ 为空返回 nullptr。
const uint8_t* BlockPool::GetBlockPtr(BlockId id) const noexcept {
    if (id >= block_count_ || arena_ == nullptr) {
        return nullptr;
    }
    return arena_ + static_cast<size_t>(id) * aligned_block_size_;
}

// 【作用】线程安全地获取当前剩余空闲块数量。
// 【入参】无。
// 【返回】free_list_ 中的空闲块个数。
size_t BlockPool::FreeCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return free_list_.size();
}

// 【作用】线程安全地获取当前已被借出的块数量。
// 【入参】无。
// 【返回】总块数减去当前空闲块数。
size_t BlockPool::UsedCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return block_count_ - free_list_.size();
}

}  // namespace flex_kv
