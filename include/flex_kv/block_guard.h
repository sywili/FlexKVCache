#pragma once

#include <cstddef>
#include <cstdint>

#include "flex_kv/block_pool.h"

namespace flex_kv {

// =============================================================================
// 第 2 关核心类：物理块 RAII 守卫 (BlockGuard)
// 职责：托管单个物理块的“使用权门禁卡”。
//       - 构造时自动 Pin(+1)，析构时自动 Unpin(-1)，杜绝忘记释放与使用中被误淘汰；
//       - 完整实现 C++ 五法则（拷贝共享 + 移动转移），可安全放进 vector 或作为函数返回值。
// =============================================================================
class BlockGuard {
public:
    // 【作用】默认构造一张“空门禁卡”（不绑定任何物理块，Valid() 为 false）。
    // 【入参】无。
    // 【返回】无。
    BlockGuard() noexcept = default;

    // 【作用】构造一张绑定指定物理块的门禁卡：自动对 id 执行一次 Pin(+1)。
    // 【入参】pool: 所属内存池指针；id: 物理块编号（若 pool 为空或 Pin 失败，保持为空卡）。
    // 【返回】无。
    BlockGuard(BlockPool* pool, BlockId id) noexcept;

    // 【作用】析构门禁卡：若当前持有有效物理块，自动调用 Unpin(-1) 归还使用权。
    // 【入参】无。
    // 【返回】无。
    ~BlockGuard();

    // 【作用】拷贝构造：复制一张指向同一物理块的新门禁卡，引用计数再 +1（类似 shared_ptr）。
    // 【入参】other: 被拷贝的源守卫。
    // 【返回】无。
    BlockGuard(const BlockGuard& other) noexcept;

    // 【作用】拷贝赋值：先退掉自己原来的旧卡，再接过对方的新卡并 Pin(+1)；需防止自己赋值给自己。
    // 【入参】other: 被拷贝的源守卫。
    // 【返回】当前对象自身引用 (*this)。
    BlockGuard& operator=(const BlockGuard& other) noexcept;

    // 【作用】移动构造：直接接管对方手里的门禁卡（不增减引用计数），并将对方置空防止析构时误 Unpin。
    // 【入参】other: 被移走的源守卫（右值引用）。
    // 【返回】无。
    BlockGuard(BlockGuard&& other) noexcept;

    // 【作用】移动赋值：先退掉自己原来的旧卡，再接管对方的卡并将对方置空；需防止自赋值。
    // 【入参】other: 被移走的源守卫（右值引用）。
    // 【返回】当前对象自身引用 (*this)。
    BlockGuard& operator=(BlockGuard&& other) noexcept;

    // 【作用】主动提前退卡：若当前持有有效块，立刻调用 Unpin(-1) 并将自己置空（可多次安全调用）。
    // 【入参】无。
    // 【返回】无。
    void Reset() noexcept;

    // 【作用】检查这张门禁卡目前是否绑定着一块有效的物理块。
    // 【入参】无。
    // 【返回】有效返回 true，空卡返回 false。
    bool Valid() const noexcept { return pool_ != nullptr && id_ != kInvalidBlockId; }

    // 【作用】语法糖：允许直接把 BlockGuard 写进 if (guard) 判断是否有效。
    // 【入参】无。
    // 【返回】等同于 Valid()。
    explicit operator bool() const noexcept { return Valid(); }

    // 【作用】获取当前托管的物理块编号。
    // 【入参】无。
    // 【返回】物理块 BlockId（空卡返回 kInvalidBlockId）。
    BlockId Id() const noexcept { return id_; }

    // 【作用】获取当前物理块的可读写数据首地址。
    // 【入参】无。
    // 【返回】有效时返回 pool_->GetBlockPtr(id_)；空卡返回 nullptr。
    uint8_t* Data() noexcept;

    // 【作用】Data() 的只读版本，供 const BlockGuard 调用。
    // 【入参】无。
    // 【返回】有效时返回只读首地址；空卡返回 nullptr。
    const uint8_t* Data() const noexcept;

    // 【作用】获取当前物理块的可用字节数（对齐前的 BlockSize）。
    // 【入参】无。
    // 【返回】有效时返回 pool_->BlockSize()；空卡返回 0。
    size_t Size() const noexcept;

private:
    BlockPool* pool_ = nullptr;        // 指向所属内存池（非拥有，仅借用）
    BlockId id_ = kInvalidBlockId;     // 当前托管的物理块编号
};

}  // namespace flex_kv
