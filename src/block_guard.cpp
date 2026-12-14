#include "flex_kv/block_guard.h"

namespace flex_kv {

// 【作用】绑定物理块并自动加一根钉子 Pin(+1)；若 pool 为空或 Pin 失败，保持为空卡。
// 【入参】pool: 所属内存池指针；id: 物理块编号。
// 【返回】无。
BlockGuard::BlockGuard(BlockPool* pool, BlockId id) noexcept {
    if (pool != nullptr && pool->Pin(id)) {
        pool_ = pool;
        id_ = id;
    }
}

// 【作用】析构时自动退卡（调用 Reset() 释放使用权）。
// 【入参】无。
// 【返回】无。
BlockGuard::~BlockGuard() {
    Reset();
}

// 【作用】拷贝构造：共享同一物理块，多复制一张门禁卡并 Pin(+1)。
// 【入参】other: 源守卫对象。
// 【返回】无。
BlockGuard::BlockGuard(const BlockGuard& other) noexcept {
    if (other.Valid() && other.pool_->Pin(other.id_)) {
        pool_ = other.pool_;
        id_ = other.id_;
    }
}

// 【作用】拷贝赋值：先防自赋值 -> 退掉自己旧卡 -> 拷贝对方并 Pin(+1)。
// 【入参】other: 源守卫对象。
// 【返回】*this。
BlockGuard& BlockGuard::operator=(const BlockGuard& other) noexcept {
    if (this == &other) {
        return *this;
    }
    Reset();
    if (other.Valid() && other.pool_->Pin(other.id_)) {
        pool_ = other.pool_;
        id_ = other.id_;
    }
    return *this;
}

// 【作用】移动构造：直接接管对方的门禁卡（不改 pin_count），并把对方置空防重复 Unpin。
// 【入参】other: 被移走的右值源守卫。
// 【返回】无。
BlockGuard::BlockGuard(BlockGuard&& other) noexcept
    : pool_(other.pool_), id_(other.id_) {
    other.pool_ = nullptr;
    other.id_ = kInvalidBlockId;
}

// 【作用】移动赋值：防自赋值 -> 退掉自己旧卡 -> 接管对方并把对方置空。
// 【入参】other: 被移走的右值源守卫。
// 【返回】*this。
BlockGuard& BlockGuard::operator=(BlockGuard&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    Reset();
    pool_ = other.pool_;
    id_ = other.id_;

    other.pool_ = nullptr;
    other.id_ = kInvalidBlockId;
    return *this;
}

// 【作用】主动退卡：如果当前持有有效块，立刻 Unpin(-1) 并将自己重置为空卡。
// 【入参】无。
// 【返回】无。
void BlockGuard::Reset() noexcept {
    if (Valid()) {
        pool_->Unpin(id_);
        pool_ = nullptr;
        id_ = kInvalidBlockId;
    }
}

// 【作用】获取当前托管物理块的可读写数据首地址。
// 【入参】无。
// 【返回】有效返回 pool_->GetBlockPtr(id_)；空卡返回 nullptr。
uint8_t* BlockGuard::Data() noexcept {
    if (Valid()) {
        return pool_->GetBlockPtr(id_);
    }
    return nullptr;
}

// 【作用】Data() 的 const 只读重载版本。
// 【入参】无。
// 【返回】有效返回只读首地址；空卡返回 nullptr。
const uint8_t* BlockGuard::Data() const noexcept {
    if (Valid()) {
        return pool_->GetBlockPtr(id_);
    }
    return nullptr;
}

// 【作用】获取当前托管物理块的可用字节数。
// 【入参】无。
// 【返回】有效返回 pool_->BlockSize()；空卡返回 0。
size_t BlockGuard::Size() const noexcept {
    if (Valid()) {
        return pool_->BlockSize();
    }
    return 0;
}

}  // namespace flex_kv
