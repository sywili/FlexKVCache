#include "flex_kv/bloom_filter.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace flex_kv {

namespace {

// FNV-1a 64 位哈希专用质数与偏置常量
inline constexpr uint64_t kFnvOffsetBasis64 = 14695981039346656037ULL;
inline constexpr uint64_t kFnvPrime64 = 1099511628211ULL;
inline constexpr uint64_t kSecondHashSeed64 = 0x9E3779B97F4A7C15ULL;

}  // namespace

// 【作用】按预期元素数与目标误判率计算最优位数组大小与哈希次数，并分配清零位数组。
// 【入参】expected_items: 预期插入元素数量(>0)；false_positive_rate: 目标误判率(0.0~1.0开区间)。
// 【返回】无（参数非法时抛出 std::invalid_argument）。
BloomFilter::BloomFilter(size_t expected_items, double false_positive_rate)
    : bit_count_(0), hash_count_(0) {
    if (expected_items == 0 || false_positive_rate <= 0.0 || false_positive_rate >= 1.0) {
        throw std::invalid_argument("BloomFilter: expected_items must be > 0 and false_positive_rate in (0, 1)");
    }

    // 1. 先转成 double，避免无符号数取负回绕及整数除法截断
    const double n = static_cast<double>(expected_items);
    const double ln2 = std::log(2.0);

    // 2. 按最优公式计算总比特数 m = ceil(-n * ln(p) / (ln2)^2)，保底至少 64 位
    const double raw_bits = std::ceil(-n * std::log(false_positive_rate) / (ln2 * ln2));
    bit_count_ = std::max<size_t>(64, static_cast<size_t>(raw_bits));

    // 3. 按最优公式计算哈希次数 k = round((m / n) * ln2)，保底至少 1 次
    const double raw_hashes = std::round((static_cast<double>(bit_count_) / n) * ln2);
    hash_count_ = std::max<size_t>(1, static_cast<size_t>(raw_hashes));

    bits_.assign((bit_count_ + 7) / 8, 0);
}

// 【作用】向布隆过滤器中插入一个键，使用双哈希点亮对应的 k 个比特位。
// 【入参】key: 待写入的字符串键。
// 【返回】无。
void BloomFilter::Add(const std::string& key) {
    const uint64_t h1 = Hash1(key);
    const uint64_t h2 = Hash2(key);
    for (size_t i = 0; i < hash_count_; ++i) {
        const uint64_t bit_idx = (h1 + i * h2) % bit_count_;
        const size_t byte_idx = static_cast<size_t>(bit_idx / 8);
        const uint8_t bit_offset = static_cast<uint8_t>(bit_idx % 8);
        bits_[byte_idx] |= static_cast<uint8_t>(1u << bit_offset);
    }
}

// 【作用】判断一个键是否可能存在于集合中（返回 false 一定不存在，返回 true 可能误判）。
// 【入参】key: 待查询的字符串键。
// 【返回】全部 k 个比特位均为 1 时返回 true，否则返回 false。
bool BloomFilter::MightContain(const std::string& key) const {
    const uint64_t h1 = Hash1(key);
    const uint64_t h2 = Hash2(key);
    for (size_t i = 0; i < hash_count_; ++i) {
        const uint64_t bit_idx = (h1 + i * h2) % bit_count_;
        const size_t byte_idx = static_cast<size_t>(bit_idx / 8);
        const uint8_t bit_offset = static_cast<uint8_t>(bit_idx % 8);
        if ((bits_[byte_idx] & static_cast<uint8_t>(1u << bit_offset)) == 0) {
            return false;
        }
    }
    return true;
}

// 【作用】清空布隆过滤器中的所有比特位，保持容量参数不变。
// 【入参】无。
// 【返回】无。
void BloomFilter::Clear() noexcept {
    std::fill(bits_.begin(), bits_.end(), static_cast<uint8_t>(0));
}

// 【作用】获取位数组的总比特数 m。
// 【入参】无。
// 【返回】总比特数 bit_count_。
size_t BloomFilter::BitCount() const noexcept {
    return bit_count_;
}

// 【作用】获取双哈希探测使用的哈希函数个数 k。
// 【入参】无。
// 【返回】哈希次数 hash_count_。
size_t BloomFilter::HashCount() const noexcept {
    return hash_count_;
}

// 【作用】获取底层位数组占用的字节数。
// 【入参】无。
// 【返回】字节数组长度 bits_.size()。
size_t BloomFilter::ByteSize() const noexcept {
    return bits_.size();
}

// 【作用】计算第一个 64 位非加密哈希值（FNV-1a 64 位标准偏置）。
// 【入参】key: 待计算哈希的字符串键。
// 【返回】64 位无符号哈希值。
uint64_t BloomFilter::Hash1(const std::string& key) noexcept {
    uint64_t h = kFnvOffsetBasis64;
    for (unsigned char ch : key) {
        h ^= static_cast<uint64_t>(ch);
        h *= kFnvPrime64;
    }
    return h;
}

// 【作用】计算第二个 64 位独立哈希步长（不同种子并强制最低位为 1 保证奇数）。
// 【入参】key: 待计算哈希的字符串键。
// 【返回】64 位无符号奇数哈希值。
uint64_t BloomFilter::Hash2(const std::string& key) noexcept {
    uint64_t h = kSecondHashSeed64;
    for (unsigned char ch : key) {
        h ^= static_cast<uint64_t>(ch);
        h *= kFnvPrime64;
    }
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33;
    return h | 1ULL;
}

}  // namespace flex_kv