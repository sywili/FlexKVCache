#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace flex_kv {

// 第 5A 关：轻量布隆过滤器（内部不加锁，由上层 DiskTier 负责线程同步）
class BloomFilter {
public:
    // 【作用】按预期元素数与目标误判率计算最优位数组大小与哈希次数，并分配清零位数组。
    // 【入参】expected_items: 预期插入元素数量(>0)；false_positive_rate: 目标误判率(0.0~1.0开区间，默认0.01)。
    // 【返回】无（参数非法时抛出 std::invalid_argument）。
    explicit BloomFilter(size_t expected_items, double false_positive_rate = 0.01);

    // 【作用】向布隆过滤器中插入一个键，使用双哈希点亮对应的 k 个比特位。
    // 【入参】key: 待写入的字符串键。
    // 【返回】无。
    void Add(const std::string& key);

    // 【作用】判断一个键是否可能存在于集合中（返回 false 一定不存在，返回 true 可能误判）。
    // 【入参】key: 待查询的字符串键。
    // 【返回】全部 k 个比特位均为 1 时返回 true，否则返回 false。
    bool MightContain(const std::string& key) const;

    // 【作用】清空布隆过滤器中的所有比特位，保持容量参数不变。
    // 【入参】无。
    // 【返回】无。
    void Clear() noexcept;

    // 【作用】获取位数组的总比特数 m。
    // 【入参】无。
    // 【返回】总比特数 bit_count_。
    size_t BitCount() const noexcept;

    // 【作用】获取双哈希探测使用的哈希函数个数 k。
    // 【入参】无。
    // 【返回】哈希次数 hash_count_。
    size_t HashCount() const noexcept;

    // 【作用】获取底层位数组占用的字节数。
    // 【入参】无。
    // 【返回】字节数组长度 bits_.size()。
    size_t ByteSize() const noexcept;

private:
    // 【作用】计算第一个 64 位非加密哈希值（FNV-1a 64 位标准偏置）。
    // 【入参】key: 待计算哈希的字符串键。
    // 【返回】64 位无符号哈希值。
    static uint64_t Hash1(const std::string& key) noexcept;

    // 【作用】计算第二个 64 位独立哈希步长（不同种子并强制最低位为 1 保证奇数）。
    // 【入参】key: 待计算哈希的字符串键。
    // 【返回】64 位无符号奇数哈希值。
    static uint64_t Hash2(const std::string& key) noexcept;

    size_t bit_count_ = 0;        // 位数组总比特数 m
    size_t hash_count_ = 0;       // 双哈希探测次数 k
    std::vector<uint8_t> bits_;   // 按字节紧凑存放的位数组，大小为 (bit_count_ + 7) / 8
};

}  // namespace flex_kv