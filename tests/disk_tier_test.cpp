#include "flex_kv/disk_tier.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace flex_kv {
namespace {

// 测试用 RAII 临时数据文件守卫：放在系统临时目录，用例结束自动删除
class TempDiskFile {
public:
    // 【作用】在系统临时目录下生成唯一测试文件路径，并提前清理同名残留文件。
    // 【入参】tag: 区分不同测试用例的标识字符串。
    // 【返回】无。
    explicit TempDiskFile(const std::string& tag) {
        static std::atomic<uint64_t> counter{0};
        const uint64_t id = counter.fetch_add(1, std::memory_order_relaxed);
        path_ = std::filesystem::temp_directory_path() /
                ("flex_kv_disk_tier_" + tag + "_" + std::to_string(id) + ".dat");
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }

    // 【作用】析构时自动删除临时测试文件，避免污染系统临时目录。
    // 【入参】无。
    // 【返回】无。
    ~TempDiskFile() {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }

    // 【作用】返回临时文件的 UTF-8/窄字符路径字符串。
    // 【入参】无。
    // 【返回】文件路径字符串。
    std::string Path() const { return path_.string(); }

private:
    std::filesystem::path path_;  // 临时数据文件的完整文件系统路径
};

// 【作用】构造指定长度并带确定性字节模式的测试载荷。
// 【入参】size: 字节长度；seed: 起始字节种子。
// 【返回】填充好的字节数组。
std::vector<uint8_t> MakePayload(size_t size, uint8_t seed) {
    std::vector<uint8_t> out(size);
    for (size_t i = 0; i < size; ++i) {
        out[i] = static_cast<uint8_t>((seed + i * 31u) & 0xFFu);
    }
    return out;
}

TEST(DiskTierTest, AsyncPutFlushAndReadBack) {
    TempDiskFile tmp("async_put_read_back");
    DiskTier tier(tmp.Path(), 1000, 0.01);

    const auto payload_a = MakePayload(256, 0x11);
    const auto payload_b = MakePayload(1024, 0x22);
    const auto payload_a_v2 = MakePayload(512, 0x33);

    tier.AsyncPut("kvblk:alpha", payload_a);
    tier.AsyncPut("kvblk:beta", payload_b);
    tier.AsyncPut("kvblk:alpha", payload_a_v2);
    tier.Flush();

    EXPECT_EQ(tier.DiskKeyCount(), 2u);

    auto got_a = tier.Get("kvblk:alpha");
    ASSERT_TRUE(got_a.has_value());
    EXPECT_EQ(*got_a, payload_a_v2);

    auto got_b = tier.Get("kvblk:beta");
    ASSERT_TRUE(got_b.has_value());
    EXPECT_EQ(*got_b, payload_b);
}

TEST(DiskTierTest, InflightReadBeforeFlushSucceeds) {
    TempDiskFile tmp("inflight_read");
    DiskTier tier(tmp.Path(), 1000, 0.01);

    constexpr size_t kBatch = 64;
    std::vector<std::vector<uint8_t>> expected;
    expected.reserve(kBatch);

    for (size_t i = 0; i < kBatch; ++i) {
        expected.push_back(MakePayload(4096, static_cast<uint8_t>(i)));
        tier.AsyncPut("inflight_key_" + std::to_string(i), expected.back());
    }

    // 不调用 Flush() 直接立刻读回，在途缓冲 inflight_ 与已落盘记录都必须立即可读
    for (size_t i = 0; i < kBatch; ++i) {
        auto got = tier.Get("inflight_key_" + std::to_string(i));
        ASSERT_TRUE(got.has_value()) << "missing key at index " << i;
        EXPECT_EQ(*got, expected[i]);
    }

    tier.Flush();
    EXPECT_EQ(tier.DiskKeyCount(), kBatch);
}

TEST(DiskTierTest, BloomFilterRejectsAbsentKeysWithZeroDiskIo) {
    TempDiskFile tmp("bloom_reject");
    DiskTier tier(tmp.Path(), 1000, 0.01);

    for (size_t i = 0; i < 50; ++i) {
        tier.AsyncPut("present_" + std::to_string(i), MakePayload(64, static_cast<uint8_t>(i)));
    }
    tier.Flush();

    constexpr size_t kAbsentQueries = 200;
    for (size_t i = 0; i < kAbsentQueries; ++i) {
        auto got = tier.Get("absent_" + std::to_string(i));
        EXPECT_FALSE(got.has_value());
    }

    // 1% 误判率下，200 次不存在键查询应绝大部分被布隆过滤器直接拦截
    EXPECT_GE(tier.BloomRejectCount(), 180u);
    EXPECT_EQ(tier.CorruptReadCount(), 0u);
}

TEST(DiskTierTest, Crc32DetectsOnDiskDataCorruption) {
    TempDiskFile tmp("crc32_corruption");
    DiskTier tier(tmp.Path(), 1000, 0.01);

    const auto payload = MakePayload(128, 0x5A);
    tier.AsyncPut("corrupt_target", payload);
    tier.Flush();

    // 确认篡改前可正常读回
    auto before = tier.Get("corrupt_target");
    ASSERT_TRUE(before.has_value());
    EXPECT_EQ(*before, payload);

    // 直接打开底层 .dat 文件，翻转最后一个数据字节模拟静默磁盘位翻转
    {
        std::fstream fs(tmp.Path(), std::ios::in | std::ios::out | std::ios::binary);
        ASSERT_TRUE(fs.is_open());
        fs.seekg(0, std::ios::end);
        const std::streamoff file_size = static_cast<std::streamoff>(fs.tellg());
        ASSERT_GT(file_size, 16);

        const std::streamoff target_pos = file_size - 1;
        fs.seekg(target_pos, std::ios::beg);
        char ch = 0;
        fs.read(&ch, 1);
        ASSERT_TRUE(fs.good());

        ch = static_cast<char>(static_cast<uint8_t>(ch) ^ 0xFFu);
        fs.seekp(target_pos, std::ios::beg);
        fs.write(&ch, 1);
        fs.flush();
        ASSERT_TRUE(fs.good());
    }

    auto after = tier.Get("corrupt_target");
    EXPECT_FALSE(after.has_value());
    EXPECT_GE(tier.CorruptReadCount(), 1u);
}

TEST(DiskTierTest, RestartRecoveryRestoresIndexAndBloom) {
    TempDiskFile tmp("restart_recovery");
    const auto val1 = MakePayload(100, 0x10);
    const auto val2 = MakePayload(200, 0x20);
    const auto val3 = MakePayload(300, 0x30);

    uint64_t clean_size = 0;
    {
        DiskTier tier(tmp.Path(), 1000, 0.01);
        tier.AsyncPut("rec_k1", val1);
        tier.AsyncPut("rec_k2", val2);
        tier.AsyncPut("rec_k3", val3);
        tier.Flush();
        EXPECT_EQ(tier.DiskKeyCount(), 3u);
    }

    clean_size = std::filesystem::file_size(tmp.Path());
    ASSERT_GT(clean_size, 0u);

    // 往文件末尾故意追加半条残缺垃圾字节模拟掉电半写
    {
        std::ofstream ofs(tmp.Path(), std::ios::binary | std::ios::app);
        ASSERT_TRUE(ofs.is_open());
        const uint8_t garbage[11] = {0x31, 0x56, 0x4B, 0x46, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x42};
        ofs.write(reinterpret_cast<const char*>(garbage), sizeof(garbage));
        ofs.flush();
    }
    ASSERT_EQ(std::filesystem::file_size(tmp.Path()), clean_size + 11u);

    // 重新打开同一数据文件，验证完好数据全部恢复、残缺尾巴被截断且布隆过滤器生效
    {
        DiskTier recovered(tmp.Path(), 1000, 0.01);
        EXPECT_EQ(recovered.RecoveredKeyCount(), 3u);
        EXPECT_EQ(recovered.DiskKeyCount(), 3u);
        EXPECT_EQ(std::filesystem::file_size(tmp.Path()), clean_size);

        auto g1 = recovered.Get("rec_k1");
        auto g2 = recovered.Get("rec_k2");
        auto g3 = recovered.Get("rec_k3");
        ASSERT_TRUE(g1.has_value());
        ASSERT_TRUE(g2.has_value());
        ASSERT_TRUE(g3.has_value());
        EXPECT_EQ(*g1, val1);
        EXPECT_EQ(*g2, val2);
        EXPECT_EQ(*g3, val3);

        // 验证重启恢复后布隆过滤器也已重建，能直接拦截不存在的 Key
        for (size_t i = 0; i < 50; ++i) {
            EXPECT_FALSE(recovered.Get("never_existed_" + std::to_string(i)).has_value());
        }
        EXPECT_GE(recovered.BloomRejectCount(), 40u);
    }
}

TEST(DiskTierTest, EndToEndL1ShardedCacheEvictionToL2DiskTier) {
    TempDiskFile tmp("l1_evict_to_l2");
    DiskTier disk(tmp.Path(), 1000, 0.01);

    // 构造小容量 L1 分片缓存（仅 4 个物理块、2 个分片），写入 12 个块必然触发冷块淘汰
    ShardedLRUCache l1_cache(/*block_size=*/128, /*total_blocks=*/4, /*num_shards=*/2);
    disk.AttachToCache(l1_cache);

    constexpr size_t kTotalKeys = 12;
    std::vector<std::vector<uint8_t>> payloads;
    payloads.reserve(kTotalKeys);

    for (size_t i = 0; i < kTotalKeys; ++i) {
        payloads.push_back(MakePayload(96, static_cast<uint8_t>(i + 1)));
        ASSERT_TRUE(l1_cache.Put(
            "kv_block_" + std::to_string(i),
            payloads.back().data(),
            payloads.back().size()));
    }

    disk.Flush();

    size_t evicted_and_recovered = 0;
    for (size_t i = 0; i < kTotalKeys; ++i) {
        const std::string key = "kv_block_" + std::to_string(i);
        auto l1_hit = l1_cache.Get(key);
        if (!l1_hit.Valid()) {
            // L1 被淘汰的冷块必须已经自动落盘并可从 L2 DiskTier 精确读回
            auto l2_hit = disk.Get(key);
            ASSERT_TRUE(l2_hit.has_value()) << "evicted key missing from DiskTier: " << key;
            EXPECT_EQ(*l2_hit, payloads[i]);
            ++evicted_and_recovered;
        }
    }

    EXPECT_GE(evicted_and_recovered, kTotalKeys - 4u);
    EXPECT_GE(disk.DiskKeyCount(), kTotalKeys - 4u);
}

}  // namespace
}  // namespace flex_kv