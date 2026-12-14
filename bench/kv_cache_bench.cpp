#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "flex_kv/block_pool.h"
#include "flex_kv/disk_tier.h"
#include "flex_kv/prefix_kv_cache.h"
#include "flex_kv/sharded_lru_cache.h"

namespace {

using Clock = std::chrono::steady_clock;

// 全局 volatile 汇槽：防止 Release 编译器把无副作用的压测读写优化消除
volatile uint64_t g_bench_sink = 0;

// 【作用】阻止编译器优化掉被压测计算出的数值结果。
// 【入参】value: 需要保留的计算结果。
// 【返回】无。
inline void DoNotOptimize(uint64_t value) noexcept {
    g_bench_sink = g_bench_sink ^ value;
}

// 【作用】计算已排序延迟样本数组的指定百分位数（如 P50、P99）。
// 【入参】sorted_ns: 升序排列的单次耗时样本（纳秒）；percentile: 目标百分位(0.0 ~ 100.0)。
// 【返回】对应百分位的延迟值（纳秒）。
double PercentileNs(const std::vector<double>& sorted_ns, double percentile) {
    if (sorted_ns.empty()) {
        return 0.0;
    }
    const double rank = (percentile / 100.0) * static_cast<double>(sorted_ns.size() - 1);
    const size_t idx = static_cast<size_t>(rank);
    return sorted_ns[std::min(idx, sorted_ns.size() - 1)];
}

// 【作用】实验 1：对比定长内存池 BlockPool 与系统堆 malloc/free 在不同块尺寸下的分配回收吞吐。
// 【入参】block_size: 单块字节数；iterations: 总分配-写入-回收轮次。
// 【返回】无（直接打印对比表格行）。
void RunBlockPoolVsMalloc(size_t block_size, size_t iterations) {
    constexpr size_t kBatchSize = 64;
    const size_t rounds = iterations / kBatchSize;

    // 1. 预热并测试 BlockPool（批量借出 + 摸首尾字节 + 批量归还，模拟真实块周转）
    flex_kv::BlockPool pool(block_size, kBatchSize * 2);
    std::vector<flex_kv::BlockId> ids(kBatchSize);
    for (size_t w = 0; w < 200; ++w) {
        for (size_t j = 0; j < kBatchSize; ++j) {
            ids[j] = *pool.Allocate();
            uint8_t* p = pool.GetBlockPtr(ids[j]);
            p[0] = static_cast<uint8_t>(j);
            p[block_size - 1] = static_cast<uint8_t>(w);
        }
        for (size_t j = 0; j < kBatchSize; ++j) {
            pool.Deallocate(ids[j]);
        }
    }

    uint64_t pool_acc = 0;
    const auto pool_t0 = Clock::now();
    for (size_t r = 0; r < rounds; ++r) {
        for (size_t j = 0; j < kBatchSize; ++j) {
            const auto id = *pool.Allocate();
            ids[j] = id;
            uint8_t* p = pool.GetBlockPtr(id);
            p[0] = static_cast<uint8_t>(r + j);
            p[block_size - 1] = static_cast<uint8_t>(j);
            pool_acc += p[0];
        }
        for (size_t j = 0; j < kBatchSize; ++j) {
            pool.Deallocate(ids[j]);
        }
    }
    const auto pool_t1 = Clock::now();
    DoNotOptimize(pool_acc);

    // 2. 预热并测试系统堆 malloc / free（完全一致的批量周转与首尾字节触摸）
    std::vector<uint8_t*> ptrs(kBatchSize, nullptr);
    for (size_t w = 0; w < 200; ++w) {
        for (size_t j = 0; j < kBatchSize; ++j) {
            ptrs[j] = static_cast<uint8_t*>(std::malloc(block_size));
            ptrs[j][0] = static_cast<uint8_t>(j);
            ptrs[j][block_size - 1] = static_cast<uint8_t>(w);
        }
        for (size_t j = 0; j < kBatchSize; ++j) {
            std::free(ptrs[j]);
        }
    }

    uint64_t malloc_acc = 0;
    const auto malloc_t0 = Clock::now();
    for (size_t r = 0; r < rounds; ++r) {
        for (size_t j = 0; j < kBatchSize; ++j) {
            uint8_t* p = static_cast<uint8_t*>(std::malloc(block_size));
            ptrs[j] = p;
            p[0] = static_cast<uint8_t>(r + j);
            p[block_size - 1] = static_cast<uint8_t>(j);
            malloc_acc += p[0];
        }
        for (size_t j = 0; j < kBatchSize; ++j) {
            std::free(ptrs[j]);
        }
    }
    const auto malloc_t1 = Clock::now();
    DoNotOptimize(malloc_acc);

    const double total_ops = static_cast<double>(rounds * kBatchSize);
    const double pool_ns =
        std::chrono::duration<double, std::nano>(pool_t1 - pool_t0).count() / total_ops;
    const double malloc_ns =
        std::chrono::duration<double, std::nano>(malloc_t1 - malloc_t0).count() / total_ops;
    const double pool_mops = 1000.0 / pool_ns;
    const double malloc_mops = 1000.0 / malloc_ns;
    const double speedup = malloc_ns / pool_ns;

    std::cout << std::left << std::setw(10) << (std::to_string(block_size / 1024) + " KB")
              << std::right << std::fixed << std::setprecision(1)
              << std::setw(12) << pool_ns << " ns"
              << std::setw(12) << malloc_ns << " ns"
              << std::setw(12) << std::setprecision(2) << pool_mops << " M/s"
              << std::setw(12) << malloc_mops << " M/s"
              << std::setw(10) << speedup << "x\n";
}

struct ShardBenchStats {
    double qps_mops = 0.0;
    double avg_ns = 0.0;
    double p50_ns = 0.0;
    double p99_ns = 0.0;
};

// 【作用】对指定分片数与线程数的 ShardedLRUCache 执行高并发混合读写（80% Get / 20% Put）压测。
// 【入参】num_shards: 分片数(1 或 64)；num_threads: 并发线程数；ops_per_thread: 每线程操作次数。
// 【返回】吞吐(M ops/s)与延迟统计(avg / P50 / P99)。
ShardBenchStats BenchShardedCache(size_t num_shards, size_t num_threads, size_t ops_per_thread) {
    constexpr size_t kBlockSize = 256;
    constexpr size_t kTotalBlocks = 4096;
    constexpr size_t kKeySpace = 4096;
    constexpr size_t kSampleMask = 63;  // 每 64 次抽样 1 次延迟，降低计时器本身开销

    flex_kv::ShardedLRUCache cache(kBlockSize, kTotalBlocks, num_shards);

    // 预生成全部 Key 与测试载荷，避免压测计时内混入字符串拼接开销
    std::vector<std::string> keys(kKeySpace);
    for (size_t i = 0; i < kKeySpace; ++i) {
        keys[i] = "kv_bench_key_" + std::to_string(i);
    }
    std::vector<uint8_t> payload(kBlockSize, 0x5A);

    // 预热填充缓存至热态
    for (size_t i = 0; i < kKeySpace; ++i) {
        payload[0] = static_cast<uint8_t>(i & 0xFFu);
        cache.Put(keys[i], payload.data(), payload.size());
    }

    std::atomic<size_t> ready_count{0};
    std::atomic<bool> start_flag{false};
    std::vector<std::vector<double>> per_thread_samples(num_threads);
    std::vector<std::thread> threads;
    threads.reserve(num_threads);

    for (size_t t = 0; t < num_threads; ++t) {
        threads.emplace_back([&, t]() {
            std::mt19937 rng(static_cast<uint32_t>(10007u + t * 97u));
            std::vector<uint8_t> local_val(kBlockSize, static_cast<uint8_t>(t + 1));
            auto& samples = per_thread_samples[t];
            samples.reserve(ops_per_thread / (kSampleMask + 1) + 1);
            uint64_t acc = 0;

            ready_count.fetch_add(1, std::memory_order_release);
            while (!start_flag.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }

            for (size_t i = 0; i < ops_per_thread; ++i) {
                const uint32_t r = rng();
                const size_t key_idx = static_cast<size_t>(r % kKeySpace);
                const bool is_read = ((r >> 16) % 100) < 80;
                const bool sample = ((i & kSampleMask) == 0);

                Clock::time_point op_t0{};
                if (sample) {
                    op_t0 = Clock::now();
                }

                if (is_read) {
                    auto res = cache.Get(keys[key_idx]);
                    if (res) {
                        acc += res.Data()[0];
                    }
                } else {
                    local_val[0] = static_cast<uint8_t>(i & 0xFFu);
                    cache.Put(keys[key_idx], local_val.data(), local_val.size());
                }

                if (sample) {
                    const auto op_t1 = Clock::now();
                    samples.push_back(
                        std::chrono::duration<double, std::nano>(op_t1 - op_t0).count());
                }
            }
            DoNotOptimize(acc);
        });
    }

    while (ready_count.load(std::memory_order_acquire) < num_threads) {
        std::this_thread::yield();
    }

    const auto t0 = Clock::now();
    start_flag.store(true, std::memory_order_release);
    for (auto& th : threads) {
        th.join();
    }
    const auto t1 = Clock::now();

    const double elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    const double total_ops = static_cast<double>(num_threads * ops_per_thread);

    std::vector<double> all_samples;
    for (const auto& s : per_thread_samples) {
        all_samples.insert(all_samples.end(), s.begin(), s.end());
    }
    std::sort(all_samples.begin(), all_samples.end());

    ShardBenchStats stats{};
    stats.qps_mops = (total_ops / elapsed_sec) / 1e6;
    stats.avg_ns = (elapsed_sec * 1e9) / (total_ops / static_cast<double>(num_threads));
    stats.p50_ns = PercentileNs(all_samples, 50.0);
    stats.p99_ns = PercentileNs(all_samples, 99.0);
    return stats;
}

// 【作用】实验 3：模拟 RAG 热门文档与多轮对话场景，实测 PrefixKVCache Token 复用率与匹配耗时。
// 【入参】无。
// 【返回】无（直接打印压测指标）。
void RunPrefixReuseBenchmark() {
    constexpr size_t kTokensPerBlock = 16;
    constexpr size_t kBlockBytes = 4096;  // 4KB/块模拟压缩后的块 KV
    constexpr size_t kTotalBlocks = 4096;
    constexpr size_t kHotDocs = 10;
    constexpr size_t kDocBlocks = 16;     // 每篇热门知识文档 256 Tokens（16 块）
    constexpr size_t kUserQueries = 2000;

    flex_kv::PrefixKVCache prefix_cache(kTokensPerBlock, kBlockBytes, kTotalBlocks, 64);

    // 构造 10 篇热门 RAG 共享文档前缀并预先写入缓存
    std::vector<std::vector<flex_kv::TokenId>> doc_prefixes(kHotDocs);
    std::vector<std::vector<uint8_t>> dummy_kv(kDocBlocks, std::vector<uint8_t>(kBlockBytes, 0x3C));
    for (size_t d = 0; d < kHotDocs; ++d) {
        doc_prefixes[d].resize(kDocBlocks * kTokensPerBlock);
        for (size_t i = 0; i < doc_prefixes[d].size(); ++i) {
            doc_prefixes[d][i] = static_cast<flex_kv::TokenId>(100000 + d * 1000 + i);
        }
        prefix_cache.InsertPrefix(doc_prefixes[d], dummy_kv);
    }

    // 构造 2000 条模拟用户请求：共享 256 Tokens 热门文档前缀 + 64 Tokens 独立用户问题后缀
    std::mt19937 rng(20261214u);
    std::vector<std::vector<flex_kv::TokenId>> queries(kUserQueries);
    for (size_t q = 0; q < kUserQueries; ++q) {
        const size_t doc_id = rng() % kHotDocs;
        queries[q] = doc_prefixes[doc_id];
        for (size_t s = 0; s < 64; ++s) {
            queries[q].push_back(static_cast<flex_kv::TokenId>(500000 + q * 100 + s));
        }
    }

    std::vector<double> latencies_ns;
    latencies_ns.reserve(kUserQueries);
    uint64_t total_matched_blocks = 0;

    const auto t0 = Clock::now();
    for (size_t q = 0; q < kUserQueries; ++q) {
        const auto q0 = Clock::now();
        auto match = prefix_cache.MatchPrefix(queries[q]);
        const auto q1 = Clock::now();
        total_matched_blocks += match.matched_blocks;
        latencies_ns.push_back(std::chrono::duration<double, std::nano>(q1 - q0).count());
    }
    const auto t1 = Clock::now();
    DoNotOptimize(total_matched_blocks);

    std::sort(latencies_ns.begin(), latencies_ns.end());
    const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double avg_us = (total_ms * 1000.0) / static_cast<double>(kUserQueries);
    const double p99_us = PercentileNs(latencies_ns, 99.0) / 1000.0;

    std::cout << "  场景配置       : " << kHotDocs << " 篇热门文档 (每篇 256 Tokens) + "
              << kUserQueries << " 次用户请求 (每次 320 Tokens)\n"
              << "  总命中前缀块数 : " << total_matched_blocks << " 块\n"
              << "  实测 Token 复用率: " << std::fixed << std::setprecision(2)
              << (prefix_cache.TokenReuseRate() * 100.0) << " %\n"
              << "  MatchPrefix 平均耗时: " << avg_us << " us | P99: " << p99_us << " us\n";
}

// 【作用】实验 4：实测 DiskTier 异步落盘吞吐、BloomFilter 零磁盘 I/O 拦截率与冷读耗时对比。
// 【入参】无。
// 【返回】无（测试结束后自动清理临时数据文件）。
void RunDiskTierBloomBenchmark() {
    const std::filesystem::path temp_file =
        std::filesystem::temp_directory_path() / "flex_kv_bench_disk_tier.bin";
    std::error_code ec;
    std::filesystem::remove(temp_file, ec);

    constexpr size_t kColdKeys = 2000;
    constexpr size_t kValBytes = 4096;
    constexpr size_t kAbsentQueries = 90000;
    constexpr size_t kPresentQueries = 1000;

    std::vector<std::string> existing_keys(kColdKeys);
    for (size_t i = 0; i < kColdKeys; ++i) {
        existing_keys[i] = "cold_kv_block_" + std::to_string(i);
    }
    std::vector<std::string> absent_keys(kAbsentQueries);
    for (size_t i = 0; i < kAbsentQueries; ++i) {
        absent_keys[i] = "non_existent_cold_key_" + std::to_string(i);
    }

    {
        flex_kv::DiskTier disk(temp_file.string(), kColdKeys * 2, 0.01);

        // 1. 异步写入 2000 个 4KB 冷块并 Flush 落盘
        const auto w0 = Clock::now();
        for (size_t i = 0; i < kColdKeys; ++i) {
            std::vector<uint8_t> val(kValBytes, static_cast<uint8_t>(i & 0xFFu));
            disk.AsyncPut(existing_keys[i], std::move(val));
        }
        disk.Flush();
        const auto w1 = Clock::now();

        const double write_sec = std::chrono::duration<double>(w1 - w0).count();
        const double total_mb =
            static_cast<double>(kColdKeys * kValBytes) / (1024.0 * 1024.0);
        const double write_mb_s = total_mb / write_sec;

        // 2. 90,000 次不存在的冷键点查（检验 BloomFilter 零磁盘 I/O 拦截效果）
        uint64_t miss_acc = 0;
        const auto b0 = Clock::now();
        for (size_t i = 0; i < kAbsentQueries; ++i) {
            auto res = disk.Get(absent_keys[i]);
            if (res.has_value()) {
                ++miss_acc;
            }
        }
        const auto b1 = Clock::now();
        DoNotOptimize(miss_acc);

        const uint64_t bloom_rejects = disk.BloomRejectCount();
        const double bloom_reject_rate =
            (static_cast<double>(bloom_rejects) / static_cast<double>(kAbsentQueries)) * 100.0;
        const double bloom_avg_ns =
            std::chrono::duration<double, std::nano>(b1 - b0).count() /
            static_cast<double>(kAbsentQueries);

        // 3. 1,000 次真实磁盘读回 + CRC32 校验耗时
        uint64_t hit_acc = 0;
        const auto r0 = Clock::now();
        for (size_t i = 0; i < kPresentQueries; ++i) {
            auto res = disk.Get(existing_keys[i % kColdKeys]);
            if (res.has_value() && !res->empty()) {
                hit_acc += (*res)[0];
            }
        }
        const auto r1 = Clock::now();
        DoNotOptimize(hit_acc);

        const double disk_read_us =
            std::chrono::duration<double, std::micro>(r1 - r0).count() /
            static_cast<double>(kPresentQueries);
        const double bloom_vs_disk_speedup = (disk_read_us * 1000.0) / bloom_avg_ns;

        std::cout << "  异步落盘 + Sync 吞吐 : " << std::fixed << std::setprecision(1)
                  << write_mb_s << " MB/s (" << kColdKeys << " x 4KB = "
                  << std::setprecision(2) << total_mb << " MB)\n"
                  << "  不存在键冷点查拦截   : " << bloom_rejects << " / " << kAbsentQueries
                  << " (" << std::setprecision(2) << bloom_reject_rate
                  << " % 零磁盘 I/O 拦截)\n"
                  << "  布隆拦截平均耗时     : " << std::setprecision(1) << bloom_avg_ns
                  << " ns | 真实读盘+CRC32 耗时: " << disk_read_us << " us ("
                  << std::setprecision(1) << bloom_vs_disk_speedup << "x 提速)\n";
    }

    std::filesystem::remove(temp_file, ec);
}

}  // namespace

int main() {
    std::cout << "========================================================================\n"
              << "          FlexKVCache Release Performance Benchmark Report              \n"
              << "========================================================================\n";
    std::cout << "Hardware Concurrency : " << std::thread::hardware_concurrency() << " threads\n\n";

    std::cout << "[实验 1] 定长内存池 BlockPool vs 系统堆 malloc/free (批量 64 块高频周转)\n";
    std::cout << "------------------------------------------------------------------------\n";
    std::cout << std::left << std::setw(10) << "BlockSize"
              << std::right << std::setw(15) << "BlockPool"
              << std::setw(15) << "malloc/free"
              << std::setw(16) << "Pool QPS"
              << std::setw(16) << "malloc QPS"
              << std::setw(11) << "Speedup\n";
    RunBlockPoolVsMalloc(4 * 1024, 320000);
    RunBlockPoolVsMalloc(16 * 1024, 160000);
    RunBlockPoolVsMalloc(64 * 1024, 80000);

    std::cout << "\n[实验 2] 64 分片 ShardedLRUCache vs 1 分片全局锁 (80% Get / 20% Put)\n";
    std::cout << "------------------------------------------------------------------------\n";
    std::cout << std::left << std::setw(9) << "Threads"
              << std::right << std::setw(14) << "1-Shard QPS"
              << std::setw(15) << "64-Shard QPS"
              << std::setw(10) << "Speedup"
              << std::setw(14) << "1-Sh P99"
              << std::setw(14) << "64-Sh P99\n";
    const std::vector<size_t> thread_counts = {1, 4, 8, 16};
    for (size_t t : thread_counts) {
        const size_t ops_per_thread = 200000;
        const auto single = BenchShardedCache(1, t, ops_per_thread);
        const auto sharded = BenchShardedCache(64, t, ops_per_thread);
        const double speedup = sharded.qps_mops / single.qps_mops;
        std::cout << std::left << std::setw(9) << t
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(10) << single.qps_mops << " M/s"
                  << std::setw(11) << sharded.qps_mops << " M/s"
                  << std::setw(9) << speedup << "x"
                  << std::setw(11) << std::setprecision(0) << single.p99_ns << " ns"
                  << std::setw(11) << sharded.p99_ns << " ns\n";
    }

    std::cout << "\n[实验 3] PrefixKVCache RAG 热门文档前缀复用压测\n";
    std::cout << "------------------------------------------------------------------------\n";
    RunPrefixReuseBenchmark();

    std::cout << "\n[实验 4] DiskTier 异步落盘与 BloomFilter 零磁盘 I/O 防穿透压测\n";
    std::cout << "------------------------------------------------------------------------\n";
    RunDiskTierBloomBenchmark();

    std::cout << "\n========================================================================\n";
    return 0;
}
