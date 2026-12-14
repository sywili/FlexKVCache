# FlexKVCache

高性能、跨平台 **C++17 分层前缀 KV 缓存存储引擎**（Windows / Linux）。  
借鉴大模型推理场景下的定长分块与前缀复用（Prefix Caching）思想，从零独立实现零碎片内存池、原子引用计数守卫、64 分片高并发 LRU 缓存、块级链式哈希前缀复用与异步持久化落盘层。

## 架构概览

```text
PrefixKVCache（块级链式哈希前缀复用：FNV-1a 64-bit / 零拷贝共享 / 复用率统计）
       │
       ▼
ShardedLRUCache（L1 内存层：64 个 alignas(64) 独立分片锁 / O(1) LRU / 无死锁跨分片淘汰）
       │                                    │
       ▼                                    ▼ EvictCallback（冷块淘汰异步落盘）
BlockPool + BlockGuard                 DiskTier（L2 磁盘层：生产者-消费者异步写盘）
 ├─ 64B 对齐 Arena + FreeList           ├─ inflight_ + 单调 seq：入队立即可读、防覆盖误删
 ├─ Double-Free 防护                    ├─ BloomFilter：最优 m/k 双哈希，零磁盘 I/O 拦截不存在键
 └─ 原子 Pin/Unpin (CAS 防下溢)         ├─ 16B 小端二进制帧 + IEEE 802.3 CRC32 损坏校验
                                        └─ Pimpl 跨平台随机读写（OVERLAPPED / pread）+ 断电扫描 Truncate 恢复
```

## 核心模块与特性

- **定长零碎片内存池（`BlockPool`）**：使用 C++17 `::operator new(..., std::align_val_t{64})` 一次性开辟 64 字节对齐连续 `Arena`，以 `BlockId` 与 `FreeList` 实现 $O(1)$ 分配/回收与 Double-Free 拦截，避免频繁堆分配与缓存行伪共享。
- **原子引用计数与 RAII 守卫（`BlockGuard`）**：每块独立维护 `std::atomic<uint32_t>` 引用计数，`Unpin` 采用无锁 CAS 循环防止无符号下溢；完整实现 Rule of Five，保障在用物理块绝不被并发淘汰或覆写。
- **64 分片高并发 LRU 缓存（`ShardedLRUCache`）**：64 个 `alignas(64)` 独立分片消除全局锁竞争与伪共享；内部以 `unordered_map + std::list::splice` 实现严格 $O(1)$ 查找与热度更新；池满时释放本分片锁后再跨分片借淘，从结构上杜绝 AB-BA 死锁。
- **块级链式哈希前缀复用（`PrefixKVCache`）**：通过确定性 64 位 FNV-1a 链式哈希 $H_i = \text{Hash}(H_{i-1}, \text{Block}_i)$ 严格编码有序上下文前缀，多并发请求通过 `BlockGuard` 零拷贝共享热门前缀块。
- **布隆过滤器与异步落盘层（`BloomFilter` + `DiskTier`）**：
  - 按预期键数与误判率动态计算最优位宽 $m$ 与哈希数 $k$，基于双哈希拦截冷点查实现零磁盘 I/O 拒收；
  - 后台工作线程在锁外打包写入 `[16B RecordHeader | Key | Value]`（显式小端编码 + CRC32），配合 `inflight_` 与单调序号 `seq` 兼顾提交立即可读与并发覆盖安全；
  - 启动时顺序扫描追加日志重建内存索引与布隆过滤器，并自动 `Truncate` 截断尾部断电残缺数据。

## 构建与测试

### 环境要求
- C++17 编译器（MSVC 2022 / GCC 9+ / Clang 10+）
- CMake 3.16+
- GoogleTest（通过 CMake `FetchContent` 自动拉取）

### 编译并运行单元测试（默认开启 AddressSanitizer）

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build --config Debug
ctest --test-dir build -C Debug --output-on-failure
```

当前状态：**37 / 37 GoogleTest 单元测试在 MSVC `/W4` + AddressSanitizer 下 100% 通过、0 编译警告**。

## 开发进度

- [x] **第 0 关**：CMake + GoogleTest + ASan 跨平台工程底座
- [x] **第 1 关**：64B 对齐定长内存池 `BlockPool`（Arena + FreeList）
- [x] **第 2 关**：原子 `Pin/Unpin` 与 Rule-of-Five RAII 守卫 `BlockGuard`
- [x] **第 3 关**：64 分片高并发 `ShardedLRUCache`（含 16 线程并发压测）
- [x] **第 4 关**：块级链式哈希前缀复用 `PrefixKVCache`
- [x] **第 5 关**：冷热分层异步落盘 `DiskTier`（`BloomFilter` + CRC32 + 断电扫描恢复）
- [ ] **第 6 关**：Release 模式 Google Benchmark 压测与性能剖析调优
