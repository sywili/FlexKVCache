#include "flex_kv/disk_tier.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace flex_kv {

namespace {

// 磁盘记录固定魔数 ("FKV1") 与 16 字节定长记录头大小
inline constexpr uint32_t kRecordMagic = 0x464B5631u;
inline constexpr size_t kRecordHeaderSize = 16;

// 16 字节定长磁盘记录头（显式按小端编解码，避免不同平台结构体对齐差异）
struct RecordHeader {
    uint32_t magic = kRecordMagic;  // 记录魔数，用于快速识别记录边界与损坏
    uint32_t key_len = 0;           // 紧随其后的 Key 字节长度
    uint32_t value_len = 0;         // 紧随 Key 之后的 Value 字节长度
    uint32_t crc32 = 0;             // 覆盖 Key + Value 全部字节的 CRC32 校验码
};

// 【作用】按小端字节序把 32 位无符号整数写入 4 字节缓冲区。
// 【入参】value: 待写入的 32 位整数；out: 至少 4 字节的目标缓冲区指针。
// 【返回】无。
[[maybe_unused]] inline void WriteUint32Le(uint32_t value, uint8_t* out) noexcept {
    out[0] = static_cast<uint8_t>(value & 0xFFu);
    out[1] = static_cast<uint8_t>((value >> 8) & 0xFFu);
    out[2] = static_cast<uint8_t>((value >> 16) & 0xFFu);
    out[3] = static_cast<uint8_t>((value >> 24) & 0xFFu);
}

// 【作用】按小端字节序从 4 字节缓冲区读取 32 位无符号整数。
// 【入参】in: 至少 4 字节的源缓冲区指针。
// 【返回】解析得到的 32 位无符号整数。
[[maybe_unused]] inline uint32_t ReadUint32Le(const uint8_t* in) noexcept {
    return static_cast<uint32_t>(in[0]) |
           (static_cast<uint32_t>(in[1]) << 8) |
           (static_cast<uint32_t>(in[2]) << 16) |
           (static_cast<uint32_t>(in[3]) << 24);
}

// 【作用】将 RecordHeader 显式序列化为固定 16 字节的小端字节流。
// 【入参】hdr: 待序列化的记录头；out: 至少 kRecordHeaderSize 字节的输出缓冲区。
// 【返回】无。
[[maybe_unused]] inline void EncodeHeader(const RecordHeader& hdr, uint8_t* out) noexcept {
    WriteUint32Le(hdr.magic, out);
    WriteUint32Le(hdr.key_len, out + 4);
    WriteUint32Le(hdr.value_len, out + 8);
    WriteUint32Le(hdr.crc32, out + 12);
}

// 【作用】从固定 16 字节的小端字节流反序列化得到 RecordHeader。
// 【入参】in: 至少 kRecordHeaderSize 字节的输入缓冲区；out: 输出记录头引用。
// 【返回】无。
[[maybe_unused]] inline void DecodeHeader(const uint8_t* in, RecordHeader& out) noexcept {
    out.magic = ReadUint32Le(in);
    out.key_len = ReadUint32Le(in + 4);
    out.value_len = ReadUint32Le(in + 8);
    out.crc32 = ReadUint32Le(in + 12);
}

}  // namespace

// 跨平台随机读/追加写文件封装（Windows 使用 CreateFileA/ReadFile/WriteFile，POSIX 使用 open/pread/pwrite）
class DiskTier::PlatformFile {
public:
    // 【作用】打开或创建指定路径的数据文件（若父目录不存在则自动创建）。
    // 【入参】path: 数据文件路径（不能为空）。
    // 【返回】无（路径为空或系统打开文件失败时抛出异常）。
    explicit PlatformFile(const std::string& path) {
        if (path.empty()) {
            throw std::invalid_argument("DiskTier::PlatformFile: file path must not be empty");
        }
        const std::filesystem::path fs_path(path);
        if (fs_path.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(fs_path.parent_path(), ec);
        }
#ifdef _WIN32
        handle_ = ::CreateFileA(
            path.c_str(),
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            nullptr,
            OPEN_ALWAYS,
            FILE_ATTRIBUTE_NORMAL,
            nullptr);
        if (handle_ == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("DiskTier::PlatformFile: CreateFileA failed for " + path);
        }
#else
        fd_ = ::open(path.c_str(), O_RDWR | O_CREAT, 0644);
        if (fd_ < 0) {
            throw std::runtime_error("DiskTier::PlatformFile: open failed for " + path);
        }
#endif
    }

    // 【作用】关闭底层操作系统文件句柄并释放系统资源。
    // 【入参】无。
    // 【返回】无。
    ~PlatformFile() {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE) {
            ::CloseHandle(handle_);
            handle_ = INVALID_HANDLE_VALUE;
        }
#else
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
    }

    PlatformFile(const PlatformFile&) = delete;
    PlatformFile& operator=(const PlatformFile&) = delete;

    // 【作用】将字节缓冲区追加写入文件末尾，并返回本次写入的起始文件偏移量。
    // 【入参】data: 待写入数据首地址；len: 写入字节数；out_offset: 输出写入前的起始偏移（可为空）。
    // 【返回】全部字节写入成功返回 true，失败返回 false。
    bool Append(const uint8_t* data, size_t len, uint64_t* out_offset) {
        std::lock_guard<std::mutex> write_lock(write_mutex_);
        const uint64_t start_offset = FileSize();
        if (out_offset != nullptr) {
            *out_offset = start_offset;
        }
        if (len == 0) {
            return true;
        }
        if (data == nullptr) {
            return false;
        }

        uint64_t cur_offset = start_offset;
        size_t written_total = 0;
        while (written_total < len) {
#ifdef _WIN32
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(cur_offset & 0xFFFFFFFFULL);
            ov.OffsetHigh = static_cast<DWORD>((cur_offset >> 32) & 0xFFFFFFFFULL);
            const DWORD chunk = static_cast<DWORD>(
                std::min<size_t>(len - written_total, 1u << 30));
            DWORD bytes_written = 0;
            if (!::WriteFile(handle_, data + written_total, chunk, &bytes_written, &ov) ||
                bytes_written == 0) {
                return false;
            }
            written_total += static_cast<size_t>(bytes_written);
            cur_offset += static_cast<uint64_t>(bytes_written);
#else
            const ssize_t n = ::pwrite(
                fd_,
                data + written_total,
                len - written_total,
                static_cast<off_t>(cur_offset));
            if (n <= 0) {
                return false;
            }
            written_total += static_cast<size_t>(n);
            cur_offset += static_cast<uint64_t>(n);
#endif
        }
        return true;
    }

    // 【作用】从指定文件偏移位置精确随机读取 len 字节到目标缓冲区（不依赖共享文件指针）。
    // 【入参】offset: 起始字节偏移；buf: 目标缓冲区首地址；len: 需要读取的字节数。
    // 【返回】完整读满 len 字节返回 true；遇到 EOF 或读盘错误返回 false。
    bool ReadAt(uint64_t offset, uint8_t* buf, size_t len) const {
        if (len == 0) {
            return true;
        }
        if (buf == nullptr) {
            return false;
        }

        uint64_t cur_offset = offset;
        size_t read_total = 0;
        while (read_total < len) {
#ifdef _WIN32
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(cur_offset & 0xFFFFFFFFULL);
            ov.OffsetHigh = static_cast<DWORD>((cur_offset >> 32) & 0xFFFFFFFFULL);
            const DWORD chunk = static_cast<DWORD>(
                std::min<size_t>(len - read_total, 1u << 30));
            DWORD bytes_read = 0;
            if (!::ReadFile(handle_, buf + read_total, chunk, &bytes_read, &ov) ||
                bytes_read == 0) {
                return false;
            }
            read_total += static_cast<size_t>(bytes_read);
            cur_offset += static_cast<uint64_t>(bytes_read);
#else
            const ssize_t n = ::pread(
                fd_,
                buf + read_total,
                len - read_total,
                static_cast<off_t>(cur_offset));
            if (n <= 0) {
                return false;
            }
            read_total += static_cast<size_t>(n);
            cur_offset += static_cast<uint64_t>(n);
#endif
        }
        return true;
    }

    // 【作用】查询底层数据文件当前的实际字节长度。
    // 【入参】无。
    // 【返回】文件总字节数（查询失败返回 0）。
    uint64_t FileSize() const {
#ifdef _WIN32
        LARGE_INTEGER size{};
        if (!::GetFileSizeEx(handle_, &size) || size.QuadPart < 0) {
            return 0;
        }
        return static_cast<uint64_t>(size.QuadPart);
#else
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < 0) {
            return 0;
        }
        return static_cast<uint64_t>(st.st_size);
#endif
    }

    // 【作用】将数据文件截断或调整到指定的字节大小（用于清理尾部断电残缺记录）。
    // 【入参】new_size: 截断后的目标文件字节长度。
    // 【返回】成功返回 true，失败返回 false。
    bool Truncate(uint64_t new_size) {
        std::lock_guard<std::mutex> write_lock(write_mutex_);
#ifdef _WIN32
        LARGE_INTEGER pos{};
        pos.QuadPart = static_cast<LONGLONG>(new_size);
        if (!::SetFilePointerEx(handle_, pos, nullptr, FILE_BEGIN)) {
            return false;
        }
        return ::SetEndOfFile(handle_) != 0;
#else
        return ::ftruncate(fd_, static_cast<off_t>(new_size)) == 0;
#endif
    }

    // 【作用】将操作系统文件缓冲区中的脏页强制刷入底层磁盘。
    // 【入参】无。
    // 【返回】成功返回 true，失败返回 false。
    bool Sync() {
        std::lock_guard<std::mutex> write_lock(write_mutex_);
#ifdef _WIN32
        return ::FlushFileBuffers(handle_) != 0;
#else
        return ::fsync(fd_) == 0;
#endif
    }

private:
    std::mutex write_mutex_;  // 串行化追加写、截断与刷盘操作的内部互斥锁
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;  // Windows 底层文件句柄
#else
    int fd_ = -1;                           // POSIX 底层文件描述符
#endif
};

// 【作用】构造异步落盘层：打开或创建数据文件、扫描恢复历史索引与布隆过滤器，并启动后台写盘线程。
// 【入参】file_path: 数据文件路径；expected_keys: 预期落盘键数；bloom_fpr: 布隆目标误判率。
// 【返回】无（路径非法或文件打开失败时抛出异常）。
DiskTier::DiskTier(const std::string& file_path, size_t expected_keys, double bloom_fpr)
    : file_path_(file_path),
      file_(std::make_unique<PlatformFile>(file_path)),
      bloom_(expected_keys, bloom_fpr) {
    RecoverFromDisk();
    worker_ = std::thread(&DiskTier::WorkerLoop, this);
}

// 【作用】优雅停机：通知后台线程把剩余队列全部刷盘后退出并 join，释放文件句柄。
// 【入参】无。
// 【返回】无。
DiskTier::~DiskTier() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    if (file_) {
        file_->Sync();
    }
}

// 【作用】提交一条异步落盘任务：立即写入在途缓冲 inflight_ 供立刻读回，并入队唤醒后台写盘线程。
// 【入参】key: 缓存键名；value: 待落盘的原始字节数组。
// 【返回】无。
void DiskTier::AsyncPut(std::string key, std::vector<uint8_t> value) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_) {
        return;
    }
    const uint64_t seq = ++next_seq_;

    inflight_[key] = value;
    inflight_seq_[key] = seq;

    queue_.push(WriteTask{std::move(key), std::move(value), seq});
    cv_.notify_one();
}

// 【作用】按 Key 读取冷数据：依次检查在途缓冲、布隆过滤器、磁盘索引，并在锁外读盘完成 CRC32 校验。
// 【入参】key: 待查询的键名。
// 【返回】命中且校验通过返回字节数组；不存在或检测到磁盘数据损坏返回 std::nullopt。
std::optional<std::vector<uint8_t>> DiskTier::Get(const std::string& key) {
    DiskLocation loc{};
    {
        std::unique_lock<std::mutex> lock(mutex_);
        auto it = inflight_.find(key);
        if (it != inflight_.end()) {
            return it->second;
        }
        if (!bloom_.MightContain(key)) {
            bloom_rejects_.fetch_add(1, std::memory_order_relaxed);
            return std::nullopt;
        }
        auto it2 = disk_index_.find(key);
        if (it2 == disk_index_.end()) {
            return std::nullopt;
        }
        loc = it2->second;
    }

    if (loc.total_len < kRecordHeaderSize) {
        corrupt_reads_.fetch_add(1, std::memory_order_relaxed);
        return std::nullopt;
    }

    std::vector<uint8_t> buf(loc.total_len);
    if (!file_->ReadAt(loc.offset, buf.data(), loc.total_len)) {
        corrupt_reads_.fetch_add(1, std::memory_order_relaxed);
        return std::nullopt;
    }

    RecordHeader hdr{};
    DecodeHeader(buf.data(), hdr);
    const size_t payload_len =
        static_cast<size_t>(hdr.key_len) + static_cast<size_t>(hdr.value_len);

    if (hdr.magic == kRecordMagic &&
        hdr.value_len == loc.value_len &&
        kRecordHeaderSize + payload_len == loc.total_len &&
        hdr.key_len == key.size() &&
        (hdr.key_len == 0 ||
         std::memcmp(buf.data() + kRecordHeaderSize, key.data(), hdr.key_len) == 0) &&
        ComputeCrc32(buf.data() + kRecordHeaderSize, payload_len) == hdr.crc32) {
        const auto val_begin =
            buf.begin() + static_cast<std::ptrdiff_t>(kRecordHeaderSize + hdr.key_len);
        return std::vector<uint8_t>(val_begin, buf.end());
    }

    corrupt_reads_.fetch_add(1, std::memory_order_relaxed);
    return std::nullopt;
}

// 【作用】阻塞等待当前所有已入队与正在写入的异步任务全部落盘完成。
// 【入参】无。
// 【返回】无。
void DiskTier::Flush() {
    {
        std::unique_lock<std::mutex> lock(mutex_);
        flush_cv_.wait(lock, [this]() { return queue_.empty() && active_writes_ == 0; });
    }
    if (file_) {
        file_->Sync();
    }
}

// 【作用】将当前 DiskTier 挂载到 ShardedLRUCache 的淘汰回调上，冷块被驱逐时自动异步落盘。
// 【入参】cache: 需要挂载 L2 磁盘层的分片 LRU 缓存引用。
// 【返回】无。
void DiskTier::AttachToCache(ShardedLRUCache& cache) {
    cache.SetEvictCallback([this](const std::string& key, const uint8_t* data, size_t size) {
        std::vector<uint8_t> payload;
        if (data != nullptr && size > 0) {
            payload.assign(data, data + size);
        }
        AsyncPut(key, std::move(payload));
    });
}

// 【作用】查询当前已成功落盘并建有索引的键总数。
// 【入参】无。
// 【返回】disk_index_ 中的条目数量。
size_t DiskTier::DiskKeyCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return disk_index_.size();
}

// 【作用】读取累计被布隆过滤器直接拦截（零磁盘 I/O）的查询次数。
// 【入参】无。
// 【返回】布隆过滤器拦截总次数。
uint64_t DiskTier::BloomRejectCount() const noexcept {
    return bloom_rejects_.load(std::memory_order_relaxed);
}

// 【作用】读取累计读盘时因魔数、键不匹配或 CRC32 校验失败而被拒收的损坏次数。
// 【入参】无。
// 【返回】磁盘损坏拒收总次数。
uint64_t DiskTier::CorruptReadCount() const noexcept {
    return corrupt_reads_.load(std::memory_order_relaxed);
}

// 【作用】读取启动阶段从已有数据文件中成功扫描恢复的记录条数。
// 【入参】无。
// 【返回】启动恢复的记录总数。
uint64_t DiskTier::RecoveredKeyCount() const noexcept {
    return recovered_keys_.load(std::memory_order_relaxed);
}

// 【作用】后台消费者线程主循环：从队列取任务、锁外打包写盘，再加锁更新索引与布隆过滤器。
// 【入参】无。
// 【返回】无。
void DiskTier::WorkerLoop() {
    while (true) {
        WriteTask task{};
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this]() { return stopping_ || !queue_.empty(); });
            if (stopping_ && queue_.empty()) {
                break;
            }
            task = std::move(queue_.front());
            queue_.pop();
            ++active_writes_;
        }

        const uint32_t key_len = static_cast<uint32_t>(task.key.size());
        const uint32_t value_len = static_cast<uint32_t>(task.value.size());
        const uint32_t total_len =
            static_cast<uint32_t>(kRecordHeaderSize) + key_len + value_len;

        std::vector<uint8_t> buf(total_len);
        if (key_len > 0) {
            std::memcpy(buf.data() + kRecordHeaderSize, task.key.data(), key_len);
        }
        if (value_len > 0) {
            std::memcpy(buf.data() + kRecordHeaderSize + key_len, task.value.data(), value_len);
        }

        RecordHeader hdr{};
        hdr.magic = kRecordMagic;
        hdr.key_len = key_len;
        hdr.value_len = value_len;
        hdr.crc32 = ComputeCrc32(buf.data() + kRecordHeaderSize,
                                 static_cast<size_t>(key_len) + static_cast<size_t>(value_len));
        EncodeHeader(hdr, buf.data());

        uint64_t record_offset = 0;
        const bool written = file_->Append(buf.data(), buf.size(), &record_offset);

        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (written) {
                disk_index_[task.key] = DiskLocation{record_offset, value_len, total_len};
                bloom_.Add(task.key);
            }
            auto seq_it = inflight_seq_.find(task.key);
            if (seq_it != inflight_seq_.end() && seq_it->second == task.seq) {
                inflight_seq_.erase(seq_it);
                inflight_.erase(task.key);
            }
            --active_writes_;
            if (queue_.empty() && active_writes_ == 0) {
                flush_cv_.notify_all();
            }
        }
    }
}

// 【作用】启动时从偏移 0 顺序扫描数据文件，重建 disk_index_ 与 bloom_，并截断尾部断电残缺数据。
// 【入参】无。
// 【返回】无。
void DiskTier::RecoverFromDisk() {
    uint64_t offset = 0;
    const uint64_t file_size = file_->FileSize();
    while (offset < file_size) {
        if (file_size - offset < kRecordHeaderSize) {
            break;
        }
        uint8_t hdr_buf[kRecordHeaderSize]{};
        if (!file_->ReadAt(offset, hdr_buf, kRecordHeaderSize)) {
            break;
        }
        RecordHeader hdr{};
        DecodeHeader(hdr_buf, hdr);
        if (hdr.magic != kRecordMagic) {
            break;
        }
        const uint64_t payload_len =
            static_cast<uint64_t>(hdr.key_len) + static_cast<uint64_t>(hdr.value_len);
        if (payload_len > file_size - offset - kRecordHeaderSize) {
            break;
        }
        std::vector<uint8_t> payload(static_cast<size_t>(payload_len));
        if (payload_len > 0 &&
            !file_->ReadAt(offset + kRecordHeaderSize, payload.data(), payload.size())) {
            break;
        }
        if (ComputeCrc32(payload.data(), payload.size()) != hdr.crc32) {
            break;
        }
        std::string key;
        if (hdr.key_len > 0) {
            key.assign(reinterpret_cast<const char*>(payload.data()), hdr.key_len);
        }
        const uint64_t record_len = kRecordHeaderSize + payload_len;
        disk_index_[key] = DiskLocation{
            offset,
            hdr.value_len,
            static_cast<uint32_t>(record_len)
        };
        bloom_.Add(key);
        recovered_keys_.fetch_add(1, std::memory_order_relaxed);
        offset += record_len;
    }
    if (offset < file_size) {
        file_->Truncate(offset);
    }
}

// 【作用】计算给定字节区间的标准 IEEE 802.3 CRC32 校验码。
// 【入参】data: 待校验数据首指针；len: 待校验字节数。
// 【返回】32 位无符号 CRC32 校验值。
uint32_t DiskTier::ComputeCrc32(const uint8_t* data, size_t len) noexcept {
    static const auto kTable = []() {
        std::vector<uint32_t> table(256, 0);
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t crc = i;
            for (int bit = 0; bit < 8; ++bit) {
                if ((crc & 1u) != 0u) {
                    crc = (crc >> 1) ^ 0xEDB88320u;
                } else {
                    crc >>= 1;
                }
            }
            table[i] = crc;
        }
        return table;
    }();

    uint32_t crc = 0xFFFFFFFFu;
    if (data != nullptr) {
        for (size_t i = 0; i < len; ++i) {
            const uint8_t idx = static_cast<uint8_t>((crc ^ data[i]) & 0xFFu);
            crc = (crc >> 8) ^ kTable[idx];
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

}  // namespace flex_kv