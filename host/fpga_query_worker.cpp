#include "../common/pq_abi.hpp"

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {
using namespace flashrag;
using Clock = std::chrono::steady_clock;
constexpr uint32_t page_bytes = 4096;
constexpr uint32_t mib = 1024 * 1024;
constexpr uint32_t max_cache_mib = 1024;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct DirectFile {
    explicit DirectFile(const char* path) : fd(::open(path, O_RDONLY | O_DIRECT | O_CLOEXEC)) {
        if (fd < 0) {
            throw std::system_error(errno, std::generic_category(), "open PQ codes with O_DIRECT");
        }
    }
    ~DirectFile() { ::close(fd); }
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;

    struct stat metadata() const {
        struct stat info {};
        if (::fstat(fd, &info) < 0) {
            throw std::system_error(errno, std::generic_category(), "stat PQ codes");
        }
        if (!S_ISREG(info.st_mode)) {
            throw std::runtime_error("expected a regular PQ code file");
        }
        return info;
    }

    void read(uint8_t* destination, uint32_t bytes, uint64_t offset) const {
        ssize_t count;
        do {
            count = ::pread(fd, destination, bytes, static_cast<off_t>(offset));
        } while (count < 0 && errno == EINTR);
        if (count < 0) {
            throw std::system_error(errno, std::generic_category(), "read NVMe into FPGA P2P buffer");
        }
        if (count != bytes) {
            throw std::runtime_error("short NVMe P2P read");
        }
    }

    int fd;
};

template <typename T>
void receive(T* data, size_t count) {
    if (std::fread(data, sizeof(T), count, stdin) != count) {
        throw std::runtime_error("incomplete query batch");
    }
}

template <typename T>
void send(FILE* reply, const T* data, size_t count) {
    if (std::fwrite(data, sizeof(T), count, reply) != count) {
        throw std::runtime_error("could not deliver FPGA results");
    }
}

struct Shard {
    uint64_t file_offset;
    uint32_t aligned_bytes;
    uint32_t rows;
    uint32_t id;
};

// The 2021.2 PCIe userptr driver keeps a scatterlist for the life of the BO.
// Allocate a dedicated shared mapping and lock it before registering the pages.
// Declare the mapping first so XRT releases the BO before munmap unlocks it.
class LockedMapping {
public:
    explicit LockedMapping(size_t bytes) : length_(bytes) {
        address_ = ::mmap(nullptr, length_, PROT_READ | PROT_WRITE,
                          MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (address_ == MAP_FAILED) {
            throw std::system_error(errno, std::generic_category(), "map XRT host buffer");
        }
        if (::mlock(address_, length_) != 0) {
            const int code = errno;
            ::munmap(address_, length_);
            throw std::system_error(code, std::generic_category(),
                                    "mlock XRT host buffer (check ulimit -l)");
        }
    }
    LockedMapping(const LockedMapping&) = delete;
    LockedMapping& operator=(const LockedMapping&) = delete;
    ~LockedMapping() { ::munmap(address_, length_); }
    void* data() const { return address_; }
private:
    const size_t length_;
    void* address_;
};

struct LockedBuffer {
    LockedMapping mapping;
    xrt::bo bo;

    LockedBuffer(const xrt::device& device, size_t bytes, xrt::memory_group group)
        : mapping(bytes), bo(device, mapping.data(), bytes, group) {}
};

struct OutputBuffers {
    OutputBuffers(const xrt::device& device, const xrt::kernel& kernel, uint32_t max_records)
        : records(device, max_records * sizeof(uint32_t), kernel.group_id(6)),
          result(device, result_words * sizeof(uint32_t), kernel.group_id(7)),
          records_view(records.bo.map<uint32_t*>()), result_view(result.bo.map<uint32_t*>()) {}

    LockedBuffer records, result;
    uint32_t* records_view;
    uint32_t* result_view;
};

void validate_addresses(const std::vector<Shard>& shards, const std::vector<uint32_t>& desc,
                        uint32_t count, uint32_t cache_capacity, uint32_t capacity) {
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    ranges.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        const auto begin = uint64_t(desc[i * descriptor_words + offset_beats]) * code_bytes;
        const auto end = begin + shards[i].aligned_bytes;
        const auto limit = begin < cache_capacity ? cache_capacity : uint64_t(cache_capacity) + capacity;
        if (begin % page_bytes || end > limit) {
            throw std::logic_error("FPGA batch address is unaligned or out of range");
        }
        ranges.emplace_back(begin, end);
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1].second) {
            throw std::logic_error("FPGA batch address ranges overlap");
        }
    }
}

void dump_words(const char* label, const uint32_t* words, size_t size) {
    // Buffer the line to avoid a write per word on unit-buffered stderr.
    std::clog << label << " count=" << size << std::hex << std::setfill('0');
    for (size_t i = 0; i < size; ++i) {
        std::clog << ' ' << std::setw(8) << words[i];
    }
    std::clog << std::dec << std::setfill(' ') << '\n' << std::flush;
}

// The tail of the P2P BO is reserved for transient reads when pinned hits
// prevent a miss from fitting in the cache.
class ShardCache {
public:
    explicit ShardCache(uint32_t capacity) : capacity_(capacity) {}

    void start_batch() { pinned_.fill(false); }

    std::optional<uint32_t> find(const Shard& shard) {
        const auto& entry = entries_[shard.id];
        if (!entry.bytes) {
            return std::nullopt;
        }
        if (entry.file_offset != shard.file_offset || entry.bytes != shard.aligned_bytes) {
            throw std::runtime_error("shard layout changed within a cache session");
        }
        recent_.splice(recent_.end(), recent_, entry.recent);
        pinned_[shard.id] = true;
        return entry.offset;
    }

    std::optional<uint32_t> insert(const Shard& shard, uint32_t& evictions) {
        auto offset = first_gap(shard.aligned_bytes, false);
        if (!offset && !first_gap(shard.aligned_bytes, true)) {
            return std::nullopt;
        }
        while (!offset) {
            auto oldest = recent_.begin();
            while (oldest != recent_.end() && pinned_[*oldest]) {
                ++oldest;
            }
            if (oldest == recent_.end()) {
                throw std::logic_error("cache gap accounting is inconsistent");
            }
            invalidate(*oldest);
            ++evictions;
            offset = first_gap(shard.aligned_bytes, false);
        }

        recent_.push_back(shard.id);
        entries_[shard.id] = {*offset, shard.aligned_bytes, shard.file_offset, std::prev(recent_.end())};
        occupied_.emplace(*offset, shard.id);
        used_ += shard.aligned_bytes;
        pinned_[shard.id] = true;
        return offset;
    }

    uint32_t used() const { return used_; }

    void invalidate(uint32_t id) {
        auto& entry = entries_[id];
        if (entry.bytes) {
            occupied_.erase(entry.offset);
            used_ -= entry.bytes;
            recent_.erase(entry.recent);
            entry.bytes = 0;
        }
    }

private:
    struct Entry {
        uint32_t offset = 0;
        uint32_t bytes = 0;
        uint64_t file_offset = 0;
        std::list<uint32_t>::iterator recent;
    };

    std::optional<uint32_t> first_gap(uint32_t bytes, bool pinned_only) const {
        uint32_t start = 0;
        for (const auto& [offset, id] : occupied_) {
            if (pinned_only && !pinned_[id]) {
                continue;
            }
            if (offset < start || offset > capacity_ || entries_[id].bytes > capacity_ - offset) {
                throw std::logic_error("cached shard address ranges are inconsistent");
            }
            if (offset - start >= bytes) {
                return start;
            }
            start = offset + entries_[id].bytes;
        }
        if (capacity_ - start >= bytes) {
            return start;
        }
        return std::nullopt;
    }

    uint32_t capacity_;
    uint32_t used_ = 0;
    std::array<Entry, max_lists> entries_{};
    std::array<bool, max_lists> pinned_{};
    std::map<uint32_t, uint32_t> occupied_;
    std::list<uint32_t> recent_;
};

void scan_batches(const char* bdf, const char* image, const char* codes, uint32_t capacity,
                  uint32_t max_batch_lists, uint32_t cache_capacity, FILE* reply) {
    DirectFile file(codes);
    const auto original = file.metadata();
    const uint64_t file_size = original.st_size;
    std::cerr << "Opening " << bdf << " and loading " << image << '\n';
    xrt::device device(std::string{bdf});
    const auto uuid = device.load_xclbin(image);
    xrt::kernel kernel(device, uuid, "fpga_pq_filter");
    std::cerr << "Allocating P2P BO with " << cache_capacity / mib
              << " MiB cache and " << capacity / mib << " MiB batch scratch\n";
    xrt::bo input(device, size_t(cache_capacity) + capacity, xrt::bo::flags::p2p, kernel.group_id(0));
    auto* input_view = input.map<uint8_t*>();
    if (!input_view || reinterpret_cast<uintptr_t>(input_view) % page_bytes) {
        throw std::runtime_error("unaligned or missing P2P buffer mapping");
    }

    std::vector<float> luts(size_t(max_batch_lists) * lut_entries);
    std::vector<uint32_t> desc(size_t(max_batch_lists) * descriptor_words);
    std::vector<Shard> shards(max_batch_lists);
    std::vector<bool> hits(max_batch_lists);
    ShardCache cache(cache_capacity);
    std::array<float, levels> thresholds;
    LockedBuffer lut_buffer(device, luts.size() * sizeof(float), kernel.group_id(1));
    LockedBuffer thresholds_buffer(device, sizeof(thresholds), kernel.group_id(2));
    LockedBuffer desc_buffer(device, desc.size() * sizeof(uint32_t), kernel.group_id(3));
    auto& lut_bo = lut_buffer.bo;
    auto& thresholds_bo = thresholds_buffer.bo;
    auto& desc_bo = desc_buffer.bo;
    std::array<OutputBuffers, 2> outputs{
        OutputBuffers(device, kernel, capacity / code_bytes),
        OutputBuffers(device, kernel, capacity / code_bytes),
    };
    std::cerr << "Using locked shared DMA buffers and per-launch result sentinel\n";
    const char* diagnostic = std::getenv("SMARTSSD_VERIFY_TRANSFERS");
    const bool verify_transfers = diagnostic && std::string(diagnostic) == "1";
    size_t next_output = 0;
    uint64_t batch_number = 0;
    uint64_t previous_batch = 0;
    std::vector<uint32_t> previous_records;
    constexpr char ready[] = "FRPQDDR2";
    send(reply, ready, sizeof(ready) - 1);
    if (std::fflush(reply) == EOF) {
        throw std::runtime_error("could not signal FPGA worker startup");
    }

    for (;;) {
        // The Python caller sends little-endian fields individually. EOF between batches is normal.
        const auto next = std::fgetc(stdin);
        if (next == EOF && !std::ferror(stdin)) {
            break;
        }
        if (next == EOF || std::ungetc(next, stdin) == EOF) {
            throw std::runtime_error("could not read batch header");
        }
        ++batch_number;
        uint32_t count;
        receive(&count, 1);
        receive(thresholds.data(), thresholds.size());
        if (!count || count > max_batch_lists || !std::isfinite(thresholds[0])
            || !std::isfinite(thresholds[3]) || !(thresholds[0] < thresholds[1]
                && thresholds[1] < thresholds[2] && thresholds[2] < thresholds[3])) {
            throw std::runtime_error("invalid batch count or thresholds");
        }
        uint32_t position = 0;
        uint32_t rows = 0;
        std::array<uint32_t, max_lists> batch_order;
        batch_order.fill(max_lists);
        for (uint32_t i = 0; i < count; ++i) {
            auto& shard = shards[i];
            receive(&shard.file_offset, 1);
            receive(&shard.aligned_bytes, 1);
            receive(&shard.rows, 1);
            receive(&shard.id, 1);
            if (!shard.rows || shard.rows > max_rows_per_list || shard.id >= max_lists
                || batch_order[shard.id] != max_lists) {
                throw std::runtime_error("invalid shard row count or ID");
            }
            batch_order[shard.id] = i;
            const uint32_t padded = (shard.rows * code_bytes + page_bytes - 1) / page_bytes * page_bytes;
            if (shard.aligned_bytes != padded || shard.file_offset % page_bytes
                || shard.aligned_bytes > capacity - position || shard.file_offset > file_size
                || shard.aligned_bytes > file_size - shard.file_offset) {
                throw std::runtime_error("invalid or out-of-bounds P2P read range");
            }
            auto* entry = desc.data() + i * descriptor_words;
            entry[flashrag::rows] = shard.rows;
            entry[list_id] = shard.id;
            entry[lut_id] = i;
            position += shard.aligned_bytes;
            rows += shard.rows;
        }
        const size_t entries = size_t(count) * lut_entries;
        const size_t desc_bytes = count * descriptor_words * sizeof(uint32_t);
        const size_t lut_bytes = entries * sizeof(float);
        receive(luts.data(), entries);

        if (cache_capacity) {
            const auto current = file.metadata();
            if (current.st_size != original.st_size ||
                current.st_mtim.tv_sec != original.st_mtim.tv_sec ||
                current.st_mtim.tv_nsec != original.st_mtim.tv_nsec) {
                throw std::runtime_error("PQ code file changed during cached scan");
            }
        }
        cache.start_batch();
        uint32_t hit_lists = 0;
        uint32_t evictions = 0;
        uint32_t bypass_bytes = 0;
        uint32_t p2p_bytes = 0;
        uint32_t scratch = cache_capacity;
        // Pin all hits before filling any misses in this batch.
        for (uint32_t i = 0; i < count; ++i) {
            const auto offset = cache.find(shards[i]);
            hits[i] = offset.has_value();
            if (offset) {
                desc[i * descriptor_words + offset_beats] = *offset / code_bytes;
                ++hit_lists;
            }
        }
        std::array<double, 5> durations{};
        for (uint32_t i = 0; i < count; ++i) {
            if (hits[i]) {
                continue;
            }
            const auto& shard = shards[i];
            const auto offset = cache.insert(shard, evictions);
            const uint32_t destination = offset.value_or(scratch);
            if (!offset) {
                scratch += shard.aligned_bytes;
                if (cache_capacity) {
                    bypass_bytes += shard.aligned_bytes;
                }
            }
            desc[i * descriptor_words + offset_beats] = destination / code_bytes;
        }
        auto load_shard = [&](uint32_t i) {
            const auto& shard = shards[i];
            const auto destination = size_t(desc[i * descriptor_words + offset_beats]) * code_bytes;
            const auto read_start = Clock::now();
            file.read(input_view + destination, shard.aligned_bytes, shard.file_offset);
            durations[0] += elapsed_ms(read_start);
            return shard.aligned_bytes;
        };
        validate_addresses(shards, desc, count, cache_capacity, capacity);
        for (uint32_t i = 0; i < count; ++i) {
            if (!hits[i]) {
                p2p_bytes += load_shard(i);
            }
        }

        uint32_t written_count = 0;
        uint32_t invalid_records = 0, invalid_headers = 0, descriptor_mismatches = 0;
        uint32_t readback_retries = 0, kernel_retries = 0, recovery_p2p_bytes = 0;
        auto recovery_start = Clock::time_point{};
        auto log_layout = [&](const char* reason) {
            if (recovery_start == Clock::time_point{}) {
                recovery_start = Clock::now();
            }
            std::clog << "FPGA batch " << batch_number << ' ' << reason
                      << " previous_valid_batch=" << previous_batch << '\n';
            for (uint32_t i = 0; i < count; ++i) {
                const auto& shard = shards[i];
                const auto* entry = desc.data() + i * descriptor_words;
                std::clog << "  list=" << shard.id << " rows=" << shard.rows << " lut=" << entry[lut_id]
                          << " file_offset=" << shard.file_offset << " bytes=" << shard.aligned_bytes
                          << " ddr_offset=" << uint64_t(entry[offset_beats]) * code_bytes
                          << " original_hit=" << hits[i] << '\n';
            }
            dump_words("previous_records", previous_records.data(), previous_records.size());
        };
        auto launch = [&](OutputBuffers& output, bool diagnostic_run) {
            auto start = Clock::now();
            lut_bo.write(luts.data(), lut_bytes, 0);
            desc_bo.write(desc.data(), desc_bytes, 0);
            thresholds_bo.write(thresholds.data());
            lut_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, lut_bytes, 0);
            desc_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, desc_bytes, 0);
            thresholds_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            if (diagnostic_run) {
                desc_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, desc_bytes, 0);
                const auto* device_desc = desc_bo.map<const uint32_t*>();
                if (!std::equal(desc.data(), desc.data() + count * descriptor_words, device_desc)) {
                    ++descriptor_mismatches;
                    log_layout("descriptor readback mismatch");
                    dump_words("device_descriptors", device_desc, count * descriptor_words);
                    durations[1] += elapsed_ms(start);
                    return false;
                }
                // Pick a row that is outside the current batch. At least one
                // such row exists because the BO cannot hold 2048 full shards.
                uint32_t poison_list = 0;
                while (batch_order[poison_list] < count
                       && shards[batch_order[poison_list]].rows == max_rows_per_list) {
                    ++poison_list;
                }
                const uint32_t poison = pack(levels - 1, poison_list, max_rows_per_list - 1);
                std::fill_n(output.records_view, rows, poison);
                output.records.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, rows * sizeof(uint32_t), 0);
            }
            // Zero matches is legal. Force a fresh header even on the normal path.
            std::fill_n(output.result_view, result_words, UINT32_MAX);
            output.result.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            durations[1] += elapsed_ms(start);
            start = Clock::now();
            auto run = kernel(input, lut_bo, thresholds_bo, desc_bo, count, rows,
                              output.records.bo, output.result.bo);
            if (run.wait() != ERT_CMD_STATE_COMPLETED) {
                throw std::runtime_error("FPGA kernel did not complete");
            }
            durations[2] += elapsed_ms(start);
            return true;
        };
        auto read_output = [&](OutputBuffers& output, const char* attempt) {
            const auto start = Clock::now();
            output.result.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            const auto* result = output.result_view;
            written_count = result[written];
            const bool bad_header = result[status] || written_count > rows || written_count != result[matched];
            uint32_t bad_records = 0;
            if (!bad_header && written_count) {
                output.records.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, written_count * sizeof(uint32_t), 0);
                uint32_t last_order = 0;
                uint32_t last_row = 0;
                bool first = true;
                for (uint32_t i = 0; i < written_count; ++i) {
                    const uint32_t word = output.records_view[i];
                    const uint32_t id = (word >> row_bits) & (max_lists - 1);
                    const uint32_t row = word & (max_rows_per_list - 1);
                    const uint32_t order = batch_order[id];
                    if (order >= count || row >= shards[order].rows ||
                        (!first && (order < last_order || (order == last_order && row <= last_row)))) {
                        ++bad_records;
                        continue;
                    }
                    first = false;
                    last_order = order;
                    last_row = row;
                }
            }
            durations[3] += elapsed_ms(start);
            if (bad_header || bad_records) {
                invalid_headers += bad_header;
                invalid_records += bad_records;
                log_layout(attempt);
                dump_words("result_header", result, result_words);
                if (!bad_header) {
                    dump_words("current_records", output.records_view, written_count);
                }
                return false;
            }
            return true;
        };
        auto take_output = [&]() {
            auto* output = &outputs[next_output];
            next_output ^= 1;
            return output;
        };
        auto* output = take_output();
        const bool launched = launch(*output, verify_transfers);
        bool valid = launched && read_output(*output, "invalid initial result");
        if (!valid && launched) {
            ++readback_retries;
            valid = read_output(*output, "invalid result after readback retry");
        }
        if (!valid) {
            ++kernel_retries;
            uint32_t destination = cache_capacity;
            for (uint32_t i = 0; i < count; ++i) {
                cache.invalidate(shards[i].id);
                desc[i * descriptor_words + offset_beats] = destination / code_bytes;
                destination += shards[i].aligned_bytes;
            }
            validate_addresses(shards, desc, count, cache_capacity, capacity);
            for (uint32_t i = 0; i < count; ++i) {
                recovery_p2p_bytes += load_shard(i);
            }
            output = take_output();
            valid = launch(*output, true) && read_output(*output, "invalid result after kernel retry");
        }
        if (readback_retries || kernel_retries) {
            durations[4] = elapsed_ms(recovery_start);
            std::clog << "FPGA batch " << batch_number
                      << (valid ? " recovered" : " requires CPU ADC fallback") << '\n' << std::flush;
        }
        if (valid) {
            previous_records.assign(output->records_view, output->records_view + written_count);
            previous_batch = batch_number;
        } else {
            written_count = 0;
        }
        send(reply, durations.data(), durations.size());
        const std::array<uint32_t, 13> stats = {
            written_count, p2p_bytes, hit_lists, evictions, bypass_bytes, cache.used(),
            recovery_p2p_bytes, invalid_records, invalid_headers, descriptor_mismatches,
            readback_retries, kernel_retries, uint32_t(!valid),
        };
        send(reply, stats.data(), stats.size());
        send(reply, output->records_view, written_count);
        if (std::fflush(reply) == EOF) {
            throw std::runtime_error("could not flush FPGA results");
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 6 && argc != 7) {
        std::cerr << "Usage: fpga_query_worker BDF XCLBIN PQ_CODES BATCH_MIB BATCH_LISTS [CACHE_MIB]\n";
        return 2;
    }
    try {
        const auto capacity_mib = std::stoul(argv[4]);
        const auto count = std::stoul(argv[5]);
        const auto cache_mib = argc == 7 ? std::stoul(argv[6]) : 0;
        if (!capacity_mib || capacity_mib > 64 || !count || count > max_lists || cache_mib > max_cache_mib) {
            throw std::runtime_error("invalid FPGA batch capacity");
        }
        // Preserve the binary reply pipe even if XRT writes messages to stdout.
        std::unique_ptr<FILE, decltype(&std::fclose)> reply(nullptr, &std::fclose);
        const int fd = ::dup(STDOUT_FILENO);
        if (fd < 0) {
            throw std::system_error(errno, std::generic_category(), "duplicate reply pipe");
        }
        reply.reset(::fdopen(fd, "wb"));
        if (!reply) {
            ::close(fd);
            throw std::runtime_error("could not open reply pipe");
        }
        if (::dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
            throw std::system_error(errno, std::generic_category(), "redirect XRT messages");
        }
        scan_batches(argv[1], argv[2], argv[3], capacity_mib * mib, count, cache_mib * mib, reply.get());
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
