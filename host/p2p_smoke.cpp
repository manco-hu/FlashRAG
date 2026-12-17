#include "../common/pq_abi.hpp"
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

extern "C" uint32_t flashrag_filter(const uint8_t*, uint32_t, const float*,
                                    const float*, uint32_t, uint32_t*, uint32_t);

namespace {
using namespace flashrag;
using Clock = std::chrono::steady_clock;
constexpr size_t io_alignment = 4096;

uint64_t integer(const char* text) {
    std::string value(text);
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("expected an unsigned integer: " + value);
    }
    return std::stoull(value);
}

double millis(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double read_p2p(const char* path, xrt::bo& input, off_t file_offset, size_t length) {
    auto* mapped = input.map<uint8_t*>();
    if (!mapped || reinterpret_cast<uintptr_t>(mapped) % io_alignment != 0) {
        throw std::runtime_error("P2P BO mapping is not 4 KiB aligned");
    }
    const int fd = ::open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd == -1) {
        throw std::system_error(errno, std::generic_category(), "open O_DIRECT");
    }
    ssize_t bytes_read;
    const auto start = Clock::now();
    do {
        bytes_read = ::pread(fd, mapped, length, file_offset);
    } while (bytes_read == -1 && errno == EINTR);
    const auto duration = millis(start);
    const int error = errno;
    ::close(fd);
    if (bytes_read == -1) {
        throw std::system_error(error, std::generic_category(), "pread NVMe into P2P BO");
    }
    if (static_cast<size_t>(bytes_read) != length) {
        throw std::runtime_error("short pread into SmartSSD P2P BO");
    }
    return duration;
}
}  // namespace

int main(int argc, char* argv[]) {
    try {
        const std::string_view mode = (argc == 4 || argc == 5) ? argv[3] : "";
        const bool load_only = argc == 4 && mode == "--load-only";
        const bool allocation_only = mode == "--alloc-only";
        const bool read_release = argc == 7 && std::string_view(argv[3]) == "--read-release";
        if (argc != 7 && !load_only && !allocation_only) {
            std::cerr << "Usage: p2p_smoke BDF XCLBIN PQ_CODES BYTE_OFFSET ROWS LIST_ID\n"
                         "       p2p_smoke BDF XCLBIN --load-only\n"
                         "       p2p_smoke BDF XCLBIN --alloc-only [BYTES]\n"
                         "       p2p_smoke BDF XCLBIN --read-release PQ_CODES BYTE_OFFSET BYTES\n";
            return 2;
        }

        uint64_t offset = 0;
        uint64_t list = 0;
        uint32_t rows_to_scan = 0;
        size_t code_size = 0;
        size_t aligned = io_alignment;
        if ((allocation_only && argc == 5) || read_release) {
            const auto bytes = integer(argv[read_release ? 6 : 4]);
            if (!bytes || bytes > 1318912 || bytes % io_alignment) {
                throw std::invalid_argument("expected 4 KiB aligned size up to 1318912");
            }
            aligned = static_cast<size_t>(bytes);
        }
        if (read_release) {
            offset = integer(argv[5]);
            if (offset % io_alignment || offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - aligned) {
                throw std::invalid_argument("invalid direct read offset");
            }
        } else if (!load_only && !allocation_only) {
            offset = integer(argv[4]);
            const uint64_t count = integer(argv[5]);
            list = integer(argv[6]);
            if (offset % io_alignment != 0 || offset > std::numeric_limits<off_t>::max()
                || count == 0 || count > max_rows_per_list || list >= max_lists) {
                throw std::invalid_argument("invalid offset, row count or list ID");
            }
            rows_to_scan = static_cast<uint32_t>(count);
            code_size = rows_to_scan * code_bytes;
            aligned = (code_size + io_alignment - 1) / io_alignment * io_alignment;
            if (offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - aligned) {
                throw std::invalid_argument("file range exceeds off_t");
            }
        }

        std::cerr << "Opening XRT device " << argv[1] << '\n';
        xrt::device device(std::string{argv[1]});
        std::cerr << "Loading xclbin " << argv[2] << '\n';
        const auto uuid = device.load_xclbin(argv[2]);
        xrt::kernel kernel(device, uuid, "fpga_pq_filter");
        if (load_only) {
            std::cout << "Loaded xclbin and opened fpga_pq_filter\n";
            return 0;
        }
        std::cerr << "Allocating " << aligned << " bytes for the P2P buffer\n";
        xrt::bo input(device, aligned, xrt::bo::flags::p2p, kernel.group_id(0));
        if (allocation_only) {
            const auto* mapped = input.map<const uint8_t*>();
            if (mapped == nullptr || reinterpret_cast<uintptr_t>(mapped) % io_alignment != 0) {
                throw std::runtime_error("P2P BO mapping is missing or unaligned");
            }
            std::cout << "Allocated and mapped a " << aligned << "-byte P2P buffer\n";
        }
        if (read_release) {
            std::cerr << "Starting NVMe direct read\n";
            const double ms = read_p2p(argv[4], input, static_cast<off_t>(offset), aligned);
            std::cerr << "Direct read completed bytes=" << aligned << " ms=" << ms << '\n';
        }
        if (allocation_only || read_release) {
            std::cerr << "Releasing P2P buffer\n";
            input = xrt::bo{};
            std::cerr << "P2P buffer release returned\n";
            kernel = xrt::kernel{};
            device = xrt::device{};
            std::cerr << "XRT context release returned\n";
            return 0;
        }
        std::cerr << "Reading SmartSSD data into the P2P buffer\n";
        const double p2p_ms = read_p2p(argv[3], input, static_cast<off_t>(offset), aligned);
        std::cerr << "P2P read completed in " << p2p_ms << " ms\n";

        std::array<float, lut_entries> lut;
        for (uint32_t m = 0; m < code_bytes; ++m) {
            for (uint32_t code = 0; code < codewords; ++code) {
                lut[m * codewords + code] = static_cast<float>((m * 13 + code) % 137) / 64.0f;
            }
        }
        const float thresholds[levels] = {53.0f, 62.0f, 68.0f, 75.0f};
        const uint32_t desc[descriptor_words] = {0, rows_to_scan, static_cast<uint32_t>(list), 0};
        xrt::bo lut_bo(device, sizeof(lut), kernel.group_id(1));
        xrt::bo thresholds_bo(device, sizeof(thresholds), kernel.group_id(2));
        xrt::bo desc_bo(device, sizeof(desc), kernel.group_id(3));
        xrt::bo records_bo(device, rows_to_scan * sizeof(uint32_t), kernel.group_id(6));
        xrt::bo result_bo(device, result_words * sizeof(uint32_t), kernel.group_id(7));

        lut_bo.write(lut.data());
        thresholds_bo.write(thresholds);
        desc_bo.write(desc);
        for (auto* bo : {&lut_bo, &thresholds_bo, &desc_bo}) {
            bo->sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
        std::cerr << "Launching FPGA kernel\n";
        const auto kernel_start = Clock::now();
        auto run = kernel(input, lut_bo, thresholds_bo, desc_bo, uint32_t{1},
                          rows_to_scan, records_bo, result_bo);
        if (run.wait() != ERT_CMD_STATE_COMPLETED) {
            throw std::runtime_error("FPGA kernel did not complete");
        }
        const auto kernel_ms = millis(kernel_start);

        std::cerr << "FPGA kernel completed, reading sparse results\n";
        const auto readback_start = Clock::now();
        std::cerr << "Synchronizing FPGA result header to the host\n";
        result_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        std::cerr << "FPGA result header synchronized\n";
        const auto* result = result_bo.map<const uint32_t*>();
        if (result[status] || result[written] > rows_to_scan || result[written] != result[matched]) {
            throw std::runtime_error("invalid or truncated FPGA output");
        }
        if (result[written] != 0U) {
            std::cerr << "Synchronizing " << result[written] << " FPGA records to the host\n";
            records_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, result[written] * sizeof(uint32_t), 0);
            std::cerr << "FPGA records synchronized\n";
        }
        const auto readback_ms = millis(readback_start);

        std::cerr << "Reading PQ codes for the CPU reference\n";
        std::ifstream file(argv[3], std::ios::binary);
        if (!file) {
            throw std::runtime_error("could not open PQ codes for CPU comparison");
        }
        std::cerr << "CPU reference file opened\n";
        std::vector<uint8_t> codes(code_size);
        std::cerr << "Reading " << code_size << " CPU reference bytes\n";
        if (!file.seekg(offset) || !file.read(reinterpret_cast<char*>(codes.data()), codes.size())) {
            throw std::runtime_error("could not read PQ codes for CPU comparison");
        }
        std::cerr << "CPU reference read completed\n";
        std::vector<uint32_t> expected(rows_to_scan);
        std::cerr << "Computing CPU reference\n";
        const auto matches = flashrag_filter(codes.data(), rows_to_scan, lut.data(), thresholds,
                                            static_cast<uint32_t>(list), expected.data(), rows_to_scan);
        std::cerr << "CPU reference computed, comparing " << matches << " records\n";
        const auto* actual = records_bo.map<const uint32_t*>();
        if (matches != result[written] || !std::equal(expected.begin(), expected.begin() + matches, actual)) {
            throw std::runtime_error("FPGA sparse records differ from CPU reference");
        }
        if (matches == 0) {
            throw std::runtime_error("test shard emitted zero records; choose a populated shard with matches");
        }
        std::cout << "P2P and sparse output match the CPU reference\n"
                  << "p2p_bytes=" << aligned << " p2p_ms=" << p2p_ms
                  << " kernel_wall_ms=" << kernel_ms << " readback_ms=" << readback_ms
                  << " records=" << matches
                  << " readback_bytes=" << (result_words + matches) * sizeof(uint32_t) << '\n';
        std::cerr << "Closing CPU reference file\n";
        file.close();
        std::cerr << "CPU reference file closed\n";
        std::cerr << "Releasing FPGA run handle\n";
        run = xrt::run{};
        std::cerr << "FPGA run handle released\nReleasing FPGA result header buffer\n";
        result_bo = xrt::bo{};
        std::cerr << "FPGA result header buffer released\nReleasing FPGA candidate buffer\n";
        records_bo = xrt::bo{};
        std::cerr << "FPGA candidate buffer released\nReleasing descriptor buffer\n";
        desc_bo = xrt::bo{};
        std::cerr << "Descriptor buffer released\nReleasing threshold buffer\n";
        thresholds_bo = xrt::bo{};
        std::cerr << "Threshold buffer released\nReleasing lookup table buffer\n";
        lut_bo = xrt::bo{};
        std::cerr << "Lookup table buffer released\n";
        std::cerr << "Releasing NVMe-to-FPGA P2P input buffer\n";
        input = xrt::bo{};
        std::cerr << "P2P input buffer released\n";
        std::cerr << "Closing FPGA kernel context\n";
        kernel = xrt::kernel{};
        std::cerr << "FPGA kernel context closed\nClosing XRT device\n";
        device = xrt::device{};
        std::cerr << "XRT teardown returned\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
