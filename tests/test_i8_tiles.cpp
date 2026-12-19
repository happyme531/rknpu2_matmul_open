#include "rk_npu_matmul.h"
#include "rk_npu_quant_matmul.h"
#include "../src/rk_npu_internal.h"
#include "../src/rk_npu_i8_reference.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace rknpu2_matmul_open::detail;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)

// Check the group's actual task descriptors against the single-GEMM query.
// Neither code path should need a device to plan the same physical tiles.
void registers(int M, int K, const std::vector<int>& rows, int entries, int first_banks) {
    rk_npu_matmul_i8_config cfg{};
    rk_npu_matmul_i8_config_init(&cfg, M, 96, K);
    cfg.c_layout = RK_NPU_I8_C_LAYOUT_NATIVE_N4_M4;
    rk_npu_matmul_sizes sz{};
    CHECK(query_i8(&cfg, &sz) == RK_NPU_OK);
    CHECK(sz.num_tasks == int(rows.size()));
    std::vector<uint64_t> cmd(sz.regcmd_bytes / 8);
    std::vector<rknpu_task> tasks(sz.num_tasks);
    rk_npu_mem a{}, b{}, c{}, regs{}, desc{};
    a.size = sz.input_bytes; b.size = sz.weight_bytes; c.size = sz.output_bytes;
    regs.vaddr = cmd.data(); regs.size = sz.regcmd_bytes;
    desc.vaddr = tasks.data(); desc.size = sz.task_bytes;
    uint32_t start[3]{}, count[3]{};
    CHECK(build_i8_group({{&cfg, &a, &b, &c, 1}}, &regs, &desc, start, count) == RK_NPU_OK);
    CHECK(count[0] == 0 && count[1] == rows.size() && count[2] == 0);
    int offset = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        auto get = [&](uint32_t reg) {
            const size_t first = (tasks[i].regcmd_addr - regs.dma_addr) / 8;
            for (size_t j = first; j < first + tasks[i].regcfg_amount; ++j) {
                if ((cmd.at(j) & 0xffff) == reg) return int(uint32_t(cmd[j] >> 16));
            }
            throw std::runtime_error("missing register");
        };
        CHECK(get(R_CNA_DATA_SIZE3) == rows[i]);
        CHECK(get(R_CNA_FEATURE_DATA_ADDR) == offset * align_up(K, 32));
        CHECK(get(R_DST_BASE_ADDR) == offset * 16);
        CHECK(get(R_CNA_CBUF_CON1) == entries);
        const int banks = get(R_CNA_CBUF_CON0);
        CHECK((banks >> 4) + (banks & 15) == 12);
        CHECK((banks & 15) * 512 >= entries * rows[i]);
        if (i == 0) CHECK((banks & 15) == first_banks);
        CHECK(get(R_CNA_CONV_CON2) == (std::max(rows[i], 2) << 4));
        offset += rows[i];
    }
    CHECK(offset == M);
}

void cpu() {
    registers(72, 3168, {71, 1}, 50, 7);
    registers(128, 3328, {68, 60}, 52, 7);
    registers(128, 3584, {64, 64}, 56, 7);
    registers(64, 3840, {59, 5}, 60, 7);
    registers(128, 4096, {64, 64}, 64, 8);
    registers(12, 6656, {12}, 104, 3);
    registers(28, 8192, {16, 12}, 128, 4);

    // Compare the independent tuner reference with scalar int64 products
    // across a vector boundary, a K panel boundary and a ragged tail.
    std::mt19937 rng(193);
    for (int k : {31, 32, 252, 256, 260, 3840, 9728}) {
        constexpr int m = 5, n = 33;
        std::vector<int8_t> a(m*k), b(k*n);
        for (auto& x : a) x = int(rng() % 256) - 128;
        for (auto& x : b) x = int(rng() % 256) - 128;
        std::vector<int32_t> out(m*n, -1);
        rknpu2_matmul_open::tune::i8_reference(m, n, k, a.data(), b.data(), out.data(), 2);
        for (int i = 0; i < m; ++i) for (int j = 0; j < n; ++j) {
            int64_t sum = 0;
            for (int x = 0; x < k; ++x) sum += int(a[i*k+x]) * b[x*n+j];
            CHECK(out[i*n+j] == sum);
        }
    }

    for (int K : {1, 31, 33, 1536, 3584, 3840, 4096, 4608, 7936, 8192, 8193, 9728, 10240, 10241, 18944}) {
        rk_npu_matmul_k_partitions parts{};
        CHECK(rk_npu_matmul_shared_k_partitions(128, K, &parts) == RK_NPU_OK);
        CHECK(parts.count > 0 && parts.count <= int(std::size(parts.tiles)));
        bool full = false;
        for (int i = 0; i < parts.count; ++i) {
            const int kt = parts.tiles[i];
            CHECK(std::find(parts.tiles, parts.tiles + i, kt) == parts.tiles + i);
            for (int m : {1, 12, 64, 128})
                CHECK(rk_npu_matmul_k_partition_query(m, K, kt) == RK_NPU_OK);
            full |= kt == K;
        }
        CHECK(full == (K <= 10240));
        if (K == 9728)
            CHECK(std::find(parts.tiles, parts.tiles + parts.count, 4864) != parts.tiles + parts.count);
    }
    CHECK(rk_npu_matmul_k_partition_query(0, 64, 64) == RK_NPU_ERR_PARAM);
    CHECK(rk_npu_matmul_k_partition_query(128, 10241, 10241) == RK_NPU_ERR_PARAM);
    CHECK(rk_npu_matmul_shared_k_partitions(128, 8192, nullptr) == RK_NPU_ERR_PARAM);
    std::puts("PASS INT8 tile geometry, tails, grouped commands and shared partitions");
}

struct Case { int m, k, n, kt, nt, mask; };

void exact(rk_npu_iommu_domain* domain, const Case& c, std::mt19937& rng) {
    const auto [m, k, n, kt, nt, mask] = c;
    std::printf("M=%d K=%d N=%d Ktile=%d Ntile=%d mask=%d\n", m, k, n, kt, nt, mask);
    std::fflush(stdout);
    std::vector<int8_t> a(size_t(m) * k), b(size_t(k) * n);
    for (auto& x : a) x = int(rng() % 256) - 128;
    for (auto& x : b) x = int(rng() % 256) - 128;
    // Exercise exact INT32 results outside FP32's consecutive integer range.
    std::fill_n(a.begin(), k, int8_t(-128));
    for (int i = 0; i < k; ++i) b[size_t(i) * n] = -128;
    b[0] = -127;
    a[0] = -127;
    std::vector<int64_t> ref(size_t(m) * n);
    for (int r = 0; r < m; ++r)
        for (int i = 0; i < k; ++i)
            for (int col = 0; col < n; ++col)
                ref[size_t(r) * n + col] += int(a[size_t(r) * k + i]) * b[size_t(i) * n + col];

    rk_npu_matmul_weight_config wc{k, n, kt};
    std::unique_ptr<rk_npu_i8i8i32_weights, decltype(&rk_npu_i8i8i32_weights_free)> weights(
        rk_npu_i8i8i32_weights_create(domain, &wc, b.data()), rk_npu_i8i8i32_weights_free);
    CHECK(weights);
    for (auto layout : {RK_NPU_MATMUL_A_LAYOUT_NORMAL, RK_NPU_MATMUL_A_LAYOUT_NATIVE_K16_M16}) {
        rk_npu_matmul_strategy s{};
        s.op_kind = RK_NPU_MATMUL_I8I8I32;
        s.M = m; s.N = n; s.K = k; s.k_tile = kt; s.n_tile = nt;
        s.wave_count = ceil_div(k, kt); s.n_groups = ceil_div(align_up(n, 32), nt);
        s.a_layout = layout; s.c_layout = RK_NPU_MATMUL_C_LAYOUT_NATIVE;
        s.npu_core_mask = mask; s.cpu_threads = 4; s.cpu_core_mask = 0xf0;
        rk_npu_matmul_workspace_requirements req{};
        CHECK(rk_npu_matmul_workspace_memory_query(&s, &req) == RK_NPU_OK);
        CHECK(req.wave_count == uint32_t(s.wave_count));
        std::unique_ptr<rk_npu_matmul_workspace, decltype(&rk_npu_matmul_workspace_free)> work(
            rk_npu_matmul_workspace_create(domain, &s), rk_npu_matmul_workspace_free);
        CHECK(work);
        std::vector<int32_t> out(ref.size());
        for (int trial = 0; trial < 3; ++trial) {
            std::fill(out.begin(), out.end(), INT32_MIN);
            CHECK(rk_npu_i8i8i32_run(work.get(), weights.get(), a.data(), out.data()) == RK_NPU_OK);
            auto bad = std::mismatch(out.begin(), out.end(), ref.begin());
            if (bad.first != out.end()) {
                const int idx = int(bad.first - out.begin());
                std::fprintf(stderr, "layout=%d trial=%d [%d,%d] got %d expected %lld\n",
                             int(layout), trial, idx / n, idx % n, *bad.first, (long long)*bad.second);
                throw std::runtime_error("incorrect INT32 result");
            }
        }
    }
}

void board() {
    std::unique_ptr<rk_npu_ctx, decltype(&rk_npu_close)> ctx(rk_npu_open(nullptr), rk_npu_close);
    CHECK(ctx);
    std::unique_ptr<rk_npu_iommu_domain, decltype(&rk_npu_iommu_domain_free)> domain(
        rk_npu_iommu_domain_create(ctx.get(), 0), rk_npu_iommu_domain_free);
    CHECK(domain);
    const Case cases[] = {
        {72, 3168, 181, 3168, 64, 7}, {128, 3328, 96, 3328, 32, 7},
        {48, 3584, 128, 3584, 128, 1}, {73, 3584, 191, 3584, 64, 7},
        {59, 3840, 64, 3840, 64, 1}, {60, 3840, 64, 3840, 64, 1},
        {64, 3840, 1280, 3840, 448, 7}, {128, 3840, 159, 3840, 64, 7},
        {64, 5120, 192, 5120, 64, 7}, {128, 7936, 185, 4096, 64, 7},
        {64, 8192, 192, 2752, 64, 7}, {12, 6656, 128, 6656, 128, 1},
        {12, 7168, 128, 7168, 64, 3}, {12, 7680, 128, 7680, 64, 3},
        {12, 8192, 128, 8192, 128, 1}, {28, 8192, 96, 8192, 32, 7},
        {65, 9728, 193, 4864, 96, 7}, {129, 7683, 127, 3840, 64, 3},
        {128, 9728, 181, 9728, 64, 7}, {64, 10240, 192, 10240, 64, 7}
    };
    std::mt19937 rng(337070);
    for (const auto& c : cases) exact(domain.get(), c, rng);
    std::puts("PASS INT8 exact full outputs against independent int64 products");
}
} // namespace

int main(int argc, char** argv) try {
    cpu();
    if (argc == 2 && !std::strcmp(argv[1], "--board")) board();
    else CHECK(argc == 1);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
