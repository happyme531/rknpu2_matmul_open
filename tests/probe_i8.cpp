// probe_i8 M N K [seed]: one i8 matmul through the library's plan, every
// element against the CPU; per-row count of wrong elements and worst error.
#include "test_common.h"
#include <cstdio>
#include <cstdlib>
using namespace rknpu2_matmul_open::test;
int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: probe_i8 M N K [seed]\n"); return 2; }
    const int M = std::atoi(argv[1]), N = std::atoi(argv[2]), K = std::atoi(argv[3]);
    std::mt19937 rng(argc > 4 ? std::atoi(argv[4]) : 1234567);
    rk_npu_ctx* ctx = rk_npu_open(nullptr);
    if (!ctx) return 1;
    rk_npu_iommu_domain* dom = rk_npu_iommu_domain_create(ctx, 0);
    rk_npu_matmul_i8_config cfg{};
    rk_npu_matmul_i8_config_init(&cfg, M, N, K);
    rk_npu_matmul_sizes sz{};
    if (rknpu2_matmul_open::detail::query_i8(&cfg, &sz) != RK_NPU_OK) return 3;
    std::printf("tasks %d in %llu wt %llu out %llu\n", sz.num_tasks,
                (unsigned long long)sz.input_bytes, (unsigned long long)sz.weight_bytes,
                (unsigned long long)sz.output_bytes);
    Buffers b;
    if (b.alloc(dom, sz)) return 4;
    b.max_tasks = 1 << 20;
    std::vector<int8_t> A((size_t)M * K), B((size_t)K * N);
    fill_i8(A, rng); fill_i8(B, rng);
    rknpu2_matmul_open::detail::pack_i8_a(&cfg, A.data(), &b.in);
    rknpu2_matmul_open::detail::pack_i8_b(&cfg, B.data(), &b.wt);
    std::memset(b.out.vaddr, 0x7f, b.out.size);
    rk_npu_mem_sync(ctx, &b.out, RK_NPU_SYNC_TO_DEVICE);
    sync_inputs_to_device(ctx, b);
    rk_npu_matmul_i8_plan* plan = rknpu2_matmul_open::detail::prepare_i8(dom, &cfg);
    int rc = rknpu2_matmul_open::detail::run_i8(ctx, plan, &b.in, &b.wt, &b.out);
    rknpu2_matmul_open::detail::free_i8_plan(plan);
    sync_output_from_device(ctx, b);
    std::vector<float> C((size_t)M * N);
    rknpu2_matmul_open::detail::unpack_i8_c(&cfg, &b.out, C.data());
    long bad = 0;
    for (int m = 0; m < M; ++m) {
        int rb = 0; double worst = 0; int first = -1;
        for (int n = 0; n < N; ++n) {
            const double d = std::fabs((double)C[(size_t)m * N + n] - ref_elem(N, K, A.data(), B.data(), m, n));
            if (d > 0) { ++rb; if (first < 0) first = n; worst = std::max(worst, d); }
        }
        bad += rb;
        if (rb) std::printf("row %3d: %3d wrong (first col %d), worst |err| %.0f, e.g. got %.0f ref %.0f\n",
                            m, rb, first, worst, C[(size_t)m * N + first], ref_elem(N, K, A.data(), B.data(), m, first));
    }
    std::printf("rc %d, %ld of %ld wrong\n", rc, bad, (long)M * N);
    b.free(ctx); rk_npu_iommu_domain_free(dom); rk_npu_close(ctx);
    return bad ? 1 : 0;
}
