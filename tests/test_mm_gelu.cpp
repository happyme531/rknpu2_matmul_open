#include "../src/rk_npu_half_bits.h"
#include "rk_npu_mm_tune.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace bits = rknpu2_matmul_open::bits;
#define CHECK(x)                                                                                             \
    do {                                                                                                     \
        if (!(x))                                                                                            \
            throw std::runtime_error(std::string(#x) + " line " + std::to_string(__LINE__));                 \
    } while (0)
using Work = std::unique_ptr<rk_npu_mm_tuned_workspace, decltype(&rk_npu_mm_tuned_workspace_free)>;
using Weight = std::unique_ptr<rk_npu_mm_tuned_weights, decltype(&rk_npu_mm_tuned_weights_free)>;
struct Device {
    rk_npu_ctx *ctx = rk_npu_open(nullptr);
    rk_npu_iommu_domain *domain = ctx ? rk_npu_iommu_domain_create(ctx, 12) : nullptr;
    Device() { CHECK(ctx && domain); }
    ~Device() {
        rk_npu_iommu_domain_free(domain);
        rk_npu_close(ctx);
    }
};
double gelu(double x) { return .5 * x * (1. + std::tanh(.7978845608028654 * (x + .044715 * x * x * x))); }
rk_npu_mm_autotune_config config(int m, int n, int k, uint32_t mask = 7) {
    rk_npu_mm_autotune_config c;
    rk_npu_mm_autotune_config_init(&c, m, n, k);
    c.activation = RK_NPU_MM_ACT_GELU_TANH;
    c.host_type = RK_NPU_MM_HOST_F32;
    c.with_bias = 1;
    c.allowed_npu_core_mask = mask;
    return c;
}
Work workspace(Device& d, const rk_npu_mm_autotune_config& cfg, int nt) {
    rk_npu_mm_strategy strategy{};
    CHECK(!rk_npu_mm_strategy_default(&cfg, &strategy));
    if (nt) strategy.options.n_tile = nt;
    rk_npu_mm_tuned_workspace* raw = nullptr;
    CHECK(!rk_npu_mm_tuned_workspace_create(d.domain, &strategy, &raw));
    return Work(raw, rk_npu_mm_tuned_workspace_free);
}
void board(Device &d, int m, int n, int k, uint32_t mask, int nt, bool sparse = false) {
    const auto cfg = config(m, n, k, mask);
    auto work = workspace(d, cfg, nt);
    std::vector<uint16_t> b(size_t(k) * n);
    std::vector<float> a(size_t(m) * k), bias(n), previous(size_t(m) * n), out(previous.size() + 1);
    uint32_t rng = 0x31415926;
    auto random = [&]() {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };
    for (auto &v : a)
        v = (int(random() % 127) - 63) / 32.f;
    Weight weights[2] = {Weight(nullptr, rk_npu_mm_tuned_weights_free),
                         Weight(nullptr, rk_npu_mm_tuned_weights_free)};
    std::vector<std::vector<uint16_t>> sources;
    for (int layer = 0; layer < 2; ++layer) {
        for (int inner = 0; inner < k; ++inner) {
            if (sparse && inner != 0 && inner != 31 && inner != 32 && inner != k / 2 && inner != k - 1)
                continue;
            for (int j = 0; j < n; ++j)
                b[size_t(inner) * n + j] = bits::float_to_half((int(random() % 127) - 63) / 128.f);
        }
        sources.push_back(b);
        rk_npu_mm_tuned_weights *w = nullptr;
        CHECK(!rk_npu_mm_tuned_weights_create(d.domain, &cfg, b.data(), b.size() * 2, nullptr, &w));
        weights[layer].reset(w);
    }
    for (int layer : {0, 1, 0}) {
        for (int j = 0; j < n; ++j)
            bias[j] = ((sparse ? j % 501 - 250 : j - n / 2) / 64.f) + layer * .125f;
        const auto output_bytes = previous.size() * sizeof(float);
        CHECK(rk_npu_mm_tuned_run_weights(work.get(), a.data(), 0, weights[layer].get(),
            bias.data(), out.data(), output_bytes) == RK_NPU_ERR_NOMEM);
        out.back() = -123.f;
        CHECK(!rk_npu_mm_tuned_run_weights(work.get(), a.data(), a.size() * sizeof(float),
            weights[layer].get(), bias.data(), out.data(), output_bytes));
        CHECK(out.back() == -123.f);
        double max_error = 0;
        for (int r = 0; r < m; ++r)
            for (int j = 0; j < n; ++j) {
                double sum = bias[j];
                const auto dot = [&](int inner) {
                    return double(a[size_t(r) * k + inner]) *
                           bits::half_to_float(sources[layer][size_t(inner) * n + j]);
                };
                if (sparse) {
                    for (int inner : {0, 31, 32, k / 2, k - 1}) sum += dot(inner);
                } else {
                    for (int inner = 0; inner < k; ++inner) sum += dot(inner);
                }
                const float value = out[size_t(r) * n + j];
                const double error = std::abs(value - gelu(sum));
                max_error = std::max(max_error, error);
                if (!std::isfinite(value) || error > .003 + .003 * std::abs(gelu(sum))) {
                    std::fprintf(stderr, "r=%d n=%d sum=%.9g actual=%.9g expected=%.9g error=%.9g\n", r, j,
                                 sum, value, gelu(sum), error);
                    CHECK(false);
                }
                if (layer == 0) {
                    if (previous[size_t(r) * n + j] != 0)
                        CHECK(previous[size_t(r) * n + j] == value);
                    previous[size_t(r) * n + j] = value;
                }
            }
        std::printf("GELU M=%d N=%d K=%d mask=%u nt=%d layer=%d max_abs=%.8g PASS\n", m, n, k, mask, nt,
                    layer, max_error);
    }
}
void tails(Device &d) {
    const int m = 13, n = 35, k = 37;
    const float anchors[] = {-65504.f, -1000.f, -32.f, -4.f, -1.f,   -0.f,   0.f,
                             .001f,    1.f,     4.f,   16.f, 1000.f, 65504.f};
    std::vector<uint16_t> b(k * n);
    std::vector<float> a(m * k), bias(n), out(m * n);
    for (int r = 0; r < m; ++r)
        for (int i = 0; i < k; ++i)
            a[r * k + i] = anchors[r];
    for (int j = 0; j < n; ++j)
        b[(j % k) * n + j] = bits::float_to_half(1.f);
    const auto wc = config(m, n, k);
    rk_npu_mm_tuned_weights *wr = nullptr;
    CHECK(!rk_npu_mm_tuned_weights_create(d.domain, &wc, b.data(), b.size() * 2, nullptr, &wr));
    Weight weight(wr, rk_npu_mm_tuned_weights_free);
    auto work = workspace(d, wc, 0);
    for (int repeat = 0; repeat < 2; ++repeat) {
        for (int j = 0; j < n; ++j)
            bias[j] = (j % 7 - 3) / 128.f;
        CHECK(!rk_npu_mm_tuned_run_weights(work.get(), a.data(), a.size() * sizeof(float),
            weight.get(), bias.data(), out.data(), out.size() * sizeof(float)));
        for (int r = 0; r < m; ++r)
            for (int j = 0; j < n; ++j) {
                const float x = a[r * k] + bias[j];
                const float value = out[r * n + j];
                CHECK(std::isfinite(value) && std::abs(value - gelu(x)) < .002 + .00001 * std::abs(x));
            }
        std::reverse(a.begin(), a.end());
    }
    std::puts("GELU large tails / zero / padded rows PASS");
}
void tune_cache(Device& d) {
    auto c = config(260, 4304, 1152);
    c.warmup = 0;
    c.loops = c.repeats = 1;
    c.verbose = 1;
    char path[] = "/tmp/rknpu-gelu-cache-XXXXXX";
    CHECK(mkdtemp(path));
    struct Cache {
        const char* directory;
        ~Cache() { std::error_code error; std::filesystem::remove_all(directory, error); }
    } cache{path};
    rk_npu_mm_strategy tuned{}, loaded{};
    int hit = -1;
    CHECK(!rk_npu_mm_autotune_cached(d.domain, &c, path, 0, &tuned, nullptr, &hit) && !hit);
    CHECK(tuned.activation == RK_NPU_MM_ACT_GELU_TANH && !tuned.k_tile && tuned.total_us > 0);
    CHECK(!rk_npu_mm_autotune_cache_load(d.ctx, &c, path, &loaded, nullptr));
    CHECK(loaded.activation == tuned.activation && loaded.m_tile == tuned.m_tile &&
          loaded.options.n_tile == tuned.options.n_tile && loaded.options.a_layout == tuned.options.a_layout);
    // A valid key cannot authenticate a strategy for a different activation.
    const auto file = std::filesystem::directory_iterator(path)->path();
    {
        std::fstream profile(file, std::ios::in | std::ios::out);
        std::string header;
        CHECK(std::getline(profile, header) && header.rfind("RKMM2 ", 0) == 0);
        int field;
        for (int i = 0; i < 5; ++i) CHECK(profile >> field); // M, N, K, dtype, host IO
        profile >> std::ws;
        const auto activation = profile.tellg();
        CHECK(profile >> field && field == RK_NPU_MM_ACT_GELU_TANH);
        profile.seekp(activation);
        CHECK(profile << int(RK_NPU_MM_ACT_NONE));
    }
    CHECK(rk_npu_mm_autotune_cache_load(d.ctx, &c, path, &loaded, nullptr) == RK_NPU_ERR_CACHE_MISS);
    c.activation = RK_NPU_MM_ACT_NONE;
    CHECK(rk_npu_mm_autotune_cache_load(d.ctx, &c, path, &loaded, nullptr) == RK_NPU_ERR_CACHE_MISS);
    std::puts("GELU autotune/cache PASS");
}
int main(int argc, char **argv) {
    try {
        const bool cpu = argc == 2 && !std::strcmp(argv[1], "--cpu");
        const bool wide = argc == 2 && !std::strcmp(argv[1], "--wide");
        const bool sliced = argc == 2 && !std::strcmp(argv[1], "--sliced");
        CHECK(cpu || wide || sliced || (argc == 2 && !std::strcmp(argv[1], "--board")));
        const auto c = config(12944, 4304, 1152);
        rk_npu_mm_strategy s{};
        const auto merger = config(256, 17216, 4608);
        CHECK(!rk_npu_mm_strategy_default(&merger, &s) && s.options.n_tile == 5760);
        const auto single_core = config(260, 4304, 1152, 1);
        CHECK(!rk_npu_mm_strategy_default(&single_core, &s) && s.options.n_tile == 4320);
        CHECK(!rk_npu_mm_strategy_default(&c, &s));
        CHECK(s.m_tile == 128 && s.options.n_tile == 1440 && s.k_tile == 0);
        CHECK(s.activation == RK_NPU_MM_ACT_GELU_TANH && s.options.c_layout == RK_NPU_MM_LAYOUT_PANEL8);
        rk_npu_mm_tuned_workspace* bad = reinterpret_cast<rk_npu_mm_tuned_workspace*>(1);
        CHECK(rk_npu_mm_tuned_workspace_create(nullptr, &s, &bad) == RK_NPU_ERR_PARAM && !bad);
        const auto unsupported = config(8, 64, 5120);
        CHECK(rk_npu_mm_strategy_default(&unsupported, &s) != RK_NPU_OK);
        if (cpu) {
            std::puts("GELU CPU contract PASS");
            return 0;
        }
        Device d;
        s.m_tile = 512;
        s.options.n_tile = 32;
        CHECK(rk_npu_mm_tuned_workspace_create(d.domain, &s, &bad) == RK_NPU_ERR_PARAM && !bad);
        CHECK(!rk_npu_mm_strategy_default(&c, &s));
        s.options.n_tile = 8224;
        CHECK(rk_npu_mm_tuned_workspace_create(d.domain, &s, &bad) == RK_NPU_ERR_PARAM && !bad);
        if (sliced) {
            board(d, 7264, 4304, 1152, 7, 0, true);
            board(d, 12944, 4304, 1152, 7, 0, true);
            board(d, 1816, 17216, 4608, 7, 0, true);
            return 0;
        }
        if (wide) {
            board(d, 17, 96, 1152, 7, 0, true);
            board(d, 1024, 4304, 1152, 7, 0, true);
            board(d, 256, 17216, 4608, 7, 0, true);
            return 0;
        }
        for (auto mask : {1u, 2u, 4u, 3u, 7u}) {
            board(d, 3, 35, 37, mask, 32);
            board(d, 129, 160, 96, mask, 0);
        }
        board(d, 260, 4096, 1024, 7, 1376);
        tails(d);
        tune_cache(d);
        std::puts("GELU board PASS");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
