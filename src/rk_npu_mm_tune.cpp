#include "rk_npu_mm_tune.h"
#include "rk_npu_autotune_common.h"
#include "rk_npu_autotune_cache.h"
#include "rk_npu_internal.h"
#include "rk_npu_half_bits.h"
#include "rk_npu_bfloat_bits.h"
#include "rk_npu_mm_linear.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <iomanip>
#include <istream>
#include <memory>
#include <map>
#include <omp.h>
#include <ostream>
#include <pthread.h>
#include <unistd.h>
#include <vector>

namespace tune = rknpu2_matmul_open::tune;
namespace bits = rknpu2_matmul_open::bits;
namespace detail = rknpu2_matmul_open::detail;
namespace {
// Bump when legal strategy geometry, layouts, execution or validation change.
uint32_t revision_for(rk_npu_mm_dtype type, rk_npu_mm_activation activation) {
    if (activation == RK_NPU_MM_ACT_GELU_TANH) return 2;
    return type == RK_NPU_MM_F16 ? 7 : 1;
}
using detail::kGeluPanel;
constexpr uint64_t kGeluOutputBudget = 16u << 20;
using detail::kMaxFullK;
constexpr int kWideKTile = 4096;
using detail::kMaxTaskN;
bool requires_k_partition(rk_npu_mm_dtype dtype, int k) {
    return dtype == RK_NPU_MM_F16 && k > kMaxFullK;
}
int environment_k_mode() {
    const char* value=std::getenv("RK_NPU_MM_K_TILING");
    if(!value || !*value || !std::strcmp(value,"fp16") || !std::strcmp(value,"on") || !std::strcmp(value,"1"))return 1;
    if(!std::strcmp(value,"off") || !std::strcmp(value,"0"))return 0;
    return -1;
}
using Clock = std::chrono::steady_clock;
class SearchProgress {
    const rk_npu_mm_autotune_config& config;
    const bool terminal;
    const Clock::time_point started = Clock::now();
    Clock::time_point phase_started{}, last{};
    const char* phase = "search";
    size_t done = 0, total = 0;
    bool line_open = false;

    void render(bool force = false) {
        const auto now = Clock::now();
        const double interval = terminal ? 0.25 : 5.0;
        if (!force && done != 3 && done != total &&
            std::chrono::duration<double>(now - last).count() < interval) return;
        const double seconds = std::chrono::duration<double>(now - started).count();
        const double phase_seconds = std::chrono::duration<double>(now - phase_started).count();
        char eta[32] = "--";
        if (done == total) std::snprintf(eta, sizeof(eta), "0.0s");
        else if (done >= 3)
            std::snprintf(eta, sizeof(eta), "%.1fs", phase_seconds * double(total - done) / double(done));
        const int fill = total ? int(done * 20 / total) : 0;
        const bool newline = !terminal || done == total;
        std::fprintf(stderr, "%sMM %s M=%d K=%d N=%d %s [%.*s%.*s] %zu/%zu (%zu%%) elapsed=%.1fs ETA=%s%s",
            terminal ? "\r" : "", config.activation == RK_NPU_MM_ACT_GELU_TANH ? "F16+GELU" :
                config.dtype == RK_NPU_MM_F16 ? "F16" : "BF16",
            config.M, config.K, config.N, phase, fill, "####################", 20 - fill, "....................",
            done, total, total ? done * 100 / total : 0, seconds, eta, newline ? "\n" : "");
        std::fflush(stderr);
        last = now;
        line_open = !newline;
    }
public:
    explicit SearchProgress(const rk_npu_mm_autotune_config& c)
        : config(c), terminal(::isatty(STDERR_FILENO) && c.verbose == 0) {}
    ~SearchProgress() { if (line_open) std::fputc('\n', stderr); }
    void begin(const char* name, size_t count) {
        phase = name; total = count; done = 0;
        phase_started = Clock::now();
        render(true);
    }
    void advance() { ++done; render(); }
};
using Plan = std::unique_ptr<rk_npu_mm_plan, decltype(&rk_npu_mm_plan_free)>;
using Work = std::unique_ptr<rk_npu_mm_workspace, decltype(&rk_npu_mm_workspace_free)>;
using Weight = std::unique_ptr<rk_npu_mm_packed_b, decltype(&rk_npu_mm_packed_b_free)>;
using TunedWork = std::unique_ptr<rk_npu_mm_tuned_workspace, decltype(&rk_npu_mm_tuned_workspace_free)>;
double us(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}
uint16_t encode(float x, rk_npu_mm_dtype type) {
    return type == RK_NPU_MM_BF16 ? bits::float_to_bfloat(x) : bits::float_to_half(x);
}
float decode(uint16_t x, rk_npu_mm_dtype type) {
    return type == RK_NPU_MM_BF16 ? bits::bfloat_to_float(x) : bits::half_to_float(x);
}
int normalize(const rk_npu_mm_autotune_config* src, rk_npu_mm_autotune_config& c) {
    if (!src) return RK_NPU_ERR_PARAM;
    c = *src;
    if (c.activation == RK_NPU_MM_ACT_GELU_TANH) {
        if (c.dtype != RK_NPU_MM_F16 || c.with_bias != 1) return RK_NPU_ERR_PARAM;
        c.allow_k_tiling = 0;
    } else if (c.activation != RK_NPU_MM_ACT_NONE) {
        return RK_NPU_ERR_PARAM;
    }
    if(c.dtype==RK_NPU_MM_BF16)c.allow_k_tiling=0;
    if (c.M < 1 || c.N < 1 || c.K < 1 || c.M > 65504 || c.N > 65504 || c.K > 65504 ||
        (c.dtype != RK_NPU_MM_F16 && c.dtype != RK_NPU_MM_BF16) ||
        (c.host_type != RK_NPU_MM_HOST_STORAGE && c.host_type != RK_NPU_MM_HOST_F32) ||
        (c.with_bias != 0 && c.with_bias != 1) ||
        (c.allow_k_tiling != 0 && c.allow_k_tiling != 1) ||
        c.warmup < 0 || c.loops < 1 || c.repeats < 1) return RK_NPU_ERR_PARAM;
    if (requires_k_partition(c.dtype, c.K) && !c.allow_k_tiling)
        return RK_NPU_MM_ERR_UNSUPPORTED;
    if (!c.allowed_npu_core_mask) c.allowed_npu_core_mask = 7;
    const auto mask = c.allowed_npu_core_mask;
    if (mask != 1 && mask != 2 && mask != 4 && mask != 3 && mask != 7) return RK_NPU_ERR_PARAM;
    const auto available = tune::process_cpu_mask();
    if (c.allowed_cpu_core_mask && (c.allowed_cpu_core_mask & available) != c.allowed_cpu_core_mask)
        return RK_NPU_ERR_PARAM;
    if (!c.allowed_cpu_core_mask)
        c.allowed_cpu_core_mask = tune::first_cpu_mask(tune::preferred_cpus(available), 4);
    if (__builtin_popcountll(c.allowed_cpu_core_mask) > 4) return RK_NPU_ERR_PARAM;
    return RK_NPU_OK;
}
int make_plan(const rk_npu_mm_strategy& s, Plan& p) {
    if (s.tuning_revision != revision_for(s.dtype, s.activation) || s.M < 1 || s.M > 65504 ||
        s.N < 1 || s.N > 65504 || s.K < 1 || s.K > 65504 || s.m_tile < 1 || s.m_tile > 65504 ||
        (s.dtype != RK_NPU_MM_F16 && s.dtype != RK_NPU_MM_BF16) ||
        (s.host_type != RK_NPU_MM_HOST_STORAGE && s.host_type != RK_NPU_MM_HOST_F32) ||
        (s.with_bias != 0 && s.with_bias != 1) ||
        s.options.split_k != 0 || (s.fused_io != 0 && s.fused_io != 1) ||
        s.k_tile < 0 || (s.k_tile && s.dtype != RK_NPU_MM_F16) ||
        (requires_k_partition(s.dtype, s.K) && (!s.k_tile || s.k_tile > kWideKTile)) ||
        (s.N > kMaxTaskN && (!s.options.n_tile || s.options.n_tile > kMaxTaskN)) ||
        (s.fused_io && (s.dtype != RK_NPU_MM_F16 || s.host_type != RK_NPU_MM_HOST_F32 || s.k_tile)))
        return RK_NPU_ERR_PARAM;
    if (s.activation == RK_NPU_MM_ACT_GELU_TANH) {
        if (s.dtype != RK_NPU_MM_F16 || !s.with_bias || s.k_tile || s.fused_io ||
            s.task_m_tile || s.options.c_layout != RK_NPU_MM_LAYOUT_PANEL8)
            return RK_NPU_ERR_PARAM;
    } else if (s.activation != RK_NPU_MM_ACT_NONE) return RK_NPU_ERR_PARAM;
    rk_npu_mm_plan* raw = nullptr;
    rk_npu_mm_desc desc;
    rk_npu_mm_desc_init(&desc, s.m_tile, s.N, s.K, 1);
    desc.a_type = desc.b_type = desc.c_type = s.dtype;
    const auto epilogue = s.activation == RK_NPU_MM_ACT_GELU_TANH
        ? detail::Epilogue::BiasGeluTanh : detail::Epilogue::None;
    const auto io = s.fused_io ? detail::LinearIO::FusedF32 :
        s.host_type == RK_NPU_MM_HOST_F32 ? detail::LinearIO::StagedF32 : detail::LinearIO::Storage;
    const int rc = detail::make_mm_plan(desc, s.options, s.task_m_tile, s.k_tile, epilogue, io, &raw);
    p.reset(raw);
    if (!rc && s.activation == RK_NPU_MM_ACT_GELU_TANH) {
        rk_npu_mm_info info{};
        rk_npu_mm_plan_get_info(raw, &info);
        if (info.device.output_bytes > kGeluOutputBudget) return RK_NPU_MM_ERR_UNSUPPORTED;
    }
    return rc;
}
rk_npu_mm_strategy baseline(const rk_npu_mm_autotune_config& c) {
    rk_npu_mm_strategy s{};
    s.M = c.M; s.N = c.N; s.K = c.K;
    s.dtype = c.dtype; s.host_type = c.host_type; s.with_bias = c.with_bias;
    s.activation = c.activation;
    s.m_tile = 128;
    rk_npu_mm_options_init(&s.options);
    s.options.a_layout = s.options.c_layout = RK_NPU_MM_LAYOUT_NATIVE;
    s.options.allowed_npu_core_mask = c.allowed_npu_core_mask;
    s.options.timeout_ms = c.timeout_ms;
    s.options.split_k = 0;
    if (requires_k_partition(c.dtype, c.K)) s.k_tile = kWideKTile;
    if (c.N > kMaxTaskN) s.options.n_tile = kMaxTaskN / 2;
    if (s.activation == RK_NPU_MM_ACT_GELU_TANH) {
        s.m_tile = std::min(128, align_up(c.M, kGeluPanel));
        const int cores = __builtin_popcount(c.allowed_npu_core_mask);
        s.options.n_tile = std::min(kMaxTaskN, align_up(ceil_div(align_up(c.N, 32), cores), 32));
        s.options.a_layout = c.K <= 1024 ? RK_NPU_MM_LAYOUT_PANEL8 : RK_NPU_MM_LAYOUT_NORMAL;
        s.options.c_layout = RK_NPU_MM_LAYOUT_PANEL8;
    }
    s.cpu_core_mask = c.allowed_cpu_core_mask;
    s.cpu_threads = __builtin_popcountll(s.cpu_core_mask);
    s.tuning_revision = revision_for(c.dtype, c.activation);
    return s;
}
std::vector<int> task_caps(const rk_npu_mm_strategy& s) {
    std::vector<int> caps{0,8,16,32,64,96,128,192,256};
    auto panel=[](rk_npu_mm_layout l) {return l==RK_NPU_MM_LAYOUT_PANEL8?8:l==RK_NPU_MM_LAYOUT_PANEL16?16:1;};
    const int alignment=std::max(panel(s.options.a_layout),panel(s.options.c_layout));
    const int cores=__builtin_popcount(s.options.allowed_npu_core_mask);
    for(int groups=1;groups<=4;++groups) {
        const int balanced=ceil_div(s.m_tile,cores*groups);
        caps.push_back(align_up(balanced,alignment));
        caps.push_back(std::max(alignment,balanced/alignment*alignment));
        if(alignment==1)caps.push_back(align_up(balanced,8));
    }
    std::sort(caps.begin(),caps.end());caps.erase(std::unique(caps.begin(),caps.end()),caps.end());
    return caps;
}
std::vector<int> k_tiles(int k) {
    std::vector<int> result;
    for (int tile : {256, 512, 1024, 2048, align_up(ceil_div(k, 2), 32), align_up(ceil_div(k, 3), 32)})
        if (tile < k && ceil_div(k, tile) <= 32
            && (!requires_k_partition(RK_NPU_MM_F16, k) || tile <= kWideKTile))
            result.push_back(tile);
    if (requires_k_partition(RK_NPU_MM_F16, k)) result.push_back(kWideKTile);
    std::sort(result.begin(),result.end());
    result.erase(std::unique(result.begin(),result.end()),result.end());
    return result;
}
using PartitionCosts = std::map<int, double>;

std::vector<rk_npu_mm_strategy> gelu_candidates(const rk_npu_mm_strategy& base) {
    std::vector<rk_npu_mm_strategy> result{base};
    std::vector<int> n_tiles{base.options.n_tile, std::min(kMaxTaskN, align_up(base.N, 32))};
    for (int n : {1024, 2048, 4096})
        if (n < base.N) n_tiles.push_back(n);
    std::sort(n_tiles.begin(), n_tiles.end());
    n_tiles.erase(std::unique(n_tiles.begin(), n_tiles.end()), n_tiles.end());
    const int full_m = align_up(base.M, kGeluPanel);
    std::vector<int> m_tiles{full_m};
    for (int m : {32, 64, 128, 256, 512})
        if (m < full_m) m_tiles.push_back(m);
    for (int m : m_tiles) {
        for (int n : n_tiles) {
            for (auto a : {RK_NPU_MM_LAYOUT_NORMAL, RK_NPU_MM_LAYOUT_PANEL8}) {
                if (a == RK_NPU_MM_LAYOUT_PANEL8 && base.K > 1024) continue;
                if (m == base.m_tile && n == base.options.n_tile && a == base.options.a_layout) continue;
                auto s = base;
                s.m_tile = m;
                s.options.n_tile = n;
                s.options.a_layout = a;
                Plan unused(nullptr, rk_npu_mm_plan_free);
                if (!make_plan(s, unused)) result.push_back(s);
            }
        }
    }
    return result;
}

std::pair<int,int> weight_partition(const rk_npu_mm_strategy& s) {
    if(s.k_tile>0)return {ceil_div(s.K,s.k_tile),s.k_tile};
    return {1,s.K};
}

double partition_bytes(const rk_npu_mm_strategy& strategy, const rk_npu_mm_info& plan) {
    const int padded_n = align_up(strategy.N, 32);
    const int n_tiles = strategy.options.n_tile
        ? ceil_div(padded_n, strategy.options.n_tile) : 1;
    const int m_tiles = plan.device.num_tasks / plan.split_count / n_tiles;
    const double weight = double(plan.device.weight_bytes) * m_tiles;
    const double input = double(plan.device.input_bytes) * n_tiles;
    // Estimate partial traffic as one write per split and one read per merge.
    const double partials = double(strategy.m_tile) * padded_n * sizeof(uint16_t)
        * (2 * plan.split_count - 1);
    return (weight + input + partials) * ceil_div(strategy.M, strategy.m_tile);
}

std::vector<rk_npu_mm_strategy> candidates(const rk_npu_mm_autotune_config& c,
                                           PartitionCosts* partition_costs = nullptr) {
    const auto base = baseline(c);
    if (c.activation == RK_NPU_MM_ACT_GELU_TANH) return gelu_candidates(base);
    std::vector<rk_npu_mm_strategy> result;
    // Always measure the production fallback first.
    result.push_back(base);
    std::vector<int> rows{c.M};
    const std::vector<int> m_values = c.dtype == RK_NPU_MM_F16
        ? std::vector<int>{16,32,64,96,128,192,256,384,512,768,1024}
        : std::vector<int>{32,64,128,256,512};
    for (int m : m_values)
        if (m < c.M && (c.dtype != RK_NPU_MM_F16 || m >= std::max(16, c.M / 8))) rows.push_back(m);
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    const int an = align_up(c.N, 32);
    std::vector<int> tiles{0};
    const std::vector<int> n_values = c.dtype == RK_NPU_MM_F16
        ? std::vector<int>{128,256,512,1024,2048,4096} : std::vector<int>{256,512,1024};
    for (int nt : n_values) if (nt < an) tiles.push_back(nt);
    const int balanced = align_up(ceil_div(an, __builtin_popcount(c.allowed_npu_core_mask)), 32);
    if (balanced < an) tiles.push_back(balanced);
    std::sort(tiles.begin(), tiles.end());
    tiles.erase(std::unique(tiles.begin(), tiles.end()), tiles.end());
    std::vector<int> kt;
    if (!base.k_tile) kt.push_back(0);
    if(c.dtype==RK_NPU_MM_F16 && c.allow_k_tiling && c.K>1024) {
        auto tiles=k_tiles(c.K);kt.insert(kt.end(),tiles.begin(),tiles.end());
    }
    for(int tile_k:kt) {
        const auto recipes = c.dtype == RK_NPU_MM_F16
            ? std::vector<std::pair<int,int>>{{0,0},{0,1},{1,0},{1,1},{2,1},{3,1},{0,2},{2,2},{3,3}}
            : std::vector<std::pair<int,int>>{{0,0},{0,1},{1,0},{1,1}};
        for (int m : rows) for (int nt : tiles) for (auto layout : recipes) {
            const int a = layout.first, d = layout.second;
            auto s = base;
            s.m_tile = m; s.options.n_tile = nt; s.k_tile=tile_k;
            s.fused_io = c.dtype == RK_NPU_MM_F16 && c.host_type == RK_NPU_MM_HOST_F32 && !tile_k;
            s.options.a_layout = static_cast<rk_npu_mm_layout>(a);
            s.options.c_layout = static_cast<rk_npu_mm_layout>(d);
            if (m == base.m_tile && nt == base.options.n_tile && tile_k == base.k_tile &&
                a == 1 && d == 1 && !s.fused_io) continue;
            Plan p(nullptr, rk_npu_mm_plan_free);
            if (make_plan(s, p)) continue;
            result.push_back(s);
            if (partition_costs && tile_k) {
                rk_npu_mm_info info{};
                if (rk_npu_mm_plan_get_info(p.get(), &info)) continue;
                const double bytes = partition_bytes(s, info);
                auto [it, inserted] = partition_costs->try_emplace(tile_k, bytes);
                if (!inserted) it->second = std::min(it->second, bytes);
            }
        }
    }
    return result;
}

size_t shortlist_partitions(std::vector<rk_npu_mm_strategy>& search,
                          const PartitionCosts& costs, bool verbose) {
    if (costs.size() <= 2) return search.size();
    std::vector<std::pair<int, double>> ranked(costs.begin(), costs.end());
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        return a.second == b.second ? a.first > b.first : a.second < b.second;
    });
    const int first = ranked[0].first, second = ranked[1].first;
    if (verbose) std::fprintf(stderr, "MM split-K shortlist: %d, %d plus baseline and full K\n", first, second);
    // Keep the baseline even when it needs a K partition.
    auto end = std::stable_partition(search.begin() + 1, search.end(), [&](const auto& s) {
        return !s.k_tile || s.k_tile == first || s.k_tile == second;
    });
    return size_t(end - search.begin());
}

struct CpuScope {
    int threads, old_threads = omp_get_max_threads(), old_dynamic = omp_get_dynamic();
    std::vector<cpu_set_t> saved;
    explicit CpuScope(uint64_t mask) : threads(__builtin_popcountll(mask)), saved(threads) {
        omp_set_dynamic(0);
#pragma omp parallel num_threads(threads)
        {
            auto& set = saved[omp_get_thread_num()];
            CPU_ZERO(&set);
            pthread_getaffinity_np(pthread_self(), sizeof(set), &set);
        }
        tune::pin_openmp_team(mask, threads);
        tune::set_thread_cpu_mask(mask);
    }
    ~CpuScope() {
#pragma omp parallel num_threads(threads)
        {
            auto& set = saved[omp_get_thread_num()];
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }
        omp_set_num_threads(old_threads);
        omp_set_dynamic(old_dynamic);
    }
};
std::vector<uint64_t> key(rk_npu_ctx* ctx, const rk_npu_mm_autotune_config& c) {
    std::vector<uint64_t> result{revision_for(c.dtype, c.activation), ctx->driver_version, uint64_t(c.M), uint64_t(c.N), uint64_t(c.K),
        uint64_t(c.dtype), uint64_t(c.host_type), uint64_t(c.with_bias),
        c.allowed_npu_core_mask, c.allowed_cpu_core_mask, 0, // fixed split policy
        uint64_t(c.warmup), uint64_t(c.loops), uint64_t(c.repeats), c.timeout_ms};
    if(c.dtype==RK_NPU_MM_F16) {
        result.push_back(c.allow_k_tiling);
    }
    if (c.activation != RK_NPU_MM_ACT_NONE) result.push_back(uint64_t(c.activation));
    return result;
}
std::string path_for(const std::vector<uint64_t>& k, const char* directory) {
    tune::Hash hash;
    for (auto v : k) hash.mix(v);
    return tune::cache_path(hash.value, directory, "rk_npu_mm");
}
std::vector<uint64_t> partition_key(rk_npu_ctx* ctx,rk_npu_mm_autotune_config c,int tile) {
    c.M=0;auto result=key(ctx,c);result.push_back(tile);return result;
}
int save_partition(rk_npu_ctx* ctx,const rk_npu_mm_autotune_config& c,const char* directory,int tile) {
    if(!tile || c.dtype!=RK_NPU_MM_F16)return RK_NPU_OK;
    const auto identity=partition_key(ctx,c,tile);
    return tune::save_cache(path_for(identity,directory),[&](std::ostream& out) {
        out<<"RKMMK7";for(auto v:identity)out<<' '<<v;out<<'\n';
    });
}
void write_strategy(std::ostream& out, const rk_npu_mm_strategy& s) {
    out << s.M << ' ' << s.N << ' ' << s.K << ' ' << int(s.dtype) << ' ' << int(s.host_type)
        << ' ' << int(s.activation) << ' ' << s.with_bias << ' ' << s.m_tile;
    if (s.dtype == RK_NPU_MM_F16) out << ' ' << s.task_m_tile << ' ' << s.fused_io << ' ' << s.k_tile;
    out << ' ' << int(s.options.a_layout)
        << ' ' << int(s.options.c_layout) << ' ' << s.options.n_tile << ' ' << s.options.split_k
        << ' ' << s.options.allowed_npu_core_mask << ' ' << s.options.timeout_ms
        << ' ' << s.cpu_core_mask << ' ' << s.cpu_threads << ' ' << s.tuning_revision
        << ' ' << s.total_us << ' ' << s.jitter_pct << ' ' << s.robust_us
        << ' ' << s.workspace_us << ' ' << s.weight_us << ' ' << s.max_abs_error << '\n';
}
bool read_strategy(std::istream& in, const rk_npu_mm_autotune_config& c, rk_npu_mm_strategy& s, bool legacy) {
    s={};
    int dtype, host, a, d;
    rk_npu_mm_options_init(&s.options);
    if (!(in >> s.M >> s.N >> s.K >> dtype >> host)) return false;
    int activation = RK_NPU_MM_ACT_NONE;
    if (!legacy && !(in >> activation)) return false;
    if (activation != int(c.activation) || !(in >> s.with_bias >> s.m_tile)) return false;
    s.activation = static_cast<rk_npu_mm_activation>(activation);
    if (c.dtype == RK_NPU_MM_F16) {
        if(!(in>>s.task_m_tile>>s.fused_io>>s.k_tile))return false;
    }
    if (!(in >> a >> d
        >> s.options.n_tile >> s.options.split_k >> s.options.allowed_npu_core_mask
        >> s.options.timeout_ms >> s.cpu_core_mask >> s.cpu_threads >> s.tuning_revision
        >> s.total_us >> s.jitter_pct >> s.robust_us >> s.workspace_us >> s.weight_us
        >> s.max_abs_error)) return false;
    s.dtype = static_cast<rk_npu_mm_dtype>(dtype);
    s.host_type = static_cast<rk_npu_mm_host_type>(host);
    s.options.a_layout = static_cast<rk_npu_mm_layout>(a);
    s.options.c_layout = static_cast<rk_npu_mm_layout>(d);
    if(s.tuning_revision!=revision_for(c.dtype, c.activation))return false;
    if (s.M != c.M || s.N != c.N || s.K != c.K || s.dtype != c.dtype || s.host_type != c.host_type ||
        s.with_bias != c.with_bias || s.options.allowed_npu_core_mask != c.allowed_npu_core_mask ||
        s.options.timeout_ms != c.timeout_ms || s.cpu_core_mask != c.allowed_cpu_core_mask ||
        s.cpu_threads != __builtin_popcountll(c.allowed_cpu_core_mask)) return false;
    for (double v : {s.total_us, s.jitter_pct, s.robust_us, s.workspace_us, s.weight_us, s.max_abs_error})
        if (!std::isfinite(v) || v < 0) return false;
    if (s.total_us <= 0 || s.robust_us < s.total_us) return false;
    Plan plan(nullptr, rk_npu_mm_plan_free);
    if (make_plan(s, plan)) return false;
    const auto all = candidates(c);
    const auto caps=task_caps(s);
    return std::any_of(all.begin(), all.end(), [&](const auto& q) {
        return s.m_tile == q.m_tile && s.options.n_tile == q.options.n_tile &&
            s.options.a_layout == q.options.a_layout && s.options.c_layout == q.options.c_layout &&
            s.options.split_k == q.options.split_k && s.tuning_revision == revision_for(c.dtype, c.activation) &&
            s.k_tile==q.k_tile &&
            (s.task_m_tile == 0 || (c.dtype == RK_NPU_MM_F16 &&
             std::binary_search(caps.begin(),caps.end(),s.task_m_tile)));
    });
}
int load_profile(rk_npu_ctx* ctx,const rk_npu_mm_autotune_config& c,const char* directory,
    rk_npu_mm_strategy& fastest,rk_npu_mm_strategy& stable) {
    const auto identity=key(ctx,c);
    return tune::load_cache(path_for(identity,directory),[&](std::istream& in) {
        std::string magic;
        if (!(in >> magic)) return false;
        const bool legacy = magic == "RKMM1" && c.activation == RK_NPU_MM_ACT_NONE;
        if (!legacy && magic != "RKMM2") return false;
        for(auto expected:identity) {uint64_t value;if(!(in>>value) || value!=expected)return false;}
        return read_strategy(in,c,fastest,legacy) && read_strategy(in,c,stable,legacy);
    });
}
} // namespace

struct rk_npu_mm_tuned_workspace {
    rk_npu_mm_strategy strategy{};
    Work work{nullptr, rk_npu_mm_workspace_free};
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
};

extern "C" void rk_npu_mm_autotune_config_init(rk_npu_mm_autotune_config* c, int m, int n, int k) {
    if (!c) return;
    *c = {};
    c->M = m; c->N = n; c->K = k;
    c->dtype = RK_NPU_MM_F16; c->host_type = RK_NPU_MM_HOST_STORAGE;
    c->allowed_npu_core_mask = 7;
    c->allow_k_tiling=environment_k_mode();
    c->warmup = 1; c->loops = 3; c->repeats = 3; c->timeout_ms = 500;
}
extern "C" int rk_npu_mm_strategy_default(const rk_npu_mm_autotune_config* src, rk_npu_mm_strategy* out) {
    if (!out) return RK_NPU_ERR_PARAM;
    rk_npu_mm_autotune_config c;
    const int rc = normalize(src, c);
    if (rc) return rc;
    auto s = baseline(c);
    Plan p(nullptr, rk_npu_mm_plan_free);
    const int result = make_plan(s, p);
    if (!result) *out = s;
    return result;
}
extern "C" int rk_npu_mm_tuned_packed_b_create(rk_npu_iommu_domain* domain,
    const rk_npu_mm_strategy* s, const uint16_t* b, uint64_t bytes, rk_npu_mm_packed_b** out) {
    if (!out) return RK_NPU_ERR_PARAM;
    *out = nullptr;
    if (!s) return RK_NPU_ERR_PARAM;
    Plan p(nullptr, rk_npu_mm_plan_free);
    int rc = make_plan(*s, p);
    if (!rc) rc = rk_npu_mm_packed_b_create(domain, p.get(), b, bytes, out);
    return rc;
}
extern "C" int rk_npu_mm_tuned_workspace_create(rk_npu_iommu_domain* domain,
    const rk_npu_mm_strategy* s, rk_npu_mm_tuned_workspace** out) {
    if (!out) return RK_NPU_ERR_PARAM;
    *out = nullptr;
    if (!s) return RK_NPU_ERR_PARAM;
    try {
        TunedWork w(new rk_npu_mm_tuned_workspace, rk_npu_mm_tuned_workspace_free);
        w->strategy = *s;
        Plan plan(nullptr, rk_npu_mm_plan_free);
        int rc = make_plan(*s, plan);
        if (rc) return rc;
        rk_npu_mm_workspace* raw = nullptr;
        rc = detail::linear_workspace(domain, plan.get(), &raw);
        if (rc) return rc;
        w->work.reset(raw);
        *out = w.release();
        return RK_NPU_OK;
    } catch (const std::bad_alloc&) { return RK_NPU_ERR_NOMEM; }
}
extern "C" void rk_npu_mm_tuned_workspace_free(rk_npu_mm_tuned_workspace* w) { delete w; }
extern "C" int rk_npu_mm_tuned_run(rk_npu_mm_tuned_workspace* w, const void* input, uint64_t ab,
    const rk_npu_mm_packed_b* weight, const float* bias, void* output, uint64_t cb) {
    if (!w || !input || !output || !weight) return RK_NPU_ERR_PARAM;
    if (w->busy.test_and_set(std::memory_order_acquire)) return RK_NPU_ERR_BUSY;
    struct Unlock { rk_npu_mm_tuned_workspace* w; ~Unlock() { w->busy.clear(std::memory_order_release); } } guard{w};
    const auto& s = w->strategy;
    const int bytes = s.host_type == RK_NPU_MM_HOST_F32 ? 4 : 2;
    const uint64_t na = uint64_t(s.M) * s.K * bytes, nc = uint64_t(s.M) * s.N * bytes;
    const auto ai = reinterpret_cast<uintptr_t>(input), ci = reinterpret_cast<uintptr_t>(output);
    if (ai % bytes || ci % bytes || ai > UINTPTR_MAX - na || ci > UINTPTR_MAX - nc ||
        (ai < ci + nc && ci < ai + na) || bool(bias) != bool(s.with_bias)) return RK_NPU_ERR_PARAM;
    if (ab < na || cb < nc) return RK_NPU_ERR_NOMEM;
    int rc = detail::linear_bind(*w->work, *weight, bias);
    if (rc) return rc;
    for (int first = 0; first < s.M; first += s.m_tile) {
        const int rows = std::min(s.m_tile, s.M - first);
        rc = detail::linear_tile(*w->work,
            static_cast<const char*>(input) + size_t(first) * s.K * bytes, *weight, bias,
            static_cast<char*>(output) + size_t(first) * s.N * bytes, rows);
        if (rc) return rc;
    }
    return RK_NPU_OK;
}

static int autotune_impl(rk_npu_iommu_domain* domain, const rk_npu_mm_autotune_config* src,
    rk_npu_mm_strategy* fastest, rk_npu_mm_strategy* stable) {
    if (!domain || !domain->ctx || (!fastest && !stable)) return RK_NPU_ERR_PARAM;
    rk_npu_mm_autotune_config c;
    int rc = normalize(src, c);
    if (rc) return rc;
    try {
        CpuScope affinity(c.allowed_cpu_core_mask);
        // Eight independent per-row coefficients and nonperiodic B give an
        // O(8*M*N + K*N) full-output oracle, independent of device layouts.
        std::vector<float> coefficients(size_t(c.M) * 8), sums(size_t(c.N) * 8, 0.f);
        std::vector<uint16_t> a(size_t(c.M) * c.K), b(size_t(c.K) * c.N), out(size_t(c.M) * c.N);
        std::vector<float> af(a.size()), cf(out.size()), reference(out.size()), bias(c.N);
        const bool gelu = c.activation == RK_NPU_MM_ACT_GELU_TANH;
        uint32_t rng = 0x6d6d4631;
        auto random = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
        for (auto& v : coefficients) v = decode(encode((int(random() % 127) - 63) / 256.f, c.dtype), c.dtype);
        for (int m = 0; m < c.M; ++m) for (int k = 0; k < c.K; ++k) {
            const size_t j = size_t(m) * c.K + k;
            af[j] = coefficients[size_t(m) * 8 + k % 8]; a[j] = encode(af[j], c.dtype);
        }
        for (int k = 0; k < c.K; ++k) for (int n = 0; n < c.N; ++n) {
            const auto v = encode((int(random() % 127) - 63) / 512.f, c.dtype);
            b[size_t(k) * c.N + n] = v; sums[size_t(k % 8) * c.N + n] += decode(v, c.dtype);
        }
        for (int n = 0; n < c.N; ++n) bias[n] = c.with_bias ? (int(random() % 63) - 31) / 1024.f : 0.f;
        for (int m = 0; m < c.M; ++m) for (int n = 0; n < c.N; ++n) {
            double value = 0;
            for (int t = 0; t < 8; ++t) value += double(coefficients[size_t(m) * 8 + t]) * sums[size_t(t) * c.N + n];
            float expected = float(value) + bias[n];
            if (gelu) {
                const double x = value + bias[n];
                expected = float(.5 * x * (1. + std::tanh(.7978845608028654 * (x + .044715 * x * x * x))));
            }
            reference[size_t(m) * c.N + n] = expected;
        }
        rk_npu_mm_strategy best{}, robust{};
        bool found = false;
        struct SharedWeight {Weight value{nullptr,rk_npu_mm_packed_b_free};double us=0;};
        std::map<std::pair<int,int>,SharedWeight> common_weights;
        PartitionCosts costs;
        const bool score_partitions = c.dtype == RK_NPU_MM_F16 && c.allow_k_tiling;
        auto search = candidates(c, score_partitions ? &costs : nullptr);
        SearchProgress progress(c);
        std::vector<rk_npu_mm_strategy> per_layout;
        auto measure = [&](rk_npu_mm_strategy s, bool final) -> int {
            const auto start = Clock::now();
            rk_npu_mm_tuned_workspace* raw = nullptr;
            rc = rk_npu_mm_tuned_workspace_create(domain, &s, &raw);
            TunedWork work(raw, rk_npu_mm_tuned_workspace_free);
            if (rc) return rc;
            const auto prepared = Clock::now();
            rk_npu_mm_packed_b* wb = nullptr;
            Weight weight(nullptr, rk_npu_mm_packed_b_free);
            const bool common = c.dtype == RK_NPU_MM_F16;
            const auto partition = weight_partition(s);
            if (common && common_weights.count(partition)) {
                wb = common_weights.at(partition).value.get();
                s.weight_us = common_weights.at(partition).us;
            } else {
                rc = rk_npu_mm_tuned_packed_b_create(domain, &s, b.data(), b.size() * 2, &wb);
                if (rc) return rc;
                s.weight_us = us(prepared, Clock::now());
                if (common) {auto& entry=common_weights[partition];entry.value.reset(wb);entry.us=s.weight_us;}
                else weight.reset(wb);
            }
            s.workspace_us = us(start, prepared);
            double max_error = 0;
            bool valid = true;
            auto validate = [&]() {
                const float atol = c.dtype == RK_NPU_MM_BF16 ? 0.015f : 0.003f;
                const float rtol = c.dtype == RK_NPU_MM_BF16 ? 0.02f : 0.005f;
                for (size_t j = 0; j < out.size(); ++j) {
                    const float v = c.host_type == RK_NPU_MM_HOST_F32 ? cf[j] : decode(out[j], c.dtype);
                    const double error = std::abs(double(v) - reference[j]);
                    if (!std::isfinite(v) || error > atol + rtol * std::abs(reference[j])) valid = false;
                    max_error = std::max(max_error, error);
                }
                return valid;
            };
            int sample = 0;
            auto run = [&](tune::Sample& timing) {
                const auto begin = Clock::now();
                const int result = rk_npu_mm_tuned_run(work.get(),
                    c.host_type == RK_NPU_MM_HOST_F32 ? static_cast<void*>(af.data()) : a.data(),
                    a.size() * (c.host_type == RK_NPU_MM_HOST_F32 ? 4 : 2), wb,
                    c.with_bias ? bias.data() : nullptr,
                    c.host_type == RK_NPU_MM_HOST_F32 ? static_cast<void*>(cf.data()) : out.data(),
                    out.size() * (c.host_type == RK_NPU_MM_HOST_F32 ? 4 : 2));
                timing.total_us = us(begin, Clock::now());
                if (c.verbose >= 2) std::fprintf(stderr, "MM sample %d M=%d tile=%d Ntile=%d A=%d C=%d split=%d us=%.3f\n",
                    sample++, c.M, s.m_tile, s.options.n_tile, int(s.options.a_layout), int(s.options.c_layout), s.options.split_k, timing.total_us);
                return result;
            };
            tune::Score score;
            rc = tune::measure({c.warmup, final ? c.loops : 1, final ? c.repeats : 1}, run, validate, score);
            if (rc && valid) return rc; // device/submit failures stop the search
            if (!valid) {
                if (c.verbose) std::fprintf(stderr, "MM rejected tile=%d Ntile=%d A=%d C=%d split=%d max_abs=%.6g\n",
                    s.m_tile, s.options.n_tile, int(s.options.a_layout), int(s.options.c_layout), s.options.split_k, max_error);
                return RK_NPU_OK;
            }
            s.total_us = score.total_us; s.robust_us = score.robust_us;
            s.jitter_pct = score.jitter_pct; s.max_abs_error = max_error;
            if (c.verbose) std::fprintf(stderr, "MM phase=%s M=%d K=%d N=%d dtype=%d tile=%d Ntile=%d A=%d C=%d split=%d taskM=%d fused=%d Ktile=%d npu_reduce=%d total=%.3f robust=%.3f max_abs=%.6g\n",
                final ? "final" : "coarse", c.M, c.K, c.N, int(c.dtype), s.m_tile, s.options.n_tile, int(s.options.a_layout), int(s.options.c_layout),
                s.options.split_k, s.task_m_tile, s.fused_io,s.k_tile,int(s.k_tile>0),s.total_us, s.robust_us, s.max_abs_error);
            if (!final) {
                auto it = std::find_if(per_layout.begin(), per_layout.end(), [&](const auto& q) {
                    return q.options.a_layout == s.options.a_layout && q.options.c_layout == s.options.c_layout &&
                        q.k_tile==s.k_tile && q.options.split_k==s.options.split_k;
                });
                if (it == per_layout.end()) per_layout.push_back(s);
                else if (s.total_us < it->total_us) *it = s;
                return RK_NPU_OK;
            }
            if (!found || s.total_us < best.total_us) best = s;
            if (!found || s.robust_us < robust.robust_us) robust = s;
            found = true;
            return RK_NPU_OK;
        };
        auto phase = [&](const char* name, auto first, auto last, bool final) -> int {
            progress.begin(name, size_t(last - first));
            for (; first != last; ++first) {
                const int status = measure(*first, final);
                if (status) return status;
                progress.advance();
            }
            return RK_NPU_OK;
        };
        if (gelu || c.dtype != RK_NPU_MM_F16) {
            rc = phase("search", search.begin(), search.end(), true);
        } else {
            auto refine = [&](auto first, auto last, bool include_baseline) -> int {
                per_layout.clear();
                int status = phase("coarse", first, last, false);
                if (status) return status;
                std::vector<rk_npu_mm_strategy> trials;
                if (include_baseline) trials.push_back(baseline(c));
                for (const auto& seed : per_layout) {
                    for (int io : {seed.fused_io, 1 - seed.fused_io}) {
                        if (io && (c.host_type != RK_NPU_MM_HOST_F32 || seed.k_tile)) continue;
                        for (int cap : task_caps(seed)) {
                            auto trial = seed;
                            trial.task_m_tile = cap;
                            trial.fused_io = io;
                            Plan plan(nullptr, rk_npu_mm_plan_free);
                            if (!make_plan(trial, plan)) trials.push_back(trial);
                        }
                    }
                }
                return phase("refine", trials.begin(), trials.end(), true);
            };
            const auto split = search.begin() + shortlist_partitions(search, costs, c.verbose != 0);
            rc = refine(search.begin(), split, true);
            if (!rc && !found && split != search.end()) rc = refine(split, search.end(), false);
        }
        if (rc || !found) return rc ? rc : RK_NPU_ERR_PARAM;
        if (fastest) *fastest = best;
        if (stable) *stable = robust;
        return RK_NPU_OK;
    } catch (const std::bad_alloc&) { return RK_NPU_ERR_NOMEM; }
}
extern "C" int rk_npu_mm_autotune(rk_npu_iommu_domain* domain,
    const rk_npu_mm_autotune_config* c,rk_npu_mm_strategy* fastest,rk_npu_mm_strategy* stable) {
    return autotune_impl(domain,c,fastest,stable);
}
extern "C" int rk_npu_mm_autotune_cache_load(rk_npu_ctx* ctx,
    const rk_npu_mm_autotune_config* src, const char* directory,
    rk_npu_mm_strategy* fastest, rk_npu_mm_strategy* stable) {
    if (!ctx || (!fastest && !stable)) return RK_NPU_ERR_PARAM;
    rk_npu_mm_autotune_config c;
    int rc = normalize(src, c);
    if (rc) return rc;
    rk_npu_mm_strategy f{}, s{};
    rc=load_profile(ctx,c,directory,f,s);
    if (!rc) { if (fastest) *fastest = f; if (stable) *stable = s; }
    return rc;
}
extern "C" int rk_npu_mm_autotune_cached(rk_npu_iommu_domain* domain,
    const rk_npu_mm_autotune_config* src, const char* directory, int refresh,
    rk_npu_mm_strategy* fastest, rk_npu_mm_strategy* stable, int* hit) {
    if (hit) *hit = 0;
    if (!domain || !domain->ctx || (!fastest && !stable)) return RK_NPU_ERR_PARAM;
    rk_npu_mm_autotune_config c;
    int rc = normalize(src, c);
    if (rc) return rc;
    rk_npu_mm_strategy f{}, s{};
    if (!refresh) {
        rc = rk_npu_mm_autotune_cache_load(domain->ctx, &c, directory, &f, &s);
        if (!rc) { if (hit) *hit = 1; }
        else if (rc != RK_NPU_ERR_CACHE_MISS) return rc;
    }
    if (refresh || rc == RK_NPU_ERR_CACHE_MISS) {
        rc=autotune_impl(domain,&c,&f,&s);
        if (rc) return rc;
        const auto identity = key(domain->ctx, c);
        rc = tune::save_cache(path_for(identity, directory), [&](std::ostream& out) {
            out << "RKMM2";
            for (auto v : identity) out << ' ' << v;
            out << '\n' << std::setprecision(17);
            write_strategy(out, f); write_strategy(out, s);
        });
        if (rc) return rc;
    }
    rc=save_partition(domain->ctx,c,directory,f.k_tile);
    if(rc)return rc;
    if (fastest) *fastest = f;
    if (stable) *stable = s;
    return RK_NPU_OK;
}
static int load_weight_tiles(rk_npu_ctx* ctx,
    const rk_npu_mm_autotune_config* src,const char* directory,int* tiles,int capacity,int* count) {
    if(!ctx || !count || capacity<0 || (capacity && !tiles))return RK_NPU_ERR_PARAM;
    *count=0;rk_npu_mm_autotune_config c;const int rc=normalize(src,c);if(rc)return rc;
    if(c.dtype!=RK_NPU_MM_F16 || !c.allow_k_tiling)return RK_NPU_OK;
    for(int tile:k_tiles(c.K)) {
        const auto identity=partition_key(ctx,c,tile);
        const int status=tune::load_cache(path_for(identity,directory),[&](std::istream& in) {
            std::string magic;if(!(in>>magic) || magic!="RKMMK7")return false;
            for(auto v:identity) {uint64_t got;if(!(in>>got) || got!=v)return false;}
            return true;
        });
        if(status==RK_NPU_ERR_CACHE_MISS)continue;
        if(status)return status;
        if(*count<capacity)tiles[*count]=tile;
        ++*count;
    }
    return *count>capacity?RK_NPU_ERR_NOMEM:RK_NPU_OK;
}
struct rk_npu_mm_tuned_weights {
    int N=0,K=0;rk_npu_mm_dtype dtype=RK_NPU_MM_F16;
    std::map<std::pair<int,int>,Weight> variants;
};
extern "C" int rk_npu_mm_tuned_weights_create(rk_npu_iommu_domain* domain,
    const rk_npu_mm_autotune_config* src,const uint16_t* b,uint64_t bytes,const char* directory,
    rk_npu_mm_tuned_weights** out) {
    if(!out)return RK_NPU_ERR_PARAM;*out=nullptr;
    if(!domain || !domain->ctx || !b)return RK_NPU_ERR_PARAM;
    rk_npu_mm_autotune_config c;int rc=normalize(src,c);if(rc)return rc;
    try {
        auto weights=std::make_unique<rk_npu_mm_tuned_weights>();
        weights->N=c.N;weights->K=c.K;weights->dtype=c.dtype;
        std::vector<rk_npu_mm_strategy> strategies{baseline(c)};
        if(directory) {
            int tiles[32]{},count=0;
            rc=load_weight_tiles(domain->ctx,&c,directory,tiles,32,&count);if(rc)return rc;
            for(int j=0;j<count;++j) {auto s=baseline(c);s.k_tile=tiles[j];strategies.push_back(s);}
        }
        for(const auto& s:strategies) {
            const auto partition=weight_partition(s);
            if(weights->variants.count(partition))continue;
            rk_npu_mm_packed_b* raw=nullptr;
            rc=rk_npu_mm_tuned_packed_b_create(domain,&s,b,bytes,&raw);if(rc)return rc;
            weights->variants.emplace(partition,Weight(raw,rk_npu_mm_packed_b_free));
        }
        *out=weights.release();return RK_NPU_OK;
    } catch(const std::bad_alloc&) {return RK_NPU_ERR_NOMEM;}
}
extern "C" void rk_npu_mm_tuned_weights_free(rk_npu_mm_tuned_weights* weights) {delete weights;}
extern "C" int rk_npu_mm_tuned_weights_match(const rk_npu_mm_tuned_weights* weights,const rk_npu_mm_strategy* s) {
    if(!weights || !s || s->options.split_k || s->k_tile<0 || s->K!=weights->K || s->N!=weights->N || s->dtype!=weights->dtype)
        return RK_NPU_ERR_PARAM;
    return weights->variants.count(weight_partition(*s))?RK_NPU_OK:RK_NPU_ERR_CACHE_MISS;
}
extern "C" int rk_npu_mm_tuned_run_weights(rk_npu_mm_tuned_workspace* work,
    const void* a,uint64_t ab,const rk_npu_mm_tuned_weights* weights,const float* bias,void* c,uint64_t cb) {
    if(!work)return RK_NPU_ERR_PARAM;
    const int rc=rk_npu_mm_tuned_weights_match(weights,&work->strategy);if(rc)return rc;
    const auto& b=weights->variants.at(weight_partition(work->strategy));
    return rk_npu_mm_tuned_run(work,a,ab,b.get(),bias,c,cb);
}
