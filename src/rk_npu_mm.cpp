#include "rk_npu_mm_linear.h"
#include "rk_npu_float_reduce.h"
#include "rk_npu_cpu_kernels.h"
#include <type_traits>
#include "rk_npu_matmul_f16.h"
#include "rk_npu_internal.h"
#include "rk_npu_half_bits.h"
#include "rk_npu_bfloat_bits.h"
#include "rk_npu_float_layout.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>

namespace detail = rknpu2_matmul_open::detail;
namespace bits = rknpu2_matmul_open::bits;

struct rk_npu_mm_plan {
    rk_npu_mm_info info{};
    rk_npu_matmul_f16_config cfg{}; // one batch/split item
    rk_npu_matmul_sizes one{};
    detail::Epilogue epilogue = detail::Epilogue::None;
    detail::LinearIO io = detail::LinearIO::Storage;
    int items = 0;
    int task_m_tile = 0;
    int k_tile = 0;
};

struct rk_npu_mm_workspace {
    rk_npu_mm_plan plan;
    rk_npu_iommu_domain* domain = nullptr;
    rk_npu_mm_workspace_mode mode{};
    detail::FloatBatchPlan* execution = nullptr;
    rk_npu_mem a{}, b{}, c{}, bias{};
    std::vector<uint16_t> host_a, host_c;
    std::unique_ptr<detail::FloatReduce> reduce;
    std::unique_ptr<rk_npu_mm_plan> collect_plan;
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    ~rk_npu_mm_workspace() {
        reduce.reset();
        detail::float_batch_free(execution);
        if (domain) {
            rk_npu_mem_free(domain->ctx, &bias);
            rk_npu_mem_free(domain->ctx, &a);
            rk_npu_mem_free(domain->ctx, &b);
            rk_npu_mem_free(domain->ctx, &c);
            detail::release_domain(domain);
        }
    }
};

struct rk_npu_mm_packed_b {
    rk_npu_mm_plan plan;
    rk_npu_iommu_domain* domain = nullptr;
    rk_npu_mem mem{};
    ~rk_npu_mm_packed_b() {
        if (domain) {
            rk_npu_mem_free(domain->ctx, &mem);
            detail::release_domain(domain);
        }
    }
};

namespace {
int dtype_bytes(rk_npu_mm_dtype type) {
    return type == RK_NPU_MM_F32 || type == RK_NPU_MM_TF32 ? 4 : 2;
}
detail::FloatPrecision precision_for(rk_npu_mm_dtype type) {
    return type == RK_NPU_MM_TF32 ? detail::FloatPrecision::TF32 :
           type == RK_NPU_MM_BF16 ? detail::FloatPrecision::BF16 : detail::FloatPrecision::F16;
}
bool add(uint64_t a, uint64_t b, uint64_t& out) {
    if (b > UINT64_MAX - a) return false;
    out = a + b; return true;
}
bool mul(uint64_t a, uint64_t b, uint64_t& out) {
    if (a && b > UINT64_MAX / a) return false;
    out = a * b; return true;
}
bool span(int rows, int cols, int batches, uint64_t& ld, uint64_t& stride,
          bool output, uint64_t& bytes, int element_bytes) {
    if (!ld) ld = cols;
    if (ld < (uint64_t)cols) return false;
    uint64_t extent, total;
    if (!mul(rows - 1, ld, extent) || !add(extent, cols, extent)) return false;
    if (output && !stride && !mul(rows, ld, stride)) return false;
    if (batches > 1 && stride && stride < extent) return false;
    if (!mul(batches - 1, stride, total) || !add(total, extent, total) ||
        !mul(total, element_bytes, bytes)) return false;
    return bytes <= PTRDIFF_MAX;
}
bool addressable(const void* ptr, uint64_t bytes, int alignment = 2) {
    return ptr && bytes <= UINTPTR_MAX - reinterpret_cast<uintptr_t>(ptr) &&
           (reinterpret_cast<uintptr_t>(ptr) % alignment == 0);
}
bool overlap(const void* a, uint64_t an, const void* b, uint64_t bn) {
    const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x < y + bn && y < x + an;
}
int conversion_buffers(const void* host, uint64_t bytes, uint64_t required,
                       const rk_npu_mem* dev, uint64_t packed, int alignment = 2) {
    if (!dev || !addressable(host, required, alignment) || !addressable(dev->vaddr, packed, alignment))
        return RK_NPU_ERR_PARAM;
    if (bytes < required || dev->size < packed) return RK_NPU_ERR_NOMEM;
    return overlap(host, required, dev->vaddr, packed) ? RK_NPU_ERR_PARAM : RK_NPU_OK;
}
int build_plan(const rk_npu_mm_desc& src, const rk_npu_mm_options& opt,
               rk_npu_mm_plan& p) {
    if (src.struct_size != sizeof(src) || opt.struct_size != sizeof(opt) ||
        src.M <= 0 || src.N <= 0 || src.K <= 0 || src.batch_count <= 0 ||
        (src.trans_a != 0 && src.trans_a != 1) ||
        (src.trans_b != 0 && src.trans_b != 1)) return RK_NPU_ERR_PARAM;
    for (auto type : {src.a_type, src.b_type, src.c_type})
        if (type < RK_NPU_MM_F16 || type > RK_NPU_MM_TF32) return RK_NPU_ERR_PARAM;
    const bool native16 = (src.a_type == RK_NPU_MM_F16 || src.a_type == RK_NPU_MM_BF16) &&
                          src.c_type == src.a_type;
    const bool tf32 = src.a_type == RK_NPU_MM_TF32 && src.c_type == RK_NPU_MM_F32;
    if ((!native16 && !tf32) || src.b_type != src.a_type)
        return RK_NPU_MM_ERR_UNSUPPORTED;
    // Bound legacy 16-bit register fields and its signed-int task arithmetic.
    if (src.M > 65504 || src.N > 65504 || src.K > 65504)
        return RK_NPU_MM_ERR_UNSUPPORTED;
    p.info.desc = src;
    auto& d = p.info.desc;
    const int bytes = dtype_bytes(d.a_type), ka = 64 / bytes;
    if (!span(d.trans_a ? d.K : d.M, d.trans_a ? d.M : d.K, d.batch_count,
              d.lda, d.batch_stride_a, false, p.info.host_a_bytes, bytes) ||
        !span(d.trans_b ? d.N : d.K, d.trans_b ? d.K : d.N, d.batch_count,
              d.ldb, d.batch_stride_b, false, p.info.host_b_bytes, bytes) ||
        !span(d.M, d.N, d.batch_count, d.ldc, d.batch_stride_c, true,
              p.info.host_c_bytes, bytes)) return RK_NPU_ERR_PARAM;
    p.info.options = opt;
    auto& o = p.info.options;
    if (!o.allowed_npu_core_mask) o.allowed_npu_core_mask = 7;
    const uint32_t mask = o.allowed_npu_core_mask;
    if (mask != 1 && mask != 2 && mask != 4 && mask != 3 && mask != 7)
        return RK_NPU_ERR_PARAM;
    for (auto layout : {o.a_layout, o.c_layout})
        if (layout < RK_NPU_MM_LAYOUT_NORMAL || layout > RK_NPU_MM_LAYOUT_PANEL16)
            return RK_NPU_ERR_PARAM;
    const int align_n = align_up(d.N, 32);
    if (o.n_tile < 0 || o.n_tile > align_n || o.n_tile % 32 ||
        o.split_k < -1 || o.split_k > 3) return RK_NPU_ERR_PARAM;
    if (p.k_tile) {
        if (d.a_type != RK_NPU_MM_F16 || p.k_tile < 32 || p.k_tile % 32 ||
            p.k_tile >= d.K || o.split_k >= 2) return RK_NPU_ERR_PARAM;
        o.split_k = 0;
    } else if (o.split_k == -1) {
        const char* env = std::getenv("RK_NPU_MM_SPLIT_K");
        if (!env || !std::strcmp(env, "1")) o.split_k = 1;
        else if (!std::strcmp(env, "0")) o.split_k = 0;
        else return RK_NPU_ERR_PARAM;
    }
    const int cores = __builtin_popcount(mask);
    int splits = p.k_tile ? ceil_div(d.K,p.k_tile) : o.split_k >= 2 ? o.split_k :
        (o.split_k && d.K >= 2048 && d.batch_count < cores ? cores : 1);
    if ((!p.k_tile && splits > cores) || splits > 32 ||
        (!p.k_tile && splits > 1 && d.K < splits * ka)) return RK_NPU_ERR_PARAM;
    p.info.split_count = splits;
    p.info.part_k = p.k_tile ? p.k_tile : splits == 1 ? d.K : align_up(ceil_div(d.K, splits), ka);
    // K=5120 unsplit timed out in the initial TF32 CBUF recipe. Keep each
    // slice within the validated range; never silently force another split.
    if (tf32 && align_up(p.info.part_k, 16) > 4096) return RK_NPU_MM_ERR_UNSUPPORTED;
    uint64_t tasks_bound = (uint64_t)d.batch_count * splits * d.M *
                          (o.n_tile ? ceil_div(align_n, o.n_tile) : 1);
    if (tasks_bound > INT_MAX / 112) return RK_NPU_MM_ERR_UNSUPPORTED;
    p.items = d.batch_count * splits;
    rk_npu_matmul_f16_config_init(&p.cfg, d.M, d.N, p.info.part_k, RK_NPU_FUSE_NONE);
    p.cfg.a_layout = static_cast<rk_npu_f16_a_layout>(o.a_layout);
    p.cfg.d_layout = static_cast<rk_npu_f16_d_layout>(o.c_layout);
    p.cfg.n_tile = o.n_tile;
    p.cfg.core_mask = mask;
    p.cfg.timeout_ms = o.timeout_ms;
    const auto precision = precision_for(d.a_type);
    if (p.epilogue == detail::Epilogue::BiasGeluTanh) {
        if (p.items != 1 || p.k_tile || p.task_m_tile || !native16 || d.a_type != RK_NPU_MM_F16)
            return RK_NPU_MM_ERR_UNSUPPORTED;
        constexpr uint64_t macs_per_ms = 5000000;
        const uint64_t macs = uint64_t(d.M) * align_n * align_up(d.K, 32);
        p.cfg.timeout_ms = std::max({500u, o.timeout_ms, uint32_t((macs + macs_per_ms - 1) / macs_per_ms)});
    }
    int rc = detail::float_batch_query(1, &p.cfg, precision, &p.one, p.task_m_tile, p.epilogue);
    if (rc) return rc;
    p.info.device = p.one;
    if (p.items > 1) rc = detail::float_batch_query(p.items, &p.cfg, precision, &p.info.device, p.task_m_tile, p.epilogue);
    if (rc) return rc;
    const auto& z = p.info.device;
    for (auto bytes : {z.input_bytes, z.weight_bytes, z.output_bytes,
                      z.regcmd_bytes, z.task_bytes})
        if (bytes > INT32_MAX) return RK_NPU_MM_ERR_UNSUPPORTED;
    p.info.actual_npu_core_mask = mask;
    while (__builtin_popcount(p.info.actual_npu_core_mask) > z.num_tasks)
        p.info.actual_npu_core_mask = p.info.actual_npu_core_mask == 7 ? 3 : 1;
    return RK_NPU_OK;
}

template<class T>
int pack_typed(const rk_npu_mm_plan* p, const void* host, uint64_t bytes,
         rk_npu_mem* packed, bool weight) {
    if (!p) return RK_NPU_ERR_PARAM;
    const auto& i = p->info;
    const auto& d = i.desc;
    const uint64_t required = weight ? i.host_b_bytes : i.host_a_bytes;
    const uint64_t total = weight ? i.device.weight_bytes : i.device.input_bytes;
    int rc = conversion_buffers(host, bytes, required, packed, total, sizeof(T));
    if (rc) return rc;
    const auto* src = static_cast<const T*>(host);
    auto* dst = static_cast<T*>(packed->vaddr);
    // Preserve the existing vectorized batch packers for compact unsplit IO.
    if constexpr (sizeof(T) == 2) { if (i.split_count == 1) {
        if (weight && !d.trans_b && d.ldb == (uint64_t)d.N &&
            (d.batch_count == 1 || d.batch_stride_b == (uint64_t)d.K * d.N)) {
            rknpu2_matmul_open::cpu::f16_pack_b_native_n16_k32_batch(d.batch_count, d.K, d.N,
                align_up(d.K, 32), align_up(d.N, 32), src, dst);
            return RK_NPU_OK;
        }
        if (!weight && !d.trans_a && d.lda == (uint64_t)d.K &&
            (d.batch_count == 1 || d.batch_stride_a == (uint64_t)d.M * d.K))
            return rk_npu_matmul_f16_batch_pack_a(d.batch_count, &p->cfg, src, packed);
    } }
    std::memset(dst, 0, total);
    const int ka = 64 / sizeof(T), atom = 16 / sizeof(T);
    const int ak = align_up(i.part_k, ka);
    const uint64_t per = (weight ? p->one.weight_bytes : p->one.input_bytes) / sizeof(T);
    // Transpose and source strides are fused into the device-layout write.
    // Each worker owns a whole N16 weight tile or A row; writes are disjoint.
    const int units = weight ? ceil_div(d.N, 16) : d.M;
    const int64_t work = (int64_t)p->items * units;
#pragma omp parallel for schedule(static) if(total >= (1u << 17))
    for (int64_t job = 0; job < work; ++job) {
        const int item = job / units, u = job % units;
        const int batch = item / i.split_count, split = item % i.split_count;
        const int k0 = split * i.part_k;
        const int valid_k = std::min(i.part_k, d.K - k0);
        T* out = dst + (uint64_t)item * per;
        const T* in = src + (uint64_t)batch *
                            (weight ? d.batch_stride_b : d.batch_stride_a);
        if (weight) {
            for (int n = u * 16; n < std::min(d.N, u * 16 + 16); ++n)
                for (int k = 0; k < valid_k; ++k) {
                    const uint64_t s = d.trans_b ? (uint64_t)n * d.ldb + k0 + k :
                                                   (uint64_t)(k0 + k) * d.ldb + n;
                    const uint64_t t = ((uint64_t)(n / 16) * (ak / ka) + k / ka) * 16 * ka +
                                       (n % 16) * ka + k % ka;
                    out[t] = in[s];
                }
        } else {
            for (int k = 0; k < valid_k; ++k) {
                const uint64_t s = d.trans_a ? (uint64_t)(k0 + k) * d.lda + u :
                                               (uint64_t)u * d.lda + k0 + k;
                const uint64_t t = i.options.a_layout != RK_NPU_MM_LAYOUT_NORMAL ?
                    detail::float_native_offset(d.M, ak, u, k, detail::float_panel_width(i.options.a_layout), atom) : (uint64_t)u * ak + k;
                out[t] = in[s];
            }
        }
    }
    return RK_NPU_OK;
}

int pack(const rk_npu_mm_plan* p, const void* host, uint64_t bytes,
         rk_npu_mem* packed, bool weight) {
    if (!p) return RK_NPU_ERR_PARAM;
    return p->info.desc.a_type == RK_NPU_MM_TF32 ?
        pack_typed<float>(p, host, bytes, packed, weight) :
        pack_typed<uint16_t>(p, host, bytes, packed, weight);
}

int unpack_f32(const rk_npu_mm_plan& p, const rk_npu_mem* packed, void* host, uint64_t bytes) {
    const auto& i = p.info;
    const auto& d = i.desc;
    const int rc = conversion_buffers(host, bytes, i.host_c_bytes, packed, i.device.output_bytes, 4);
    if (rc) return rc;
    const auto* in = static_cast<const float*>(packed->vaddr);
    auto* out = static_cast<float*>(host);
    const int an = align_up(d.N, 32), nt = i.options.n_tile ? i.options.n_tile : an;
    const uint64_t per = p.one.output_bytes / 4;
    const int64_t rows = (int64_t)d.batch_count * d.M;
#pragma omp parallel for schedule(static) if(rows * d.N >= (1u << 17))
    for (int64_t row = 0; row < rows; ++row) {
        const int batch = row / d.M, m = row % d.M;
        for (int n = 0; n < d.N; ++n) {
            const int n0 = n / nt * nt, width = std::min(nt, an - n0);
            const uint64_t offset = i.options.c_layout == RK_NPU_MM_LAYOUT_NATIVE ?
                ((uint64_t)(n / 4) * d.M + m) * 4 + n % 4 :
                (uint64_t)d.M * n0 + (uint64_t)m * width + n - n0;
            const uint64_t base = (uint64_t)batch * i.split_count * per + offset;
            float value = in[base];
            for (int s = 1; s < i.split_count; ++s) value += in[base + s * per];
            out[(uint64_t)batch * d.batch_stride_c + (uint64_t)m * d.ldc + n] = value;
        }
    }
    return RK_NPU_OK;
}

struct BusyGuard {
    rk_npu_mm_workspace* w;
    explicit BusyGuard(rk_npu_mm_workspace* p) : w(p) {
        if (w && w->busy.test_and_set(std::memory_order_acquire)) w = nullptr;
    }
    ~BusyGuard() { if (w) w->busy.clear(std::memory_order_release); }
};

int device_buffers(rk_npu_mm_workspace& w, rk_npu_mem* a, rk_npu_mem* b, rk_npu_mem* c) {
    if (!a || !b || !c) return RK_NPU_ERR_PARAM;
    const auto& z = w.plan.info.device;
    rk_npu_mem* mems[] = {a, b, c};
    const uint64_t sizes[] = {z.input_bytes, z.weight_bytes, z.output_bytes};
    for (int j = 0; j < 3; ++j) {
        const auto& m = *mems[j];
        if (m.ctx_id != w.domain->ctx->id) return RK_NPU_ERR_PARAM;
        if (m.iommu_domain_id != w.domain->id) return RK_NPU_ERR_DOMAIN;
        if (m.size < sizes[j]) return RK_NPU_ERR_NOMEM;
        if (m.dma_addr > UINT32_MAX || sizes[j] > (UINT64_C(1) << 32) - m.dma_addr ||
            m.dma_addr % 16) return RK_NPU_ERR_PARAM;
    }
    for (int j = 0; j < 2; ++j)
        if (c->dma_addr < mems[j]->dma_addr + sizes[j] &&
            mems[j]->dma_addr < c->dma_addr + sizes[2]) return RK_NPU_ERR_PARAM;
    return RK_NPU_OK;
}
int submit(rk_npu_mm_workspace& w, rk_npu_mem* a, rk_npu_mem* b, rk_npu_mem* c) {
    int rc = device_buffers(w, a, b, c);
    if (rc) return rc;
    return detail::float_batch_run(w.domain->ctx, w.execution, a, b, c);
}
int packed_compatible(const rk_npu_mm_workspace& w,const rk_npu_mm_packed_b& packed) {
    const auto& i=w.plan.info;const auto& q=packed.plan.info;
    if(packed.domain->ctx!=w.domain->ctx)return RK_NPU_ERR_PARAM;
    if(packed.domain->id!=w.domain->id)return RK_NPU_ERR_DOMAIN;
    return q.desc.a_type!=i.desc.a_type || q.desc.b_type!=i.desc.b_type ||
        q.desc.c_type!=i.desc.c_type || q.desc.K!=i.desc.K || q.desc.N!=i.desc.N ||
        q.desc.batch_count!=i.desc.batch_count || q.split_count!=i.split_count ||
        q.part_k!=i.part_k ? RK_NPU_ERR_PARAM:RK_NPU_OK;
}
int host_run(rk_npu_mm_workspace* w, const void* a, uint64_t ab,
             const void* b, uint64_t bb, const rk_npu_mm_packed_b* packed,
             void* c, uint64_t cb) {
    if (!w) return RK_NPU_ERR_PARAM;
    BusyGuard lock(w);
    if (!lock.w) return RK_NPU_ERR_BUSY;
    const auto& i = w->plan.info;
    const int alignment = dtype_bytes(i.desc.a_type);
    if (w->mode != (packed ? RK_NPU_MM_HOST_PACKED_B : RK_NPU_MM_HOST_DYNAMIC))
        return RK_NPU_ERR_PARAM;
    if (!addressable(a, i.host_a_bytes, alignment) || !addressable(c, i.host_c_bytes, alignment) ||
        (!packed && !addressable(b, i.host_b_bytes, alignment))) return RK_NPU_ERR_PARAM;
    if (ab < i.host_a_bytes || cb < i.host_c_bytes ||
        (!packed && bb < i.host_b_bytes)) return RK_NPU_ERR_NOMEM;
    if (overlap(a, i.host_a_bytes, c, i.host_c_bytes) ||
        (!packed && overlap(b, i.host_b_bytes, c, i.host_c_bytes))) return RK_NPU_ERR_PARAM;
    if (packed) {
        const int rc=packed_compatible(*w,*packed);
        if(rc)return rc;
    }
    rk_npu_mem* weight = packed ? const_cast<rk_npu_mem*>(&packed->mem) : &w->b;
    int rc = rk_npu_mm_pack_a(&w->plan, a, ab, &w->a);
    if (!rc && !packed) rc = rk_npu_mm_pack_b(&w->plan, b, bb, &w->b);
    if (!rc) rc = rk_npu_mem_sync(w->domain->ctx, &w->a, RK_NPU_SYNC_TO_DEVICE);
    if (!rc && !packed) rc = rk_npu_mem_sync(w->domain->ctx, &w->b, RK_NPU_SYNC_TO_DEVICE);
    if (!rc) rc = submit(*w, &w->a, weight, &w->c);
    if (!rc) rc = rk_npu_mem_sync(w->domain->ctx, &w->c, RK_NPU_SYNC_FROM_DEVICE);
    if (!rc) rc = rk_npu_mm_unpack_c(&w->plan, &w->c, c, cb);
    return rc;
}
} // namespace

extern "C" void rk_npu_mm_desc_init(rk_npu_mm_desc* d, int m, int n, int k, int batches) {
    if (!d) return;
    *d = {};
    d->struct_size = sizeof(*d);
    d->M = m; d->N = n; d->K = k; d->batch_count = batches;
    if (m > 0 && k > 0) d->batch_stride_a = (uint64_t)m * k;
    if (k > 0 && n > 0) d->batch_stride_b = (uint64_t)k * n;
}
extern "C" void rk_npu_mm_options_init(rk_npu_mm_options* o) {
    if (!o) return;
    *o = {};
    o->struct_size = sizeof(*o);
    o->allowed_npu_core_mask = 7;
    o->split_k = -1;
}
extern "C" int rk_npu_mm_plan_create(const rk_npu_mm_desc* d, const rk_npu_mm_options* o,
                                      rk_npu_mm_plan** out) {
    return rk_npu_mm_plan_create_partitioned(d, o, 0, 0, out);
}
extern "C" int rk_npu_mm_plan_create_tiled(const rk_npu_mm_desc* d, const rk_npu_mm_options* o,
    int task_m_tile, rk_npu_mm_plan** out) {
    return rk_npu_mm_plan_create_partitioned(d,o,task_m_tile,0,out);
}
extern "C" int rk_npu_mm_plan_create_partitioned(const rk_npu_mm_desc* d, const rk_npu_mm_options* o,
    int task_m_tile,int k_tile,rk_npu_mm_plan** out) {
    if (!out) return RK_NPU_ERR_PARAM;
    *out = nullptr;
    if (!d || task_m_tile < 0 || k_tile < 0) return RK_NPU_ERR_PARAM;
    rk_npu_mm_options defaults;
    rk_npu_mm_options_init(&defaults);
    return detail::make_mm_plan(*d, o ? *o : defaults, task_m_tile, k_tile,
                                detail::Epilogue::None, detail::LinearIO::Storage, out);
}
extern "C" int rk_npu_mm_plan_get_info(const rk_npu_mm_plan* p, rk_npu_mm_info* out) {
    if (!p || !out) return RK_NPU_ERR_PARAM;
    *out = p->info; return RK_NPU_OK;
}
extern "C" void rk_npu_mm_plan_free(rk_npu_mm_plan* p) { delete p; }
extern "C" int rk_npu_mm_pack_a(const rk_npu_mm_plan* p, const void* a, uint64_t n, rk_npu_mem* b) {
    return pack(p, a, n, b, false);
}
extern "C" int rk_npu_mm_pack_b(const rk_npu_mm_plan* p, const void* a, uint64_t n, rk_npu_mem* b) {
    return pack(p, a, n, b, true);
}
extern "C" int rk_npu_mm_unpack_c(const rk_npu_mm_plan* p, const rk_npu_mem* packed,
                                   void* host, uint64_t bytes) {
    if (!p) return RK_NPU_ERR_PARAM;
    if (p->info.desc.c_type == RK_NPU_MM_F32) return unpack_f32(*p, packed, host, bytes);
    const auto& i = p->info;
    const auto& d = i.desc;
    int rc = conversion_buffers(host, bytes, i.host_c_bytes, packed, i.device.output_bytes);
    if (rc) return rc;
    const auto* in = static_cast<const uint16_t*>(packed->vaddr);
    auto* out = static_cast<uint16_t*>(host);
    if (i.split_count == 1 && d.ldc == (uint64_t)d.N &&
        (d.batch_count == 1 || d.batch_stride_c == (uint64_t)d.M * d.N)) {
        // The legacy tiled unpacker creates memory views. CPU-only callers
        // need only vaddr/size, so supply its capacity metadata locally.
        rk_npu_mem view = *packed;
        if (!view.capacity) view.capacity = view.size;
        return rk_npu_matmul_f16_batch_unpack_d(d.batch_count, &p->cfg, &view, out);
    }
    const int an = align_up(d.N, 32), nt = i.options.n_tile ? i.options.n_tile : an;
    const uint64_t part_stride = p->one.output_bytes / 2;
    const int64_t rows = (int64_t)d.batch_count * d.M;
    const auto decode = d.c_type == RK_NPU_MM_BF16 ? bits::bfloat_to_float : bits::half_to_float;
    const auto encode = d.c_type == RK_NPU_MM_BF16 ? bits::float_to_bfloat : bits::float_to_half;
#pragma omp parallel for schedule(static) if(rows * d.N >= (1u << 17))
    for (int64_t row = 0; row < rows; ++row) {
        const int batch = row / d.M, m = row % d.M;
        for (int n = 0; n < d.N; ++n) {
            uint64_t offset;
            if (i.options.c_layout != RK_NPU_MM_LAYOUT_NORMAL)
                offset = detail::float_native_offset(d.M, an, m, n, detail::float_panel_width(i.options.c_layout));
            else {
                const int n0 = n / nt * nt, width = std::min(nt, an - n0);
                offset = (uint64_t)d.M * n0 + (uint64_t)m * width + n - n0;
            }
            const uint64_t base = (uint64_t)batch * i.split_count * part_stride + offset;
            uint16_t value = in[base];
            if (i.split_count > 1) {
                float sum = decode(value);
                for (int s = 1; s < i.split_count; ++s)
                    sum += decode(in[base + s * part_stride]);
                value = encode(sum);
            }
            out[(uint64_t)batch * d.batch_stride_c + (uint64_t)m * d.ldc + n] = value;
        }
    }
    return RK_NPU_OK;
}
extern "C" int rk_npu_mm_workspace_create(rk_npu_iommu_domain* domain,
    const rk_npu_mm_plan* p, rk_npu_mm_workspace_mode mode, rk_npu_mm_workspace** out) {
    if (!out) return RK_NPU_ERR_PARAM;
    *out = nullptr;
    if (!domain || !domain->ctx || !p || mode < RK_NPU_MM_HOST_DYNAMIC ||
        mode > RK_NPU_MM_DEVICE_ONLY) return RK_NPU_ERR_PARAM;
    try {
        std::unique_ptr<rk_npu_mm_workspace> w(new rk_npu_mm_workspace);
        w->plan = *p; w->mode = mode; w->domain = domain;
        detail::retain_domain(domain);
        int rc = RK_NPU_OK;
        if (mode != RK_NPU_MM_DEVICE_ONLY) {
            rc = rk_npu_mem_alloc(domain, p->info.device.input_bytes, RK_NPU_MEM_DATA_DEFAULT, &w->a);
            if (!rc) rc = rk_npu_mem_alloc(domain, p->info.device.output_bytes, RK_NPU_MEM_DATA_DEFAULT, &w->c);
            if (!rc && mode == RK_NPU_MM_HOST_DYNAMIC)
                rc = rk_npu_mem_alloc(domain, p->info.device.weight_bytes, RK_NPU_MEM_DATA_DEFAULT, &w->b);
        }
        if (rc) return rc;
        const auto precision = precision_for(p->info.desc.a_type);
        const bool gelu = p->epilogue == detail::Epilogue::BiasGeluTanh;
        if (gelu) {
            rc = rk_npu_mem_alloc(domain, align_up(p->cfg.N, 32) * sizeof(float), RK_NPU_MEM_DATA_DEFAULT, &w->bias);
            if (rc) return rc;
            std::memset(w->bias.vaddr, 0, w->bias.size);
        }
        rc = detail::float_batch_prepare(domain, p->items, &p->cfg, precision, &w->execution,
                                         p->task_m_tile, gelu ? &w->bias : nullptr);
        if (rc) return rc;
        *out = w.release(); return RK_NPU_OK;
    } catch (const std::bad_alloc&) { return RK_NPU_ERR_NOMEM; }
}
extern "C" void rk_npu_mm_workspace_free(rk_npu_mm_workspace* w) { delete w; }
extern "C" int rk_npu_mm_packed_b_create(rk_npu_iommu_domain* domain,
    const rk_npu_mm_plan* p, const void* b, uint64_t bytes, rk_npu_mm_packed_b** out) {
    if (!out) return RK_NPU_ERR_PARAM;
    *out = nullptr;
    if (!domain || !domain->ctx || !p ||
        !addressable(b, p->info.host_b_bytes, dtype_bytes(p->info.desc.a_type)))
        return RK_NPU_ERR_PARAM;
    if (bytes < p->info.host_b_bytes) return RK_NPU_ERR_NOMEM;
    std::unique_ptr<rk_npu_mm_packed_b> w(new (std::nothrow) rk_npu_mm_packed_b);
    if (!w) return RK_NPU_ERR_NOMEM;
    w->plan = *p; w->domain = domain;
    detail::retain_domain(domain);
    int rc = rk_npu_mem_alloc(domain, p->info.device.weight_bytes, RK_NPU_MEM_DATA_DEFAULT, &w->mem);
    if (!rc) rc = rk_npu_mm_pack_b(p, b, bytes, &w->mem);
    if (!rc) rc = rk_npu_mem_sync(domain->ctx, &w->mem, RK_NPU_SYNC_TO_DEVICE);
    if (!rc) *out = w.release();
    return rc;
}
extern "C" void rk_npu_mm_packed_b_free(rk_npu_mm_packed_b* w) { delete w; }
extern "C" int rk_npu_mm_run(rk_npu_mm_workspace* w, const void* a, uint64_t ab,
    const void* b, uint64_t bb, void* c, uint64_t cb) {
    return host_run(w, a, ab, b, bb, nullptr, c, cb);
}
extern "C" int rk_npu_mm_run_packed_b(rk_npu_mm_workspace* w, const void* a, uint64_t ab,
    const rk_npu_mm_packed_b* b, void* c, uint64_t cb) {
    if (!b) return RK_NPU_ERR_PARAM;
    return host_run(w, a, ab, nullptr, 0, b, c, cb);
}
extern "C" int rk_npu_mm_run_packed_b_f32(rk_npu_mm_workspace* w, const float* a,
    const rk_npu_mm_packed_b* b, const float* bias, float* c, int rows) {
    if (!w || !a || !b || !c) return RK_NPU_ERR_PARAM;
    BusyGuard lock(w);
    if (!lock.w) return RK_NPU_ERR_BUSY;
    const auto& p = w->plan;
    const auto& i = p.info;
    const auto& d = i.desc;
    if (w->mode != RK_NPU_MM_HOST_PACKED_B || rows < 1 || rows > d.M ||
        d.batch_count != 1 || d.trans_a || d.lda != uint64_t(d.K) || d.ldc != uint64_t(d.N))
        return RK_NPU_ERR_PARAM;
    if (d.a_type != RK_NPU_MM_F16 || i.split_count != 1) return RK_NPU_MM_ERR_UNSUPPORTED;
    const uint64_t ab = uint64_t(rows) * d.K * 4, cb = uint64_t(rows) * d.N * 4;
    if (!addressable(a, ab, 4) || !addressable(c, cb, 4) || overlap(a, ab, c, cb)) return RK_NPU_ERR_PARAM;
    const auto& q = b->plan.info;
    if (b->domain->ctx != w->domain->ctx) return RK_NPU_ERR_PARAM;
    if (b->domain->id != w->domain->id) return RK_NPU_ERR_DOMAIN;
    if (q.desc.a_type != d.a_type || q.desc.N != d.N || q.desc.K != d.K ||
        q.desc.batch_count != 1 || q.split_count != 1) return RK_NPU_ERR_PARAM;
    auto* input = static_cast<uint16_t*>(w->a.vaddr);
    const int ak = align_up(d.K, 32), an = align_up(d.N, 32);
    const int aw = detail::float_panel_width(i.options.a_layout);
#pragma omp parallel for schedule(static) if(uint64_t(d.M) * ak >= (1u << 18))
    for (int rb = 0; rb < ceil_div(d.M, 8); ++rb) {
        for (int m = rb * 8; m < std::min(d.M, rb * 8 + 8); ++m) {
            for (int k = 0; k < ak; k += 8) {
                uint16_t value[8]{};
                if (m < rows) {
                    int j = 0;
#if defined(__aarch64__)
                    if (k + 8 <= d.K) {
                        const auto lo = vcvt_f16_f32(vld1q_f32(a + size_t(m) * d.K + k));
                        const auto hi = vcvt_f16_f32(vld1q_f32(a + size_t(m) * d.K + k + 4));
                        vst1q_u16(value, vreinterpretq_u16_f16(vcombine_f16(lo, hi)));
                        j = 8;
                    }
#endif
                    for (; j < 8 && k + j < d.K; ++j) value[j] = bits::float_to_half(a[size_t(m) * d.K + k + j]);
                }
                const uint64_t off = i.options.a_layout == RK_NPU_MM_LAYOUT_NORMAL
                    ? uint64_t(m) * ak + k : detail::float_native_offset(d.M, ak, m, k, aw);
                std::memcpy(input + off, value, sizeof(value));
            }
        }
    }
    int rc = rk_npu_mem_sync(w->domain->ctx, &w->a, RK_NPU_SYNC_TO_DEVICE);
    if (!rc) rc = submit(*w, &w->a, const_cast<rk_npu_mem*>(&b->mem), &w->c);
    if (!rc) rc = rk_npu_mem_sync(w->domain->ctx, &w->c, RK_NPU_SYNC_FROM_DEVICE);
    if (rc) return rc;
    const auto* input_c = static_cast<const uint16_t*>(w->c.vaddr);
    const int nt = i.options.n_tile ? i.options.n_tile : an;
    const int cw = detail::float_panel_width(i.options.c_layout);
#pragma omp parallel for schedule(static) if(uint64_t(rows) * d.N >= (1u << 18))
    for (int rb = 0; rb < ceil_div(rows, 4); ++rb) {
        for (int n = 0; n < d.N; n += 8) {
            const int n0 = n / nt * nt, width = std::min(nt, an - n0);
            for (int m = rb * 4; m < std::min(rows, rb * 4 + 4); ++m) {
                const uint64_t off = i.options.c_layout == RK_NPU_MM_LAYOUT_NORMAL
                    ? uint64_t(d.M) * n0 + uint64_t(m) * width + n - n0
                    : detail::float_native_offset(d.M, an, m, n, cw);
                const auto* src = input_c + off;
                int j = 0;
#if defined(__aarch64__)
                if (n + 8 <= d.N) {
                    const auto v = vreinterpretq_f16_u16(vld1q_u16(src));
                    auto lo = vcvt_f32_f16(vget_low_f16(v)), hi = vcvt_f32_f16(vget_high_f16(v));
                    if (bias) { lo = vaddq_f32(lo, vld1q_f32(bias + n)); hi = vaddq_f32(hi, vld1q_f32(bias + n + 4)); }
                    vst1q_f32(c + size_t(m) * d.N + n, lo); vst1q_f32(c + size_t(m) * d.N + n + 4, hi);
                    j = 8;
                }
#endif
                for (; j < 8 && n + j < d.N; ++j)
                    c[size_t(m) * d.N + n + j] = bits::half_to_float(src[j]) + (bias ? bias[n + j] : 0.f);
            }
        }
    }
    return RK_NPU_OK;
}
extern "C" int rk_npu_mm_run_device(rk_npu_mm_workspace* w, rk_npu_mem* a,
    rk_npu_mem* b, rk_npu_mem* c) {
    if (!w) return RK_NPU_ERR_PARAM;
    BusyGuard lock(w);
    if (!lock.w) return RK_NPU_ERR_BUSY;
    return submit(*w, a, b, c);
}
extern "C" int rk_npu_mm_run_device_packed_b(rk_npu_mm_workspace* w,rk_npu_mem* a,
    const rk_npu_mm_packed_b* b,rk_npu_mem* c) {
    if(!w || !b)return RK_NPU_ERR_PARAM;
    BusyGuard lock(w);
    if(!lock.w)return RK_NPU_ERR_BUSY;
    const int rc=packed_compatible(*w,*b);
    return rc?rc:submit(*w,a,const_cast<rk_npu_mem*>(&b->mem),c);
}

namespace {
using detail::kGeluPanel;
void narrow(const float* src, uint16_t* dst, size_t count, rk_npu_mm_dtype type) {
    size_t j = 0;
#if defined(__aarch64__)
    if (type == RK_NPU_MM_F16) {
        for (; j + 8 <= count; j += 8) {
            const auto lo = vcvt_f16_f32(vld1q_f32(src + j));
            const auto hi = vcvt_f16_f32(vld1q_f32(src + j + 4));
            vst1q_u16(dst + j, vreinterpretq_u16_f16(vcombine_f16(lo, hi)));
        }
    }
#endif
    const auto encode = type == RK_NPU_MM_BF16 ? bits::float_to_bfloat : bits::float_to_half;
    for (; j < count; ++j) dst[j] = encode(src[j]);
}
void collect(const uint16_t* src, float* dst, size_t count, int n,
             const float* bias, rk_npu_mm_dtype type) {
    const auto decode = type == RK_NPU_MM_BF16 ? bits::bfloat_to_float : bits::half_to_float;
    for (size_t row = 0; row < count; row += n) {
        int j = 0;
#if defined(__aarch64__)
        for (; j + 8 <= n; j += 8) {
            const auto raw = vld1q_u16(src + row + j);
            float32x4_t lo, hi;
            if (type == RK_NPU_MM_F16) {
                const auto h = vreinterpretq_f16_u16(raw);
                lo = vcvt_f32_f16(vget_low_f16(h));
                hi = vcvt_f32_f16(vget_high_f16(h));
            } else {
                lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16));
                hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(raw), 16));
            }
            if (bias) { lo = vaddq_f32(lo, vld1q_f32(bias + j)); hi = vaddq_f32(hi, vld1q_f32(bias + j + 4)); }
            vst1q_f32(dst + row + j, lo); vst1q_f32(dst + row + j + 4, hi);
        }
#endif
        for (; j < n; ++j) dst[row + j] = decode(src[row + j]) + (bias ? bias[j] : 0.f);
    }
}
void storage_bias(const uint16_t* src,uint16_t* dst,size_t count,int n,
                  const float* bias,rk_npu_mm_dtype type) {
    const auto encode = type == RK_NPU_MM_BF16 ? bits::float_to_bfloat : bits::float_to_half;
    const auto decode = type == RK_NPU_MM_BF16 ? bits::bfloat_to_float : bits::half_to_float;
    for(size_t row=0;row<count;row+=n) {
        int j=0;
#if defined(__aarch64__)
        if(type==RK_NPU_MM_F16)for(;j+8<=n;j+=8) {
            const auto h=vreinterpretq_f16_u16(vld1q_u16(src+row+j));
            const auto lo=vaddq_f32(vcvt_f32_f16(vget_low_f16(h)),vld1q_f32(bias+j));
            const auto hi=vaddq_f32(vcvt_f32_f16(vget_high_f16(h)),vld1q_f32(bias+j+4));
            vst1q_u16(dst+row+j,vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(lo),vcvt_f16_f32(hi))));
        }
#endif
        for(;j<n;++j)dst[row+j]=encode(decode(src[row+j]) + bias[j]);
    }
}
template<class T>
void collect_gelu(const rk_npu_mem& buffer, int rows, int n, T* output) {
    const auto* carrier = static_cast<const float*>(buffer.vaddr);
    const int aligned_n = align_up(n, 32);
    constexpr float kGeluCarrierScale = 1.f / 8192.f;
    constexpr int atom = 4;
    constexpr int block = 2 * atom;
#pragma omp parallel for schedule(static) if (uint64_t(rows) * n >= (1u << 16))
    for (int first = 0; first < rows; first += kGeluPanel) {
        const int end = std::min(first + kGeluPanel, rows);
        int col = 0;
#if defined(__aarch64__)
        for (; col + block <= n; col += block) {
            for (int r = first; r < end; ++r) {
                const auto* src = carrier + detail::float_native_offset(rows, aligned_n, r, col, kGeluPanel, atom);
                auto* dst = output + size_t(r) * n + col;
                const auto lo = vmulq_n_f32(vld1q_f32(src), kGeluCarrierScale);
                const auto hi = vmulq_n_f32(vld1q_f32(src + kGeluPanel * atom), kGeluCarrierScale);
                if constexpr (std::is_same_v<T, float>) {
                    vst1q_f32(dst, lo);
                    vst1q_f32(dst + atom, hi);
                } else {
                    vst1q_u16(dst, vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi))));
                }
            }
        }
#endif
        for (; col < n; ++col) {
            for (int r = first; r < end; ++r) {
                const float v = carrier[detail::float_native_offset(rows, aligned_n, r, col, kGeluPanel, atom)] *
                    kGeluCarrierScale;
                if constexpr (std::is_same_v<T, float>) output[size_t(r) * n + col] = v;
                else output[size_t(r) * n + col] = bits::float_to_half(v);
            }
        }
    }
}
} // namespace

int detail::make_mm_plan(const rk_npu_mm_desc& d, const rk_npu_mm_options& options, int task_m_tile, int k_tile,
                        Epilogue epilogue, LinearIO io, rk_npu_mm_plan** out) {
    *out = nullptr;
    std::unique_ptr<rk_npu_mm_plan> p(new (std::nothrow) rk_npu_mm_plan);
    if (!p) return RK_NPU_ERR_NOMEM;
    p->epilogue = epilogue;
    p->io = io;
    p->task_m_tile = task_m_tile;
    p->k_tile = k_tile;
    const int rc = build_plan(d, options, *p);
    if (!rc) *out = p.release();
    return rc;
}

int detail::linear_workspace(rk_npu_iommu_domain* domain, const rk_npu_mm_plan* p,
                             rk_npu_mm_workspace** out) {
    rk_npu_mm_workspace* raw = nullptr;
    int rc = rk_npu_mm_workspace_create(domain, p, RK_NPU_MM_HOST_PACKED_B, &raw);
    if (rc) return rc;
    std::unique_ptr<rk_npu_mm_workspace> w(raw);
    if (p->k_tile) {
        const auto& i = p->info;
        w->reduce = std::make_unique<FloatReduce>();
        rc = w->reduce->prepare(domain, w->c, i.split_count, i.device.output_bytes / i.split_count,
                                i.options.allowed_npu_core_mask, i.options.timeout_ms);
        if (rc) return rc;
        auto d = i.desc;
        d.K = i.part_k;
        d.lda = d.K;
        d.batch_stride_a = uint64_t(d.M) * d.K;
        d.batch_stride_b = uint64_t(d.K) * d.N;
        rk_npu_mm_plan* collect = nullptr;
        rc = rk_npu_mm_plan_create(&d, &i.options, &collect);
        if (rc) return rc;
        w->collect_plan.reset(collect);
    }
    if (p->io != LinearIO::FusedF32) {
        if (p->epilogue == Epilogue::None || p->io == LinearIO::StagedF32)
            w->host_a.resize(size_t(p->info.desc.M) * p->info.desc.K);
        if (p->epilogue == Epilogue::None) {
            w->host_c.resize(size_t(p->info.desc.M) * p->info.desc.N);
        }
    }
    *out = w.release();
    return RK_NPU_OK;
}

int detail::linear_bind(rk_npu_mm_workspace& w, const rk_npu_mm_packed_b& weight, const float* bias) {
    int rc = packed_compatible(w, weight);
    if (rc || !w.bias.vaddr) return rc;
    if (!bias || reinterpret_cast<uintptr_t>(bias) % alignof(float)) return RK_NPU_ERR_PARAM;
    std::memcpy(w.bias.vaddr, bias, w.plan.cfg.N * sizeof(float));
    return rk_npu_mem_sync(w.domain->ctx, &w.bias, RK_NPU_SYNC_TO_DEVICE);
}

int detail::linear_tile(rk_npu_mm_workspace& w, const void* input, const rk_npu_mm_packed_b& weight,
                        const float* bias, void* output, int rows) {
    const auto& p = w.plan;
    const auto& d = p.info.desc;
    if (p.io == LinearIO::FusedF32) return rk_npu_mm_run_packed_b_f32(&w, static_cast<const float*>(input),
        &weight, bias, static_cast<float*>(output), rows);
    const bool f32 = p.io == LinearIO::StagedF32;
    const size_t count = size_t(rows) * d.K;
    const uint16_t* a = static_cast<const uint16_t*>(input);
    if (f32) {
        narrow(static_cast<const float*>(input), w.host_a.data(), count, d.a_type);
        a = w.host_a.data();
    }
    if (p.epilogue == detail::Epilogue::BiasGeluTanh) {
        const int ak = align_up(d.K, 32);
        const bool panel = p.info.options.a_layout == RK_NPU_MM_LAYOUT_PANEL8;
        auto* dst = static_cast<uint16_t*>(w.a.vaddr);
        if (rows < d.M) {
            const int start = panel ? rows / kGeluPanel * kGeluPanel : rows;
            std::fill(dst + size_t(start) * ak, dst + size_t(d.M) * ak, 0);
        }
        if (panel) cpu::f16_pack_a_native_k8_m8(rows, d.K, ak, a, dst, kGeluPanel);
        else cpu::f16_pack_a_normal(rows, d.K, ak, a, dst);
    } else {
        if (rows < d.M) {
            if (!f32) std::copy_n(a, count, w.host_a.data());
            std::fill(w.host_a.begin() + count, w.host_a.end(), 0);
            a = w.host_a.data();
        }
        const int rc = rk_npu_mm_pack_a(&p, a, w.host_a.size() * 2, &w.a);
        if (rc) return rc;
    }
    int rc = rk_npu_mem_sync(w.domain->ctx, &w.a, RK_NPU_SYNC_TO_DEVICE);
    if (!rc) rc = submit(w, &w.a, const_cast<rk_npu_mem*>(&weight.mem), &w.c);
    if (!rc && w.reduce) rc = w.reduce->run();
    auto& result = w.reduce ? w.reduce->output() : w.c;
    if (!rc) rc = rk_npu_mem_sync(w.domain->ctx, &result, RK_NPU_SYNC_FROM_DEVICE);
    if (rc) return rc;
    if (p.epilogue == detail::Epilogue::BiasGeluTanh) {
        if (f32) collect_gelu(result, rows, d.N, static_cast<float*>(output));
        else collect_gelu(result, rows, d.N, static_cast<uint16_t*>(output));
    } else {
        rc = rk_npu_mm_unpack_c(w.collect_plan ? w.collect_plan.get() : &p, &result,
                                w.host_c.data(), w.host_c.size() * 2);
        if (rc) return rc;
        const size_t outputs = size_t(rows) * d.N;
        if (f32) collect(w.host_c.data(), static_cast<float*>(output), outputs, d.N, bias, d.a_type);
        else if (bias) storage_bias(w.host_c.data(), static_cast<uint16_t*>(output), outputs, d.N, bias, d.a_type);
        else std::memcpy(output, w.host_c.data(), outputs * 2);
    }
    return RK_NPU_OK;
}
