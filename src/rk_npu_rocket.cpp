/*
 * rk_npu_rocket.cpp - the Rocket backend; see rk_npu_rocket.h.
 */
#include "rk_npu_rocket.h"
#include "rk_npu_common.h"

#include <drm/drm.h>
#include <drm/rocket_accel.h>

#include <sys/ioctl.h>
#include <sys/mman.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace rknpu2_matmul_open::rocket {
namespace {

/* struct rknpu_task of rk_npu_internal.h (not included: its drm_gem_close
 * and drm_prime_handle clash with <drm/drm.h>). */
#pragma pack(push, 1)
struct RknpuTask {
    uint32_t flags, op_idx, enable_mask, int_mask, int_clear, int_status;
    uint32_t regcfg_amount, regcfg_offset;
    uint64_t regcmd_addr;
};
#pragma pack(pop)
static_assert(sizeof(RknpuTask) == 40, "rknpu_task layout");

/* struct rknpu_submit, likewise. */
struct RknpuSubmit {
    uint32_t flags, timeout, task_start, task_number, task_counter;
    int32_t priority;
    uint64_t task_obj_addr;
    uint32_t iommu_domain_id, reserved;
    uint64_t task_base_addr;
    int64_t hw_elapse_time;
    uint32_t core_mask;
    int32_t fence_fd;
    struct { uint32_t task_start, task_number; } subcore_task[5];
};
static_assert(sizeof(RknpuSubmit) == 104, "rknpu_submit layout");
constexpr uint32_t kJobPingpong = 1u << 2;

/* A BO's CPU mapping. Shared by the BO's entry and by every submit that
 * cleans/invalidates it by VA (USERCACHE), so destroy_bo() on another thread
 * can't unmap it under a running submit: the last owner unmaps. */
struct Mapping {
    void* base;
    uint64_t size;
    bool unmap = true; /* rocket_close() leaves the mappings as they were */
    Mapping(void* b, uint64_t n) : base(b), size(n) {}
    ~Mapping() { if (unmap && base) munmap(base, size); }
};

struct Bo {
    uint32_t handle;
    bool cached; /* allocated RK_NPU_MEM_CACHEABLE: the library syncs it */
    uint64_t dma_addr;
    std::shared_ptr<Mapping> map; /* unmapped when the last owner drops it */
};

struct FdState {
    std::map<uintptr_t, Bo> bo_by_vaddr; /* CPU mapping -> BO */
    std::vector<uint32_t> fences;        /* per-slice out BOs (spread) */
};

std::mutex g_lock;
std::map<int, FdState> g_fds;

/* Rocket BOs are all cached. The library syncs the ones it allocates
 * RK_NPU_MEM_CACHEABLE and writes the rest (uncached under rknpu: command
 * streams, tasks...) without syncs, so by default those are flushed before
 * each job and invalidated after it. RKNPU_ROCKET_SYNC=all does that for
 * every BO, =none for none (to see what breaks). */
enum class SyncMode { Uncached, All, None };
SyncMode sync_mode() {
    static const SyncMode m = [] {
        const char* e = std::getenv("RKNPU_ROCKET_SYNC");
        if (e && !std::strcmp(e, "all")) return SyncMode::All;
        if (e && !std::strcmp(e, "none")) return SyncMode::None;
        return SyncMode::Uncached;
    }();
    return m;
}

bool needs_sync(const Bo& bo) {
    switch (sync_mode()) {
    case SyncMode::All: return true;
    case SyncMode::None: return false;
    default: return !bo.cached;
    }
}

/* RKNPU_ROCKET_USERCACHE=1: the BOs the library writes without syncs
 * ("uncached" under rknpu, small) are cleaned (DC CVAC) before a job and
 * cleaned+invalidated (DC CIVAC) after it from user space (Linux sets
 * SCTLR_EL1.UCI), instead of a FINI and a PREP ioctl each. */
bool user_cache() {
    static const bool on = [] {
        const char* e = std::getenv("RKNPU_ROCKET_USERCACHE");
        return e && *e == '1';
    }();
    return on;
}
size_t dline() {
    static const size_t l = [] {
        uint64_t ctr;
        asm volatile("mrs %0, ctr_el0" : "=r"(ctr));
        return (size_t)4 << ((ctr >> 16) & 0xf);
    }();
    return l;
}
void cache_range(const void* p, size_t n, bool invalidate) {
    const size_t l = dline();
    uintptr_t a = (uintptr_t)p & ~(uintptr_t)(l - 1);
    const uintptr_t e = (uintptr_t)p + n;
    if (invalidate)
        for (; a < e; a += l) asm volatile("dc civac, %0" ::"r"(a) : "memory");
    else
        for (; a < e; a += l) asm volatile("dc cvac, %0" ::"r"(a) : "memory");
}
void cache_fence() { asm volatile("dsb sy" ::: "memory"); }

/* RKNPU_ROCKET_BOS=task: a job names only the task BO (the wait needs no
 * more; the other BOs are synced by hand). Default: every BO of the fd. */
bool task_bo_only() {
    static const bool on = [] {
        const char* e = std::getenv("RKNPU_ROCKET_BOS");
        return e && !std::strcmp(e, "task");
    }();
    return on;
}

/* The test rocket.ko's chain parameter: tasks run as one hardware chain,
 * so each per-core slice (its chain ends there) must be its own job. */
bool module_param_on(const char* path) {
    FILE* f = std::fopen(path, "r");
    if (!f) return false;
    const int c = std::fgetc(f);
    std::fclose(f);
    return c == 'Y' || c == '1';
}
bool kernel_chains() {
    static const bool on = module_param_on("/sys/module/rocket/parameters/chain");
    return on;
}
/* The test rocket.ko's spread parameter: the jobs of one submit go to
 * different cores at once, so each needs its own out BO (no implicit
 * write-after-write dependency between them). */
bool kernel_spreads() {
    static const bool on = module_param_on("/sys/module/rocket/parameters/spread");
    return on;
}

/* RKNPU_ROCKET_SPLIT=1: each task its own job, waited for (diagnosis). */
bool split_jobs() {
    static const bool on = std::getenv("RKNPU_ROCKET_SPLIT") != nullptr;
    return on;
}

bool debug() {
    static const bool on = std::getenv("RKNPU_ROCKET_DEBUG") != nullptr;
    return on;
}

int64_t now_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

int prep(int fd, uint32_t handle, uint32_t timeout_ms) {
    drm_rocket_prep_bo p{};
    p.handle = handle;
    p.timeout_ns = now_ns() + (int64_t)timeout_ms * 1000000LL; /* absolute */
    return ioctl(fd, DRM_IOCTL_ROCKET_PREP_BO, &p) < 0 ? -errno : 0;
}

int fini(int fd, uint32_t handle) {
    drm_rocket_fini_bo f{};
    f.handle = handle;
    return ioctl(fd, DRM_IOCTL_ROCKET_FINI_BO, &f) < 0 ? -errno : 0;
}

} /* namespace */

bool is_rocket(int fd) {
    std::lock_guard<std::mutex> l(g_lock);
    return g_fds.count(fd) != 0;
}

void rocket_open(int fd) {
    std::lock_guard<std::mutex> l(g_lock);
    g_fds[fd] = FdState{};
}

void rocket_close(int fd) {
    std::lock_guard<std::mutex> l(g_lock);
    auto it = g_fds.find(fd);
    if (it == g_fds.end()) return;
    for (auto& kv : it->second.bo_by_vaddr)
        if (kv.second.map) kv.second.map->unmap = false;
    g_fds.erase(it);
}

int create_bo(int fd, uint64_t size, bool cached, uint32_t* handle,
              uint64_t* dma_addr, void** vaddr) {
    if (size == 0 || size > UINT32_MAX) return RK_NPU_ERR_PARAM;
    const uint64_t alloc = size;
    drm_rocket_create_bo c{};
    c.size = (uint32_t)alloc;
    if (ioctl(fd, DRM_IOCTL_ROCKET_CREATE_BO, &c) < 0) return RK_NPU_ERR_IOCTL;
    void* base = mmap(nullptr, alloc, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                      (off_t)c.offset);
    if (base == MAP_FAILED) {
        drm_gem_close gc{};
        gc.handle = c.handle;
        ioctl(fd, DRM_IOCTL_GEM_CLOSE, &gc);
        return RK_NPU_ERR_IOCTL;
    }
    void* va = base;
    const uint64_t dma = c.dma_address;
    {
        std::lock_guard<std::mutex> l(g_lock);
        g_fds[fd].bo_by_vaddr[(uintptr_t)va] = Bo{c.handle, cached, dma, std::make_shared<Mapping>(base, alloc)};
    }
    if (debug())
        std::fprintf(stderr, "rocket: BO %u size 0x%llx at 0x%llx%s\n", c.handle,
                     (unsigned long long)size, (unsigned long long)dma,
                     cached ? " (cached)" : "");
    *handle = c.handle;
    *dma_addr = dma;
    *vaddr = va;
    return RK_NPU_OK;
}

void destroy_bo(int fd, uint32_t handle, void* vaddr, uint64_t size) {
    std::shared_ptr<Mapping> map;
    bool known = false;
    {
        std::lock_guard<std::mutex> l(g_lock);
        auto it = g_fds.find(fd);
        if (it != g_fds.end()) {
            auto bo = it->second.bo_by_vaddr.find((uintptr_t)vaddr);
            if (bo != it->second.bo_by_vaddr.end()) {
                map = std::move(bo->second.map);
                known = true;
                it->second.bo_by_vaddr.erase(bo);
            }
        }
    }
    /* Unmaps now, or when the last submit still using it finishes. */
    map.reset();
    if (!known && vaddr) munmap(vaddr, size);
    drm_gem_close gc{};
    gc.handle = handle;
    ioctl(fd, DRM_IOCTL_GEM_CLOSE, &gc);
}

bool find_bo(int fd, uint32_t handle, uint64_t* dma_addr) {
    std::lock_guard<std::mutex> l(g_lock);
    auto it = g_fds.find(fd);
    if (it == g_fds.end()) return false;
    for (const auto& kv : it->second.bo_by_vaddr)
        if (kv.second.handle == handle) {
            *dma_addr = kv.second.dma_addr;
            return true;
        }
    return false;
}

/* RKNPU_ROCKET_PROFILE=1: totals printed at exit (library syncs, submits:
 * whole call, its own syncs, submit+wait). */
struct Prof {
    std::atomic<int64_t> lib_syncs{0}, lib_sync_ns{0}, submits{0}, submit_ns{0},
        own_sync_ns{0}, job_ns{0}, tasks{0};
    ~Prof() {
        if (!submits) return;
        std::fprintf(stderr,
                     "rocket profile: %lld submits (%lld tasks): call %.1f ms, own syncs %.1f ms, "
                     "submit+wait %.1f ms; library syncs %lld, %.1f ms\n",
                     (long long)submits, (long long)tasks, submit_ns / 1e6, own_sync_ns / 1e6,
                     job_ns / 1e6, (long long)lib_syncs, lib_sync_ns / 1e6);
    }
};
Prof* prof() {
    static Prof* p = [] {
        const char* e = std::getenv("RKNPU_ROCKET_PROFILE");
        return (e && *e == '1') ? new Prof : nullptr;
    }();
    return p;
}
void prof_exit() { if (prof()) prof()->~Prof(); }
const bool g_prof_atexit = (std::atexit(prof_exit), true);

int sync_bo(int fd, uint32_t handle, bool to_device) {
    const int64_t a = now_ns();
    const int r = to_device ? fini(fd, handle) : prep(fd, handle, 10000);
    if (Prof* p = prof()) { p->lib_syncs++; p->lib_sync_ns += now_ns() - a; }
    return r < 0 ? RK_NPU_ERR_IOCTL : RK_NPU_OK;
}

/* A range of a BO (an rk_npu_mem view). Rocket's PREP/FINI have no range,
 * so FINI cleans the whole BO from the CPU caches: for the KV cache's
 * per-token appends that is several whole-cache cleans a layer. With
 * RKNPU_ROCKET_USERCACHE=1 a to-device range is cleaned by hand (DC CVAC
 * over the range): the same effect on just these lines, and no job wait is
 * needed for it. From-device ranges keep PREP (it also waits for jobs). */
int sync_range(int fd, uint32_t handle, const void* vaddr, uint64_t size, bool to_device) {
    if (!to_device || !user_cache() || !vaddr) return sync_bo(fd, handle, to_device);
    const int64_t a = now_ns();
    cache_range(vaddr, (size_t)size, false);
    cache_fence();
    if (Prof* p = prof()) { p->lib_syncs++; p->lib_sync_ns += now_ns() - a; }
    return RK_NPU_OK;
}

namespace {
int submit_ranges(int fd, uint64_t task_obj_addr, const uint32_t* starts,
                  const uint32_t* counts, int nranges, uint32_t timeout_ms,
                  int64_t* elapsed_ns) {
    const int64_t tcall = now_ns();
    int num_tasks = 0;
    for (int r = 0; r < nranges; ++r) num_tasks += (int)counts[r];
    if (num_tasks <= 0 || !task_obj_addr) return RK_NPU_ERR_PARAM;
    std::vector<uint32_t> bos, synced;
    std::vector<std::shared_ptr<Mapping>> user_synced; /* kept alive here */
    uint32_t task_bo = 0;
    {
        std::lock_guard<std::mutex> l(g_lock);
        auto it = g_fds.find(fd);
        if (it == g_fds.end()) return RK_NPU_ERR_PARAM;
        auto bo = it->second.bo_by_vaddr.find((uintptr_t)task_obj_addr);
        if (bo == it->second.bo_by_vaddr.end()) return RK_NPU_ERR_PARAM;
        task_bo = bo->second.handle;
        for (const auto& kv : it->second.bo_by_vaddr) {
            bos.push_back(kv.second.handle);
            if (needs_sync(kv.second) && kv.second.handle != task_bo) {
                if (user_cache() && kv.second.map)
                    user_synced.push_back(kv.second.map);
                else
                    synced.push_back(kv.second.handle);
            }
        }
    }

    /* The task array was written by the CPU: read it after a CPU sync. */
    if (prep(fd, task_bo, timeout_ms) < 0) return RK_NPU_ERR_SUBMIT;
    const RknpuTask* all = reinterpret_cast<const RknpuTask*>(task_obj_addr);
    std::vector<const RknpuTask*> tk;
    tk.reserve((size_t)num_tasks);
    for (int r = 0; r < nranges; ++r)
        for (uint32_t j = 0; j < counts[r]; ++j) tk.push_back(all + starts[r] + j);
    std::vector<drm_rocket_task> tasks((size_t)num_tasks);
    for (int i = 0; i < num_tasks; ++i) {
        /* Rockchip's driver programs (amount + 4 + 1) / 2 - 1 (the 4-qword
         * chain tail); Rocket programs (count + 1) / 2 - 1. */
        if (tk[i]->regcmd_addr > UINT32_MAX || (tk[i]->regcmd_addr & 15)) {
            std::fprintf(stderr, "rocket: task %d regcmd 0x%llx unusable\n", i,
                         (unsigned long long)tk[i]->regcmd_addr);
            return RK_NPU_ERR_PARAM;
        }
        tasks[i].regcmd = (uint32_t)tk[i]->regcmd_addr;
        tasks[i].regcmd_count = tk[i]->regcfg_amount + 4;
    }

    const int64_t ts = now_ns();
    fini(fd, task_bo);
    for (uint32_t h : synced) fini(fd, h);
    if (!user_synced.empty()) {
        for (auto& m : user_synced) cache_range(m->base, m->size, false);
        cache_fence();
    }
    if (task_bo_only()) bos.assign(1, task_bo);

    /* One job, or (chained/spread kernel) one job per slice, in one SUBMIT. */
    std::vector<drm_rocket_job> jobs;
    const bool per_slice = (kernel_chains() || kernel_spreads()) && nranges > 1;
    std::vector<uint32_t> fences;
    if (per_slice && kernel_spreads()) {
        std::lock_guard<std::mutex> l(g_lock);
        auto& st = g_fds[fd];
        while (st.fences.size() < (size_t)nranges) {
            drm_rocket_create_bo c{};
            c.size = 4096;
            if (ioctl(fd, DRM_IOCTL_ROCKET_CREATE_BO, &c) < 0) return RK_NPU_ERR_IOCTL;
            st.fences.push_back(c.handle);
        }
        fences.assign(st.fences.begin(), st.fences.begin() + nranges);
    }
    uint32_t first = 0;
    for (int r = 0; r < (per_slice ? nranges : 1); ++r) {
        drm_rocket_job j{};
        const uint32_t count = per_slice ? counts[r] : (uint32_t)num_tasks;
        if (count == 0) continue;
        j.tasks = (uint64_t)(uintptr_t)&tasks[first];
        j.task_count = count;
        j.task_struct_size = sizeof(drm_rocket_task);
        if (!fences.empty()) {
            j.out_bo_handles = (uint64_t)(uintptr_t)&fences[r];
            j.out_bo_handle_count = 1;
        } else {
            j.out_bo_handles = (uint64_t)(uintptr_t)bos.data();
            j.out_bo_handle_count = (uint32_t)bos.size();
        }
        jobs.push_back(j);
        first += count;
    }
    drm_rocket_job& job = jobs[0];
    drm_rocket_submit s{};
    s.jobs = (uint64_t)(uintptr_t)jobs.data();
    s.job_count = (uint32_t)jobs.size();
    s.job_struct_size = sizeof(drm_rocket_job);

    const int64_t t0 = now_ns();
    const int parts = split_jobs() ? num_tasks : 1;
    for (int p = 0; p < parts; ++p) {
        if (parts > 1) {
            job.tasks = (uint64_t)(uintptr_t)&tasks[p];
            job.task_count = 1;
            s.job_count = 1;
        }
        const int64_t tp = now_ns();
        if (ioctl(fd, DRM_IOCTL_ROCKET_SUBMIT, &s) < 0) {
            std::fprintf(stderr, "rocket: SUBMIT failed: %s\n", std::strerror(errno));
            return RK_NPU_ERR_SUBMIT;
        }
        /* Every BO carries the job's write fence: waiting on one waits the job
         * (spread: each slice job fences its own BO, wait them all). */
        int w = 0;
        if (!fences.empty() && parts == 1) {
            for (uint32_t h : fences)
                if ((w = prep(fd, h, timeout_ms ? timeout_ms : 10000)) < 0) break;
        } else {
            w = prep(fd, task_bo, timeout_ms ? timeout_ms : 10000);
        }
        if (w < 0) {
            std::fprintf(stderr, "rocket: job wait failed: %s\n", std::strerror(-w));
            return RK_NPU_ERR_SUBMIT;
        }
        if (parts > 1 && debug() && now_ns() - tp > 400000000LL)
            std::fprintf(stderr, "rocket: task %d of %d (regcmd 0x%x, %u) took %.0f ms\n", p,
                         num_tasks, tasks[p].regcmd, tasks[p].regcmd_count,
                         (now_ns() - tp) / 1e6);
    }
    const int64_t t1 = now_ns();
    for (uint32_t h : synced) prep(fd, h, timeout_ms ? timeout_ms : 10000);
    if (!user_synced.empty()) {
        for (auto& m : user_synced) cache_range(m->base, m->size, true);
        cache_fence();
    }
    if (elapsed_ns) *elapsed_ns = t1 - t0;
    if (Prof* p = prof()) {
        const int64_t te = now_ns();
        p->submits++; p->tasks += num_tasks; p->submit_ns += te - tcall;
        p->own_sync_ns += (t0 - ts) + (te - t1); p->job_ns += t1 - t0;
    }
    if (debug())
        std::fprintf(stderr, "rocket: %d tasks in %zu job(s)%s, %zu BOs (%zu synced), %.1f us, sync %.1f us\n",
                     num_tasks, jobs.size(), kernel_chains() ? " chained" : "",
                     bos.size(), synced.size() + 1, (t1 - t0) / 1000.0,
                     ((t0 - ts) + (now_ns() - t1)) / 1000.0);
    return RK_NPU_OK;
}
} /* namespace */

int submit(int fd, uint64_t task_obj_addr, uint32_t task_start, int num_tasks,
           uint32_t timeout_ms, int64_t* elapsed_ns) {
    const uint32_t start = task_start, count = (uint32_t)(num_tasks > 0 ? num_tasks : 0);
    return submit_ranges(fd, task_obj_addr, &start, &count, 1, timeout_ms, elapsed_ns);
}

int submit_slices(int fd, uint64_t task_obj_addr, const uint32_t* task_start,
                  const uint32_t* task_count, int nslices, uint32_t timeout_ms,
                  int64_t* elapsed_ns) {
    return submit_ranges(fd, task_obj_addr, task_start, task_count, nslices,
                         timeout_ms, elapsed_ns);
}

int submit_rknpu(int fd, void* rknpu_submit) {
    auto* s = static_cast<RknpuSubmit*>(rknpu_submit);
    if (!(s->flags & kJobPingpong)) {
        static bool warned = false;
        if (!warned) std::fprintf(stderr, "rocket: a job without ping-pong; Rocket always uses it\n");
        warned = true;
    }
    uint32_t starts[5], counts[5];
    int n = 0;
    for (int slot = 0; slot < 5; ++slot)
        if (s->subcore_task[slot].task_number) {
            starts[n] = s->subcore_task[slot].task_start;
            counts[n] = s->subcore_task[slot].task_number;
            ++n;
        }
    int64_t ns = 0;
    const int rc = submit_ranges(fd, s->task_obj_addr, starts, counts, n, s->timeout, &ns);
    s->hw_elapse_time = ns / 1000; /* rknpu reports microseconds */
    return rc;
}

} /* namespace rknpu2_matmul_open::rocket */
