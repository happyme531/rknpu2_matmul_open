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
#include <map>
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

struct FdState {
    std::map<uintptr_t, uint32_t> bo_by_vaddr; /* CPU mapping -> handle */
    std::vector<uint32_t> handles() const {
        std::vector<uint32_t> v;
        v.reserve(bo_by_vaddr.size());
        for (const auto& kv : bo_by_vaddr) v.push_back(kv.second);
        return v;
    }
};

std::mutex g_lock;
std::map<int, FdState> g_fds;

/* RKNPU_ROCKET_SYNC_ALL=0 trusts the library's own mem_sync calls; the
 * default flushes every BO before a job and invalidates every BO after it
 * (rknpu BOs the library never syncs may be uncached there). */
bool sync_all() {
    static const bool on = [] {
        const char* e = std::getenv("RKNPU_ROCKET_SYNC_ALL");
        return !(e && e[0] == '0');
    }();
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
    g_fds.erase(fd);
}

int create_bo(int fd, uint64_t size, uint32_t* handle, uint64_t* dma_addr,
              void** vaddr) {
    if (size == 0 || size > UINT32_MAX) return RK_NPU_ERR_PARAM;
    drm_rocket_create_bo c{};
    c.size = (uint32_t)size;
    if (ioctl(fd, DRM_IOCTL_ROCKET_CREATE_BO, &c) < 0) return RK_NPU_ERR_IOCTL;
    void* va = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                    (off_t)c.offset);
    if (va == MAP_FAILED) {
        drm_gem_close gc{};
        gc.handle = c.handle;
        ioctl(fd, DRM_IOCTL_GEM_CLOSE, &gc);
        return RK_NPU_ERR_IOCTL;
    }
    {
        std::lock_guard<std::mutex> l(g_lock);
        g_fds[fd].bo_by_vaddr[(uintptr_t)va] = c.handle;
    }
    *handle = c.handle;
    *dma_addr = c.dma_address;
    *vaddr = va;
    return RK_NPU_OK;
}

void destroy_bo(int fd, uint32_t handle, void* vaddr, uint64_t size) {
    if (vaddr) munmap(vaddr, size);
    {
        std::lock_guard<std::mutex> l(g_lock);
        auto it = g_fds.find(fd);
        if (it != g_fds.end()) it->second.bo_by_vaddr.erase((uintptr_t)vaddr);
    }
    drm_gem_close gc{};
    gc.handle = handle;
    ioctl(fd, DRM_IOCTL_GEM_CLOSE, &gc);
}

int sync_bo(int fd, uint32_t handle, bool to_device) {
    const int r = to_device ? fini(fd, handle) : prep(fd, handle, 10000);
    return r < 0 ? RK_NPU_ERR_IOCTL : RK_NPU_OK;
}

int submit(int fd, uint64_t task_obj_addr, uint32_t task_start, int num_tasks,
           uint32_t timeout_ms, int64_t* elapsed_ns) {
    if (num_tasks <= 0 || !task_obj_addr) return RK_NPU_ERR_PARAM;
    std::vector<uint32_t> bos;
    uint32_t task_bo = 0;
    {
        std::lock_guard<std::mutex> l(g_lock);
        auto it = g_fds.find(fd);
        if (it == g_fds.end()) return RK_NPU_ERR_PARAM;
        auto bo = it->second.bo_by_vaddr.find((uintptr_t)task_obj_addr);
        if (bo == it->second.bo_by_vaddr.end()) return RK_NPU_ERR_PARAM;
        task_bo = bo->second;
        bos = it->second.handles();
    }

    /* The task array was written by the CPU: read it after a CPU sync. */
    if (prep(fd, task_bo, timeout_ms) < 0) return RK_NPU_ERR_SUBMIT;
    const RknpuTask* tk = reinterpret_cast<const RknpuTask*>(task_obj_addr) + task_start;
    std::vector<drm_rocket_task> tasks((size_t)num_tasks);
    for (int i = 0; i < num_tasks; ++i) {
        /* Rockchip's driver programs (amount + 4 + 1) / 2 - 1 (the 4-qword
         * chain tail); Rocket programs (count + 1) / 2 - 1. */
        if (tk[i].regcmd_addr > UINT32_MAX || (tk[i].regcmd_addr & 15)) {
            std::fprintf(stderr, "rocket: task %d regcmd 0x%llx unusable\n", i,
                         (unsigned long long)tk[i].regcmd_addr);
            return RK_NPU_ERR_PARAM;
        }
        tasks[i].regcmd = (uint32_t)tk[i].regcmd_addr;
        tasks[i].regcmd_count = tk[i].regcfg_amount + 4;
    }

    if (sync_all())
        for (uint32_t h : bos) fini(fd, h);
    else
        fini(fd, task_bo);

    drm_rocket_job job{};
    job.tasks = (uint64_t)(uintptr_t)tasks.data();
    job.task_count = (uint32_t)num_tasks;
    job.task_struct_size = sizeof(drm_rocket_task);
    job.out_bo_handles = (uint64_t)(uintptr_t)bos.data();
    job.out_bo_handle_count = (uint32_t)bos.size();
    drm_rocket_submit s{};
    s.jobs = (uint64_t)(uintptr_t)&job;
    s.job_count = 1;
    s.job_struct_size = sizeof(job);

    const int64_t t0 = now_ns();
    if (ioctl(fd, DRM_IOCTL_ROCKET_SUBMIT, &s) < 0) {
        std::fprintf(stderr, "rocket: SUBMIT failed: %s\n", std::strerror(errno));
        return RK_NPU_ERR_SUBMIT;
    }
    /* Every BO carries the job's write fence: waiting on one waits the job. */
    const int w = prep(fd, task_bo, timeout_ms ? timeout_ms : 10000);
    const int64_t t1 = now_ns();
    if (w < 0) {
        std::fprintf(stderr, "rocket: job wait failed: %s\n", std::strerror(-w));
        return RK_NPU_ERR_SUBMIT;
    }
    if (sync_all())
        for (uint32_t h : bos)
            if (h != task_bo) prep(fd, h, timeout_ms ? timeout_ms : 10000);
    if (elapsed_ns) *elapsed_ns = t1 - t0;
    if (debug())
        std::fprintf(stderr, "rocket: %d tasks, %zu BOs, %.1f us\n", num_tasks,
                     bos.size(), (t1 - t0) / 1000.0);
    return RK_NPU_OK;
}

} /* namespace rknpu2_matmul_open::rocket */
