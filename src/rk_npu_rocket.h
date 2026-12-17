/*
 * rk_npu_rocket.h - run the library on mainline's Rocket driver
 * (/dev/accel/accel*, include/uapi/drm/rocket_accel.h) instead of
 * Rockchip's rknpu DRM driver.
 *
 * Rocket takes the same register command streams, but runs one task per
 * kick (an interrupt per task), one NPU core per job, one IOMMU domain per
 * fd, and syncs whole BOs (PREP_BO/FINI_BO). The rknpu task array lives in
 * a BO the driver reads; here obj_addr is that BO's CPU mapping, and the
 * submit converts the tasks to Rocket tasks on the CPU.
 */
#ifndef RK_NPU_ROCKET_H
#define RK_NPU_ROCKET_H

#include <stdint.h>

namespace rknpu2_matmul_open::rocket {

/* True if fd was opened by rocket_open(). */
bool is_rocket(int fd);

/* Register an fd whose DRM driver name is "rocket". */
void rocket_open(int fd);
void rocket_close(int fd);

/* Create and map a BO; *vaddr is the CPU mapping (also the lookup key).
 * cached: the library allocated it RK_NPU_MEM_CACHEABLE and syncs it. */
int create_bo(int fd, uint64_t size, bool cached, uint32_t* handle,
              uint64_t* dma_addr, void** vaddr);
void destroy_bo(int fd, uint32_t handle, void* vaddr, uint64_t size);

/* A handle of one of this fd's own BOs (importing a dmabuf this fd
 * exported gives the original handle back): its NPU address. Rocket maps
 * BOs into its IOMMU only at CREATE_BO, so foreign dmabufs can't be used. */
bool find_bo(int fd, uint32_t handle, uint64_t* dma_addr);

/* to_device: FINI_BO (flush); otherwise PREP_BO (wait for jobs, invalidate). */
int sync_bo(int fd, uint32_t handle, bool to_device);

/* A range [vaddr, vaddr + size) of BO handle: with RKNPU_ROCKET_USERCACHE=1
 * and to_device, cleaned by hand; otherwise as sync_bo (whole BO). */
int sync_range(int fd, uint32_t handle, const void* vaddr, uint64_t size, bool to_device);

/* Run tasks [task_start, task_start + num_tasks) of the rknpu task array at
 * task_obj_addr as one Rocket job and wait for it. */
int submit(int fd, uint64_t task_obj_addr, uint32_t task_start, int num_tasks,
           uint32_t timeout_ms, int64_t* elapsed_ns);

/* Per-core slices [task_start[i], +task_count[i]): one job, or one job per
 * slice when the test rocket.ko chains tasks in hardware. */
int submit_slices(int fd, uint64_t task_obj_addr, const uint32_t* task_start,
                  const uint32_t* task_count, int nslices, uint32_t timeout_ms,
                  int64_t* elapsed_ns);

/* Run a filled-in struct rknpu_submit (its per-core slices back to back as
 * one job); sets hw_elapse_time (wall clock, microseconds as rknpu). */
int submit_rknpu(int fd, void* rknpu_submit);

} /* namespace rknpu2_matmul_open::rocket */

#endif
