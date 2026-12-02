#pragma once
#include "rk_npu_mm.h"
#include "rk_npu_float_backend.h"

namespace rknpu2_matmul_open::detail {
enum class LinearIO { Storage, StagedF32, FusedF32 };

int make_mm_plan(const rk_npu_mm_desc&, const rk_npu_mm_options&, int task_m_tile, int k_tile,
                Epilogue, LinearIO, rk_npu_mm_plan**);
int linear_workspace(rk_npu_iommu_domain*, const rk_npu_mm_plan*, rk_npu_mm_workspace**);
int linear_bind(rk_npu_mm_workspace&, const rk_npu_mm_packed_b&, const float* bias);
int linear_tile(rk_npu_mm_workspace&, const void* a, const rk_npu_mm_packed_b&,
                const float* bias, void* c, int rows);
}
