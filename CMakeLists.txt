cmake_minimum_required(VERSION 3.16)
project(rknpu2_matmul_open LANGUAGES C CXX)
include(CTest)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O2")

find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)
include(CheckCXXCompilerFlag)

option(RK_NPU_ENABLE_TRACE "Enable in-process Perfetto diagnostic traces" OFF)
set(RK_NPU_PERFETTO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/perfetto-v58.2"
    CACHE PATH "Pinned Perfetto v58.2 amalgamated SDK directory")
if(RK_NPU_ENABLE_TRACE)
  if(NOT EXISTS "${RK_NPU_PERFETTO_ROOT}/perfetto.h" OR NOT EXISTS "${RK_NPU_PERFETTO_ROOT}/perfetto.cc")
    message(FATAL_ERROR "Run python3 ${CMAKE_CURRENT_SOURCE_DIR}/tools/bootstrap_perfetto.py first")
  endif()
  find_package(Threads REQUIRED)
  add_library(rk_npu_perfetto_sdk STATIC "${RK_NPU_PERFETTO_ROOT}/perfetto.cc")
  set_target_properties(rk_npu_perfetto_sdk PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_include_directories(rk_npu_perfetto_sdk PUBLIC "${RK_NPU_PERFETTO_ROOT}")
  target_link_libraries(rk_npu_perfetto_sdk PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
  # Both driver variants and their callers use this single category/session
  # owner, even when static and shared driver libraries enter one executable.
  add_library(rk_npu_trace SHARED src/rk_npu_trace.cpp)
  target_include_directories(rk_npu_trace PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${RK_NPU_PERFETTO_ROOT}>
    $<INSTALL_INTERFACE:include>)
  target_compile_definitions(rk_npu_trace PUBLIC RK_NPU_ENABLE_TRACE=1)
  target_link_libraries(rk_npu_trace PRIVATE rk_npu_perfetto_sdk)
endif()

set(RK_NPU_AARCH64_FP16_FLAGS "")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
  check_cxx_compiler_flag("-march=armv8.2-a+fp16" RK_NPU_HAS_ARMV82_FP16_FLAG)
  if(RK_NPU_HAS_ARMV82_FP16_FLAG)
    set(RK_NPU_AARCH64_FP16_FLAGS "-march=armv8.2-a+fp16")
  endif()
endif()

# ---- module sources (one translation unit per datapath + shared core) ----
set(RK_NPU_SRCS
  src/rk_npu_core.cpp          # device / memory / submit / PC-chain (shared)
  src/rk_npu_rocket.cpp        # mainline Rocket backend (/dev/accel)
  src/rk_npu_cpu_kernels.cpp   # CPU-side layout pack/unpack kernels
  src/rk_npu_dcomp.cpp         # standalone lossless normal codec + basic RTN
  src/rk_npu_kn_plan.cpp       # persistent split-K / multi-core-N plan
  src/rk_npu_i8_dpu_chain.cpp  # optional SDK-style INT32 reduce + NPU dequant
  src/rk_npu_autotune_common.cpp # shared resources, timing and ranking
  src/rk_npu_autotune_cache.cpp  # shared cache paths and atomic I/O
  src/rk_npu_quant_matmul.cpp  # typed single-GEMM autotune/execution API
  src/rk_npu_matmul_i8.cpp     # int8 x int8 -> fp32 matmul
  src/rk_npu_moe_w8.cpp        # routed W8 SwiGLU, shared weights/workspace
  src/rk_npu_moe_cpu.cpp       # fused W4/W8 expert middle and native A8 packing
  src/rk_npu_i4_cpu.cpp        # INT4 packing + INT16 partial reduction
  src/rk_npu_i4_bounds.cpp     # weight-only INT16 bounds and safe K selection
  src/rk_npu_i4_regs.cpp       # native W4A4 register body only
  src/rk_npu_i4_plan.cpp       # persistent K/M/N tiles + shared packed B
  src/rk_npu_i4_executor.cpp   # optional CPU/NPU K-wave pipeline
  src/rk_npu_matmul_i4.cpp     # integer-only C ABI + input producer boundary
  src/rk_npu_flatquant_regs.cpp # FP16 GEMM with fold2 transpose writeback
  src/rk_npu_flatquant_cpu.cpp # initial pack and native-output scan/INT4 packing
  src/rk_npu_flatquant.cpp     # reusable transform weights and double-buffer pipeline
  src/rk_npu_w4a4_linear_cpu.cpp # packed INT4 input producer
  src/rk_npu_w4a4_output.cpp   # native INT32 accumulation and cache-line output
  src/rk_npu_w4a4_linear.cpp   # fused FP32/FP16 W4A4 Linear C ABI
  src/rk_npu_w4a8_quant.cpp    # full-token A8 scale + fused MSD/native packing
  src/rk_npu_w4a8_output.cpp   # partial MSD reconstruction + floating output
  src/rk_npu_w4a8_swiglu.cpp   # fused CPU SwiGLU, two-wave consumption and maxabs
  src/rk_npu_w4a8_chain.cpp    # one per-core PC chain over all K waves
  src/rk_npu_w4a8_npu_reduce.cpp # optional retained-partial INT32 Conv consumer
  src/rk_npu_w4a8.cpp          # shared scaled W4 weights + f32/f16 entry points
  src/rk_npu_w4a8_tune_policy.cpp # weight-aware candidate and cache identity policy
  src/rk_npu_w4a8_tune_data.cpp   # deterministic calibration and independent oracle
  src/rk_npu_w4a8_tune_cache.cpp  # W4 strategy serialization
  src/rk_npu_w4a8_tune.cpp        # W4 complete-call tuning
  src/rk_npu_w4a8_tune_family.cpp # shared K selection across M values
  src/rk_npu_matmul_f16.cpp    # fp16 x fp16 -> fp16 matmul + fused MUL/ADD
  src/rk_npu_gdn.cpp          # scalar GDN C API, workspace and CPU workers
  src/rk_npu_gdn_device.cpp   # native TF32 GEMM / FP32 DPU task chains
  src/rk_npu_gdn_prefill.cpp  # chunked GDN and fused CPU Conv/SiLU/L2 producer
  src/rk_npu_attention_f16.cpp # experimental causal/no-mask/boolean GQA workspace
  src/rk_npu_attention_f16_cache.cpp # persistent native KV and tail staging
  src/rk_npu_attention_f16_pipeline.cpp # two-slot query-block CPU/NPU overlap
  src/rk_npu_mla_f16.cpp      # Ling tiny gated MLA: expanded / absorbed latent cache
  src/rk_npu_mm.cpp           # additive raw MM/BMM descriptor and FP16 executor
  src/rk_npu_mm_tune.cpp      # explicit FP16/BF16 complete-call tuning
  src/rk_npu_float_reduce.cpp # device-resident FP16 partial Add tree
  src/rk_npu_add_rmsnorm_f16.cpp)
if(NOT RK_NPU_ENABLE_TRACE)
  list(APPEND RK_NPU_SRCS src/rk_npu_trace.cpp)
endif()

set(RK_NPU_PUBLIC_HEADERS
  include/rk_npu_common.h
  include/rk_npu_trace.h
  include/rk_npu_matmul.h
  include/rk_npu_moe_w8.h
  include/rk_npu_matmul_i4.h
  include/rk_npu_w4a4_linear.h
  include/rk_npu_w4a8.h
  include/rk_npu_w4a8_tune.h
  include/rk_npu_quant_matmul.h
  include/rk_npu_matmul_f16.h
  include/rk_npu_gdn.h
  include/rk_npu_attention_f16.h
  include/rk_npu_mla_f16.h
  include/rk_npu_mm.h
  include/rk_npu_mm_tune.h
  include/rk_npu_add_rmsnorm_f16.h)

# ---- the C-ABI shared library (callable like librknnrt.so) ----
add_library(rk_npu_matmul SHARED ${RK_NPU_SRCS})
target_include_directories(rk_npu_matmul PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
set_target_properties(rk_npu_matmul PROPERTIES
  PUBLIC_HEADER "${RK_NPU_PUBLIC_HEADERS}")
target_compile_options(rk_npu_matmul PRIVATE ${RK_NPU_AARCH64_FP16_FLAGS})
target_link_libraries(rk_npu_matmul PUBLIC OpenMP::OpenMP_CXX Threads::Threads)

# also a static lib for easy embedding
add_library(rk_npu_matmul_static STATIC ${RK_NPU_SRCS})
target_include_directories(rk_npu_matmul_static PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(rk_npu_matmul_static PROPERTIES OUTPUT_NAME rk_npu_matmul)
target_compile_options(rk_npu_matmul_static PRIVATE ${RK_NPU_AARCH64_FP16_FLAGS})
target_link_libraries(rk_npu_matmul_static PUBLIC OpenMP::OpenMP_CXX Threads::Threads)
set_property(SOURCE src/rk_npu_gdn_prefill.cpp APPEND PROPERTY COMPILE_OPTIONS -O3 -ffp-contract=off)
set_property(SOURCE src/rk_npu_w4a8_swiglu.cpp APPEND PROPERTY COMPILE_OPTIONS -O3)
set_property(SOURCE src/rk_npu_moe_cpu.cpp APPEND PROPERTY COMPILE_OPTIONS -O3)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
  set_property(SOURCE src/rk_npu_gdn_prefill.cpp APPEND PROPERTY COMPILE_OPTIONS -mtune=cortex-a76)
endif()
if(RK_NPU_ENABLE_TRACE)
  target_link_libraries(rk_npu_matmul PUBLIC rk_npu_trace)
  target_link_libraries(rk_npu_matmul_static PUBLIC rk_npu_trace)
else()
  target_compile_definitions(rk_npu_matmul PUBLIC RK_NPU_ENABLE_TRACE=0)
  target_compile_definitions(rk_npu_matmul_static PUBLIC RK_NPU_ENABLE_TRACE=0)
endif()

# ---- demo executables ----
add_executable(demo examples/demo.cpp)
target_link_libraries(demo PRIVATE rk_npu_matmul)

add_executable(bench examples/bench.cpp)
target_link_libraries(bench PRIVATE rk_npu_matmul)

add_executable(bench_llm_i8 examples/bench_llm_i8.cpp)
target_link_libraries(bench_llm_i8 PRIVATE rk_npu_matmul)

add_executable(bench_i4 examples/bench_i4.cpp)
target_link_libraries(bench_i4 PRIVATE rk_npu_matmul)

add_executable(bench_w4a8 examples/bench_w4a8.cpp)
target_link_libraries(bench_w4a8 PRIVATE rk_npu_matmul)
add_executable(bench_w4a4_flatquant examples/bench_w4a4_flatquant.cpp)
target_link_libraries(bench_w4a4_flatquant PRIVATE rk_npu_matmul)
add_executable(tune_w4a8 examples/tune_w4a8.cpp)
target_link_libraries(tune_w4a8 PRIVATE rk_npu_matmul)

add_executable(demo_f16 examples/demo_f16.cpp)
target_link_libraries(demo_f16 PRIVATE rk_npu_matmul)

# ---- test framework (int8 correctness + performance sweeps) ----
add_executable(test_correctness tests/test_correctness.cpp)
target_link_libraries(test_correctness PRIVATE rk_npu_matmul)

add_executable(test_perf tests/test_perf.cpp)
target_link_libraries(test_perf PRIVATE rk_npu_matmul)

# Optional: build test_perf --official against the vendor rknn_matmul runtime.
# Board example:
#   cmake -B build -DRK_NPU_OFFICIAL=ON \
#     -DRKNN_INCLUDE_DIR=/path/to/runtime/Linux/librknn_api/include \
#     -DRKNN_LIB=/usr/lib/librknnrt.so
option(RK_NPU_OFFICIAL "Bench test_perf against the vendor librknnrt rknn_matmul" OFF)
set(RKNN_INCLUDE_DIR "" CACHE PATH   "Directory containing rknn_matmul_api.h / rknn_api.h")
set(RKNN_LIB         "rknnrt" CACHE STRING "Vendor runtime lib (name or full path to librknnrt.so)")
if(RK_NPU_OFFICIAL)
  target_compile_definitions(test_perf PRIVATE RK_WITH_OFFICIAL)
  if(RKNN_INCLUDE_DIR)
    target_include_directories(test_perf PRIVATE ${RKNN_INCLUDE_DIR})
  endif()
  target_link_libraries(test_perf PRIVATE ${RKNN_LIB})
endif()

add_executable(test_mem_api tests/test_mem_api.cpp)
target_link_libraries(test_mem_api PRIVATE rk_npu_matmul)

add_executable(test_device tests/test_device.cpp src/rk_npu_core.cpp src/rk_npu_rocket.cpp)
target_include_directories(test_device PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_options(test_device PRIVATE
  -Wl,--wrap=open -Wl,--wrap=close -Wl,--wrap=ioctl
  -Wl,--wrap=glob -Wl,--wrap=globfree)
if(BUILD_TESTING)
  add_test(NAME device COMMAND test_device)
endif()

add_executable(test_batch tests/test_batch.cpp)
target_link_libraries(test_batch PRIVATE rk_npu_matmul)

add_executable(test_batch_f16 tests/test_batch_f16.cpp)
target_link_libraries(test_batch_f16 PRIVATE rk_npu_matmul)

add_executable(test_attention_f16 tests/test_attention_f16.cpp)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(test_attention_command_memory tests/test_attention_command_memory.cpp)
  target_link_libraries(test_attention_command_memory PRIVATE rk_npu_matmul_static)
  target_link_options(test_attention_command_memory PRIVATE
    -Wl,--wrap=rk_npu_mem_alloc -Wl,--wrap=rk_npu_mem_free
    -Wl,--wrap=rk_npu_mem_sync -Wl,--wrap=ioctl)
  if(BUILD_TESTING)
    add_test(NAME attention_command_memory_cpu COMMAND test_attention_command_memory)
  endif()
endif()
add_executable(test_gdn tests/test_gdn.cpp)
target_link_libraries(test_gdn PRIVATE rk_npu_matmul)
target_compile_options(test_gdn PRIVATE -ffp-contract=off)
add_executable(test_gdn_static tests/test_gdn.cpp)
target_link_libraries(test_gdn_static PRIVATE rk_npu_matmul_static)
target_compile_options(test_gdn_static PRIVATE -ffp-contract=off)
add_library(test_gdn_header_c OBJECT tests/test_gdn_header.c)
target_include_directories(test_gdn_header_c PRIVATE include)
if(BUILD_TESTING)
  add_test(NAME gdn_cpu COMMAND test_gdn)
  add_test(NAME gdn_static_cpu COMMAND test_gdn_static)
endif()
target_compile_options(test_attention_f16 PRIVATE ${RK_NPU_AARCH64_FP16_FLAGS})
target_link_libraries(test_attention_f16 PRIVATE rk_npu_matmul)
add_library(test_attention_f16_header_c OBJECT tests/test_attention_f16_header.c)
target_include_directories(test_attention_f16_header_c PRIVATE include)
if(BUILD_TESTING)
  add_test(NAME attention_f16_cpu COMMAND test_attention_f16)
endif()
add_executable(test_attention_f16_causal tests/test_attention_f16_causal.cpp)
target_compile_options(test_attention_f16_causal PRIVATE ${RK_NPU_AARCH64_FP16_FLAGS})
target_link_libraries(test_attention_f16_causal PRIVATE rk_npu_matmul_static)
add_executable(test_attention_f16_pipeline tests/test_attention_f16_pipeline.cpp)
target_compile_options(test_attention_f16_pipeline PRIVATE ${RK_NPU_AARCH64_FP16_FLAGS})
target_link_libraries(test_attention_f16_pipeline PRIVATE rk_npu_matmul_static)
if(BUILD_TESTING)
  add_test(NAME attention_f16_pipeline_cpu COMMAND test_attention_f16_pipeline)
endif()
if(BUILD_TESTING)
  add_test(NAME attention_f16_causal_cpu COMMAND test_attention_f16_causal --cpu)
endif()
add_executable(bench_attention_f16 tests/bench_attention_f16.cpp)
target_link_libraries(bench_attention_f16 PRIVATE rk_npu_matmul)
add_executable(bench_attention_f16_multicore tests/bench_attention_f16_multicore.cpp)
target_link_libraries(bench_attention_f16_multicore PRIVATE rk_npu_matmul)
add_executable(test_mla_f16 tests/test_mla_f16.cpp)
target_link_libraries(test_mla_f16 PRIVATE rk_npu_matmul)
add_library(test_mla_f16_header_c OBJECT tests/test_mla_f16_header.c)
target_include_directories(test_mla_f16_header_c PRIVATE include)
add_executable(bench_mla_f16 tests/bench_mla_f16.cpp)
target_link_libraries(bench_mla_f16 PRIVATE rk_npu_matmul)
add_executable(compare_mla_f16 tests/compare_mla_f16.cpp)
target_link_libraries(compare_mla_f16 PRIVATE rk_npu_matmul ${CMAKE_DL_LIBS})
add_executable(profile_attention_stable tests/profile_attention_stable.cpp)
target_include_directories(profile_attention_stable PRIVATE src)
target_link_libraries(profile_attention_stable PRIVATE rk_npu_matmul)
add_executable(compare_attention_decode tests/compare_attention_decode.cpp)
target_link_libraries(compare_attention_decode PRIVATE rk_npu_matmul ${CMAKE_DL_LIBS})
if(BUILD_TESTING)
  add_test(NAME mla_f16_cpu COMMAND test_mla_f16)
endif()

add_executable(test_mm tests/test_mm.cpp)
target_link_libraries(test_mm PRIVATE rk_npu_matmul)
add_executable(test_mm_tf32 tests/test_mm_tf32.cpp)
target_link_libraries(test_mm_tf32 PRIVATE rk_npu_matmul)
add_library(test_mm_header_c OBJECT tests/test_mm_header.c)
target_include_directories(test_mm_header_c PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(BUILD_TESTING)
  add_test(NAME mm_cpu COMMAND test_mm --cpu)
  add_test(NAME mm_tf32_cpu COMMAND test_mm_tf32 --cpu)
endif()

add_executable(bench_f16 tests/bench_f16.cpp)
target_link_libraries(bench_f16 PRIVATE rk_npu_matmul)

add_executable(test_add_rmsnorm_f16 tests/test_add_rmsnorm_f16.cpp)
target_link_libraries(test_add_rmsnorm_f16 PRIVATE rk_npu_matmul)

add_executable(test_cpu_kernels tests/test_cpu_kernels.cpp)
target_link_libraries(test_cpu_kernels PRIVATE rk_npu_matmul)
if(BUILD_TESTING)
  add_test(NAME cpu_kernels COMMAND test_cpu_kernels)
endif()

add_executable(test_quant_matmul tests/test_quant_matmul.cpp)
target_link_libraries(test_quant_matmul PRIVATE rk_npu_matmul)

add_executable(test_i8_tiles tests/test_i8_tiles.cpp)
target_link_libraries(test_i8_tiles PRIVATE rk_npu_matmul)
if(BUILD_TESTING)
  add_test(NAME i8_tiles_cpu COMMAND test_i8_tiles)
endif()

add_executable(test_i8_dpu_chain tests/test_i8_dpu_chain.cpp)
target_link_libraries(test_i8_dpu_chain PRIVATE rk_npu_matmul)

add_executable(test_moe_w8 tests/test_moe_w8.cpp)
target_link_libraries(test_moe_w8 PRIVATE rk_npu_matmul)
add_executable(test_moe_cpu tests/test_moe_cpu.cpp)
target_link_libraries(test_moe_cpu PRIVATE rk_npu_matmul)
if(BUILD_TESTING)
  add_test(NAME moe_cpu COMMAND test_moe_cpu)
endif()
add_executable(test_moe_quant tests/test_moe_quant.cpp)
target_link_libraries(test_moe_quant PRIVATE rk_npu_matmul_static)
target_link_options(test_moe_quant PRIVATE
  -Wl,--wrap=rk_npu_mem_alloc -Wl,--wrap=rk_npu_mem_free -Wl,--wrap=rk_npu_mem_sync)
add_library(test_moe_w8_header_c OBJECT tests/test_moe_w8_header.c)
target_include_directories(test_moe_w8_header_c PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(test_i4_cpu tests/test_i4_cpu.cpp)
target_link_libraries(test_i4_cpu PRIVATE rk_npu_matmul)
add_executable(test_i4 tests/test_i4.cpp)
target_link_libraries(test_i4 PRIVATE rk_npu_matmul)
add_library(test_i4_header_c OBJECT tests/test_i4_header.c)
target_include_directories(test_i4_header_c PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
add_executable(test_w4a4_linear_cpu tests/test_w4a4_linear_cpu.cpp)
target_link_libraries(test_w4a4_linear_cpu PRIVATE rk_npu_matmul)
add_executable(test_w4a4_linear tests/test_w4a4_linear.cpp)
target_link_libraries(test_w4a4_linear PRIVATE rk_npu_matmul)
add_library(test_w4a4_linear_header_c OBJECT tests/test_w4a4_linear_header.c)
target_include_directories(test_w4a4_linear_header_c PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(BUILD_TESTING)
  add_test(NAME i4_cpu COMMAND test_i4_cpu)
  add_test(NAME w4a4_linear_cpu COMMAND test_w4a4_linear_cpu)
endif()

add_executable(test_w4a8_cpu tests/test_w4a8_cpu.cpp)
target_link_libraries(test_w4a8_cpu PRIVATE rk_npu_matmul)
add_executable(test_w4a8_reduction tests/test_w4a8_reduction.cpp)
target_link_libraries(test_w4a8_reduction PRIVATE rk_npu_matmul)
add_executable(test_w4a8 tests/test_w4a8.cpp)
target_link_libraries(test_w4a8 PRIVATE rk_npu_matmul)
add_executable(test_w4a8_swiglu tests/test_w4a8_swiglu.cpp)
target_link_libraries(test_w4a8_swiglu PRIVATE rk_npu_matmul)
add_executable(test_w4a8_ffn tests/test_w4a8_ffn.cpp)
target_link_libraries(test_w4a8_ffn PRIVATE rk_npu_matmul)
add_executable(test_w4a8_chain tests/test_w4a8_chain.cpp)
target_link_libraries(test_w4a8_chain PRIVATE rk_npu_matmul)
add_executable(test_i4_bounds tests/test_i4_bounds.cpp)
target_link_libraries(test_i4_bounds PRIVATE rk_npu_matmul)
add_executable(test_w4a8_multiplier tests/test_w4a8_multiplier.cpp)
target_link_libraries(test_w4a8_multiplier PRIVATE rk_npu_matmul)
add_executable(test_autotune_cpu tests/test_autotune_cpu.cpp)
target_link_libraries(test_autotune_cpu PRIVATE rk_npu_matmul)
add_executable(test_mm_gelu tests/test_mm_gelu.cpp)
target_link_libraries(test_mm_gelu PRIVATE rk_npu_matmul)
add_executable(test_mm_tune tests/test_mm_tune.cpp)
target_link_libraries(test_mm_tune PRIVATE rk_npu_matmul)
add_executable(test_w4a8_tune tests/test_w4a8_tune.cpp)
target_link_libraries(test_w4a8_tune PRIVATE rk_npu_matmul)
add_library(test_w4a8_header_c OBJECT tests/test_w4a8_header.c)
target_include_directories(test_w4a8_header_c PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(BUILD_TESTING)
  add_test(NAME w4a8_cpu COMMAND test_w4a8_cpu)
  add_test(NAME w4a8_reduction COMMAND test_w4a8_reduction)
  add_test(NAME w4a8_swiglu_cpu COMMAND test_w4a8_swiglu --cpu)
  add_test(NAME w4a8_ffn_cpu COMMAND test_w4a8_ffn --cpu)
  add_test(NAME i4_bounds COMMAND test_i4_bounds)
  add_test(NAME autotune_cpu COMMAND test_autotune_cpu)
  add_test(NAME mm_gelu_cpu COMMAND test_mm_gelu --cpu)
  add_test(NAME mm_tune_cpu COMMAND test_mm_tune --cpu)
endif()

add_executable(test_panel_layout tests/test_panel_layout.cpp)
target_link_libraries(test_panel_layout PRIVATE rk_npu_matmul)
if(BUILD_TESTING)
  add_test(NAME panel_layout COMMAND test_panel_layout)
endif()

add_executable(test_dcomp_codec tests/test_dcomp_codec.cpp)
target_link_libraries(test_dcomp_codec PRIVATE rk_npu_matmul)
add_executable(test_compress tests/test_compress.cpp)
target_link_libraries(test_compress PRIVATE rk_npu_matmul)
if(BUILD_TESTING)
  add_test(NAME dcomp_codec COMMAND test_dcomp_codec)
endif()

# Compile the public quantized API as C on every build.  The implementation is
# C++, but callers must not need a C++ compiler to include its C ABI header.
add_library(test_quant_header_c OBJECT tests/test_quant_header.c)
target_include_directories(test_quant_header_c PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Keep the raw FP16 + split-K/dmabuf public surface valid for C callers too.
add_library(test_f16_header_c OBJECT tests/test_f16_header.c)
target_include_directories(test_f16_header_c PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(probe_n_tiling tests/probe_n_tiling.cpp)
target_link_libraries(probe_n_tiling PRIVATE rk_npu_matmul)

add_executable(tune_quant_matmul tests/tune_quant_matmul.cpp)
target_link_libraries(tune_quant_matmul PRIVATE rk_npu_matmul)

add_executable(probe_ac_layout tests/probe_ac_layout.cpp)
target_link_libraries(probe_ac_layout PRIVATE rk_npu_matmul)

include(GNUInstallDirs)
install(TARGETS rk_npu_matmul
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
if(RK_NPU_ENABLE_TRACE)
  install(TARGETS rk_npu_trace LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
  install(FILES "${RK_NPU_PERFETTO_ROOT}/perfetto.h" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(FILES "${RK_NPU_PERFETTO_ROOT}/LICENSE"
          DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/rk_npu_matmul RENAME Perfetto-LICENSE)
endif()

add_executable(test_w4a8_low_cpu tests/test_w4a8_low_cpu.cpp)
target_link_libraries(test_w4a8_low_cpu PRIVATE rk_npu_matmul ${CMAKE_DL_LIBS})
if(BUILD_TESTING)
  add_test(NAME w4a8_low_cpu_host COMMAND test_w4a8_low_cpu --host)
endif()

add_executable(test_w4a8_tune_layout_cpu tests/test_w4a8_tune_layout_cpu.cpp)
target_link_libraries(test_w4a8_tune_layout_cpu PRIVATE rk_npu_matmul)
if(BUILD_TESTING)
  add_test(NAME w4a8_tune_layout_cpu COMMAND test_w4a8_tune_layout_cpu)
endif()

add_executable(test_w4a8_tune_layout tests/test_w4a8_tune_layout.cpp)
target_link_libraries(test_w4a8_tune_layout PRIVATE rk_npu_matmul)

# CPU-only validation, including public C headers. Some hardware-only FP16
# programs use __fp16 and therefore cannot be built by an x86 compiler.
add_custom_target(rknpu2_matmul_open_cpu_tests DEPENDS
  test_device test_cpu_kernels test_i8_tiles test_i4_cpu test_w4a4_linear_cpu test_w4a8_cpu
  test_w4a8_reduction test_w4a8_swiglu test_w4a8_ffn test_i4_bounds test_autotune_cpu test_panel_layout
  test_dcomp_codec test_w4a8_low_cpu test_w4a8_tune_layout_cpu
  test_quant_header_c test_f16_header_c test_i4_header_c test_w4a8_header_c test_mm_tune test_mm_gelu
  test_w4a4_linear_header_c test_moe_w8_header_c test_moe_cpu test_mm test_mm_header_c test_mm_tf32
  test_attention_f16 test_attention_f16_causal test_attention_f16_pipeline
  test_attention_f16_header_c test_mla_f16 test_mla_f16_header_c
  test_gdn test_gdn_static test_gdn_header_c)

if(TARGET test_attention_command_memory)
  add_dependencies(rknpu2_matmul_open_cpu_tests test_attention_command_memory)
endif()

add_executable(probe_i8 tests/probe_i8.cpp)
target_link_libraries(probe_i8 PRIVATE rk_npu_matmul)
