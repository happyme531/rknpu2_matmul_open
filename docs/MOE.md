# Routed W8A8 MoE API

Public C header: [`include/rk_npu_moe_w8.h`](../include/rk_npu_moe_w8.h).
The operator implements routed SwiGLU experts plus an optional shared expert.
The caller computes routing IDs and coefficients; NPU gather is the default
and only dispatch implementation in this API.

## Ownership and reuse

`rk_npu_moe_w8_weights_create` copies and packs an array of expert descriptors.
Each descriptor supplies gate/up INT8 `[H,2*I]`, down INT8 `[I,H]`, and positive
FP32 per-output-channel scales. Gate columns precede up columns. The source
arrays may be released after creation.

`rk_npu_moe_w8_workspace_create` allocates scratch for up to `max_rows` tokens.
A workspace accepts different immutable weight handles with matching geometry
on successive calls. Both must belong to the same context and IOMMU domain.
Weights do not depend on batch length or A layout. Context lifetime covers all
handles; callers may release the original domain handle after creation.

Supported envelope: H=64..1536 and I=32..512 in multiples of32, 1..128 routed
experts, top-k≤8, and zero or one shared expert of the same intermediate width.
`max_rows` is 1..256. Normal/native-A use conservative M tiles128/84.
Smaller shapes and fewer active experts use only the required NPU cores.

## Execution

```c
rk_npu_moe_w8_config config;
rk_npu_moe_w8_config_init(&config, 1536, 512, 128, 1, 8, 256);
/* descriptors has 129 entries; entry128 is the shared expert. */
rk_npu_moe_w8_weights *weights =
    rk_npu_moe_w8_weights_create(domain, &config.weights, descriptors);
rk_npu_moe_w8_workspace *workspace =
    rk_npu_moe_w8_workspace_create(domain, &config);
/* Check both handles before use. IDs and coefficients are [rows,8]. */
int status = rk_npu_moe_w8_run_f32(workspace, weights, rows, input,
                                  ids, coefficients, output, NULL);
```

`run_f32` quantizes each complete input row once using nearest-even rounding.
`run_quantized` accepts compact INT8 input and one FP32 scale per source row,
without changing its codes/scales. Both return compact FP32 `[rows,H]`.
Duplicate routed IDs are permitted, route coefficients are nonnegative finite
values, and no normalization is implicit. The shared expert has coefficient1.
The final sum follows route slot order, then the shared expert.

Workspaces reject concurrent use with BUSY. Invalid routes, scales, input NaNs,
input/output overlap, mismatched shapes and domains are rejected. The operator
does not reset or retry a failed NPU submission. Hot calls reuse all device
allocations and templates; CPU scheduling vectors may allocate.

## Middle-stage choice

CPU middle uses INT32 GEMM, fused FP32 dequantization/SwiGLU/maxabs,
nearest-even hidden quantization, INT32 down GEMM and FP32 weighted combine.
W8, mixed W4/W8 and all-W4 experts share the same CPU middle kernel. It holds
one hidden row, then quantizes directly into the Down input layout, avoiding
separate gate/up arrays, a second maxabs scan and an intermediate A8 copy.

AArch64 shares the degree-7 FP32 SwiGLU kernel with dense W4A8. Its exponent
uses branch-free saturation to [-80,80], and gate<-80 maps to signed zero.
NOTE: rounding, the tiny negative tail and nonfinite semantics can differ
from scalar expf; no old activation kernel is selected as a fallback.
The MoE scale rule and nearest-even rounding remain unchanged.
NOTE: internal activations must remain finite, with representable nonzero row
scales and reciprocals. The middle stage does not scan or validate intermediate
values; public input validation remains at the API boundary.

`config.middle=RK_NPU_MOE_MIDDLE_NPU_LUT` explicitly enables the approximate
NPU dequantization/SiLU path for I=512. It uses FP16 coefficients, FP32 main
tensors, a SiLU table on[-8,8] and a4096 output carrier. MUL/requantization and
final weighted combine remain on CPU. Unsupported half coefficients fail
instead of silently selecting CPU execution. LUT refresh is immediately before
the DPU consumer; callers must serialize competing NPU users during the call.

Library timings report **actual complete-call time including LUT refresh**,
with `lut_load_us` separately available. To reproduce the user's experimental
LUT-ready latency, subtract that field. No runtime-PM controls are changed.
`*_device_bytes` reports requested device payload bytes, excluding page
rounding, FP32 scale vectors, other host containers and thread stacks.

## Validation and integration

- `test_moe_cpu` checks exact row scales/codes and ordinary-A8, native-A8 and
  split-A4 layouts, W4 partial reconstruction, zero rows and output guards.
- `test_moe_w8` checks independent integer/float references, A/B/A weight
  rebinding, batch transitions, duplicates, zero input, nearest-even input,
  invalid arguments, domain mismatch, and fewer jobs than requested cores.
- `test_moe_quant` checks K2048, K1024 and K512 gate/up against a K512
  reference, including task counts and synchronized bytes. It imports
  certified W4 cache records into mixed slot banks,
  rotates routed slots and compares with independently packed mixed weights at
  M1/5/128 and 1/2/3 NPU cores. It checks that the shared W8 entry
  cannot be exported or overwritten as a routed slot. Batch results also match
  single-row controls at H2048, where gathering five rows exceeds one copy.
  Wider top-16/17/32/33 cases compare with independent top-1 calls followed by
  rank-ordered FMA. These include an empty middle rank window, a final row
  with an invalid input scale and a pre-quantized input reference.
- `test_moe_w8 --w4-wide` checks the H8128 boundary against an independent
  integer/float oracle, including splitting one shared input row across copies.
- `tools/ling_moe_probe/compare_api.cpp` compares both public input entries to
  the original real-weight experiment on two fixture slices, normal/native-A,
  and CPU/NPU middle. Historical bitwise results predate the shared FP32
  activation; current CPU comparisons must account for its documented rounding.
  The approximate LUT path has its own numerical behavior.
- The parent research workspace contains a MindNano adapter in
  `integrations/mindnano/`; it applies the API to the actual decoder factory
  and retains its original router. That adapter and its fixtures are not
  bundled with this standalone library.

The public `rk_npu_moe_w4_weights_create` and `rk_npu_moe_w4_workspace_create`
entries keep routed weights in packed INT4 and the shared expert in INT8.
They reuse the same run/free functions with compatible mixed handles and
require H/I multiples of64, H<=8128, normal input and CPU middle.

Routed W4 gate/up banks allocate at most 8 MiB per mapping. Each down bank
holds the same experts in half the space. These allocations are independent
of the record stride and the number of experts in the resident or paged bank.

Native expert record v3 stores the certified gate/up layout in the low three
bits of the last down correction. Import removes these bits. Tag 1 uses
K<=512. Tag 2 divides H into the fewest slices allowed by the native K
limit. Tag 3 uses twice that slice count. Slice widths round up to a multiple
of 32, with a shorter final slice as needed. At H2048 the three tags still
mean K512, K2048 and K1024. Existing v3 records retain their arithmetic.
Use `rk_npu_moe_quant_query` to validate H and I and obtain the packing
revision for newly prepared expert stores. The record ABI is versioned
separately. Older readers can reject the extended partition choices.

The mixed bank and `rk_npu_moe_quant_weights_create_full_k` check the
wide, split and conservative partitions against the INT16 bounds for
every output channel. Only distinct candidates wider than the conservative
tile are tried before it. Each job writes adjacent gate/up partials. One
sync covers the active region. Down reuses the result buffer after all
workers finish reading the gate/up output.

An all-W4 bank without a shared expert accepts the full logical top-k
and up to 256 rows. The workspace schedules up to 16 ranks per pass,
retaining the FP32 accumulator between passes. A zero route contributes
nothing, including in a completely empty pass. The scheduler bounds row
count by gather capacity and the K layout of the current bank. Short,
wide top-k reductions distribute output channels in groups of 64.
Every output channel uses exactly the original rank order. Input validation
and activation quantization cover the entire logical call before submission.
Each physical row tile shares its packed input across all rank windows.

The output arena fits the larger of a full down output and the conservative
gate partials for eight routes per row, with at least one full row even for
wide top-k. When the requested tile could exceed that space, the runner uses
the current bank's narrowest K tile to cap its rows. Slot replacement and
weight rebinding can therefore change the internal row count without resizing
the workspace. At H2048/I512 with 128 rows, top-16 and three cores, K1024
allows all 128 rows. A bank containing K512 uses at most 64.

Shared gate/up and Down split N across the active
cores and join the mixed command chains. Input quantization and CPU middle
use the MoE nearest-even rule for both expert types. Shared and routed widths
must match; routing IDs must be ready before the joint call begins.
The old `RK_NPU_MOE_W4_MIXED` experimental switch is removed; mixed handles
always use joint command chains.
`test_moe_w8 --w4` and `--w4-split` exercise one-wave and multi-wave mixed paths.
Group-wise W4, different shared-expert widths, router kernels,
and CPU/NPU request overlap are not implemented by this backend.

`rk_npu_moe_w4_slots_create(domain, config, shared)` creates mutable routed W4
slots plus one immutable shared W8 expert (`shared_expert=1`). It packs shared
weights once and imports routed weights through the quantized cache API.
Routed records use the same v3 format as all-W4 slot banks with matching
geometry. Only routed indices may be imported or exported. Every selected
routed slot must be initialized before execution, and imports must occur
between blocking runs.

The shared expert contributes once per input row with coefficient 1. A caller
that expands one token into separate routed assignments must not attach shared
weights to every such call: that repeats the shared computation and contribution.
Paged runtimes may keep their once-per-token shared FFN separate until they can
submit the routed assignments for each row together.
