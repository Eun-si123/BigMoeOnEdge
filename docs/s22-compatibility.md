# Stock Android / Snapdragon 8 Gen 1 compatibility plan

Goal: run large local MoE GGUFs on stock Android (12 GB RAM, Adreno 730, Hexagon v69, UFS 3.1) without root or a remote inference host. Preserve the upstream engine's lossless streaming, isolation, and portable planner. Optimize sustained decode, not just prefill. No claimed support until tested on the actual device.

See [external research and implementation references](research-references.md) for source-specific reuse candidates and validation requirements.

## Evidence and baseline

- User observation: Vulkan probe SIGSEGV (11), HTP probe SIGABRT (6), OpenCL prompt rate approximately 1.0x CPU, CPU selected. These are symptoms, not symbolized root causes.
- Large 35B Q5_K_M model reportedly generated at 2.8 tokens/s after a failed load; launcher reload suggests memory pressure, but no LMKD record or exact model/backend diagnostic has been captured.
- [Box #109](https://github.com/jegly/Box/issues/109) attributes a matching Adreno 730 crash to an unresolved Vulkan buffer-device-address entry point, established by disassembly. [Box #121](https://github.com/jegly/Box/issues/121) records remaining failures after a fix. Treat this as a hypothesis for this device.
- [llama.cpp #28593](https://github.com/ggml-org/llama.cpp/pull/28593) describes device dispatch and extension fixes on a different GPU, not proof on Adreno. It was not merged; do not globally replace the dispatcher or claim support for pre-1.2 devices.
- [PocketPal #1049](https://github.com/a-ghorbani/pocketpal-ai/pull/1049) handles OpenCL integer-dot capability. [#1110](https://github.com/a-ghorbani/pocketpal-ai/issues/1110) identifies an unrelated unsupported opt-in large-buffer compiler flag. The current BigMoeOnEdge frontend does not set that opt-in.
- [ExecuTorch Qualcomm backend](https://docs.pytorch.org/executorch/stable/backends-qualcomm.html) and [snapdragon-npu-llm](https://github.com/avisre/snapdragon-npu-llm) are research references for v69, not drop-in GGUF or MoE compatibility.

## Ordered work and acceptance gates

| Priority | Work | Acceptance |
| --- | --- | --- |
| P0 | Capture device/driver/API, model fingerprint, probe and load stages, sanitized child crash logs and memory figures; make diagnostics exportable | On stock device, distinguish native SIGSEGV, SIGABRT, driver error and LMKD; no prompt or secret in export by default |
| P0 | Vulkan: resolve optional commands per logical device, disable unavailable paths; investigate required timeline commands and core/KHR dispatch separately | No null calls in mocked capability cases; Android arm64 build, isolated probe, small GGUF prefill and decode correctness; then Adreno 730 35B streaming test. CPU fallback remains available |
| P0 | Memory: audit planner budget, load peak, common weights, context, cache brake and child restart | Repeated cold and warm loads of 35B Q5_K_M, context sweep, background pressure; no uncontrolled OOM or silent downgrade; report cache and memory high-water |
| P1 | OpenCL: check integer-dot fallback and large-buffer opt-in; measure actual kernels | Unsupported features do not abort; compare prompt and decode separately with CPU at identical model/context |
| P1 | Hexagon v69: check SDK/firmware availability, ABI and supported ops; isolated probe, then a small model with a supported backend | Real v69 device test, numerical equivalence within backend tolerance, graceful refusal of unsupported operations; only then consider GGUF/MoE integration |
| P1 | Heterogeneous CPU/GPU/NPU planning | Compare each backend and combinations, include transfer/synchronization overhead; only choose faster verified paths |
| P2 | UFS 3.1 reads, cache/prefetch policy, sustained thermal behavior | Same model and output, fixed context, repeated cold/warm measurements; report median and sustained generation, read volume, memory and temperature |
| P2 | Optional app-local Turnip | No root/system driver replacement; verify loader, license, compatibility and fallback; only if system Vulkan cannot be made reliable |
| P3 | Debug APK, regression gates, portable release | Build arm64 CPU/Vulkan/OpenCL; run existing host gates, real-device tests and independent regression checks before release |

### Device diagnostics (stock S22 Ultra, Vulkan report, 2026-11-27)

What the phone's own report said, reported by the owner (values from the Vulkan API only; no
serial, account or path):

| Item | Value |
| --- | --- |
| Loader (instance) version | 1.4.0 |
| Physical device | Adreno 730, **API 1.1.128** |
| Conformance version | 1.2.7.2 |
| `VK_KHR_buffer_device_address` / `VK_KHR_timeline_semaphore` | offered |
| `bufferDeviceAddress` / `timelineSemaphore` (through the extensions' structs) | yes / yes |
| Logical device with both KHR extensions enabled | created |
| `vkGetDeviceProcAddr`, core names (`vkGetBufferDeviceAddress`, `vkWaitSemaphores`, `vkSignalSemaphore`, `vkGetSemaphoreCounterValue`) | NULL |
| `vkGetDeviceProcAddr`, the `...KHR` names | valid |
| Core `vkGetBufferDeviceAddress` through the instance | **SIGSEGV** (reproduced) |

So on this phone the cause is settled: a 1.4 loader in front of a device that reports 1.1 and offers
the 1.2 features only as extensions. ggml requires 1.2 from the instance alone, reads features
through `VkPhysicalDeviceVulkan12Features` (not defined for a 1.1 device: left unfilled), never
enables the KHR extensions, and calls the core names. Box #109's "1.3" on another Adreno 730 is
probably that phone's loader version; it is not this phone's device version.

### Second report from the phone (report with KHR-only calls and SPIR-V pipelines, 2026-11-27)

Same device: Adreno 730, API 1.1.128, loader 1.4.0, driver id 8 (Qualcomm proprietary), 90 device
extensions offered.

| Item | Value |
| --- | --- |
| Features (through the extensions' structs) | bufferDeviceAddress, timelineSemaphore, storageBuffer16BitAccess, storageBuffer8BitAccess, shaderInt8, shaderFloat16: yes. **shaderInt64: no** |
| Offered | `KHR_spirv_1_4`, `KHR_shader_float_controls`, `KHR_vulkan_memory_model`, `EXT_scalar_block_layout`, `KHR_shader_subgroup_extended_types`, `KHR_uniform_buffer_standard_layout`, `EXT_host_query_reset`, `EXT_subgroup_size_control`, `KHR_driver_properties` |
| Not offered | `EXT_external_memory_host`, `EXT_memory_budget`, `KHR_shader_integer_dot_product`, `KHR_cooperative_matrix`, `EXT_pipeline_robustness`, `KHR_maintenance4` |
| Logical device with the KHR extensions enabled | created |
| `vkGetBufferDeviceAddressKHR` / timeline commands through the device | resolved, called: non-zero address; signal, read and wait succeed |
| Compute pipelines from SPIR-V **1.3 and 1.5** modules (plain, and with 8/16-bit storage, Int8, Float16, subgroup arithmetic) | **all four created** |

What follows for the backend:
- The SPIR-V 1.5 shaders ggml ships are taken by this driver below 1.2, at least for the capabilities
  most of them declare. A SPIR-V 1.3 shader set is not needed, and is not built.
- With no `shaderInt64`, the four `_bda` shader variants are not used. The backend gates them on
  int64 and BDA together, which is the path tested with `S22_NO_INT64`.
- No host-pointer import (`EXT_external_memory_host`): uploads go through staging. No memory budget
  extension: ggml estimates the budget itself.
- No integer dot or cooperative matrix: the scalar shader paths, which are the only ones the Android
  build carries anyway.

Still open: the backend itself loading a model on this device, every real shader's pipeline (not
only the report's four), and what the planner measures for it.

### Plans on the phone with the 1.1 + KHR path (2026-11-27)

The Vulkan device now registers and its probe runs; no SIGSEGV. Two models, as reported by the owner:

| | Dense model (about 5 GB) | Qwen3.6-35B-A3B Q4_K_M (MoE) |
| --- | --- | --- |
| Vulkan0 | prompt-width probe 2.5x the cores; refused: "has not been shown to compute the host's results on this model" | **SIGABRT (signal 6) in the memory-rate step** (`bandwidth`); unusable |
| OpenCL | refused on memory headroom | prompt 1.2x the cores, results agree: **armed for the prefill** |
| Decode | cores (the model is dense: nothing streams) | cores; expert cache 3.9 GiB of a 7.2 GiB budget; direct I/O on, 4 read lanes; predicted 5.7 tok/s |

**What the two runs measure differently** (`bandwidth_probe.cpp`, `layer_probe.cpp`):

| | Dense | MoE |
| --- | --- | --- |
| One-token probe | **F32** 16384x4096, **256 MiB** in one tensor (a model with no expert type measures in F32) | the experts' type (Q4_K), 16384x4096, about 36 MiB |
| Prompt-width probe | synthetic F32 4096x4096 at 512 tokens (64 MiB) | **the model's own layer** (`MUL_MAT_ID` on its Q4_K/Q6_K experts, about 64 MiB held, plus its dense matrices) at decode and prompt width |
| Identity (same result as the cores) | the one-token probe only: the real-layer probe declines a model without experts | the real layer at decode width, and at prompt width |

So the shaders differ (an F32 matvec against quantized `MUL_MAT_VEC`/`MUL_MAT_ID` paths), and so do the
sizes (one 256 MiB binding against several bindings of a few to tens of MiB).

- **Dense, "not shown":** reproduced on the host (lavapipe behind the shim with
  `S22_MAX_SBR=134217728`). A device whose `maxStorageBufferRange` is below the 256 MiB F32 probe
  declines it (`supports_op` false), so its identity stays Unknown, its rate 0, and the plan refuses
  it on "not shown". Nothing measured it wrong; nothing measured it at all. The phone's actual range
  is not known yet: the report now prints it.
  Changed: such a device is now asked for identity on the wide instrument's smaller matrix (4096
  rows) at one token, against the cores on the same bytes. Its rate stays unmeasured, because a
  matrix that size can sit in a cache. The bound is unchanged; this is a comparison that now
  happens, not a check skipped.
- **MoE, SIGABRT:** not reproduced on the host. The same Q4_K_M expert mix (`llama-quantize` of a
  1024-wide, 64-expert synthetic model) runs both probes there. That holds under the S22 shim with
  coopmat hidden, with the storage range at 8 MiB, and with the allocation limit at 16 MiB. The real
  layer agrees with the exact result (1.7e-13 at one token, 1.9e-5 at prompt width). With the range
  at 8 MiB the expert ops are declined, not aborted. The real layer holds about 64 MiB of experts,
  so a size limit is not the likely cause. A `GGML_ABORT` or an uncaught `vk::` exception (a
  pipeline the Adreno compiler refuses, or a lost device) in one of the quantized shaders is. Both
  print a line before the abort, which the probe kept and dropped.
  Changed: the probe's reason now carries that line, cut to the source file's name and the message
  (`probe_last_words`), e.g. `it said: "ggml-vulkan.cpp:8655: Requested preallocation size is too large"`.
  The next run on the phone names the failing step.

### The abort named, and the fix tried (fork commit `d486a5759`)

The next run on the phone (same Qwen3.6-35B-A3B Q4_K_M) carried the backend's last words in Vulkan0's
reason:

> its probe ended the process that ran it (signal 6, SIGABRT), while the device's memory rate was
> measured; it said: "libc++abi: terminating due to uncaught exception of type vk::UnknownError:
> vk::Device::createComputePipeline: ErrorUnknown"

and its Vulkan report gave the limits: `maxStorageBufferRange=134217728` (128 MiB),
`maxMemoryAllocationSize=1073741824`, `maxComputeSharedMemorySize=32768`, workgroup at most 1024
invocations (`1024x1024x64`), subgroup size 64, no clustered subgroup operations, heaps of 11204 and
256 MiB.

- **Dense "not shown": confirmed.** 128 MiB is below the dense probe's 256 MiB F32 matrix. The
  previous commit's identity check on the smaller matrix is the fix for it.
- **MoE abort: the driver's shader compiler refuses a pipeline.** The memory-rate step first builds
  the q4_K mat-vec (the model's experts are Q4_K). llama.cpp #28635 reports exactly this on an Adreno
  830 for `mul_mat_vec_q4_k_*` and `mul_mat_vec_id_q4_k`, with no fix upstream. A commenter narrowed
  it: the pipeline fails when its workgroup (specialization constant 0) is 32 or more, passes at 31
  and below, and every other quant passes (q4_0, q5_K, q6_K, q8_0, ...). On the Adreno, ggml already
  turns subgroup arithmetic off, so the q4_K mat-vec is built with the shared-memory reduction at
  workgroup 64 or 256, both in the failing range.
- **Fix tried:** on `VK_DRIVER_ID_QUALCOMM_PROPRIETARY`, with that reduction, the three q4_K mat-vec
  pipelines (f32, f16, `MUL_MAT_ID`) are created at workgroup 16. The shader splits its workgroup
  into groups of 16, so 16 is its smallest valid size. Nothing else changes: other drivers, other
  quants, the reduction. On lavapipe behind the shim with `S22_QCOM=1` (Qualcomm's driver id, so
  this path is taken), `test-backend-ops` MUL_MAT q4_K 117/117 and MUL_MAT_ID q4_K 114/114.
  **Whether the Adreno compiler accepts it, and how fast a 16-wide q4_K mat-vec runs there, is the
  phone's to show.** If another pipeline is refused, the reason will now name it: the probe's last
  words lead with ggml-vulkan's "compute pipeline creation failed for <name>" line.

### Still refused, and every pipeline asked at once (fork commit `d5dde4318`)

With `d486a5759` the phone's probe still ended the same way (`createComputePipeline: ErrorUnknown`).
Its reason did not carry ggml's "creation failed for <name>" line, so which pipeline it was is not
known: the q4_K mat-vec still refused at workgroup 16, or another one. On the same run the plan put
the prefill on OpenCL (1.3x the cores, same results) and the decode on the cores, streaming the experts
with a 4346 MiB cache.

Two changes, so one more run answers it:
- The pipeline's name now travels in the exception's own text, the line that does reach the reason:
  `... ErrorUnknown (pipeline <name>)`.
- `ggml_backend_vk_check_pipelines` (fork) and `check_backend_pipelines` (`core/src/plan/pipeline_probe.cpp`)
  create every pipeline of a family one at a time and report each one. "Copy Vulkan report" now ends
  with that check, run in a process of its own after the report: 1333 pipelines in f32, f16, q4_0,
  q8_0, q4_K, q5_K and q6_K (mat-vec, mat-vec by expert, matmul, and the graph's other kernels). It
  lists every one the driver refuses, or the one it was creating when the driver ended the process.
  About two minutes on a software rasterizer; up to five allowed.

Host test: the S22 shim gains `S22_REFUSE_WG_GE=N`, which refuses any pipeline whose workgroup
constant is N or more. That is #28635's condition, applied to every shader rather than the q4_K one
alone. With it at 32 and the Qualcomm driver id reported, the q4_K mat-vec pipelines all pass
(workgroup 16), the q6_K ones are listed as refused, and the endpoint returns the report with the
refused names.

### What the phone's compiler refuses, and the way around it (fork commit `437dde482`)

The pipeline check ran on the phone (after `69e303d`; before it the check's child had collided with the
server's port). Of 1297 pipelines created, 565 were refused, all with `createComputePipeline:
ErrorUnknown`. By family:

| Family | Refused | Created |
| --- | --- | --- |
| mat-vec (`mul_mat_vec_*`, plain and by expert, f32 and f16 input, every workgroup and column variant) | q8_0, q2_K, q3_K, q4_K, q5_K, q6_K, IQ types, tq2_0, mxfp4, nvfp4 | q4_0, f16, f32 |
| matmul (`matmul_*`, `matmul_id_*`) | none | every type checked, q4_K to q8_0 included |
| `get_rows_*` | IQ types, tq1_0, mxfp4, nvfp4 | the others, q4_K and q6_K included |
| `cpy_*` | q8_0 to f32, iq4_nl both ways | the others |
| norm, rope, softmax, flash attention, top-k MoE, argsort, elementwise | none | all |

So the q4_K mat-vec was refused at workgroup 16 too: #28635's threshold (Adreno 830) does not describe
this compiler, and `d486a5759` changed nothing on it (reverted). Why it refuses is not known. The
pattern is every mat-vec of a quantized type but q4_0's, so it is not one shader's code.

**The way around it:** ggml chose the mat-vec by type alone. On Qualcomm's proprietary driver the fork
now creates one pipeline of each family and type when the device is created. A refusal marks that
family for that type, and every place that would need it goes another way:
- the mat-vec choice for `MUL_MAT`, its `MUL_MAT+ADD` fusion, and the `MUL_MAT_ID` path (with its
  `ADD_ID` fusion) take the matmul of that type, which the compiler creates;
- `supports_op` declines a refused `get_rows` or copy, so the scheduler gives those to the CPU.

Other drivers try nothing and change nothing. A refusal that the device-creation check did not foresee
still ends the process, with the pipeline's name.

**Host tests** (lavapipe, S22 shim, Qualcomm driver id, no int64, no int dot, no coopmat, no host import,
128 MiB storage range, and the phone's refusal list injected with the fork's test hook
`GGML_VK_REFUSE_PIPELINES`):
- a Q4_K/Q6_K MoE (`llama-simple`, all layers on the device) runs;
- `test-backend-ops`: MUL_MAT 773/773, MUL_MAT_ID 359/359, GET_ROWS 140/140, CPY 253/253, every refused
  op reported as not supported (the CPU's);
- BigMoe's isolated probe (`--probe-device Vulkan0`) completes every step, where on the phone it had
  aborted. The real layer agrees with the exact result: experts 2.0e-5 and dense 2.4e-5 at one token
  against a bound of 1e-3, and 1.9e-5 / 2.4e-5 at prompt width against 1e-2. Its decode-width rates
  are low there, the matmul doing a mat-vec's work on a software rasterizer.

**What the phone has to show:** that the device check passes on it; Vulkan0's status and reason on the
Plan screen; and the rates. A matmul one token wide does a mat-vec's job at a cost, so the planner may
measure the GPU slower than the cores at decode and keep it to the prompt, or to nothing. The
accuracy checks are unchanged.

### The matmul fallback was refused too (fork commits `525db2870`, `2246879d7`)

The next run (APK with `437dde482`) got past the mat-vecs and stopped on the matmul they fell back to:
`compute pipeline creation failed for matmul_quant_f32_f16acc_0`. The quantized matmuls on this path
share one shader family (`matmul_quant_*`), which the check's prefix list (`matmul_q4_k`, ...) did not
name, so "every matmul compiles" in the section below was wrong: those were not the matmuls a run uses.

- **Stable path:** where refusals are looked for, `supports_op` works out which path a `MUL_MAT` /
  `MUL_MAT_ID` would take, using the dispatch's own conditions. For a matmul it creates every
  registered tile and alignment of that type once (`ggml_vk_matmul_usable`, cached), and a refusal
  leaves the op to the CPU. With the phone's refusals plus `matmul_quant`/`matmul_id_quant` injected:
  a Q4_K/Q6_K MoE runs, and `test-backend-ops` MUL_MAT 436/436 and MUL_MAT_ID 126/126 pass with no
  abort. What remains on the GPU then is what the driver creates (norms, rope, attention, q4_0
  mat-vecs, ...); the planner measures whether that is worth it.
- **No more prefix list:** the report's pipeline check now creates every pipeline the backend
  registers (empty prefix = all; 2075 pipelines in 211 s on a software rasterizer), with up to 600 s. If it runs out, the refusals found so far are kept.

**Next, beyond the fallback** (not done yet; each reads the full check's output):
1. Refused against created, by instruction: the SPIR-V of each pair through `scripts/spirv-audit.py`
   (capabilities, extensions), and a diff of the opcodes they use (int8/16 unpack, shared-memory
   tables, spec-constant-sized arrays...).
2. The same shader at SPIR-V 1.3, 1.4 and 1.5, and with its specialization constants folded in
   (`spirv-opt --set-spec-const-default-value` + `--freeze-spec-const`) against the shipped form:
   the report can create these variants on the phone the way it creates its four test modules.
3. Mesa Turnip without root (libadrenotools loads it app-locally): Adreno 730 support at a pinned Mesa
   version, licence, and whether its compiler takes these shaders.
4. OpenCL, which the plan already arms for the prompt (1.6x the cores, same results): its kernel
   choices for Q4_K/Q6_K and its decode rate.

### Every pipeline checked: what the compiler refuses is 8-bit vectors (APK v8, 2026-11-27)

With the fallback in place the phone measured Vulkan0 for the first time, with the host's results:
**1.1x the cores on a prompt**. That was not used, because OpenCL measured 1.7x and the plan arms the
fastest. The report's full check created **1966 pipelines, 957 refused**, every one with
`createComputePipeline: ErrorUnknown`:

| Family | Refused | Created |
| --- | --- | --- |
| quantized matmul (`matmul_quant_*`, `matmul_id_subgroup_quant_*`, `matmul_iq*`, FP4) | all | f32/f16/bf16 matmuls |
| mat-vec (`mul_mat_vec_*`, `mul_mat_vec_id_*`) | q8_0, q2_K..q6_K, tq2_0, IQ*, FP4 | f32, f16, q4_0, q4_1, q5_0, q5_1 |
| dequant to f16 | tq1_0, IQ*, FP4 | q4_0..q8_0, **q2_K..q6_K** |
| get_rows | tq1_0, IQ2*, iq3_xxs, IQ4*, FP4 | the rest, iq3_s included |
| copies / misc | `cpy_q8_0_f32`, iq4_nl copies and `set_rows`, `quantize_q8_1_x4`, `lightning_indexer_*` | `cpy_f32_q8_0`, the rest |

**The common factor, by instruction** (`scripts/spirv-8bit-audit.py`): over the 152 modules whose
outcome the phone reported (mat-vecs, dequants, get_rows, copies, quantize, matmuls), every refused
module holds an 8-bit value as more than a scalar, and no created one does:

- an **8-bit vector**: `unpack8(u32)` into `u8vec4`/`i8vec4` (every refused K-quant and q8_0
  mat-vec, the IQ2/IQ3 grids, every quantized matmul, which carries all types' decoders in one shader);
- an **8-bit array**: `int8_t` lookup tables (`kvalues_iq4nl`, FP4 tables, iq4_nl copies);
- an **8-bit phi**: a `uint8_t` merged across branches (tq1_0).

Scalar 8-bit loads from a buffer and their conversions compile (q8_0 dequant and get_rows, K-quant
dequants), although the driver also reports `shaderInt8`. The capability alone does not separate the
sets (the K-quant dequants declare `Int8` and compile); nor do the SPIR-V version (all 1.5, and the
report's 1.3 and 1.5 test modules were both created) or specialization constants (q4_0's mat-vec
uses the same ones as q4_K's). This is a finding about structure, not yet a confirmed cause: it is
confirmed only when a rewritten module is created on the phone.

**What changes (fork commit below):**
1. **The K-quant mat-vecs without 8-bit vectors.** `mul_mat_vec_q{2..6}_k` read four packed values
   with `vec4(unpack8(word))`; they now take `unpack8_vec4(word)`, the same four bytes extracted with
   32-bit shifts. The values are identical on every device; the audit shows no 8-bit vector left in
   any of their variants. These are the decode kernels of Q4_K_M / Q6_K models, by expert too.
2. **A refused quantized matmul dequantizes instead of leaving the GPU.** The dequant shaders of the
   K-quants and q4_0..q8_0 were created, and so were the f16 matmuls. A `MUL_MAT` whose quantized
   matmul is refused now runs as dequant-to-f16 followed by the f16 matmul, which ggml-vulkan already
   does for types without a matmul shader. `supports_op` accepts it only where the dequant shader and
   the f16 matmul were both created and the f16 copy of the weight fits one storage buffer (128 MiB on
   this phone). That excludes the experts of a large MoE (one tensor holds every expert), which stay
   on the CPU for the prompt. The f16 copy is made only from a fully contiguous weight (the
   dequant shader reads one run of blocks), so an expert tensor viewed with gaps stays on the CPU.
3. **The K-quant dequant shaders without the 256-way unroll.** That path was rarely taken upstream
   (every K-quant has its own matmul there) and it was wrong: from about the 64th superblock on,
   q2_K/q4_K/q5_K/q6_K came out as zeros on lavapipe. A harness that multiplies by an identity matrix
   reads the dequantized weight back; without `[[unroll]]` on the block loop (which has an early
   return) every type matches the CPU exactly. Dropped on all six K-quant dequants, the loop body
   unchanged, since the Adreno compiler could take the same turn.

Host evidence (lavapipe behind `tests/vulkan_s22_shim.c`, no cooperative matrix, no integer dot, as
on the phone), types q2_K..q6_K, q8_0, q4_0, f16:

| Run | MUL_MAT | MUL_MAT_ID |
| --- | --- | --- |
| rewritten shaders, nothing refused | 967/967 | 505/505 |
| quantized matmuls refused (dequant path) | 967/967 | 504/504 (experts viewed with gaps now go to the CPU: 504/505 before) |

CPY 259/259 and GET_ROWS 236/236 with the rewritten q8_0 functions. Without the shim, some f16/f32
cases fail on lavapipe's cooperative-matrix path, before these changes as after: not a path the phone
has. **Not yet run on the phone**: whether its compiler now creates the rewritten mat-vecs is what
the next "Copy Vulkan report" shows.

### APK v9 on the phone: the 8-bit rewrite is created, q4_K/q5_K still not (2026-11-29)

The full check: **1941 pipelines, 764 refused** (957 of 1966 before). Against v8:

| Pipeline | v8 | v9 |
| --- | --- | --- |
| `mul_mat_vec_q8_0_*`, `_q2_k_*`, `_q3_k_*`, `_q6_k_*` (and by expert) | refused | **created** |
| `cpy_q8_0_f32` | refused | **created** |
| `mul_mat_vec_q4_k_*`, `_q5_k_*` (and by expert) | refused | refused |
| `matmul_quant_*`, `matmul_id_subgroup_quant_*` (not rewritten) | refused | refused |
| IQ*, FP4, tq1_0/tq2_0 families (not rewritten) | refused | refused |

So removing the 8-bit vectors is what the compiler needed for q8_0, q2_K, q3_K and q6_K: the
finding is confirmed for those modules, on the phone. q4_K and q5_K hold no 8-bit value any more
(`scripts/spirv-8bit-audit.py`) and are still refused, so a second construct is involved. Of the
K-quant mat-vecs, only q4_K and q5_K put `[[unroll]]` on the block loop whose length is known only at
run time (`for (i = ix; i < num_blocks_per_row; i += it_size)`, around a whole superblock's work);
q2_K, q3_K and q6_K split it into full iterations and one partial call. Every IQ mat-vec (refused)
has that unrolled loop too. The same attribute made the K-quant dequant loops write zeros on
lavapipe (above). The next APK (v10) drops it from q4_K and q5_K; whether that is the cause is
again for the phone's check to say.

v10 also rewrites the **quantized matmul** the same way (fork commit `49852130f`). `matmul_quant`
is one module for q1_0..tq2_0, picked by a specialization constant, so a single 8-bit vector in any
type's decoder refuses it for all types, the dead branches included: unpack8 becomes
`unpack8_vec4` (moved to `types.glsl`, shared with the mat-vecs), q8_0's `i8vec2` becomes
`bitfieldExtract`, the `uint8_t`/`int8_t` scale temporaries (at most 63) become `uint`/`int`, and
tq1_0 widens each byte before its select. The audit finds nothing left in `matmul_quant_*` or
`matmul_id_subgroup_quant_*`; the IQ and FP4 families are untouched. Host, under the S22 shim with
nothing refused: MUL_MAT **1175/1175** and MUL_MAT_ID **586/586** over q4_0..q6_K and f16
(q4_K/q5_K alone, after the unroll change: 202/202 and 119/119). If the phone creates it, the
prompt's matmuls, the MoE's experts included, run on the GPU without the dequant detour.

Measured in the same run (Qwen3.6-35B-A3B Q4_K_M): Vulkan0 **0.4x** the cores on a prompt (1.1x in
v8), with the host's results; OpenCL 1.6x, still the one armed for the prompt; tokens on the CPU at
2.9 tok/s measured against 5.8 expected, 86% expert-cache hits. The lower Vulkan rate is expected
from the dequant path: each prompt matmul first writes the whole weight out as f16. That path keeps
the op on the GPU; whether it is worth it is the planner's measurement, and here it is not.

### APK v10 on the phone: the quantized matmul is created; Vulkan is still slower than the cores (2026-11-30)

The full check: **1941 pipelines, 540 refused** (764 in v9, 957 in v8).

| Pipeline | v9 | v10 |
| --- | --- | --- |
| `matmul_quant_*`, `matmul_id_subgroup_quant_*` (every q4_0..q6_K matmul, by expert too) | refused | **created** |
| `mul_mat_vec_q4_k_*`, `_q5_k_*` (and by expert) | refused | refused |
| IQ*, FP4, tq1_0/tq2_0, `quantize_q8_1_x4`, `lightning_indexer_*` (not rewritten) | refused | refused |

- **The 8-bit finding holds for the matmul**: rewriting its decoders without 8-bit vectors, arrays
  or phis is what made the phone's compiler create it. With v9 that makes every family the finding
  predicted, and none it did not.
- **The `[[unroll]]` hypothesis for q4_K/q5_K is refuted**: dropped, and both are still refused.
  Something else in those two modules, which the type/opcode audit does not separate, is what the
  compiler stops on. Until it is found, a q4_K/q5_K op that would take the mat-vec runs as the
  (now created) matmul, as before.
- **Speed**: Vulkan0 measured **0.3x** the cores on a prompt (Qwen3.6-35B-A3B Q4_K_M), with the
  host's results: the quantized matmul runs, and on this driver it is slower than the CPU. OpenCL
  measured 1.6x again. So far Qualcomm's own OpenCL kernels are the faster GPU path on this phone; ggml's
  generic Vulkan matmul has no tuning for Adreno (no cooperative matrix or integer dot here, tile
  sizes chosen for desktop GPUs). That is a measurement, not yet a limit: tile sizes and the
  workgroup shape for Adreno are untried.
- **No device was armed for the prompt** in this run (CPU for prompt and tokens; OpenCL "not used"),
  where v9 armed OpenCL. The plan's device lines point at the prefill decision; its line in the
  Decisions section says which of its branches fired (an earlier load that did not keep OpenCL,
  memory, or a conflict). Not yet read.

### APK v11: why OpenCL was not armed, which part of q4_K is refused, and Vulkan's tile sizes

**OpenCL not armed (v10).** The plan's line: `GPUOpenCL was not armed: earlier loads of this model here
armed it and never kept it`. Two loads in a row that arm a prefill device and do not keep it keep it
out (`MeasuredKnobs::prefill_unconfirmed_max`); a new engine is meant to try it again. Two faults:
- The record kept the verdict, not the reason, and a phone has no log to read. It now keeps the
  latest load's reason (`prefill_why=`: the load never returned, the device was missing, it did not
  open, its confirmation had no room, failed, or did not match the host's), and the plan's line
  quotes it.
- "A new engine" was the version string alone, which every test APK shared (0.50.2), so a refusal
  left by an earlier build held under every later one. The record's engine is now the version and
  the llama.cpp commit (`bmoe::engine_id()`, `0.50.2+<commit>`; the submodule's HEAD is a configure
  dependency). The next load arms OpenCL again; if it is not kept, the line says why.

**q4_K/q5_K mat-vec.** The report creates ten modules from ggml's own source with the NDK glslc
(`scripts/gen-vulkan-bisect.py`; the controls equal the APK's modules byte for byte), as ggml creates
its mat-vecs (5 buffers, 13-word push constants, specialization 64/2/1): q4_K as shipped in its three
reduction forms, q5_K and q6_K, and q4_K with one part replaced by values that do not come from the
weights: the scale decode, the scale loads, the quant loads, `dm`, the activation loads. If the
controls are refused as in the pipeline check and one variant is created, that part is the one the
compiler stops on. Ruled out before this: 8-bit constructs, the `[[unroll]]` (v10), the required
subgroup size (q2_K/q3_K/q6_K are created with the same) and the vec4 activation view (q6_K uses it).

**Vulkan's tile sizes.** Qualcomm's default in ggml is the medium and small tiles, the large one off.
The fork exports `ggml_backend_vk_force_matmul_tiles` (diagnostic), and the report times a q4_K
4096x2048 times 512-token matmul in a process per configuration: the cores, OpenCL, and Vulkan at the
default and at each tile alone, each beside its small product's NMSE against the cores. This is the
figure a tuning decision needs, from the device; nothing is changed by it yet.

### APK v11 on the phone: OpenCL back, the bisection, and the tile timings (2026-11-30)

- **OpenCL armed again** for the prompt (measured 1.3x the cores this run; 1.6x and 1.7x before),
  once the record was keyed by the new engine id. Vulkan0 measured 0.2x.
- **Bisection** (`bisect.` lines): the three q4_K controls and q5_K refused (VkResult -13,
  `VK_ERROR_UNKNOWN`), q6_K created, exactly as in the pipeline check, so the test reproduces the
  refusal. Of the variants only **`q4k-no-b`** was created: with the activation loads replaced by a
  constant, the module compiles; without the scale decode, the scale loads, the quant loads or
  `dm`, it is still refused. The loads themselves are not the cause (q6_K and q2_K load the same
  buffer, through vec4 and vec2 views). Taking B away also lets the compiler fold the whole
  B-dependent arithmetic (four 4-term `fma` chains and the 16-term `smin` chain, per column), so
  what the compiler stops on is most likely that arithmetic: its depth or its register pressure.
  Not narrowed further, for the reason below.
- **Tile timings** (q4_K 4096x2048 times 512 tokens, median of 5, each checked against the cores):

| Configuration | GFLOP/s | ms | NMSE vs cores |
| --- | --- | --- | --- |
| Vulkan0, vendor default (= medium) | 46.0 | 186.8 | 2.6e-5 |
| Vulkan0, small | 38.6 | 222.6 | 2.6e-5 |
| Vulkan0, medium | 46.0 | 186.8 | 2.6e-5 |
| Vulkan0, large | 5.0 | 1702.5 | 2.6e-5 |
| GPUOpenCL | **577.4** | 14.9 | 1.5e-5 |
| CPU (4 threads) | 141.5 | 60.7 | 0 |

  Qualcomm's default is already the best tile; no tile closes the gap. On the kernel alone OpenCL
  is 12.5x Vulkan and 4.1x the cores. ggml's generic Vulkan matmul (no cooperative matrix or integer
  dot on this driver) is not a path to a fast prompt here; Qualcomm's own Adreno kernels in the OpenCL
  backend are. Vulkan work on this phone stops at correctness: it creates what it runs, falls back
  where it does not, and the planner leaves it unarmed.
- **Where the next speed is**: OpenCL's kernel is 4.1x the cores, its whole-prompt figure 1.3-1.7x.
  The rest of a prompt (what runs on the cores beside it, the weights copied to the device for the
  pass, the streamed experts) is where the difference goes, and that is the next thing to measure.

### APK v12 on the phone: where a prompt and a token go (2026-12-02)

Three answers' figures (Qwen3.6-35B-A3B Q4_K_M, "Copy figures"):

| Prompt tokens | Prefill s | tok/s | CPU s / wall s | Device tokens | Read MiB |
| --- | --- | --- | --- | --- | --- |
| 1910 | 210.6 | 9.1 | 418.7 / 210.6 | 0 | 14 365 |
| 375 | 59.6 | 6.3 | 122.0 / 59.6 | 0 | 13 335 |
| 948 | 162.2 | 5.8 | 330.2 / 162.2 | 0 | 19 165 |

| Answer tokens | context | tok/s | compute s/tok | stall s/tok | mgmt s/tok | majflt/tok | hit % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 260 | 2 170 | 2.63 | 0.278 | 0.079 | 0.023 | 2.4 | 74.4 |
| 835 | 3 116 | 2.08 | 0.336 | 0.105 | 0.040 | 4.6 | 76.3 |
| 833 | 4 058 | 1.79 | 0.372 | 0.121 | 0.066 | 3.0 | 72.1 |

- **The prompt never reached OpenCL**: `prefill_dev_tokens` and `prefill_dev_nodes` are 0 in all three,
  though the plan screen showed OpenCL for prompts. Every prompt ran on the CPU, and on **two
  threads**: process CPU is twice the wall each time. The thread count was the decode's, from a sweep
  of a one-token (memory-bound) matmul that found 4 no better than 2. A prompt is compute: the sweep
  now runs at a prompt's width too and its winner reads prompts (`--threads-batch`). Why the prompts
  did not run on OpenCL is open: the plan's `prefill-device` line now says why a device was not kept.
- **Decode**: 380-560 ms a token against the plan's 169. Most of it is the compute residual
  (0.28-0.37 s, 73%) on two threads, growing with the context (attention); then flash (stall
  0.08-0.12 s) at a 72-76% hit rate where the plan credited 87% from 34 recorded tokens. The thread
  trial had only tried 1 against 2: a count the one-token sweep rejected is now tried when the sweep
  at a prompt's width finds it faster.

### APK v13 on the phone: prompts on eight threads; no prefill device asked (2026-12-03)

The plan applied `--threads 2 --threads-batch 8` (the sweep at a prompt's width chose 8), and the
same three requests as v12:

| Prompt tokens | v12 (2 threads) | v13 (8 threads) | CPU s / wall s (v13) |
| --- | --- | --- | --- |
| 1910 | 210.6 s, 9.1 tok/s | **163.9 s, 11.7 tok/s** (+28%) | 624.8 / 163.9 (3.8 cores) |
| 375 | 59.6 s, 6.3 tok/s | **44.3 s, 8.5 tok/s** (+34%) | 154.9 / 44.3 |
| 948 | 162.2 s, 5.8 tok/s | **106.5 s, 8.9 tok/s** (+52%) | 403.6 / 106.5 |

Eight threads keep 3.8 cores busy, not 8: the four little cores add little and wait at each barrier.
The sweep measured 8 fastest all the same.

Decode did not move (2.31, 2.06, 1.94 tok/s; compute 0.30-0.34 s a token, stall 0.09-0.11 s, hit
71-75%). The first answer of a load runs the thread trial, so its verdict is the next load's to apply.

**The prefill device**: `prefill_dev_asked` is empty in all three. This load was not asked for a
prefill device at all ("Compute devices: CPU only", and no prefill device among the plan's changed
settings), unlike v11, whose plan armed OpenCL. The likely cause is this change itself: the host's
wide rate a device is weighed against is now taken at 8 threads, and OpenCL's whole-layer rate on
this MoE (512 tokens spread over 256 experts, a few tokens each) may no longer clear the margin. The
single dense matmul in the report (OpenCL 4.1x the cores) is not that shape. The plan's
`prefill-device` line names the ratio.

### APK v13, a later load: OpenCL armed, then lost at open (2026-12-03)

Reloaded, the plan measured OpenCL at 1.3x the host on this model's 512-token matmul and armed it
(351 MiB of device memory plus 864 MiB of expert slots lent by the cache during a prompt). The
prefill threads came out at 4, not 8, and the decode trial set 1 and 3 against 2. One sweep at load
decides each of these, and two loads of the same model on the same phone gave different answers.
The v13 note above ("the likely cause is the margin") is therefore not supported: this load cleared
the margin.

Both answers of this load report `prefill_dev_asked` GPUOpenCL and `prefill_dev_lost` **open**: the
device was asked for and did not open, so every prompt ran on the cores (`prefill_dev_tokens` 0).
Opening the path takes, in order, the layer weights' and model state's device allocations, the
expert arena (slots, file readers, staging), the dense arena, and one device-placed reservation
decode; the summary did not say which one failed. Earlier loads that "armed it and never kept it"
are most likely this same failure. `prefill_dev_lost_why` now carries the logged message.

| Prompt tokens | v13 first load (8 threads) | this load (4 threads) |
| --- | --- | --- |
| 1910 | 163.9 s, 11.7 tok/s | **143.5 s, 13.3 tok/s**, CPU s 546.0 |
| 375 | 44.3 s, 8.5 tok/s | **40.4 s, 9.3 tok/s**, CPU s 137.3 |

Four threads were faster than eight on both prompts with less CPU time, which agrees with the 3.8
busy cores above. Thermal state differed between the runs, so this is one comparison, not a verdict.

Decode: 2.82 tok/s over 260 tokens and 2.57 over 835 (compute 0.26 s a token, flash wait
0.07-0.08 s, hit 74.6-75.6%), against 5.3 expected at the 84% hit the plan credited. The 835-token
answer re-read 75,213 experts (98 GiB read in total).

### APK v14: why OpenCL does not open (2026-12-03)

With OpenCL named by hand (a pinned device is not handed back), the load stopped with the cause:

> prefill device GPUOpenCL expert arena: the device pads a single expert of blk.0.ffn_down_exps.weight
> past its share of the whole tensor (590336 against 589826 bytes), so the arena cannot address one
> expert at a time

This is the limit `docs/npu-prefill.md` already records for OpenCL named by hand, now confirmed on
the S22 and on this model. ggml-opencl's `get_alloc_size` adds 4 x the device alignment (4 x 128 =
512 bytes) to every quantized tensor, room for its structure-of-arrays carve. One expert of
`ffn_down_exps` (Q4_K, 512 x 2048) is 589824 bytes; the whole 256-expert tensor's share is 589826,
a single expert's own allocation 590336. Every load the plan armed OpenCL failed here, so no prompt
on this phone has run on OpenCL through the streamed path; the 1.2-1.7x the Devices screen showed
is the probe's matmul on a resident tensor.

The padding is the first of two obstacles. The second is the layout itself: with
`GGML_OPENCL_SOA_Q` (the Adreno kernels need it), `set_tensor` accepts only a whole tensor
(`offset == 0 && size == ggml_nbytes`) and splits it into component arrays (quants, scales,
d/dmin), each across every expert. One expert is not a contiguous range of that layout, so writing
experts one at a time, as the arena does, would put them where the kernel does not read them, even
with the padding fixed. Using OpenCL for this model's prompts needs a fork commit that writes one
expert into each component array at its offset (and a byte-identity gate for it), then the arena to
write through it. Its ceiling here is the probe's 1.2-1.3x on the layer's matmul, of a prompt
whose flash read is a third of its wall.

The engine now records this failure as a refusal after one load (`prefill_why=GPUOpenCL:layout`),
and the plan says why, instead of arming it again on the next load and after each new build.

### OpenCL with the experts left on the CPU (2026-12-03)

A third obstacle came out of the source: ggml-opencl declines `MUL_MAT_ID` for Q4_K, Q5_K and Q6_K
except through its Adreno MoE kernels, and turns those off on A6x and A7x GPUs, whose compiler
miscompiles their repack (`use_adreno_moe_kernels`). The S22's Adreno 730 is A7x, so OpenCL cannot
compute this model's experts at all, whatever the arena does.

What it can compute is the rest of each layer: the attention and linear-attention projections and
the shared expert, the larger part of the arithmetic of a model with 8 of 256 small experts
routed. The arena now opens without expert slots where it refuses the device's expert layout:
those matrices ride the dense slots, the experts stay with the streamer and run on the CPU in the
same graph, and the routing ids are copied from the device. On the host the mode gives the same
text and the same perplexity, bit for bit, as an all-CPU run (gate G17j, four tiny models, loopback
RPC device). The record of this model on the phone still refuses OpenCL from the two failed loads,
so the device is named by hand to try it; a load that keeps it clears that.

The expected gain is a guess until measured: the report's dense q4_K matmul ran at 4.1x the cores
on OpenCL, and how much of the prompt's 136 s of compute moves depends on which other ops
(linear-attention recurrence, norms) the backend takes and how often the graph crosses between
the two.

### Vulkan 1.1 + KHR path (fork commit `8644cb849`)

A device below 1.2 is driven through its extensions (`vk_pre12_features` in the fork):

1. **Features and properties**: through each extension's own struct (16-bit storage (core 1.1),
   `KHR_shader_float16_int8`, `KHR_8bit_storage`, `KHR_buffer_device_address`,
   `KHR_timeline_semaphore`, `KHR_vulkan_memory_model`, `EXT_scalar_block_layout`,
   `KHR_shader_subgroup_extended_types`, `KHR_uniform_buffer_standard_layout`, `EXT_host_query_reset`;
   subgroup, float-controls and driver properties). Their values are copied into the fields the rest
   of the backend reads, so every later decision is the same code.
2. **Enabling**: each of those extensions the device offers is enabled by name, with its struct in
   `vkCreateDevice`, plus `KHR_shader_float_controls` and `KHR_spirv_1_4`. Enabling the extension is
   what makes its KHR commands valid to call.
3. **Dispatch**: each 1.2 command comes from `vkGetDeviceProcAddr`, by its core name, else by its
   KHR/EXT alias only if that extension was enabled; the global dispatcher's entries are replaced by
   these. Because the dispatcher is global, a pre-1.2 device is kept only when it is the sole Vulkan
   device (a phone); a device with no timeline semaphores at all is skipped.
4. **1.2+ devices** take the unchanged path. On every device the CPU stays the fallback, and the
   planner still uses the GPU only where it measures faster with the same results.

Earlier commits on the branch: `f7adfde` (BDA and host-import guards), `1aa23b22b` (the pre-1.2 skip,
replaced by this path; its fallback-path check stays), `ba5f8943f` (timeline commands from the device).

**Host tests**: lavapipe behind `tests/vulkan_s22_shim.c`, which reproduces the phone's report:
apiVersion 1.1.128, the Vulkan1x structs ignored, core names NULL on the device, pc-0 stubs on the
instance.

| Test | Result |
| --- | --- |
| Vulkan report under the shim | completes; no core call below 1.2; KHR buffer address and timeline calls succeed; SPIR-V 1.3 and 1.5 pipelines created |
| Tiny MoE (`llama-simple`, all layers on the device) under the shim | runs on the GPU; output byte-identical to the unchanged 1.2+ path |
| `test-backend-ops -o MUL_MAT_ID` under the shim, with `shaderInt64`, integer dot, coopmat, BDA and host import hidden | 1194/1194 |
| `MUL_MAT` f16 x f32 with n>8 | fails the same way under the shim, on the 1.2+ path and with no shim at all (lavapipe's cooperative-matrix path); passes with coopmat hidden. The Android build compiles no coopmat shaders |

The full `test-backend-ops` result under the shim with coopmat hidden is in the PR.

**SPIR-V audit** (`scripts/spirv-audit.py` over the modules the Android build produces: each one's
header and its `OpCapability`/`OpExtension`):

- All 1190 modules of the Android build are **SPIR-V 1.5** (`glslc --target-env=vulkan1.2`). By the
  spec, a 1.1 device takes SPIR-V 1.3, or 1.4 with `VK_KHR_spirv_1_4`. Whether the Adreno driver takes
  1.5 below 1.2 was the open question; the phone's second report answers it: all four of its test
  pipelines (SPIR-V 1.3 and 1.5) were created.
- Capabilities (number of modules): StorageBuffer16BitAccess 984, StorageBuffer8BitAccess 711,
  Int8 564, Int16 398, Float16 344, GroupNonUniform 223, GroupNonUniformArithmetic 201, mixed float
  dot (VALVE) 170, Shuffle 18, Vote 7, Int64 4, PhysicalStorageBufferAddresses 4, Clustered 3,
  Ballot 2, ShaderClock 1, VulkanMemoryModel 1. Each one is gated by the feature it needs, read in
  step 1. Int64 and buffer addresses appear only in the four `_bda` variants, used only with both
  features. On Adreno, ggml already turns subgroup arithmetic off (a known driver issue).
- The NDK's glslc builds no cooperative-matrix or integer-dot shaders, so on the phone those paths
  are the scalar ones already.
- Rebuilt for SPIR-V 1.3 (`--target-env=vulkan1.1`), 161 of 162 sources compile. `im2col`
  (convolutions, not used by these LLMs) needs 1.4 for a specialization-constant conversion. So a 1.3
  shader set is a viable fallback if the phone refuses 1.5. It would double the shader binaries
  (about 35 MB more in the APK). The phone accepted 1.5, so it is not built.

### Vulkan report (`/api/diagnostics/vulkan`, "Copy Vulkan report")

The question the fixes above cannot answer without the phone is which command the S22 driver leaves
NULL, and on which path. The report asks the driver directly, in a child process, without ggml. It
lists the loader and device versions; features; extensions; every command above, core and KHR, through
the instance and through the device, on a device created as ggml creates it and again with the KHR
extensions enabled; and then the buffer-address and timeline calls themselves. See
[server-api.md](server-api.md). On the phone: Plan screen, "Copy Vulkan report", paste the text into
the issue.

### Probe diagnostics

The isolated device probe now prints the step it enters (`BMOE_PROBE_STAGE devices|model|support|
bandwidth|costs`). When the child dies, the Plan screen's reason names the signal and the step, for
example `its probe ended the process that ran it (signal 11, SIGSEGV), while the device was asked
which operations it runs (its first buffers)`. Only names from a fixed list reach the reason; the
child's other output (driver logs, paths) does not.

### What to record on the phone

1. Plan screen, "Devices": Vulkan0's status and reason. A probe that aborts now ends its reason with
   what the backend said (`it said: "..."`); that line is the next fix's input.
2. Plan screen, "Copy Vulkan report": the whole text, now with `limits` (the storage range among
   them), `limits2` and `memory-heaps`.
3. For a first-load failure: the error text shown, and whether the engine process was killed
   (`adb logcat | grep -i "lowmemorykiller\|lmkd"`) or ended with a signal.

### What a working GPU can be expected to give

Getting the Adreno past its crash makes it *eligible*; the planner still decides whether to use it, on
the same measurements as on every machine (`docs/backends.md`). On the phones measured so far, a GPU
that shares the cores' memory did not decode faster: decode reads every active weight once per token,
and the GPU reads the same LPDDR at a similar rate. Prefill is where it could help. So "the GPU runs"
and "the GPU is used" are separate results, and the plan reports both. The planner is not loosened to
choose a device that measured slower or did not reproduce the CPU's answer.

### Hexagon v69 (research; no code)

The release APK carries Hexagon skels for v73-v81 only. PocketPal #960 records the same SIGABRT on an
SM8450: fastrpc fails to load the v73 skel on the v69 DSP, and the abort follows. Here the probe runs
in its own process, so the abort costs only time, and the device is marked unusable. llama.cpp's
Snapdragon backend documents v73 and newer only (`docs/backend/snapdragon/README.md`, read 2026-11-27).
For the v69 paths, see [research-references.md](research-references.md). None of them is a GGUF/ggml
backend, and none is a drop-in for this engine's streamed MoE. Each needs Qualcomm's QNN/QAIRT SDK,
which is account-walled and not redistributable, so a build here cannot include it.

### Fork commits pinned

`f7adfde`, `1aa23b22b`, `ba5f8943f`, `8644cb849`, `d486a5759` (reverted by `437dde482`), `d5dde4318`,
`437dde482`, `525db2870`, `2246879d7`, `ffdc6ccd9`, `2c4e1e569`, `7d59f7581`, `0d86165c1`, `49852130f`, `80c45a184` on `Eun-si123/llama.cpp`
`s22/vk-device-api-gate`, on top of the two upstream hooks (`docs/seam.md`). Unverified on an Adreno
730. No release or speed claim follows from these changes alone.

## V15 OpenCL load regression investigation (2026-12-08)

Base engine 0c1d7249, dependency 80c45a184. A stock Adreno 730 phone loads
Qwen3.6-35B-A3B Q4_K_M with prefill device unset (CPU), but exits 139 with
GPUOpenCL explicitly selected during initialization. The restart obscured stderr;
there is no native stack trace yet. The existing plan records the failed device.

The source exposes two credible defects: OpenCL quantized `set_tensor` replaces
`extra` with a typed object, whereas streamed arena aliases copy the earlier pointer
and subsequent writes assume generic allocation metadata. Also the dense uploader
and compute thread share mutable backend command state. The experimental patch fixes
these by stable typed metadata, retaining the original allocation metadata, releasing
completed conversion events, and serialized dense refills. Unsupported matrix formats
are left on the CPU without requantization. Expert streaming remains CPU-based.
This may add load time and reduce overlap; no speedup is claimed.

Validation: Linux native OpenCL module compiled with Adreno kernel support; host
CTest 12 passed, one real OpenCL test skipped (no ICD platform). G17k serial refill
on RPC passed including bit-identical perplexity across the tiny model fixtures.
`opencl_stream_extra` checks ownership transfer and bounded wrapper recycling;
`opencl_stream_upload` repeats alternating weights with the same graph alias and
checks reference NMSE at widths 1/32/512 for Q4_K/Q5_K/Q6_K/Q4_0/Q8_0, with
upload and compute timing separately. A CPU RPC pass is not an Adreno pass.
Android Kotlin compilation and dev-debug JVM unit suite passed (122 tests, no failures or skips) after resolving the missing Kotlin plugin from its repository; the offline attempt failed. Android stderr copy is an in-app runtime record, not a native tombstone or durable file. No native Android build or signed APK was produced.

Real-device acceptance: require the actual-device upload test (not a skip), then
three model loads with explicit GPUOpenCL, positive GPU node count, no crash, and
CPU/GPU answer checks. Compare the same 1910-token prompt, context, cache and thread
configuration with the CPU baseline (143.5 s, 13.3 tok/s), and measure decode
separately. If it still crashes, copy the retained stderr and collect the native
Android crash buffer/tombstone. Keep model files and existing app data intact.

Decode remains a separate task: a streamed dense refill per token moves the whole
set of dense weights repeatedly; width-1 graphs also share reservation/reuse
constraints with CPU decode. A resident subset or a validated zero-copy mechanism
and distinct placement-safe graph lifetime are necessary before enabling it.
The existing Vulkan tile sweep and pipeline audit are retained; real-device timing
and numerical results must justify any next kernel/tile change rather than forcing
another unmeasured tile. Do not weaken the planner's correctness or speed gates.

### Follow-up: ARM64 diagnostic APK (2026-12-08)

- Dependency `090f89f5f`: track Q4_0/Q8_0 SoA layout by the shared extra's identity, not the tensor header address. Recycled temporary extras are removed from the registry. The host ownership/alias gate covers the production predicate, including a view and a non-SoA allocation.
- Engine `cb08070`: leave existing state buffers in place when their type is already the requested type. The new host-state test checks that the original buffer, pointer, metadata and values survive initialization and teardown. The OpenCL test covers 30 shape/type/width cases, with repeated uploads, byte readback, finite-value and reference NMSE checks, and separate upload/compute timing.
- Packaging `1c17da3`: Android NDK r27c, API 29, ARM64, CPU variants 7, OpenCL and Vulkan enabled, Hexagon disabled. Built both the engine and CLI. The opt-in diagnostic APK is `io.bigmoeonedge.example.dev.gputest` and debug-signed; it neither replaces the normal application nor carries the link-time OpenCL ICD stub. The Plan screen can launch the native OpenCL test in an isolated child process with a 180-second limit and copy the report.
- Host: 6 CTest passes and one real OpenCL skip; includes Qwen3MoE and Nemotron-H MoE. The updated alias helper was separately rebuilt and passed. Android JVM: 122/122. Native Android cross-build completed; APK signature v2, archive CRC and exact library allowlist (19 ARM64 libraries including AndroidX) passed. No physical S22 was connected; APK execution, GPU arithmetic, model loading and performance are not yet verified.
- Artifact: `build-artifacts/BigMoeOnEdge-S22-GPU-Test-1c17da3.apk` (55,627,027 bytes), SHA-256 `8087cbcbc74855672c6c49eb22321c014375435122a717764f6d1590f272526a`. The original branch/app was not changed, and nothing was pushed or published. Keep the old app and model data intact.
- Next: install the side-by-side app; run and copy the OpenCL test before loading a model; then try the same 35B model on CPU and GPUOpenCL with the same settings. The existing Vulkan report remains available. Treat exit 77 as skipped, not success. GPU decode and Vulkan throughput optimization still require measured results; no performance gain is claimed.

### Signed V15 update (2026-12-08)

The user supplied the original V9–V15 debug signing key. Packaging commit `d18f3d4` adds opt-in `--update` mode; the normal side-by-side build remains available. The resulting `build-artifacts/BigMoeOnEdge-V15-GPU-Update-d18f3d4.apk` (55,626,999 bytes) uses package `io.bigmoeonedge.example.dev`, versionCode 90 and the supplied certificate SHA-256 `3c2953fc79e53bb65aad1a76603b4f86bf4516c13f7e3d68eecb5619808a64f5`. APK signature v2, certificate and package match, exact 19 ARM64 libraries, CRC and SHA-256 all verified. APK SHA-256 `4f6ebd4ae30dde60dcb51538ffa0de097945668d94ebecfbf00f24dec0203181`. Temporary signing material removed; no key committed. No physical device install was performed; data retention and GPU execution have not yet been verified on the phone. Hexagon is absent from this experimental GPU build.

### Real Adreno 730 follow-up: whole-model accuracy (2026-12-08)

The user ran the signed V15 update on their Adreno 730 (OpenCL 3.0). The streamed
upload test completed with exit 0: 30/30 cases, 135 rounds, no failures/skips;
maximum observed matmul NMSE 0.000155282. The Qwen3.6-35B-A3B Q4_K_M load did
not exit 139 this time, but the 64-token confirmation rejected OpenCL: only
21/31 top-token positions matched. This does not prove the earlier crash's
root cause or whole-model correctness. Keep the 90% gate unchanged.

The follow-up records logit NMSE, KL mean/max, mismatched zero-based positions,
CPU/device top IDs and CPU margin for the device-selected token. On an actual
OpenCL mismatch, it replays CPU and GPU passes with bounded intermediate sampling:
match named contiguous F32 computed nodes by name, op, shape and occurrence,
report the earliest sampled divergence above NMSE 0.001, other divergences,
last sampled node per layer and matching coverage. Additional barriers may alter
fusion/scheduling, so the original uninstrumented verdict remains authoritative.
The trace is sampled, not a proof of the first causal fault; large/non-contiguous
and non-F32 nodes can be absent. The Models screen has Copy load failure report.

The independent diagnostic now also compares standalone GDN, GDN+L2, SSM_CONV
and SSM_CONV+SILU at widths 1/64/256, including contiguous/padded V and repeated
heads for GDN (18 cases). GDN compares both attention output and final recurrent
state; all values must be finite and full-output NMSE <=0.001. No scheduler
CPU fallback is accepted as a GPU pass. CPU-vs-CPU control and synthetic trace
unit tests pass; physical-device execution is still required to locate the fault.

### Whole-model divergence follow-up (2026-12-08)

Physical Adreno 730: all 48 isolated diagnostics passed (30 streamed matmul,
18 linear attention). The signed diagnostic update's real-model confirmation
still matched 21/31 positions; logit NMSE 0.187489, mean KL 0.560045, max KL
1.50688. Instrumented replay 20/31, 2157/2157 matched sampled nodes, 2049 over
threshold. The original trace's node_1 GET_ROWS and node_2 DUP appeared before
GDN, but ggml's unselected embedding branches remain allocated and callbacks
can see them without computing them. The trace had omitted the COMPUTE flag
check. Their numbers are not reliable evidence of a real embedding error.

Now trace only COMPUTE-flagged nodes, retain the first 18 active comparisons,
and compare the first K=1 GDN's six logical inputs and full attention/state
outputs separately. At the synchronized callback, run a separate CPU GDN
on the *device pass's own inputs*, repacking strided F32 views into contiguous
leaves. GDN is not in-place; this reads before subsequent graph nodes reuse
its inputs. Cap each input at 8 MiB and the total at 16 MiB. Same-input CPU
reference is diagnostic, not a changed acceptance criterion or production
fallback. Host tests cover inactive nodes, nonzero-offset padded V and an
injected attention error without corrupting state. No GPU kernel changed.

### Same-input real-model GDN fault and conservative kernel (2026-12-08)

On Adreno 730, active embedding and initial normalization matched exactly.
First GDN q/k/v NMSE 2.17e-5/5.69e-5/1.36e-5; gate and beta below 1e-6;
initial state zero in both passes. Crucially, replaying the actual GPU inputs
on CPU yielded attention NMSE 0.175944 (max abs 1.16011), but final recurrent
state NMSE 7.60492e-14. The discrepancy is within the GDN output calculation
or its input addressing, not merely the preceding quantized matmuls. The
particular driver/compiler failure mechanism has not been proven.

The candidate correction switches only Adreno GDN to strict FP32 compiler
options, one column per lane group and workgroup-local reductions (no vendor
shuffle), with independent K strides instead of assuming Q's. Intel retains
its original reduction and dispatch. The new diagnostic adds six model-like
cases (independent deterministic inputs, different padded Q/K/V views with
nonzero offsets, strong decay gates, zero initial state, widths 1/64/256,
standalone and model-style RMS+scale normalization). The 24-case CPU control,
trace and answer tests passed; eight strict OpenCL C kernel specializations
passed offline syntax checks. This is not confirmation of actual Adreno
correctness or performance; the 90% model gate remains unchanged.

### Adreno performance follow-up (2026-12-08)

The user reports the GDN-correctness update loaded the model and generated at
TG 2.4 tok/s / PP 14 tok/s; an earlier CPU run was PP 13.3 tok/s. Exact prompt,
cache state, GPU device-node counters and final confirmation metrics were not
provided, so these observations are not a controlled speedup measurement.

The eight-lane workgroup reduction now reads an immutable local-memory snapshot
and evaluates the identical per-lane XOR addition tree (4,2,1) directly. This
reduces full workgroup barriers from seven to two per reduction while preserving
strict FP32, one column per group and no vendor shuffle. A host test parses the
actual kernel expression and checks 131072 float32 lane results bit-for-bit
against the prior butterfly. Both 128-dimension OpenCL C specializations pass
syntax checks. Other lane widths retain the previous reduction.

New serial dense upload telemetry includes attempted logical bytes, write count
and wall time, including initial graph uploads, repacking and queue waits. It is
not flash read bandwidth, and it overlaps the existing arena stall counter.
Available in CLI BMOE_DONE, server done JSON and CSV; Android already has Copy
figures below a completed answer. The JSON also reports decode-only cache hits.
The six model-like diagnostic graphs now time three warmed repetitions, excluding
uploads and readback, and require unchanged outputs on each repeat. These are
isolated graph wall times, not whole-model GDN timings. Actual Adreno throughput
and accuracy of this performance candidate still require measurement; the
previous correctness build remains available as rollback.

### SM-S908N hardware capability follow-up

Physical report on 9717224, 1910 prompt / 274 generated tokens: PP 16.5967
tok/s, TG 2.92888 tok/s, 1906 prompt tokens on the mixed OpenCL path, 2901
device nodes, 390 serial uploads (1508.046875 MiB, 3.3638 s), 2844 MiB expert
cache, decode hit rate 79.0032%. Prior long run at a 1500 MiB cache: PP
14.6919/TG 2.39486, four times the device nodes and dense writes. This is
an observational baseline, not a controlled isolation of the individual
settings. Plan shows width 2048, decode threads 2, prefill threads 4,
read lanes 4, direct/overlap I/O enabled.

The earlier manual plan had been measured with the model resident, so its
cache-off recommendation was not the running configuration. Its warning
was attached only to the response, not the saved plan. Persist the warning
and a flag, reject applying those undersized plans until measured unloaded,
and disable Apply in Android. Take the same load/measure lock order as
auto-load. No model or user's manual settings are changed.

The vendored ggml Hexagon backend caps detected architectures below v73 to
v73, builds v73/v75/v79/v81/v85 skels and unconditionally passes -mhmx.
It requires the Hexagon SDK/toolchain, absent on this host. The v69
OnePlus 10 Pro QNN/ExecuTorch results are useful evidence that this SoC
generation can execute NPU graphs, not that this fork supports v69 GGUF.
Sources:
- https://github.com/avisre/snapdragon-npu-llm
- https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/README.md
- https://developer.android.com/ndk/guides/neuralnetworks

Add isolated, opt-in Android diagnostics, with model unloaded:
- CPU: actual OS feature bits and allowed CPU mask, safe ggml variant
  scoring, 20 MoE quantized matmul timing conditions (Q4_K/Q6_K; 1/64
  tokens; 1/2/4/6/8 threads), 3 warmed repetitions and numerical
  comparison with one thread. Synthetic resident weights, no disk I/O;
  not whole-model speed. ARM tiled matmul currently gated to x86 in this
  vendored fork; a future port must be tested on the actual ARM path.
- NPU: check FastRPC library/symbol visibility without issuing RPCs.
  Enumerate Android NNAPI devices and run INT8 fully connected graphs
  only on explicitly selected accelerator devices (1/32 rows), with
  a CPU integer oracle, warm latency and no NNAPI CPU device fallback.
  NNAPI is deprecated; the probe does not establish which internal
  execution unit a vendor driver uses, nor enable QNN/HTP/GGUF offload.
  If FastRPC/dspqueue is missing, do not override firmware restrictions.

Both tests run separately from the inference server, with bounded output
and a timeout; no root, GPU/NPU clock changes or firmware changes. Keep
the verified 9717224 inference kernels unchanged until actual device
results justify targeted optimization.

OpenCL expert offload is a second concrete blocker: use_adreno_moe_kernels()
explicitly rejects A6x/A7x/unknown because private ushort8-to-uchar pointer
aliasing in the trans4_ns repack kernels caused corrupted weights on some
compilers. Q4_K/Q5_K/Q6_K MUL_MAT_ID therefore falls back to CPU on A730.
Do not simply remove this gate. Next candidate is a portable repacker plus
byte-exact upload/readback and same-input expert matmul tests, followed by
separate evaluation of bounded resident experts versus flash streaming.

### Physical SM-S908N CPU and NNAPI results; portable K-quant repack candidate

User report from bd86573: SM-S908N Android 16 QTI/SM8450; OS exposes
DotProd, FP16 and I8MM, no SVE/SVE2. CPU backend armv8.6_1 score 23
selected. Allowed CPU mask is 0-5,7 in both probes (CPU 6 absent at
measurement, not proof it is permanently disabled). All 20 CPU MoE
thread/shape comparisons passed with NMSE 0. At 64 tokens, four threads
were fastest for Q4_K (7.757 ms) and Q6_K (16.722 ms). At one token,
Q4_K favors four threads (0.277 ms), Q6_K favors two (0.554 ms).
Six/eight threads degraded severely, with variable four-thread Q6_K
decode timing too. Keep the measured production plan of 2 decode /
4 prefill threads; do not force all cores or infer a permanent CPU mask.
A future affinity/thermal study should compare repeated, interleaved
measurements across allowed fast cores vs default scheduling.

NNAPI enumerates only nnapi-reference (CPU), no accelerator. Exit 77 is
skip, not a failed arithmetic result. All seven inspected FastRPC
symbols are visible, but no DSP session or DSP operation was attempted.
Android deprecated NNAPI in 15; the QNN/ExecuTorch SoC table explicitly
lists SM8450/v69, minimum QNN SDK 2.14. The separate QNN HTP path needs
compatible runtime/stub/skel and a real device execution test. Do not
treat library presence as permission or capability to run custom DSP
code. References:
- https://developer.android.com/ndk/guides/neuralnetworks/
- https://android.googleid.googlesource.com/platform/external/executorch/%2B/8e9da438c434c9c9b4deb9e632da62af7782ea7d/.wiki/backends/qnn/soc-compatibility.md
- https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/htp_backend.html

On a separate experimental branch, remove private vector pointer
reinterpretation from the six Q4_K/Q5_K/Q6_K trans4_ns convert/restore
kernels. Explicit scalar byte packing preserves the existing little-endian
layout. High bits and scales retain their previous mapping. Host test
extracts the actual six kernel bodies and their block definitions,
simulates global IDs, checks an independent byte oracle and exact
roundtrip for 54 shapes / 12936 random blocks, including tail work-items
and multiple experts. Offline OpenCL C syntax check passed.
The existing A6x/A7x exclusion is intentionally unchanged. This does
not establish correctness of the Adreno compiler, expert GEMV/GEMM or
streaming integration. No APK or production activation from this branch
until an isolated GPU test exercises repack/readback and expert matmul.

### Isolated GPU expert arithmetic experiment

On the portable repack branch, add a diagnostic-only support predicate:
A7X, Q4_K/Q5_K/Q6_K, exact synthetic tensor name
`as.bmoe.s22.moe.diagnostic`, explicit process-local opt-in. Before running,
verify default support is false, diagnostic support true, and an ordinary
model expert name still false. The normal production A6x/A7x gate is unchanged.

18 shape/type combinations (1/32/64 tokens, gate/up and down projection
shapes, Q4_K/Q5_K/Q6_K), 2 changing weight/routing rounds each. Top-8 router
views have the padded 16-expert stride used by the router preprocessing;
down projection uses 8 separate activation rows. Reuse the allocation and
copied quantized metadata header, require exact byte readback and compare
all outputs to the CPU graph plus sampled independent dequantized dot
products. Three warmed timed computations, finite/repeat checks. CPU oracle
control passed 18/18. No full model or scheduler fallback is involved.
This only tests synthetic resident experts, not flash-streamed full-model
offload. On the S22, use Plan > Run and copy GPU MoE test while unloaded.

QNN follow-up: official ExecuTorch Android instructions provide the v69
stub/skel deployment route, and current Qualcomm QAIRT support table lists
SM8450/aarch64-android/API 36/v69. SDK has not been acquired; no QNN DSP
execution performed. Third-party OnePlus reports do not establish app-UID
access on Samsung. Obtain the official SDK and test a minimal HTP graph
before attempting custom GGUF integration.
- https://docs.pytorch.org/executorch/stable/android-qualcomm.html
- https://docs.qualcomm.com/nav/home/QNN_general_overview.html

### SM-S908N physical expert diagnostic: scale/min candidate and raw buffer oracle

24f302a on Adreno 730: support gate default=0, diagnostic=1, normal_model=0.
All attempted inverse readbacks exact. Q4_K/Q5_K failed all 12 arithmetic
cases, with independent reference NMSE 8.61–23.39. Q6_K passed all six
cases / 12 changing weight+route rounds; decode NMSE <=1.32e-14 and
prefill <=3.43e-7. At 64 tokens CPU/GPU were 15.953/8.753 ms (up) and
16.494/10.408 ms (down), round 0. However Q6 uploads took ~56–63 ms for
~13.1 MiB of synthetic weights; resident speed does not establish streaming
speedup. No production gate changed.

Candidate: replace pointer-output scale/min extraction in Q4/Q5 expert
GEMV and GEMM with a packed uint return; avoid half narrowing of Q5
decode scale/min; compile these four programs without relaxed math on A7X.
This is a hypothesis, not a demonstrated driver root cause. Read the
device SoA components directly, comparing every byte to an independent
host oracle based on GGUF logical coordinates; report first mismatch
separately for low/high quants, d, dmin and scales. Inverse readback alone
can conceal mutually compensating conversion/restore errors. If the raw
layout passes but single-token arithmetic fails, run one-hot feature
probes to isolate subblock decoding. No scheduler fallback.

Q6 upload candidate replaces the dynamically indexed private 16-word
array with one accumulator per output word. Exact host layout and restore
pass; actual Qualcomm compiler latency and correctness still need measurement.
54 host layout fixtures / 12936 blocks also exercise the new raw oracle,
with three deliberate corruptions rejected. 2097152 scale/min field
comparisons pass. Generic Clang accepts cvt and Q4/Q5 GEMV; the GEMM sources
use Qualcomm-specific float32 and cannot be fully syntax-checked by this
generic compiler. Native ARM64 build does not compile device OpenCL C.

### Physical scale-correctness result and partial expert refill

62e9c6b, SM-S908N, Android 16, Adreno 730 driver 0c393b63cf:
18/18 direct expert matmul cases, all 36 weight/routing rounds, every
physical SoA component and inverse readback exact. Independent sampled
FP32 oracle NMSE <=1.43e-14 decode and <=3.59e-7 prefill. Q4/Q5 are
now correct under the combined scale/min and strict compilation changes;
these changes were not individually isolated. Q6 high-bit scalar repack
cut the two 64-token up-projection upload samples from 60.739/58.545
ms to 12.686/13.944 ms (4.48x by mean). Not a controlled thermal test.
64-token resident CPU/GPU mean times (ms):
Q4 up 7.77/8.90, down 9.00/9.28; Q5 up 12.46/9.45, down 13.37/8.59;
Q6 up 17.05/8.16, down 17.32/9.87. GPU decode is slower on these
measurements. Do not force Q4 or single-token expert offload. Resident
matmul timings exclude weight upload and model graph overhead.

Production OpenCL prefill still deliberately calls init_host_experts:
DeviceExpertArena's per-expert buffer views assume separately addressable
contiguous expert slots. OpenCL trans4 stores multiple disjoint SoA planes
and pads allocations. Simply relaxing the A7X support gate or removing
the arena layout refusal is incorrect. The new experimental refill seam
uses the original whole-tensor SoA metadata and the same conversion
kernels; nonzero dimension-2 global offset selects a destination expert,
while source index subtracts that offset. Full writes use zero offset.
A single input expert is uploaded and repacked directly into its disjoint
plane ranges; no reallocation of the whole quantized tensor or metadata.
Only the named synthetic diagnostic tensor is accepted, with valid index,
exact per-expert bytes, and no auxiliary Q5 expanded scale/min buffers.
Caller serializes queue execution; actual production scheduler, streaming
lifetime and memory-budget integration are not implemented here.

Host test executes the actual conversion/restore bodies for 54 shapes,
checks 81 single-expert replacements including first/middle/last positions,
and compares every physical component, including untouched neighbors.
The Android diagnostic adds partial refill for all six 64-token cases
(first/middle/last experts, invalid index/size/null rejection, full raw
layout and inverse readback, same graph CPU and independent FP32 comparison).
Measure partial upload wall time separately from the full upload.
Do not enable full-model expert offload before physical partial-refill
verification and model-level correctness and performance checks.

### Physical partial refill and indexed batch experiment

17a7c31 on SM-S908N: 18/18 expert arithmetic cases; all six partial
refill cases passed (18 expert replacements), all SoA planes and inverse
readback exact. Partial reference NMSE <=3.51e-7. Median single-expert
upload in ms (up/down): Q4_K 1.766/1.516 (576 KiB), Q5_K 1.250/1.521
(704 KiB), Q6_K 2.059/2.290 (840 KiB). This is too expensive if repeated
for every expert in a 256-expert layer. Do not sum these numbers as a
measured full-model result.

New isolated indexed conversion kernels take compact GGUF bytes and an
explicit mapping from source ordinal to destination expert ID. One
upload/dispatch for arbitrary unique IDs. Reuse the existing SoA buffers
and metadata; reject duplicate/out-of-range IDs and bad byte counts
before touching GPU memory. Keep the verified full and single kernels
unchanged. Host extraction asserts the indexed kernel differs from the
original only in source/destination indexing, and 54 indexed batches
verify every physical component and untouched experts.

New Plan > Run and copy GPU MoE batch test (unload model): six 16-expert
projection/type combinations at 256 tokens, plus a 256-expert Q4_K
fixture with smaller K=M=512 to bound memory. Compare serial vs indexed
uploads at 1/4/8/16 or 8/32/128/256 experts, with two alternating-order
trials and exact physical layout after each measured route. Compact
payload gathering and reset/verification are excluded from timed API
intervals. Final output checked against CPU and sampled FP32 oracle.
No actual model offload, planner changes, or production activation.

### Physical indexed upload and opt-in model integration

50839c5 on SM-S908N (Adreno 730, Android 16, driver 0c393b63cf):
7/7 indexed batch fixtures, every raw SoA plane exact, final reference
NMSE <=3.44e-7. For 256 synthetic 512x512 Q4_K experts, 8/32/128/256
uploads were 6.989/26.773/115.464/215.246 ms serial and
1.742/2.750/12.956/27.495 ms indexed (4.01/9.74/8.91/7.83x).
These are two alternating-order samples, not whole-model results;
gathering/reset/verification and flash I/O excluded. At 256 tokens,
resident matmul CPU/GPU ms: Q4 up 33.629/29.229, down 38.353/26.902;
Q5 up 53.948/31.959, down 57.376/29.091;
Q6 up 67.681/37.271, down 71.526/34.572.

First actual-model implementation, default OFF:
`--prefill-opencl-experts --prefill-device GPUOpenCL --prefill-slots 1
--prefill-slots-on-demand --prefill-verify --prefill-min-tokens 128`
with MoE streaming. In the Android settings (Advanced/experimental
Prefill group), disable automatic planning for the experiment, enable
Experimental S22 GPU experts, Prefill slots share the cache, and Confirm
the prefill device; set slot count 1 and width 64–128. Keep all other
known-good settings. Set the experimental option OFF to return to the
previous mixed CPU-expert/OpenCL-dense path. The normal auto planner and
device verdict are not changed by this experiment.

Only explicitly prepared arena buffers, identified by their stable
metadata ownership, are eligible for A730 expert kernels. The backend
requires the exact physically tested device/compiler/driver, contiguous
Q4_K/Q5_K/Q6_K expert matrices, bounded size, and no auxiliary Q5 expanded
scale buffers. CPU-bound model tensors do not become globally eligible.
At each routing callback the one slot is synchronously filled from the
expert cache or GGUF shard, up to 32 experts / 32 MiB per upload.
The payload is indexed into existing SoA buffers. No parallel OpenCL
queue calls, no speculative expert prefetch. Reorder routing for each
projection (the verified synthetic behavior). Decode rebinds original
host tensors; loaned cache space is returned. Track peak slot+initial
zero/upload scratch+batch storage and refuse if measured memory
headroom is insufficient. Initialization still relies on the vendor
backend's existing allocation path, which can abort on driver errors;
headroom is not a guarantee against Android memory pressure.

Check every expert projection's actual slot identity and output buffer
and refuse a graph with missing layers/projections, invalid routing,
or failed reads/uploads. Whole-model confirmation remains mandatory;
an unchecked experiment cannot be kept. Experimental results do not
poison the normal prefill verdict. First implementation streams all
supported projections on wide prefill, not a dynamic CPU/GPU policy.

Host integration test uses a CPU buffer stand-in for the OpenCL seam
and the actual DeviceExpertArena, real file reads, two layers of different
quant variants, padded top-k router stride, and CPU graph results compared
with original fully resident weights. It checks routed byte count,
invalid/stale routing and original host binding restoration. Two initial
test failures exposed the CPU buffer type's null device field and a
missing explicit routed setting in the fixture; both corrected. This is
not an actual OpenCL scheduler/model test. Physical full-model load and
end-to-end performance remain unverified. Do not treat this option as
production-ready until actual confirmation and long-context results.

### First physical model expert-stream result; I/O optimization

373de4e on SM-S908N, 1910 prompt tokens (1906 device tokens), 282
generated tokens: PP 17.136 tok/s, TG 2.459 tok/s, load 151.947 s.
Device expert file reads 13029.1875 MiB, cache copies 518.0625 MiB,
device stall 35.479 s, 3061 device nodes, no reported device loss.
This is the first reported full-model expert-stream run. Compared with
the preceding CPU-expert run (same prompt count, 274 generated tokens,
same 1667 MiB final cache budget), PP 18.240 -> 17.136, TG 2.439 -> 2.459;
prefill process CPU time 271.33 -> 91.48 s. CPU time is cumulative across
threads, not elapsed compute time. Load 68.53 -> 151.95 s includes the
mandatory confirmation path; temperature and exact prompt equality were
not independently controlled. Not a speed improvement yet. Device
stall includes dense synchronization, routing, expert file/cache gather
and uploads; it does not isolate the storage bottleneck.

The next candidate merges contiguous uncached selected expert ranges
within each existing bounded upload batch. No gap is read and cache hits
remain copies; the per-read cap is 4 MiB or one expert if larger. The
reader's existing alignment/bounce and EOF checks remain authoritative.
Direct-mode bounce reservation is correspondingly larger per shard.
No extra queue thread, no additional slot, no quantization or arithmetic
changes. New server turn summary fields prefill_expert_read_calls,
prefill_expert_upload_calls, prefill_expert_read_s, prefill_expert_upload_s,
prefill_expert_setup_s measure the serialized path separately (read
includes bounce copy; upload includes packing/queue sync; setup includes
slot allocation and initialization). These intervals are subsets of
prefill wall time; read/upload also overlap the existing stall metric.
Counts/times are zero on the normal host-expert path. Existing CSV/CLI
fields are unchanged for this candidate.

Host tests exercise a cache hit splitting contiguous runs, sparse gaps,
run cap, read failure, exact payload bytes, and a real arena using the CPU
stand-in: four adjacent experts now require one file-read call per
projection instead of four. All 8 targeted host tests passed. This does
not establish the physical phone's speed or sustained thermal behavior.

### Recovery after 6742e02 load crash (physical cause unknown)

User reported a load lasting about 125 s, followed by a stall, black
screen and home launcher reinitialization. No Android exit reason,
kernel log or native failure report supplied. System memory pressure
is plausible, not established; the previous successful 373de4e load
took 151.95 s. Suspend coalesced read experiment rather than repeatedly
reproduce the failure. Restore the prior one-expert file-read path and
bounce reservation, retain indexed GPU uploads and new stage counters.
On Android require an additional 512 MiB estimated headroom instead of
128 MiB for the experimental arena. This is a conservative policy,
not a measured LMKD threshold or a guarantee against vendor memory use.
For the explicit experiment only, omit the extra GPU timing warmup and
automatic mismatch trace replay. Still require the full host/device
logit comparison with the same acceptance threshold. The device timing
is now cold; standard CPU-expert prefill verification is unchanged.
Log the experimental confirmation phase and measured/estimated memory.
8/8 targeted host tests passed. Physical recovery remains unverified.

### Android confirmed low-memory exits; load guard candidate

Android ApplicationExitInfo on SM-S908N recorded four LOW_MEMORY (3)
terminations of the app, all importance=100, at 2026-12-09 02:18:25,
02:21:07, 02:28:41 and 02:30:39 KST. Other eight records were PACKAGE_UPDATED.
The reported app RSS is a final sample, not total/peak native+GPU memory.
A reduced CPU-only configuration subsequently loaded successfully.
This establishes memory-related process kills, not the specific
allocation responsible. Exact GPU and system peak memory remain unknown.

New Android GPUOpenCL load guard checks available memory at safe
boundaries around model/context creation, streaming capture and dense
weights, arena/reservation, and confirmation passes. First heuristic
reserve is 1024 MiB; this is not an Android LMKD threshold. If low and
a streamed cache exists, reduce its current session budget toward the
one-token-cycle floor, using resident bytes rather than assuming the
whole budget is occupied; remeasure before continuing. No growth,
persistent user configuration change or eviction during a running
graph. Missing or inadequate headroom refuses the load with the phase
and available memory, without treating it as a numerical mismatch.
The usual CPU path and other platforms are unchanged. For Android
GPUOpenCL skip the redundant timing warmup and automatic mismatch trace
replay; retain the same host/device comparison and acceptance threshold.
This is not a hard memory cap: vendor allocation, reclaim, LMKD and
other processes can still cause a kill between checks. Do not
deliberately reproduce the high-memory configuration. Start from the
known working small CPU configuration and change only the prefill
device if further physical testing is justified.
