# Metal 分页 KV 缓存

<cite>
**本文引用的文件**
- [vllm_metal/metal/paged_ops.cpp](file://vllm_metal/metal/paged_ops.cpp)
- [vllm_metal/metal/kernels_v2/reshape_and_cache.metal](file://vllm_metal/metal/kernels_v2/reshape_and_cache.metal)
- [vllm_metal/metal/kernels_v2/pagedattention.metal](file://vllm_metal/metal/kernels_v2/pagedattention.metal)
- [vllm_metal/metal/kernels_v2/turboquant.metal](file://vllm_metal/metal/kernels_v2/turboquant.metal)
- [vllm_metal/metal_kernel_backend/cache.py](file://vllm_metal/metal_kernel_backend/cache.py)
- [vllm_metal/metal_kernel_backend/turboquant.py](file://vllm_metal/metal_kernel_backend/turboquant.py)
- [vllm_metal/v1/cache_policy.py](file://vllm_metal/v1/cache_policy.py)
- [vllm_metal/config.py](file://vllm_metal/config.py)
- [tests/test_turboquant.py](file://tests/test_turboquant.py)
- [README.md](file://README.md)
- [docs/turboquant.md](file://docs/turboquant.md)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖关系分析](#依赖关系分析)
7. [性能考量](#性能考量)
8. [故障排查指南](#故障排查指南)
9. [结论](#结论)
10. [附录](#附录)

## 简介
本文件面向 vLLM Metal 插件中的 Metal 分页 KV 缓存子系统，系统性阐述 MetalPagedKVCache 类的实现架构与工作机制，包括：
- 分页缓存的数据结构设计、内存布局与访问模式
- 缓存初始化流程、块分配策略
- 内存优化技术与 TurboQuant 压缩机制
- 缓存配置参数、量化选项与性能监控方法
- 代码示例路径，展示缓存的创建、使用与优化实践

## 项目结构
vLLM Metal 将分页 KV 缓存分为三层：
- Python 层：MetalPagedKVCache 负责缓存数组的创建、形状与内存预算计算
- MLX 层：Metal 内核与 nanobind 桥接，提供 reshape_and_cache 与 paged_attention 的 GPU 执行
- Metal 内核层：K/V 写入与注意力计算，含 TurboQuant 解码与反变换

```mermaid
graph TB
subgraph "Python 层"
A["MetalPagedKVCache<br/>缓存创建/形状/预算"]
B["TurboQuant 编解码<br/>量化/打包/FWHT"]
C["缓存策略<br/>预算/块数/规格"]
end
subgraph "MLX 层"
D["_paged_ops<br/>nanobind 桥接"]
E["reshape_and_cache<br/>写入 K/V"]
F["paged_attention_v2_online<br/>注意力计算"]
end
subgraph "Metal 内核层"
G["reshape_and_cache.metal<br/>K/V 写入"]
H["pagedattention.metal<br/>注意力/softmax"]
I["turboquant.metal<br/>解码/反变换"]
end
A --> D
B --> D
C --> A
D --> E
D --> F
E --> G
F --> H
F --> I
```

**图表来源**
- [vllm_metal/metal/paged_ops.cpp:921-1039](file://vllm_metal/metal/paged_ops.cpp#L921-L1039)
- [vllm_metal/metal/kernels_v2/reshape_and_cache.metal:34-93](file://vllm_metal/metal/kernels_v2/reshape_and_cache.metal#L34-L93)
- [vllm_metal/metal/kernels_v2/pagedattention.metal:798-800](file://vllm_metal/metal/kernels_v2/pagedattention.metal#L798-L800)
- [vllm_metal/metal/kernels_v2/turboquant.metal:1-366](file://vllm_metal/metal/kernels_v2/turboquant.metal#L1-L366)
- [vllm_metal/metal_kernel_backend/cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [vllm_metal/metal_kernel_backend/turboquant.py:1-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L1-L558)
- [vllm_metal/v1/cache_policy.py:187-728](file://vllm_metal/v1/cache_policy.py#L187-L728)

**章节来源**
- [README.md:1-39](file://README.md#L1-L39)
- [docs/turboquant.md:1-105](file://docs/turboquant.md#L1-L105)

## 核心组件
- MetalPagedKVCache：Python 层缓存对象，负责按层分配 K/V 缓存数组、计算 TurboQuant 压缩后的维度与内存占用，并在启用 TurboQuant 时创建 scale/zero 等量化元数据缓存。
- _paged_ops（nanobind 模块）：将 MLX 数组桥接至 Metal 内核，提供 reshape_and_cache 与 paged_attention_v2_online 的调用入口。
- Metal 内核：reshape_and_cache.metal 负责将投影后的 K/V 写入分页缓存；pagedattention.metal 负责注意力计算；turboquant.metal 提供 TurboQuant 解码与 FWHT 反变换。
- 缓存策略（cache_policy）：根据设备内存与模型规格，计算每块字节数、预算与块数，决定分页 KV 缓存的规模。

**章节来源**
- [vllm_metal/metal_kernel_backend/cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [vllm_metal/metal/paged_ops.cpp:921-1039](file://vllm_metal/metal/paged_ops.cpp#L921-L1039)
- [vllm_metal/v1/cache_policy.py:187-728](file://vllm_metal/v1/cache_policy.py#L187-L728)

## 架构总览
分页 KV 缓存的端到端流程如下：
- 初始化阶段：根据配置与模型规格创建 MetalPagedKVCache，分配 K/V 缓存数组与 TurboQuant 元数据数组；计算每块字节数与可用块数。
- 写入阶段：调用 reshape_and_cache 将新 token 的投影 K/V 写入分页缓存，支持 FP16/FP8 与 TurboQuant 压缩。
- 注意力阶段：调用 paged_attention_v2_online，按 block_tables 与 seq_lens 从分页缓存读取 K/V，执行注意力计算；TurboQuant 路径使用内核中的解码与反变换。
- 运行时：MLX 命令编码器管理 GPU 命令缓冲与临时数组生命周期，确保内存安全与同步。

```mermaid
sequenceDiagram
participant Py as "Python 层<br/>MetalPagedKVCache"
participant Ops as "MLX 层<br/>_paged_ops"
participant Kern as "Metal 内核<br/>reshape_and_cache/pagedattention"
participant GPU as "GPU 设备"
Py->>Ops : 创建/初始化缓存
Ops->>GPU : 编译/获取内核库
Py->>Ops : 调用 reshape_and_cache
Ops->>Kern : 写入 K/V 到分页缓存
Kern->>GPU : 执行写入内核
Py->>Ops : 调用 paged_attention_v2_online
Ops->>Kern : 读取 K/V 并执行注意力
Kern->>GPU : 执行注意力/softmax/反变换
Ops-->>Py : 返回注意力输出
```

**图表来源**
- [vllm_metal/metal/paged_ops.cpp:141-193](file://vllm_metal/metal/paged_ops.cpp#L141-L193)
- [vllm_metal/metal/paged_ops.cpp:209-315](file://vllm_metal/metal/paged_ops.cpp#L209-L315)
- [vllm_metal/metal/paged_ops.cpp:321-461](file://vllm_metal/metal/paged_ops.cpp#L321-L461)
- [vllm_metal/metal/kernels_v2/reshape_and_cache.metal:34-93](file://vllm_metal/metal/kernels_v2/reshape_and_cache.metal#L34-L93)
- [vllm_metal/metal/kernels_v2/pagedattention.metal:798-800](file://vllm_metal/metal/kernels_v2/pagedattention.metal#L798-L800)

## 详细组件分析

### MetalPagedKVCache 类
- 数据结构与内存布局
  - K/V 缓存数组形状：[num_blocks, block_size, num_kv_heads, head_dim]，按 token 连续布局，便于变长/FlashInfer 风格的分页注意力。
  - TurboQuant 模式下：
    - K 缓存：形状为 [num_blocks, block_size, num_kv_heads, k_packed_dim]，dtype 由 k_quant 决定（如 int8/uint8），k_packed_dim = head_dim * k_bits / 8。
    - V 缓存：形状为 [num_blocks, block_size, num_kv_heads, v_packed_dim]，dtype 为 uint8，v_packed_dim = head_dim * v_bits / 8。
    - scale/zero 缓存：形状为 [num_blocks, block_size, num_kv_heads, head_dim // BLOCK_SIZE]，dtype float16，用于 per-block 量化参数。
- 初始化流程
  - 校验 turboquant 配置（k/v 量化类型、head_dim 对齐、FWHT 支持的 head_dim）。
  - 计算每层 K/V 维度与内存占用，记录压缩比与等效 fp16 大小。
  - 分配 MLX 数组并触发 eval，确保内存已分配。
- 配置参数
  - num_layers、num_kv_heads、head_dim、num_blocks、block_size、dtype、turboquant、k_quant、v_quant。
  - per-layer 可选 kv_heads_per_layer、head_dim_per_layer、sliding_window_per_layer。

```mermaid
classDiagram
class MetalPagedKVCache {
+int num_layers
+int num_kv_heads
+int head_dim
+int num_blocks
+int block_size
+Dtype dtype
+bool turboquant
+str k_quant
+str v_quant
+list key_caches
+list value_caches
+list key_scale_caches
+list value_scale_caches
+list key_zero_caches
+int k_bits
+int v_bits
+int k_packed_dim
+int v_packed_dim
+__init__(...)
+_dtype_size(dtype)
}
```

**图表来源**
- [vllm_metal/metal_kernel_backend/cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)

**章节来源**
- [vllm_metal/metal_kernel_backend/cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)

### 分页写入内核：reshape_and_cache
- 功能：将新 token 的投影 K/V 写入分页缓存，支持 FP16/FP8 与 TurboQuant 压缩。
- 数据流：
  - 输入：key/value 投影张量 [num_tokens, num_heads, head_size]，slot_mapping [num_tokens]，缓存 key_cache/value_cache [num_blocks, block_size, num_heads, head_size]。
  - 计算：根据 slot_mapping 计算 block_idx 与 block_offset，按 head 维度写入缓存。
  - TurboQuant：当 use_fp8_scales 为真时，按 scale/zero 解码；否则直接写入。
- 内存访问模式：按 token 并行，每个线程处理 num_heads*head_size 个元素，按连续 stride 访问源与目标。

```mermaid
flowchart TD
Start(["reshape_and_cache 入口"]) --> ReadSlot["读取 slot_mapping"]
ReadSlot --> ValidSlot{"slot >= 0 ?"}
ValidSlot --> |否| End(["跳过"])
ValidSlot --> |是| ComputeIdx["计算 block_idx/block_offset"]
ComputeIdx --> LoopHeads["遍历 head 维度"]
LoopHeads --> ComputeTgt["计算目标索引<br/>[block, offset, head, head_offset]"]
ComputeTgt --> WriteCache["写入 key/value_cache"]
WriteCache --> End
```

**图表来源**
- [vllm_metal/metal/kernels_v2/reshape_and_cache.metal:34-93](file://vllm_metal/metal/kernels_v2/reshape_and_cache.metal#L34-L93)

**章节来源**
- [vllm_metal/metal/kernels_v2/reshape_and_cache.metal:34-93](file://vllm_metal/metal/kernels_v2/reshape_and_cache.metal#L34-L93)
- [vllm_metal/metal/paged_ops.cpp:141-193](file://vllm_metal/metal/paged_ops.cpp#L141-L193)

### 注意力内核：paged_attention_v2_online
- 功能：变长/分页注意力计算，支持在线 softmax 与分块分区。
- 数据流：
  - 输入：query [num_heads, num_seqs, head_size]，key/value_cache，block_tables，seq_lens，cu_seqlens_q。
  - 计算：按 head 与 token 并行，查找序列索引，遍历 block_tables 读取 KV，计算 QK^T，softmax，加权求和。
  - TurboQuant：当 use_turboquant 为真时，内核从 scale/zero/centroids 读取并解码 K/V，执行 FWHT 反变换。
- 内存访问模式：共享内存用于 logits 与输出累加，按 block 维度分块访问 KV 缓存。

```mermaid
flowchart TD
Start(["paged_attention_v2_online 入口"]) --> FindSeq["二分查找序列索引"]
FindSeq --> LoopHeads["遍历 head 与 token"]
LoopHeads --> LoadKV["按 block_tables 读取 KV"]
LoadKV --> QK["计算 QK^T"]
QK --> Softmax["在线 softmax"]
Softmax --> WeightedSum["加权求和"]
WeightedSum --> WriteOut["写入输出"]
WriteOut --> End(["结束"])
```

**图表来源**
- [vllm_metal/metal/kernels_v2/pagedattention.metal:758-784](file://vllm_metal/metal/kernels_v2/pagedattention.metal#L758-L784)
- [vllm_metal/metal/paged_ops.cpp:321-461](file://vllm_metal/metal/paged_ops.cpp#L321-L461)

**章节来源**
- [vllm_metal/metal/paged_ops.cpp:209-315](file://vllm_metal/metal/paged_ops.cpp#L209-L315)
- [vllm_metal/metal/paged_ops.cpp:321-461](file://vllm_metal/metal/paged_ops.cpp#L321-L461)
- [vllm_metal/metal/kernels_v2/pagedattention.metal:758-784](file://vllm_metal/metal/kernels_v2/pagedattention.metal#L758-L784)

### TurboQuant 压缩机制
- K 量化：每 block 内的对称/非对称均匀量化，存储为 int8/uint8 或子 8 位打包；解码公式：x_hat = (indices + zero_point) * scale。
- V 量化：FWHT 旋转 + Lloyd-Max 均匀量化，存储为 uint8；解码：centroid 查表 + 反变换。
- 内核集成：内核通过 function_constant 与函数常量传递 k_bits/v_bits，按 head_size 支持的维度执行 FWHT 反变换。
- Python 编解码：提供 pack/unpack、FWHT、Lloyd-Max centroid 计算与测试用例，确保与内核一致。

```mermaid
flowchart TD
Start(["TurboQuant 编码"]) --> KQuant["K 均匀量化<br/>scale/zero"]
Start --> VQuant["V FWHT + Lloyd-Max"]
KQuant --> PackK["子 8 位打包"]
VQuant --> PackV["打包 V 索引"]
PackK --> StoreK["写入 K 缓存/元数据"]
PackV --> StoreV["写入 V 缓存/元数据"]
StoreK --> End(["完成"])
StoreV --> End
```

**图表来源**
- [vllm_metal/metal_kernel_backend/turboquant.py:368-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L368-L558)
- [vllm_metal/metal/kernels_v2/turboquant.metal:143-366](file://vllm_metal/metal/kernels_v2/turboquant.metal#L143-L366)

**章节来源**
- [vllm_metal/metal_kernel_backend/turboquant.py:1-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L1-L558)
- [vllm_metal/metal/kernels_v2/turboquant.metal:1-366](file://vllm_metal/metal/kernels_v2/turboquant.metal#L1-L366)

### 缓存策略与块分配
- 预算计算：根据设备内存上限、模型内存、使用比例与 overhead 计算 KV 缓存预算，再除以每块字节数得到可用块数。
- 每块字节数：
  - FP16/FP8：2 × block_size × num_kv_heads × head_dim × dtype_size。
  - TurboQuant：按 k/v 位宽与打包维度计算，包含 scale/zero 元数据。
- 分配与校验：当预算不足或块数过少时抛出异常，提示调整内存比例或模型规模。

```mermaid
flowchart TD
Start(["预算计算"]) --> GetLimits["获取设备内存上限/使用比例"]
GetLimits --> CalcBudget["计算 KV 预算"]
CalcBudget --> PerBlock["计算每块字节数"]
PerBlock --> NumBlocks["预算 // 每块字节数"]
NumBlocks --> Check{"块数足够?"}
Check --> |否| Error["抛出异常"]
Check --> |是| Allocate["分配缓存/后端"]
Allocate --> End(["完成"])
```

**图表来源**
- [vllm_metal/v1/cache_policy.py:547-728](file://vllm_metal/v1/cache_policy.py#L547-L728)
- [vllm_metal/v1/cache_policy.py:49-61](file://vllm_metal/v1/cache_policy.py#L49-L61)

**章节来源**
- [vllm_metal/v1/cache_policy.py:547-728](file://vllm_metal/v1/cache_policy.py#L547-L728)
- [vllm_metal/v1/cache_policy.py:49-61](file://vllm_metal/v1/cache_policy.py#L49-L61)

## 依赖关系分析
- Python 层依赖 MLX 数组与 dtype，依赖 nanobind 桥接至 C++。
- C++ 层依赖 MLX Metal 设备与命令编码器，管理内核库与临时数组生命周期。
- Metal 内核依赖 utils.metal 与 turboquant.metal（通过构建系统拼接）。
- 缓存策略依赖设备信息与 vLLM 规格，输出 KV 规格与块数。

```mermaid
graph TB
Py["Python 层<br/>cache.py/turboquant.py"] --> NB["C++ 桥接<br/>_paged_ops.cpp"]
NB --> MLX["MLX Metal 设备/命令编码器"]
MLX --> Kern["Metal 内核<br/>reshape_and_cache/pagedattention/turboquant"]
Py --> Policy["缓存策略<br/>cache_policy.py"]
Policy --> Py
```

**图表来源**
- [vllm_metal/metal/paged_ops.cpp:921-1039](file://vllm_metal/metal/paged_ops.cpp#L921-L1039)
- [vllm_metal/metal_kernel_backend/cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [vllm_metal/v1/cache_policy.py:187-728](file://vllm_metal/v1/cache_policy.py#L187-L728)

**章节来源**
- [vllm_metal/metal/paged_ops.cpp:921-1039](file://vllm_metal/metal/paged_ops.cpp#L921-L1039)
- [vllm_metal/metal_kernel_backend/cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [vllm_metal/v1/cache_policy.py:187-728](file://vllm_metal/v1/cache_policy.py#L187-L728)

## 性能考量
- 内存带宽与吞吐
  - FP16/FP8：写入与读取带宽高，但占用大；TurboQuant 通过压缩显著降低带宽与显存占用。
  - TurboQuant：K 使用均匀量化，V 使用 FWHT + Lloyd-Max，内核中按 head_size 支持的维度执行反变换，减少额外开销。
- 线程组与共享内存
  - 注意力内核使用 threadgroup shared memory 存储 logits 与输出累加，减少全局内存访问。
- 分块与分区
  - 分块访问 KV 缓存，按 block 维度并行；分区路径在长上下文时减少中间结果峰值。
- 配置建议
  - 默认 q8_0/q3_0 在大多数模型上质量与压缩比平衡最佳；更激进配置（如 int2/q2_0）可能引入明显质量退化。

[本节为通用指导，不直接分析具体文件]

## 故障排查指南
- TurboQuant 配置错误
  - k/v 量化类型不在支持集合内：检查 config 与 QUANT_PARAMS/V_QUANT_PARAMS。
  - head_dim 不对齐或不在 FWHT 支持集合：确保 head_dim 能被 32 整除且在 (64,128,256,512)。
- 内存不足
  - 预算计算为负或块数过少：提高 VLLM_METAL_MEMORY_FRACTION 或降低模型规模/量化强度。
- 内核编译/函数常量
  - 函数常量未正确传递：确认 use_turboquant、k_bits、v_bits 等参数与内核 hash 名一致。
- 测试与回归
  - 使用测试套件验证：pack/unpack、Python 与 Metal 内核一致性、端到端正确性与内存容量分析。

**章节来源**
- [vllm_metal/config.py:85-105](file://vllm_metal/config.py#L85-L105)
- [vllm_metal/metal_kernel_backend/turboquant.py:117-178](file://vllm_metal/metal_kernel_backend/turboquant.py#L117-L178)
- [vllm_metal/v1/cache_policy.py:667-695](file://vllm_metal/v1/cache_policy.py#L667-L695)
- [tests/test_turboquant.py:148-280](file://tests/test_turboquant.py#L148-L280)

## 结论
Metal 分页 KV 缓存通过 Python 层的 MetalPagedKVCache、MLX 层的 nanobind 桥接与 Metal 内核的高效实现，提供了高性能、可扩展且可压缩的 KV 缓存方案。TurboQuant 在不显著影响质量的前提下，将 KV 缓存压缩 2.5x–5x，显著提升上下文长度与吞吐。合理的配置与预算规划是稳定运行的关键。

[本节为总结，不直接分析具体文件]

## 附录

### 配置参数与量化选项
- 配置项（additional-config）
  - turboquant：是否启用 TurboQuant
  - k_quant：K 量化类型（q8_0/int8/uint8/q5_0/q4_0/int4/uint4/int2/uint2）
  - v_quant：V 量化类型（q2_0/q3_0/q4_0/q5_0/q8_0）
- 环境变量
  - VLLM_METAL_MEMORY_FRACTION：内存使用比例（auto 或 (0,1]）
  - VLLM_METAL_BLOCK_SIZE：每块 token 数
  - VLLM_METAL_USE_PAGED_ATTENTION：启用分页注意力
  - VLLM_METAL_USE_MLX：使用 MLX 后端
  - VLLM_METAL_DEBUG：调试模式

**章节来源**
- [docs/turboquant.md:16-46](file://docs/turboquant.md#L16-L46)
- [vllm_metal/config.py:37-146](file://vllm_metal/config.py#L37-L146)

### 代码示例路径（创建、使用与优化）
- 创建 MetalPagedKVCache
  - [vllm_metal/metal_kernel_backend/cache.py:43-170](file://vllm_metal/metal_kernel_backend/cache.py#L43-L170)
- 启用 TurboQuant 并分配缓存
  - [vllm_metal/metal_kernel_backend/cache.py:170-231](file://vllm_metal/metal_kernel_backend/cache.py#L170-L231)
- 写入 K/V 到分页缓存
  - [vllm_metal/metal/paged_ops.cpp:141-193](file://vllm_metal/metal/paged_ops.cpp#L141-L193)
  - [vllm_metal/metal/kernels_v2/reshape_and_cache.metal:34-93](file://vllm_metal/metal/kernels_v2/reshape_and_cache.metal#L34-L93)
- 执行注意力计算（TurboQuant 路径）
  - [vllm_metal/metal/paged_ops.cpp:321-461](file://vllm_metal/metal/paged_ops.cpp#L321-L461)
  - [vllm_metal/metal/kernels_v2/pagedattention.metal:798-800](file://vllm_metal/metal/kernels_v2/pagedattention.metal#L798-L800)
- 编解码与测试
  - [vllm_metal/metal_kernel_backend/turboquant.py:368-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L368-L558)
  - [tests/test_turboquant.py:396-501](file://tests/test_turboquant.py#L396-L501)