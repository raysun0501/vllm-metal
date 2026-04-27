# KV 缓存管理

<cite>
**本文档引用的文件**
- [paged_ops.cpp](file://vllm_metal/metal/paged_ops.cpp)
- [cache.py](file://vllm_metal/metal_kernel_backend/cache.py)
- [turboquant.py](file://vllm_metal/metal_kernel_backend/turboquant.py)
- [cache_policy.py](file://vllm_metal/v1/cache_policy.py)
- [config.py](file://vllm_metal/config.py)
- [constants.py](file://vllm_metal/metal/constants.py)
- [reshape_and_cache.metal](file://vllm_metal/metal/kernels_v1/reshape_and_cache.metal)
- [pagedattention.metal](file://vllm_metal/metal/kernels_v1/pagedattention.metal)
- [gdn_cache.py](file://vllm_metal/mlx_backend/gdn_cache.py)
- [mla_cache.py](file://vllm_metal/mlx_backend/mla_cache.py)
- [worker.py](file://vllm_metal/v1/worker.py)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖关系分析](#依赖关系分析)
7. [性能考虑](#性能考虑)
8. [故障排除指南](#故障排除指南)
9. [结论](#结论)

## 简介
本文件为 vLLM Metal 后端的 KV 缓存管理提供全面技术文档，重点覆盖分页 KV 缓存的架构设计、内存布局与访问模式，以及 MetalPagedKVCache 与 GDNPagedStateCache 的实现差异与适用场景。文档还包含缓存初始化流程、块分配策略、内存优化技术、性能监控方法、配置最佳实践与故障排除指南。

## 项目结构
围绕 KV 缓存管理的关键代码分布在以下模块：
- C++/Metal 桥接与内核调度：vllm_metal/metal/paged_ops.cpp
- MLX 后端缓存与量化：vllm_metal/metal_kernel_backend/cache.py、turboquant.py
- 适配层与策略：vllm_metal/v1/cache_policy.py、vllm_metal/v1/worker.py
- Metal 内核：vllm_metal/metal/kernels_v1/reshape_and_cache.metal、pagedattention.metal
- 其他缓存类型：vllm_metal/mlx_backend/gdn_cache.py、mla_cache.py
- 配置与常量：vllm_metal/config.py、metal/constants.py

```mermaid
graph TB
subgraph "MLX 后端"
A["MetalPagedKVCache<br/>MLX 数组缓存"]
B["GDNPagedStateCache<br/>GDN 线性注意力状态"]
C["MLAPagedLatentCache<br/>MLA 潜在向量缓存"]
D["TurboQuant 量化工具"]
end
subgraph "C++/Metal 桥接"
E["_paged_ops 模块<br/>nanobind 暴露接口"]
F["reshape_and_cache 内核"]
G["paged_attention 内核"]
end
subgraph "策略与配置"
H["WorkerCachePlanner<br/>缓存预算与分配"]
I["ModelCachePolicy<br/>缓存规格与后端选择"]
J["MetalConfig<br/>运行时配置"]
K["常量<br/>分区大小等"]
end
A --> E
B --> E
C --> E
D --> A
E --> F
E --> G
H --> I
I --> A
I --> B
I --> C
J --> H
K --> G
```

**图表来源**
- [cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)
- [mla_cache.py:7-42](file://vllm_metal/mlx_backend/mla_cache.py#L7-L42)
- [paged_ops.cpp:921-1039](file://vllm_metal/metal/paged_ops.cpp#L921-L1039)
- [cache_policy.py:187-728](file://vllm_metal/v1/cache_policy.py#L187-L728)
- [config.py:37-164](file://vllm_metal/config.py#L37-L164)
- [constants.py:4-6](file://vllm_metal/metal/constants.py#L4-L6)

**章节来源**
- [paged_ops.cpp:921-1039](file://vllm_metal/metal/paged_ops.cpp#L921-L1039)
- [cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)
- [mla_cache.py:7-42](file://vllm_metal/mlx_backend/mla_cache.py#L7-L42)
- [cache_policy.py:187-728](file://vllm_metal/v1/cache_policy.py#L187-L728)
- [config.py:37-164](file://vllm_metal/config.py#L37-L164)
- [constants.py:4-6](file://vllm_metal/metal/constants.py#L4-L6)

## 核心组件
- MetalPagedKVCache：MLX 后端的分页 KV 缓存，支持每层异构形状与 TurboQuant 压缩，内存布局为 [num_blocks, block_size, num_kv_heads, head_dim]。
- GDNPagedStateCache：GDN 线性注意力的每请求递归状态缓存，内存布局为卷积状态与隐状态矩阵，按请求槽管理。
- MLAPagedLatentCache：MLA 分页注意力的潜在向量缓存，布局为 [num_blocks, block_size, latent_dim]。
- C++/Metal 桥接层：通过 nanobind 暴露 reshape_and_cache 与 paged_attention_v1/v2 接口，负责内核编译、参数绑定与调度。
- TurboQuant：子 8-bit 量化与位打包、FWHT 旋转、Lloyd-Max 量化，显著降低 KV 缓存占用。
- 策略与预算：WorkerCachePlanner 与 ModelCachePolicy 负责内存预算、块数计算与后端选择。

**章节来源**
- [cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)
- [mla_cache.py:7-42](file://vllm_metal/mlx_backend/mla_cache.py#L7-L42)
- [paged_ops.cpp:921-1039](file://vllm_metal/metal/paged_ops.cpp#L921-L1039)
- [turboquant.py:1-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L1-L558)
- [cache_policy.py:187-728](file://vllm_metal/v1/cache_policy.py#L187-L728)

## 架构总览
KV 缓存管理采用“策略/配置层 + MLX 后端缓存 + C++/Metal 桥接 + Metal 内核”的分层架构。策略层根据模型与配置计算缓存预算与块数；MLX 后端缓存负责实际内存布局与数据类型；桥接层负责将 MLX 数组传递给 Metal 内核；内核执行 reshape_and_cache 与 paged_attention 的高性能计算。

```mermaid
sequenceDiagram
participant Runner as "模型运行器"
participant Planner as "WorkerCachePlanner"
participant Policy as "ModelCachePolicy"
participant Cache as "MetalPagedKVCache"
participant Bridge as "_paged_ops"
participant Kernel as "Metal 内核"
Runner->>Planner : 请求设置分页注意力
Planner->>Policy : 构建缓存规格与后端
Policy-->>Planner : 返回后端与规格
Planner->>Cache : 初始化缓存分配 MLX 数组
Cache-->>Planner : 缓存就绪
Planner->>Bridge : 调用 reshape_and_cache / paged_attention
Bridge->>Kernel : 绑定参数并调度内核
Kernel-->>Bridge : 返回结果
Bridge-->>Planner : 完成
```

**图表来源**
- [cache_policy.py:547-728](file://vllm_metal/v1/cache_policy.py#L547-L728)
- [cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [paged_ops.cpp:921-1039](file://vllm_metal/metal/paged_ops.cpp#L921-L1039)
- [reshape_and_cache.metal:34-93](file://vllm_metal/metal/kernels_v1/reshape_and_cache.metal#L34-L93)
- [pagedattention.metal:766-1124](file://vllm_metal/metal/kernels_v1/pagedattention.metal#L766-L1124)

## 详细组件分析

### MetalPagedKVCache：分页 KV 缓存核心
- 内存布局：[num_blocks, block_size, num_kv_heads, head_dim]，键值缓存共享同一布局，便于按 token 连续访问。
- 异构支持：支持每层独立的 kv_heads 与 head_dim，便于 YOCO 等共享层场景。
- TurboQuant 支持：当启用时，key/value 分别按 k_quant 与 v_quant 进行量化与位打包，scale/zero_point 与 V 的 centroids 作为额外缓存。
- 内存占用估算：非 TurboQuant 为 2×K+V 的字节数；TurboQuant 通过 _turboquant_page_size_bytes 计算压缩后的真实页大小。
- 初始化流程：校验 dtype、量化参数与 head_dim 对齐，分配 MLX 数组并记录日志。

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
+list kv_heads_per_layer
+list head_dim_per_layer
+list sliding_window_per_layer
+list key_caches
+list value_caches
+list key_scale_caches
+list value_scale_caches
+list key_zero_caches
+_dtype_size(dtype) int
}
```

**图表来源**
- [cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)

**章节来源**
- [cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [turboquant.py:1-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L1-L558)
- [cache_policy.py:49-144](file://vllm_metal/v1/cache_policy.py#L49-L144)

### GDNPagedStateCache：GDN 线性注意力状态缓存
- 适用场景：GDN 线性注意力，每请求固定大小的递归状态，包括卷积缓冲区与隐状态矩阵。
- 内存布局：卷积状态 [max_seqs, conv_kernel_dim-1, conv_dim]，隐状态 [max_seqs, num_v_heads, value_head_dim, key_head_dim]。
- 状态管理：按请求槽管理，不由调度器的块系统管理。

```mermaid
classDiagram
class GDNPagedStateCache {
+int num_layers
+int max_seqs
+int conv_kernel_dim
+int conv_dim
+int num_v_heads
+int value_head_dim
+int key_head_dim
+Dtype dtype
+list conv_states
+list recurrent_states
}
```

**图表来源**
- [gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)

**章节来源**
- [gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)

### MLAPagedLatentCache：MLA 潜在向量缓存
- 适用场景：MLA 分页注意力，将每个 token 的 KV 压缩为潜在向量 [kv_norm || k_pe]。
- 内存布局：[num_blocks, block_size, latent_dim]，块分配由调度器管理。

**章节来源**
- [mla_cache.py:7-42](file://vllm_metal/mlx_backend/mla_cache.py#L7-L42)

### C++/Metal 桥接与内核：分页注意力与写入
- nanobind 模块：暴露 init_libraries、reshape_and_cache、paged_attention_v1/v2、gdn_linear_attention 等接口。
- reshape_and_cache：将投影后的 K/V 写入分页缓存，支持 FP8 scale 与位打包。
- paged_attention_v1/v2：执行分页注意力，v1 无分区，v2 支持在线 softmax 分区与 sink 处理，支持 TurboQuant 参数。
- 内核常量：通过 function_constant 传递 use_partitioning/use_fp8/use_turboquant 等标志，确保内核特化正确。

```mermaid
sequenceDiagram
participant Py as "Python 调用"
participant NB as "_paged_ops 模块"
participant Enc as "Metal 命令编码器"
participant Kern as "Metal 内核"
Py->>NB : 调用 reshape_and_cache(...)
NB->>Enc : 绑定 key/value/缓存/slot_mapping
NB->>Enc : 设置 stride/头数/头维/块大小
Enc->>Kern : dispatch_threadgroups
Kern-->>Enc : 写入完成
Enc-->>NB : 完成
NB-->>Py : 返回
Py->>NB : 调用 paged_attention_v2_online(...)
NB->>Enc : 绑定 query/key/value 缓存
NB->>Enc : 设置 num_kv_heads/scale/softcap
NB->>Enc : 设置 block_tables/seq_lens/cu_seqlens
NB->>Enc : 设置 stride/分区/滑动窗口
Enc->>Kern : dispatch_threadgroups
Kern-->>Enc : 注意力输出
Enc-->>NB : 完成
NB-->>Py : 返回
```

**图表来源**
- [paged_ops.cpp:921-1039](file://vllm_metal/metal/paged_ops.cpp#L921-L1039)
- [reshape_and_cache.metal:34-93](file://vllm_metal/metal/kernels_v1/reshape_and_cache.metal#L34-L93)
- [pagedattention.metal:766-1124](file://vllm_metal/metal/kernels_v1/pagedattention.metal#L766-L1124)

**章节来源**
- [paged_ops.cpp:921-1039](file://vllm_metal/metal/paged_ops.cpp#L921-L1039)
- [reshape_and_cache.metal:34-93](file://vllm_metal/metal/kernels_v1/reshape_and_cache.metal#L34-L93)
- [pagedattention.metal:766-1124](file://vllm_metal/metal/kernels_v1/pagedattention.metal#L766-L1124)

### TurboQuant：KV 压缩与量化
- Key 量化：支持对称/非对称均匀量化，子 8-bit 通过位打包存储，支持 q8_0、q5_0、q4_0、int4/uint4、int2/uint2。
- Value 量化：FWHT 旋转 + Lloyd-Max 量化，3-bit 使用预计算表，其他位宽动态计算。
- 编码/解码：提供 encode/decode 接口，支持位打包/解包与 scale/zero_point 处理。
- 压缩字节：通过 packed_dim 计算打包后的维度，按 block_size=32 分组存储 scale。

```mermaid
flowchart TD
Start(["开始"]) --> CheckKV["检查 head_dim 与 bits 对齐"]
CheckKV --> KQuant{"Key 量化类型?"}
KQuant --> |q8_0/int8/uint8| KUniform["均匀量化<br/>存储 dtype=char/uchar"]
KQuant --> |子8位| KPack["位打包<br/>uint8 存储"]
KUniform --> VQuant{"Value 量化类型?"}
KPack --> VQuant
VQuant --> |3-bit| VFWHT3["FWHT + 预计算 centroids"]
VQuant --> |其他| VLloyd["FWHT + Lloyd-Max 动态 centroids"]
VFWHT3 --> PackV["打包 indices 与 scale"]
VLloyd --> PackV
PackV --> End(["完成"])
```

**图表来源**
- [turboquant.py:1-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L1-L558)
- [cache.py:69-230](file://vllm_metal/metal_kernel_backend/cache.py#L69-L230)

**章节来源**
- [turboquant.py:1-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L1-L558)
- [cache.py:69-230](file://vllm_metal/metal_kernel_backend/cache.py#L69-L230)

### 分区与滑动窗口：v1 与 v2 的差异
- v1（无分区）：直接执行 softmax，适合小上下文；使用固定分区大小常量。
- v2（在线 softmax 分区）：支持大上下文，通过 PARTITION_SIZE 划分，先计算每分区 max/logsumexp，再在 reduce 内核中合并；支持 sink 与滑动窗口。

```mermaid
flowchart TD
A["输入: query, key/value 缓存, block_tables, seq_lens"] --> B{"是否启用分区?"}
B --> |否| C["v1: 直接 softmax 计算"]
B --> |是| D["v2: 分区 softmax<br/>计算每分区 max/logsumexp"]
D --> E["reduce 内核合并结果"]
C --> F["输出注意力"]
E --> F
```

**图表来源**
- [constants.py:4-6](file://vllm_metal/metal/constants.py#L4-L6)
- [pagedattention.metal:1126-1250](file://vllm_metal/metal/kernels_v1/pagedattention.metal#L1126-L1250)

**章节来源**
- [constants.py:4-6](file://vllm_metal/metal/constants.py#L4-L6)
- [pagedattention.metal:1126-1250](file://vllm_metal/metal/kernels_v1/pagedattention.metal#L1126-L1250)

## 依赖关系分析
- MetalPagedKVCache 依赖 MLX 数组与 dtype，依赖 TurboQuant 工具进行量化与打包。
- C++/Metal 桥接依赖 nanobind 与 MLX Metal 设备，负责内核编译与参数绑定。
- 策略层依赖配置与设备信息，计算缓存预算与块数，选择后端类型（MHA/MLA/Hybrid）。
- GDNPagedStateCache 与 MLAPagedLatentCache 独立于分页块系统，分别服务于 GDN 与 MLA。

```mermaid
graph TB
Cache["MetalPagedKVCache"] --> MLX["mlx.core"]
Cache --> Turbo["TurboQuant 工具"]
Bridge["_paged_ops"] --> MLX
Bridge --> Metal["Metal 内核"]
Planner["WorkerCachePlanner"] --> Policy["ModelCachePolicy"]
Policy --> Cache
Policy --> GDN["GDNPagedStateCache"]
Policy --> MLA["MLAPagedLatentCache"]
```

**图表来源**
- [cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [turboquant.py:1-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L1-L558)
- [paged_ops.cpp:921-1039](file://vllm_metal/metal/paged_ops.cpp#L921-L1039)
- [cache_policy.py:187-728](file://vllm_metal/v1/cache_policy.py#L187-L728)
- [gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)
- [mla_cache.py:7-42](file://vllm_metal/mlx_backend/mla_cache.py#L7-L42)

**章节来源**
- [cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [turboquant.py:1-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L1-L558)
- [paged_ops.cpp:921-1039](file://vllm_metal/metal/paged_ops.cpp#L921-L1039)
- [cache_policy.py:187-728](file://vllm_metal/v1/cache_policy.py#L187-L728)
- [gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)
- [mla_cache.py:7-42](file://vllm_metal/mlx_backend/mla_cache.py#L7-L42)

## 性能考虑
- 内存布局与访问模式
  - 分页 KV 缓存采用 [num_blocks, block_size, num_kv_heads, head_dim]，head_size 连续，便于向量化加载与减少跨块跳转。
  - reshape_and_cache 通过线程组并行写入，按 token 与 head 维度分块，减少内存竞争。
- 分区与共享内存
  - v2 分区 softmax 将 logits 与输出缓冲区映射到共享内存，减少全局内存带宽压力。
  - 分区大小常量与线程组配置需与 block_size 协调，避免碎片化。
- 量化与带宽
  - TurboQuant 显著降低带宽与显存占用，但增加编码/解码开销；需在延迟与内存占用间权衡。
- 设备内存预算
  - 通过 WorkerCachePlanner 动态计算可用显存，结合模型权重与中间缓冲区 overhead，确定块数与分区策略。

[本节为通用性能指导，不直接分析具体文件]

## 故障排除指南
- 显存不足
  - 现象：计算 num_blocks 时预算为负或过小。
  - 处理：增大 VLLM_METAL_MEMORY_FRACTION，或选择更小/更量化模型；确认 overhead 评估合理。
- TurboQuant 配置错误
  - 现象：head_dim 与 bits 不对齐、位宽不受支持、未启用 paged attention。
  - 处理：确保 head_dim 能被 32 整除，bits 与量化类型在支持集合内，且启用 paged attention。
- dtype 不支持
  - 现象：KV 缓存或 GDN 状态 dtype 非法。
  - 处理：仅使用 float16/bfloat16/float32（KV 缓存）或 float32（GDN 状态）。
- 分区参数不匹配
  - 现象：分区大小与 block_size 不整除，或上下文过长导致分区过多。
  - 处理：调整 VLLM_METAL_PARTITION_SIZE 与 block_size，确保整除关系；必要时降低 max_seq_len。

**章节来源**
- [cache_policy.py:647-728](file://vllm_metal/v1/cache_policy.py#L647-L728)
- [config.py:85-105](file://vllm_metal/config.py#L85-L105)
- [cache.py:135-137](file://vllm_metal/metal_kernel_backend/cache.py#L135-L137)
- [gdn_cache.py:36-38](file://vllm_metal/mlx_backend/gdn_cache.py#L36-L38)

## 结论
本文档系统梳理了 vLLM Metal 后端的 KV 缓存管理：从策略与配置层的预算与块数计算，到 MLX 后端缓存的内存布局与 TurboQuant 压缩，再到 C++/Metal 桥接与内核的高性能执行。MetalPagedKVCache 适用于标准分页注意力，GDNPagedStateCache 适用于 GDN 线性注意力，MLAPagedLatentCache 适用于 MLA。通过合理的分区、量化与内存预算策略，可在 Apple Silicon 上实现高效、可扩展的 KV 缓存管理。