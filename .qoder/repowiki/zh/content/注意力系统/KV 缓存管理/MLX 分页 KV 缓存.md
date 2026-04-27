# MLX 分页 KV 缓存

<cite>
**本文引用的文件**
- [vllm_metal/mlx_backend/gdn_cache.py](file://vllm_metal/mlx_backend/gdn_cache.py)
- [vllm_metal/mlx_backend/mla_cache.py](file://vllm_metal/mlx_backend/mla_cache.py)
- [vllm_metal/metal_kernel_backend/cache.py](file://vllm_metal/metal_kernel_backend/cache.py)
- [vllm_metal/metal_kernel_backend/attention_linear.py](file://vllm_metal/metal_kernel_backend/attention_linear.py)
- [vllm_metal/metal_kernel_backend/paged_attention.py](file://vllm_metal/metal_kernel_backend/paged_attention.py)
- [vllm_metal/paged_attention_backend/mla.py](file://vllm_metal/paged_attention_backend/mla.py)
- [vllm_metal/paged_attention_backend/hybrid.py](file://vllm_metal/paged_attention_backend/hybrid.py)
- [vllm_metal/paged_attention_common.py](file://vllm_metal/paged_attention_common.py)
- [vllm_metal/v1/cache_policy.py](file://vllm_metal/v1/cache_policy.py)
- [vllm_metal/metal_kernel_backend/turboquant.py](file://vllm_metal/metal_kernel_backend/turboquant.py)
- [vllm_metal/paged_attention_backend/protocol.py](file://vllm_metal/paged_attention_backend/protocol.py)
- [tests/test_mla_paged_backend.py](file://tests/test_mla_paged_backend.py)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖关系分析](#依赖关系分析)
7. [性能考量](#性能考量)
8. [故障排除指南](#故障排除指南)
9. [结论](#结论)
10. [附录](#附录)

## 简介
本文面向 MLX 分页 KV 缓存的技术文档，重点解释 GDNPagedStateCache 与 MLX 后端的 MLA 缓存实现差异与适用场景，阐述 MLX 后端的缓存管理策略、内存优化技术（含 TurboQuant）与 Metal 后端的集成方式。文档覆盖缓存的状态管理、块操作接口、性能优化技巧，并提供配置最佳实践与故障排除指南，帮助读者在不同模型（如 MLA、GDN 线性注意力、混合模型）中正确选择与使用分页缓存。

## 项目结构
本仓库围绕“分页注意力”与“缓存后端”两条主线组织代码：
- MLX 后端缓存：GDNPagedStateCache（线性注意力状态）、MLAPagedLatentCache（MLA 潜在向量缓存）
- Metal 后端缓存：MetalPagedKVCache（标准分页 KV 缓存，支持量化）
- 通用上下文与模型修补：PagedAttentionContext、OffsetCache、模型层查找与修补
- 后端选择与预算：ModelCachePolicy、WorkerCachePlanner
- 混合模型支持：HybridPagedAttentionBackend（SDPA + GDN 线性注意力）
- MLA 后端：MLAPagedAttentionBackend（MLX 原生 scatter/gather，非 Metal）

```mermaid
graph TB
subgraph "MLX 后端"
A["GDNPagedStateCache<br/>线性注意力状态池"]
B["MLAPagedLatentCache<br/>MLA 潜在向量缓存"]
end
subgraph "Metal 后端"
C["MetalPagedKVCache<br/>分页 KV 缓存"]
end
subgraph "通用"
D["PagedAttentionContext<br/>上下文元数据"]
E["OffsetCache<br/>RoPE/掩码适配"]
F["ModelCachePolicy<br/>缓存规格/预算"]
G["WorkerCachePlanner<br/>块数预算/初始化"]
end
subgraph "后端实现"
H["MLAPagedAttentionBackend<br/>MLA 后端"]
I["HybridPagedAttentionBackend<br/>混合后端"]
J["MetalKernelPagedAttentionWrapper<br/>Metal SDPA 封装"]
end
A --> I
B --> H
C --> J
D --> H
D --> I
D --> J
F --> G
G --> H
G --> I
G --> J
```

**图表来源**
- [vllm_metal/mlx_backend/gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)
- [vllm_metal/mlx_backend/mla_cache.py:7-42](file://vllm_metal/mlx_backend/mla_cache.py#L7-L42)
- [vllm_metal/metal_kernel_backend/cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [vllm_metal/paged_attention_common.py:35-212](file://vllm_metal/paged_attention_common.py#L35-L212)
- [vllm_metal/v1/cache_policy.py:187-728](file://vllm_metal/v1/cache_policy.py#L187-L728)
- [vllm_metal/paged_attention_backend/mla.py:170-241](file://vllm_metal/paged_attention_backend/mla.py#L170-L241)
- [vllm_metal/paged_attention_backend/hybrid.py:67-234](file://vllm_metal/paged_attention_backend/hybrid.py#L67-L234)
- [vllm_metal/metal_kernel_backend/paged_attention.py:39-179](file://vllm_metal/metal_kernel_backend/paged_attention.py#L39-L179)

**章节来源**
- [vllm_metal/paged_attention_common.py:1-212](file://vllm_metal/paged_attention_common.py#L1-L212)
- [vllm_metal/v1/cache_policy.py:187-728](file://vllm_metal/v1/cache_policy.py#L187-L728)

## 核心组件
- GDNPagedStateCache：为 GDN 线性注意力层维护每请求的固定大小递归状态（卷积缓冲与隐状态矩阵），按层分配 MLX 数组，状态由 GDN 封装器管理，不参与分页块调度。
- MLAPagedLatentCache：为 MLA（GLM/DeepSeek 系列）缓存压缩后的每 token 潜在向量（kv 归一化 + RoPE 过后的 k_pe），布局为 [num_blocks, block_size, latent_dim]，块分配由调度器管理。
- MetalPagedKVCache：为标准分页注意力（SDPA）维护 K/V 缓存，布局为 [num_blocks, block_size, num_kv_heads, head_dim]，支持均匀/异构层形状与 TurboQuant 量化。
- PagedAttentionContext：线程本地上下文，承载 slot_mapping、block_tables、context_lens、offsets 等元数据，供注意力封装器读取。
- ModelCachePolicy/WorkerCachePlanner：根据设备内存与模型规格，计算块大小、预算与后端选择（MLA、SDPA、混合）。

**章节来源**
- [vllm_metal/mlx_backend/gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)
- [vllm_metal/mlx_backend/mla_cache.py:7-42](file://vllm_metal/mlx_backend/mla_cache.py#L7-L42)
- [vllm_metal/metal_kernel_backend/cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [vllm_metal/paged_attention_common.py:35-212](file://vllm_metal/paged_attention_common.py#L35-L212)
- [vllm_metal/v1/cache_policy.py:187-728](file://vllm_metal/v1/cache_policy.py#L187-L728)

## 架构总览
MLX 分页 KV 缓存的运行时路径分为两条：
- MLX 原生路径（MLA）：MLAPagedAttentionWrapper 在每步将新 token 的潜在向量 scatter 写入缓存，再按请求 gather 读取历史潜在向量，计算注意力得分。
- Metal 路径（SDPA）：MetalKernelPagedAttentionWrapper 通过 Metal 内核执行分页注意力，K/V 以块为单位写入/读取，支持量化与滑动窗口。

```mermaid
sequenceDiagram
participant Runner as "模型运行器"
participant Backend as "后端选择"
participant MLA as "MLA 后端"
participant GDN as "GDN 后端"
participant Metal as "Metal SDPA 封装"
participant Ctx as "PagedAttentionContext"
Runner->>Backend : "构建缓存规格/预算"
Backend-->>Runner : "选择 MLA/SDPA/混合"
Runner->>MLA : "initialize(num_blocks)"
Runner->>GDN : "initialize(state_pool)"
Runner->>Metal : "initialize(kv_cache)"
Runner->>Ctx : "prepare_unified(decode/prefill)"
Runner->>MLA : "调用封装注意力"
MLA->>Ctx : "读取 slot_mapping/block_tables"
MLA-->>Runner : "输出注意力结果"
Runner->>GDN : "调用封装注意力"
GDN->>Ctx : "读取 slot_mapping/gdn_slot_mapping"
GDN-->>Runner : "输出注意力结果"
Runner->>Metal : "调用封装注意力"
Metal->>Ctx : "读取 cu_seqlens/block_tables"
Metal-->>Runner : "输出注意力结果"
```

**图表来源**
- [vllm_metal/paged_attention_common.py:155-212](file://vllm_metal/paged_attention_common.py#L155-L212)
- [vllm_metal/paged_attention_backend/mla.py:53-167](file://vllm_metal/paged_attention_backend/mla.py#L53-L167)
- [vllm_metal/metal_kernel_backend/paged_attention.py:75-114](file://vllm_metal/metal_kernel_backend/paged_attention.py#L75-L114)
- [vllm_metal/paged_attention_backend/hybrid.py:167-217](file://vllm_metal/paged_attention_backend/hybrid.py#L167-L217)

## 详细组件分析

### GDNPagedStateCache（GDN 线性注意力状态缓存）
- 设计要点
  - 每层维护两组状态：卷积缓冲 conv_state 与隐状态矩阵 recurrent_state。
  - 每请求占用一个稳定槽位（batch 位置到槽位的映射），状态由 GDN 封装器管理，不参与分页块系统。
  - dtype 校验与内存分配在构造时完成，使用 MLX 数组并强制求值确保 Metal 缓冲区就绪。
- 数据布局
  - conv_state: [max_seqs, conv_kernel_dim - 1, conv_dim]
  - recurrent_state: [max_seqs, num_v_heads, value_head_dim, key_head_dim]（float32 以避免累积溢出）
- 适用场景
  - GDN 线性注意力（如 Qwen3.5 的 GatedDeltaNet 层）。
  - 与 HybridPagedAttentionBackend 集成，与 SDPA 分页缓存共享统一块池。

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
+array[] conv_states
+array[] recurrent_states
}
```

**图表来源**
- [vllm_metal/mlx_backend/gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)

**章节来源**
- [vllm_metal/mlx_backend/gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)
- [vllm_metal/paged_attention_backend/hybrid.py:147-156](file://vllm_metal/paged_attention_backend/hybrid.py#L147-L156)

### MLAPagedLatentCache（MLA 潜在向量缓存）
- 设计要点
  - 每层维护 [num_blocks, block_size, latent_dim] 的潜在向量缓存。
  - latent_dim = kv_lora_rank + qk_rope_head_dim，包含压缩后的 KV 归一化与 RoPE 过后的 k_pe。
  - dtype 校验与内存分配在构造时完成，使用 MLX 数组并强制求值。
- 适用场景
  - MLA（GLM/DeepSeek 系列）模型，注意力前将 KV 压缩为潜在向量再缓存。
  - 与 MLAPagedAttentionWrapper 配合，scatter 写入新 token 潜在，gather 读取历史潜在。

```mermaid
classDiagram
class MLAPagedLatentCache {
+int num_layers
+int latent_dim
+int num_blocks
+int block_size
+Dtype dtype
+array[] latent_caches
}
```

**图表来源**
- [vllm_metal/mlx_backend/mla_cache.py:7-42](file://vllm_metal/mlx_backend/mla_cache.py#L7-L42)

**章节来源**
- [vllm_metal/mlx_backend/mla_cache.py:7-42](file://vllm_metal/mlx_backend/mla_cache.py#L7-L42)
- [vllm_metal/paged_attention_backend/mla.py:23-114](file://vllm_metal/paged_attention_backend/mla.py#L23-L114)

### MetalPagedKVCache（标准分页 KV 缓存）
- 设计要点
  - 支持均匀/异构层形状（每层独立 num_kv_heads/head_dim）。
  - 支持 TurboQuant 量化（K/V 分别量化，支持子 8-bit 位打包与 FWHT 旋转）。
  - 内存占用日志：fp16 K+V 与 TurboQuant 压缩后的 MB 数与压缩比。
- 量化与内存
  - TurboQuant：K 使用对称/非对称量化（支持 q8_0、q5_0、q4_0、int4、int2 等），V 使用 Lloyd-Max + FWHT（支持 q2_0 到 q8_0）。
  - 位打包：子 8-bit 按 8 位对齐打包，减少存储。
- 适用场景
  - 标准分页注意力（SDPA）模型（如 Qwen3、Llama、Mistral 等）。
  - 与 MetalKernelPagedAttentionWrapper 集成，通过 Metal 内核执行注意力。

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
+array[] key_caches
+array[] value_caches
+array[] key_scale_caches
+array[] value_scale_caches
+array[] key_zero_caches
}
```

**图表来源**
- [vllm_metal/metal_kernel_backend/cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [vllm_metal/metal_kernel_backend/turboquant.py:58-82](file://vllm_metal/metal_kernel_backend/turboquant.py#L58-L82)

**章节来源**
- [vllm_metal/metal_kernel_backend/cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [vllm_metal/metal_kernel_backend/turboquant.py:1-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L1-L558)

### PagedAttentionContext（上下文与元数据）
- 设计要点
  - 线程本地存储，包含 slot_mapping、block_tables、context_lens、offsets、cu_seqlens、gdn_slot_mapping 等。
  - prepare_unified 将 decode 与 prefill 请求打包为统一序列，计算 cu_seqlens、slot_mapping、offsets。
- 作用
  - 供 MLX/金属封装器读取，完成 scatter/gather 与块索引计算。

```mermaid
classDiagram
class PagedAttentionContext {
+int[] slot_mapping
+list[] block_tables
+int[] context_lens
+int[] offsets
+int[] cu_seqlens
+int[] gdn_slot_mapping
}
```

**图表来源**
- [vllm_metal/paged_attention_common.py:35-67](file://vllm_metal/paged_attention_common.py#L35-L67)

**章节来源**
- [vllm_metal/paged_attention_common.py:155-212](file://vllm_metal/paged_attention_common.py#L155-L212)

### 后端选择与预算（ModelCachePolicy/WorkerCachePlanner）
- 设计要点
  - 根据模型类型（MLA、SDPA、混合）与配置（turboquant、per-layer 形状）构建 KV 缓存规格。
  - 计算可用 Metal 内存预算、每块字节数、块数，支持 hybrid 模型线性层状态预算扣减。
  - 提供“单序列估计”“PA 容量报告”“STT 名义”三种调度内存上报模式。
- 关键接口
  - build_paged_attention_backend：返回 MLA/SDPA/混合后端实例。
  - get_cache_block_size_bytes：返回每块字节数（含 MLA 与 TurboQuant 特殊处理）。
  - estimate_one_sequence_kv_bytes：估算单条最大长度序列的缓存字节数。

```mermaid
flowchart TD
Start(["开始"]) --> CheckModel["检查模型类型/配置"]
CheckModel --> BuildSpec["构建 KV 规格/Spec"]
BuildSpec --> Budget["计算可用预算/块数"]
Budget --> HybridCheck{"混合模型?"}
HybridCheck --> |是| LinearBudget["扣减线性层状态预算"]
HybridCheck --> |否| SDPABudget["SDPA 预算"]
LinearBudget --> SelectBackend["选择后端"]
SDPABudget --> SelectBackend
SelectBackend --> InitBackend["initialize(num_blocks)"]
InitBackend --> PatchModel["patch_model(model)"]
PatchModel --> End(["完成"])
```

**图表来源**
- [vllm_metal/v1/cache_policy.py:351-474](file://vllm_metal/v1/cache_policy.py#L351-L474)
- [vllm_metal/v1/cache_policy.py:563-603](file://vllm_metal/v1/cache_policy.py#L563-L603)

**章节来源**
- [vllm_metal/v1/cache_policy.py:187-728](file://vllm_metal/v1/cache_policy.py#L187-L728)

### 混合模型后端（HybridPagedAttentionBackend）
- 设计要点
  - SDPA 层：MetalKernelPagedAttentionWrapper + MetalPagedKVCache。
  - GDN 层：GDNPagedAttentionWrapper + GDNPagedStateCache。
  - 统一块池：SDPA 与 GDN 共享块池，需保证 block_size 一致。
  - 层索引映射：full_attention_interval 决定哪些层为 SDPA，其余为 GDN。
- 适用场景
  - Qwen3.5 等模型，部分层使用 SDPA，部分层使用 GDN 线性注意力。

```mermaid
classDiagram
class HybridPagedAttentionBackend {
+int _max_num_seqs
+int _block_size
+Dtype _dtype
+int[] _sdpa_indices
+int[] _linear_indices
+MetalPagedKVCache _kv_cache
+GDNPagedStateCache _state_cache
}
HybridPagedAttentionBackend --> MetalPagedKVCache : "SDPA 层"
HybridPagedAttentionBackend --> GDNPagedStateCache : "GDN 层"
```

**图表来源**
- [vllm_metal/paged_attention_backend/hybrid.py:67-234](file://vllm_metal/paged_attention_backend/hybrid.py#L67-L234)

**章节来源**
- [vllm_metal/paged_attention_backend/hybrid.py:67-234](file://vllm_metal/paged_attention_backend/hybrid.py#L67-L234)

### MLA 后端（MLAPagedAttentionBackend）
- 设计要点
  - MLX 原生实现：不依赖 Metal 内核，使用 MLX scatter/gather。
  - 初始化：创建 MLAPagedLatentCache，patch_model 将注意力模块替换为 MLAPagedAttentionWrapper。
  - warm_up：跳过 Metal 内核预热（MLX JIT 编译在首次使用时进行）。
- 适用场景
  - MLA（GLM/DeepSeek 系列）模型，注意力前将 KV 压缩为潜在向量缓存。

```mermaid
sequenceDiagram
participant B as "MLAPagedAttentionBackend"
participant C as "MLAPagedLatentCache"
participant W as "MLAPagedAttentionWrapper"
participant M as "模型"
B->>B : "initialize(num_blocks)"
B->>C : "创建 latent_caches"
B->>M : "patch_model(model)"
M->>W : "替换注意力模块"
W->>C : "scatter 写入新 token 潜在"
W->>C : "gather 读取历史潜在"
W-->>M : "输出注意力结果"
```

**图表来源**
- [vllm_metal/paged_attention_backend/mla.py:170-241](file://vllm_metal/paged_attention_backend/mla.py#L170-L241)
- [vllm_metal/paged_attention_backend/mla.py:23-167](file://vllm_metal/paged_attention_backend/mla.py#L23-L167)

**章节来源**
- [vllm_metal/paged_attention_backend/mla.py:170-241](file://vllm_metal/paged_attention_backend/mla.py#L170-L241)

### GDN 线性注意力封装（GDNPagedAttentionWrapper）
- 设计要点
  - 将 GDN 模块分解为投影、卷积、归一化、门控与 C++ Metal 批量递归更新。
  - 使用稳定槽位映射（gdn_slot_mapping）访问状态池，避免请求重排导致的状态错位。
  - 内核 dtype 使用 float32 避免累积溢出，输出后转换回输入 dtype。
- 适用场景
  - Qwen3.5 的 GDN 线性注意力层，与 SDPA 分页缓存共享统一块池。

```mermaid
flowchart TD
In(["输入 x"]) --> Proj["投影/拼接 QKV"]
Proj --> Conv["逐请求 Conv1d读取/更新 conv_state"]
Conv --> Split["拆分 Q/K/V + RMS 归一化"]
Split --> Gate["门控 g/beta 计算"]
Gate --> Kernel["C++ Metal 批量递归更新"]
Kernel --> Out(["输出 + 投影"])
```

**图表来源**
- [vllm_metal/metal_kernel_backend/attention_linear.py:34-223](file://vllm_metal/metal_kernel_backend/attention_linear.py#L34-L223)

**章节来源**
- [vllm_metal/metal_kernel_backend/attention_linear.py:34-223](file://vllm_metal/metal_kernel_backend/attention_linear.py#L34-L223)

## 依赖关系分析
- 后端协议
  - PagedAttentionBackend 为后端统一接口，MLA、SDPA、混合后端均实现该协议。
- 模型修补
  - 通过 find_layers/find_attn_attr 定位注意力模块，替换为对应封装器。
- 量化与内存
  - TurboQuant 仅用于 SDPA 层，MLA 不支持 TurboQuant。
  - 混合模型中，SDPA 层可启用 TurboQuant，线性层使用固定大小状态池。

```mermaid
graph TB
P["PagedAttentionBackend 协议"] --> MLA["MLA 后端"]
P --> SDPA["SDPA 后端"]
P --> HYB["混合后端"]
MLA --> MLACache["MLAPagedLatentCache"]
SDPA --> MetalCache["MetalPagedKVCache"]
HYB --> MetalCache
HYB --> GDNCache["GDNPagedStateCache"]
MLACache --> Ctx["PagedAttentionContext"]
MetalCache --> Ctx
GDNCache --> Ctx
```

**图表来源**
- [vllm_metal/paged_attention_backend/protocol.py:7-13](file://vllm_metal/paged_attention_backend/protocol.py#L7-L13)
- [vllm_metal/paged_attention_backend/mla.py:170-241](file://vllm_metal/paged_attention_backend/mla.py#L170-L241)
- [vllm_metal/paged_attention_backend/hybrid.py:67-234](file://vllm_metal/paged_attention_backend/hybrid.py#L67-L234)
- [vllm_metal/metal_kernel_backend/cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [vllm_metal/mlx_backend/gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)

**章节来源**
- [vllm_metal/paged_attention_backend/protocol.py:7-13](file://vllm_metal/paged_attention_backend/protocol.py#L7-L13)
- [vllm_metal/paged_attention_backend/mla.py:170-241](file://vllm_metal/paged_attention_backend/mla.py#L170-L241)
- [vllm_metal/paged_attention_backend/hybrid.py:67-234](file://vllm_metal/paged_attention_backend/hybrid.py#L67-L234)

## 性能考量
- 内存预算与块数
  - 使用 WorkerCachePlanner 根据设备内存上限、模型内存与开销计算可用预算与块数，确保满足最小块数阈值。
  - 混合模型需从预算中扣减线性层状态池占用（按最大并发请求数 × 每槽字节数）。
- TurboQuant 压缩
  - SDPA 层可显著降低 KV 存储与带宽占用，压缩比取决于 head_dim、量化位宽与分组大小。
  - 需满足 head_dim 能被 32 整除与 FWHT 支持的维度集合。
- MLA 散集性能
  - MLX 原生 scatter/gather 无需 Metal 内核，避免内核启动开销，适合 MLA 的潜在向量布局。
- 状态池与批处理
  - GDN 线性注意力通过 C++ Metal 批量递归更新，减少 Python 循环开销，提高吞吐。
- dtype 选择
  - 线性注意力状态使用 float32 避免累积溢出，MLA/SDPA 可使用 float16/bfloat16 节省内存。

[本节为通用性能建议，不直接分析具体文件]

## 故障排除指南
- 初始化顺序错误
  - 现象：调用 initialize 之前访问 num_blocks/warm_up/patch_model 抛出异常。
  - 处理：确保先 initialize 再 patch_model，或在 patch_model 前检查缓存是否已初始化。
- dtype 不支持
  - 现象：构造 GDNPagedStateCache/MLAPagedLatentCache/MetalPagedKVCache 时 dtype 非法。
  - 处理：仅支持 float16/bfloat16/float32（MLX）或 int8/uint8（量化）。
- TurboQuant 配置错误
  - 现象：head_dim 不满足 32 整除或维度不在 FWHT 支持集合；或混合/MLA 模型启用 TurboQuant。
  - 处理：调整 head_dim 或禁用 TurboQuant；混合模型仅 SDPA 层支持 TurboQuant。
- 上下文缺失
  - 现象：MLA/GDN 封装器在无 PagedAttentionContext 时抛出错误。
  - 处理：确保在 forward 前调用 prepare_unified 并在完成后 clear_context。
- 混合模型块大小不一致
  - 现象：SDPA 与 GDN 层块大小不一致导致统一块池分配失败。
  - 处理：确保两者 block_size 一致。

**章节来源**
- [vllm_metal/paged_attention_backend/mla.py:89-118](file://vllm_metal/paged_attention_backend/mla.py#L89-L118)
- [vllm_metal/metal_kernel_backend/cache.py:69-97](file://vllm_metal/metal_kernel_backend/cache.py#L69-L97)
- [vllm_metal/v1/cache_policy.py:661-694](file://vllm_metal/v1/cache_policy.py#L661-L694)
- [vllm_metal/paged_attention_common.py:155-212](file://vllm_metal/paged_attention_common.py#L155-L212)

## 结论
- GDNPagedStateCache 与 MLAPagedLatentCache 分别服务于 GDN 线性注意力与 MLA 模型的缓存需求，前者按请求固定大小状态池，后者按分页块缓存压缩后的潜在向量。
- MetalPagedKVCache 为 SDPA 模型提供高性能分页 KV 缓存，支持异构层形状与 TurboQuant 量化。
- 混合模型通过统一块池与层索引映射，实现 SDPA 与 GDN 的协同运行。
- 通过 ModelCachePolicy/WorkerCachePlanner 的预算与规格构建，可为不同模型与配置选择最优缓存策略，并在运行时进行 warm_up 与 patch 操作。

[本节为总结性内容，不直接分析具体文件]

## 附录

### 配置最佳实践
- 选择后端
  - MLA 模型：优先使用 MLAPagedAttentionBackend，避免 Metal 内核依赖。
  - SDPA 模型：优先使用 MetalKernelPagedAttentionWrapper + MetalPagedKVCache。
  - 混合模型：使用 HybridPagedAttentionBackend，确保 SDPA 与 GDN 层 block_size 一致。
- TurboQuant
  - SDPA 层可启用，以降低 KV 存储与带宽占用；MLA 与混合模型不支持。
  - head_dim 必须满足 32 整除与 FWHT 支持维度集合。
- dtype 与内存
  - 优先使用 float16/bfloat16；线性注意力状态使用 float32。
  - 合理设置 VLLM_METAL_MEMORY_FRACTION，确保分页缓存预算充足。
- 批处理与上下文
  - 使用 prepare_unified 统一 decode/prefill 请求，确保 cu_seqlens、slot_mapping、offsets 正确。
  - 混合模型中，为 GDN 层提供稳定槽位映射（gdn_slot_mapping）。

[本节为通用配置建议，不直接分析具体文件]

### 测试参考
- MLA 后端测试覆盖缓存形状、dtype 校验、后端协议实现、模型修补与 paged 路径输出形状等。
- 可参考测试文件验证缓存初始化、scatter/gather 行为与因果掩码正确性。

**章节来源**
- [tests/test_mla_paged_backend.py:1-419](file://tests/test_mla_paged_backend.py#L1-L419)