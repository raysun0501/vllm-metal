# 混合注意力（Hybrid）

<cite>
**本文引用的文件**
- [hybrid.py](file://vllm_metal/paged_attention_backend/hybrid.py)
- [mha.py](file://vllm_metal/paged_attention_backend/mha.py)
- [mla.py](file://vllm_metal/paged_attention_backend/mla.py)
- [protocol.py](file://vllm_metal/paged_attention_backend/protocol.py)
- [attention_sdpa.py](file://vllm_metal/metal_kernel_backend/attention_sdpa.py)
- [attention_linear.py](file://vllm_metal/metal_kernel_backend/attention_linear.py)
- [cache.py](file://vllm_metal/metal_kernel_backend/cache.py)
- [gdn_cache.py](file://vllm_metal/mlx_backend/gdn_cache.py)
- [paged_attention_common.py](file://vllm_metal/paged_attention_common.py)
- [cache_policy.py](file://vllm_metal/v1/cache_policy.py)
- [model_lifecycle.py](file://vllm_metal/v1/model_lifecycle.py)
- [model_runner.py](file://vllm_metal/v1/model_runner.py)
- [gdn_linear_attention.metal](file://vllm_metal/metal/kernels_v2/gdn_linear_attention.metal)
- [paged_ops.cpp](file://vllm_metal/metal/paged_ops.cpp)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖分析](#依赖分析)
7. [性能考量](#性能考量)
8. [故障排查指南](#故障排查指南)
9. [结论](#结论)
10. [附录](#附录)

## 简介
本文件为混合注意力（Hybrid）后端的技术文档，聚焦于如何在同一个模型中融合标准的缩放点积注意力（MHA，SDPA）与线性注意力（MLA，Gated DeltaNet，GDN）两种路径，实现按层自适应的注意力计算策略。混合注意力后端通过“按层间隔切换”的机制，将部分层配置为使用 Metal 内核的分页 KV 缓存（SDPA 路径），另一部分层配置为使用 MLX 原生状态管理的线性注意力（GDN 路径）。该策略在保持高吞吐与低延迟的同时，兼顾长上下文与高内存效率。

## 项目结构
与混合注意力相关的核心代码分布在以下模块：
- 后端与协议：hybrid.py、mha.py、mla.py、protocol.py
- Metal 内核与包装：attention_sdpa.py、attention_linear.py、cache.py、gdn_cache.py、gdn_linear_attention.metal、paged_ops.cpp
- 通用分页注意力：paged_attention_common.py
- 运行期集成：cache_policy.py、model_lifecycle.py、model_runner.py

```mermaid
graph TB
subgraph "后端与协议"
H["HybridPagedAttentionBackend<br/>hybrid.py"]
MHA["MHAPagedAttentionBackend<br/>mha.py"]
MLA["MLAPagedAttentionBackend<br/>mla.py"]
Proto["PagedAttentionBackend 协议<br/>protocol.py"]
end
subgraph "Metal 内核与包装"
SDPA["SDPA 分类/前向<br/>attention_sdpa.py"]
GDNW["GDN 包装器<br/>attention_linear.py"]
MKC["MetalPagedKVCache<br/>cache.py"]
GDNState["GDNPagedStateCache<br/>gdn_cache.py"]
Kernel["gdn_linear_attention.metal"]
Cpp["paged_ops.cpp"]
end
subgraph "通用"
Common["PagedAttentionContext 等<br/>paged_attention_common.py"]
end
subgraph "运行期集成"
CP["CachePolicy 构建后端<br/>cache_policy.py"]
ML["模型生命周期/参数<br/>model_lifecycle.py"]
MR["ModelRunner 调度<br/>model_runner.py"]
end
H --> SDPA
H --> GDNW
H --> MKC
H --> GDNState
SDPA --> MKC
GDNW --> GDNState
SDPA --> Kernel
GDNW --> Cpp
H --> Common
CP --> H
ML --> H
MR --> H
```

**图示来源**
- [hybrid.py:1-234](file://vllm_metal/paged_attention_backend/hybrid.py#L1-L234)
- [mha.py:1-137](file://vllm_metal/paged_attention_backend/mha.py#L1-L137)
- [mla.py:1-241](file://vllm_metal/paged_attention_backend/mla.py#L1-L241)
- [protocol.py:1-13](file://vllm_metal/paged_attention_backend/protocol.py#L1-L13)
- [attention_sdpa.py:1-545](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L1-L545)
- [attention_linear.py:1-223](file://vllm_metal/metal_kernel_backend/attention_linear.py#L1-L223)
- [cache.py:1-250](file://vllm_metal/metal_kernel_backend/cache.py#L1-L250)
- [gdn_cache.py:1-59](file://vllm_metal/mlx_backend/gdn_cache.py#L1-L59)
- [gdn_linear_attention.metal:1-124](file://vllm_metal/metal/kernels_v2/gdn_linear_attention.metal#L1-L124)
- [paged_ops.cpp:848-883](file://vllm_metal/metal/paged_ops.cpp#L848-L883)
- [paged_attention_common.py:1-212](file://vllm_metal/paged_attention_common.py#L1-L212)
- [cache_policy.py:396-432](file://vllm_metal/v1/cache_policy.py#L396-L432)
- [model_lifecycle.py:316-335](file://vllm_metal/v1/model_lifecycle.py#L316-L335)
- [model_runner.py:1-200](file://vllm_metal/v1/model_runner.py#L1-L200)

**章节来源**
- [hybrid.py:1-234](file://vllm_metal/paged_attention_backend/hybrid.py#L1-L234)
- [mha.py:1-137](file://vllm_metal/paged_attention_backend/mha.py#L1-L137)
- [mla.py:1-241](file://vllm_metal/paged_attention_backend/mla.py#L1-L241)
- [protocol.py:1-13](file://vllm_metal/paged_attention_backend/protocol.py#L1-L13)
- [attention_sdpa.py:1-545](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L1-L545)
- [attention_linear.py:1-223](file://vllm_metal/metal_kernel_backend/attention_linear.py#L1-L223)
- [cache.py:1-250](file://vllm_metal/metal_kernel_backend/cache.py#L1-L250)
- [gdn_cache.py:1-59](file://vllm_metal/mlx_backend/gdn_cache.py#L1-L59)
- [gdn_linear_attention.metal:1-124](file://vllm_metal/metal/kernels_v2/gdn_linear_attention.metal#L1-L124)
- [paged_ops.cpp:848-883](file://vllm_metal/metal/paged_ops.cpp#L848-L883)
- [paged_attention_common.py:1-212](file://vllm_metal/paged_attention_common.py#L1-L212)
- [cache_policy.py:396-432](file://vllm_metal/v1/cache_policy.py#L396-L432)
- [model_lifecycle.py:316-335](file://vllm_metal/v1/model_lifecycle.py#L316-L335)
- [model_runner.py:1-200](file://vllm_metal/v1/model_runner.py#L1-L200)

## 核心组件
- 混合注意力后端（HybridPagedAttentionBackend）
  - 负责按层分类 SDPA 与线性注意力层，分别绑定 Metal KV 缓存与 MLX 状态缓存，并在模型中进行包装与替换。
  - 支持 TurboQuant（仅 SDPA 层）以降低 KV 缓存带宽与内存占用。
- SDPA 后端与内核
  - 提供 SDPA 分类器与前向实现，支持 MHA/GQA/MQA、RoPE、可变 head_dim、滑动窗口、TurboQuant 等。
  - Metal 内核通过分页块表与块大小翻译实现高效读写。
- 线性注意力（GDN）后端与内核
  - 通过 MLX 包装器将 GDN 前向分解为投影、卷积、归一化、门控与批处理递推更新，递推更新由 C++/Metal 内核执行。
  - 状态缓存为每请求固定大小的卷积缓冲与隐状态矩阵。
- 通用上下文与分页元数据
  - 通过线程局部上下文传递 slot_mapping、block_tables、cu_seqlens、offsets 等，统一支持混合模型的调度与包装。
- 运行期集成
  - CachePolicy 根据配置与模型参数构建 Hybrid 后端；ModelLifecycle 解析混合模型的层间隔与线性层参数；ModelRunner 协调调度与 patch 模型。

**章节来源**
- [hybrid.py:67-234](file://vllm_metal/paged_attention_backend/hybrid.py#L67-L234)
- [attention_sdpa.py:48-67](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L48-L67)
- [attention_sdpa.py:330-545](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L330-L545)
- [attention_linear.py:25-31](file://vllm_metal/metal_kernel_backend/attention_linear.py#L25-L31)
- [attention_linear.py:34-223](file://vllm_metal/metal_kernel_backend/attention_linear.py#L34-L223)
- [cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)
- [paged_attention_common.py:35-212](file://vllm_metal/paged_attention_common.py#L35-L212)
- [cache_policy.py:396-432](file://vllm_metal/v1/cache_policy.py#L396-L432)
- [model_lifecycle.py:316-335](file://vllm_metal/v1/model_lifecycle.py#L316-L335)
- [model_runner.py:177-200](file://vllm_metal/v1/model_runner.py#L177-L200)

## 架构总览
混合注意力后端在“按层间隔切换”的策略下，将模型的若干层作为 SDPA 层（使用 Metal 内核 + 分页 KV 缓存），其余层作为线性注意力层（使用 MLX 原生状态 + C++/Metal 递推内核）。运行期通过统一的上下文与块表，将 SDPA 与线性注意力层在同一个前向中协同调度。

```mermaid
sequenceDiagram
participant Runner as "ModelRunner<br/>model_runner.py"
participant Policy as "CachePolicy<br/>cache_policy.py"
participant Hybrid as "HybridBackend<br/>hybrid.py"
participant SDPA as "SDPA 包装器<br/>attention_sdpa.py"
participant GDN as "GDN 包装器<br/>attention_linear.py"
participant MKC as "MetalKVCache<br/>cache.py"
participant GDNState as "GDNPagedStateCache<br/>gdn_cache.py"
participant Ctx as "PagedAttentionContext<br/>paged_attention_common.py"
Runner->>Policy : 构建后端根据配置与模型参数
Policy-->>Runner : 返回 HybridPagedAttentionBackend
Runner->>Hybrid : initialize(num_blocks)
Hybrid->>MKC : 创建 SDPA KV 缓存
Hybrid->>GDNState : 创建线性层状态缓存
Runner->>Hybrid : patch_model(model)
Hybrid->>Hybrid : 分类 SDPA 与线性层索引
Hybrid->>SDPA : 包装 SDPA 层Metal 内核
Hybrid->>GDN : 包装线性层MLX + C++ 递推
Runner->>Ctx : prepare_unified(...)
Runner->>Hybrid : 前向调用统一调度
Hybrid-->>Runner : 输出结果
```

**图示来源**
- [model_runner.py:177-200](file://vllm_metal/v1/model_runner.py#L177-L200)
- [cache_policy.py:396-432](file://vllm_metal/v1/cache_policy.py#L396-L432)
- [hybrid.py:134-217](file://vllm_metal/paged_attention_backend/hybrid.py#L134-L217)
- [attention_sdpa.py:48-67](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L48-L67)
- [attention_linear.py:25-31](file://vllm_metal/metal_kernel_backend/attention_linear.py#L25-L31)
- [cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)
- [paged_attention_common.py:155-212](file://vllm_metal/paged_attention_common.py#L155-L212)

## 详细组件分析

### 混合注意力后端（HybridPagedAttentionBackend）
- 层分类与索引
  - 通过“全注意力间隔（full_attention_interval）”将层按序号分组：每隔 N 层为 SDPA 层，其余为线性层。
  - 生成 SDPA 与线性层的索引映射，用于后续缓存索引与包装。
- 缓存初始化
  - SDPA 层：创建 MetalPagedKVCache，支持 TurboQuant（仅 K/V 量化，不包含线性层状态）。
  - 线性层：创建 GDNPagedStateCache，为每请求分配固定大小的卷积缓冲与隐状态矩阵。
- 模型包装（patch_model）
  - 遍历模型层，识别注意力模块：
    - SDPA：若已是 MetalKernelPagedAttentionWrapper，则刷新缓存引用；否则用 MetalKernelPagedAttentionWrapper 包装。
    - 线性注意力：若已是 GDNPagedAttentionWrapper，则刷新状态缓存引用；否则用 GDNPagedAttentionWrapper 包装。
  - 通过 is_sdpa 与 is_linear_attention 判定模块类型，避免误判。
- 预热与查询
  - warm_up 调用共享的 warm_up_paged_cache，触发 Metal 内核编译。
  - 提供 kv_cache 与 state_cache 属性访问。

```mermaid
classDiagram
class HybridPagedAttentionBackend {
+initialize(num_blocks)
+patch_model(model) int
+warm_up() void
+num_blocks() int
+kv_cache MetalPagedKVCache
+state_cache GDNPagedStateCache
-_sdpa_indices list[int]
-_linear_indices list[int]
}
class MetalPagedKVCache {
+num_layers int
+num_blocks int
+block_size int
+dtype
+turboquant bool
+kv_heads_per_layer list[int]
+head_dim_per_layer list[int]
+sliding_window_per_layer list[int]
}
class GDNPagedStateCache {
+num_layers int
+max_seqs int
+conv_kernel_dim int
+conv_dim int
+num_v_heads int
+value_head_dim int
+key_head_dim int
+dtype
}
HybridPagedAttentionBackend --> MetalPagedKVCache : "SDPA 层缓存"
HybridPagedAttentionBackend --> GDNPagedStateCache : "线性层缓存"
```

**图示来源**
- [hybrid.py:67-234](file://vllm_metal/paged_attention_backend/hybrid.py#L67-L234)
- [cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)

**章节来源**
- [hybrid.py:117-166](file://vllm_metal/paged_attention_backend/hybrid.py#L117-L166)
- [hybrid.py:167-217](file://vllm_metal/paged_attention_backend/hybrid.py#L167-L217)
- [hybrid.py:219-234](file://vllm_metal/paged_attention_backend/hybrid.py#L219-L234)

### SDPA 路径（MHA）
- 分类与前向
  - is_sdpa 通过检查 q_proj、k_proj、o_proj 与 v_proj 或 use_k_eq_v 判定是否为 SDPA。
  - sdpa_forward 完成投影、归一化、RoPE、块表翻译、KV 写入（支持 TurboQuant）与 Metal 内核调用，最后输出经 o_proj 变换。
- 可变 head_dim 与滑动窗口
  - pad_qkv_to_cache_head_dim 与 truncate_padded_output 处理不同层 head_dim 的差异。
  - 每层可配置 sliding_window_per_layer。
- 块大小翻译
  - _build_block_tables 将 vLLM 的大块大小翻译为内核支持的小块大小，零拷贝重排缓存。

```mermaid
flowchart TD
Start(["进入 sdpa_forward"]) --> Proj["投影/归一化/RoPE"]
Proj --> Pad{"是否需要 head_dim 对齐?"}
Pad --> |是| PadKV["零填充到缓存 head_dim"]
Pad --> |否| QKV["保持原状"]
PadKV --> QKV
QKV --> BlockTbl["构建块表必要时翻译"]
BlockTbl --> WriteKV{"是否 YOCO 共享 KV?"}
WriteKV --> |是| SkipWrite["跳过写入，复用参考层 KV"]
WriteKV --> |否| Scatter["散列写入 KV 缓存"]
Scatter --> Kernel["调用 paged_attention_primitive"]
SkipWrite --> Kernel
Kernel --> Trunc{"是否需要截断 padding?"}
Trunc --> |是| Slice["截断回实际 head_dim"]
Trunc --> |否| Keep["保持原状"]
Slice --> Gate["可选门控"]
Keep --> Gate
Gate --> Out["o_proj 输出"]
Out --> End(["返回"])
```

**图示来源**
- [attention_sdpa.py:330-545](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L330-L545)
- [attention_sdpa.py:85-122](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L85-L122)
- [attention_sdpa.py:244-325](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L244-L325)

**章节来源**
- [attention_sdpa.py:48-67](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L48-L67)
- [attention_sdpa.py:330-545](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L330-L545)
- [mha.py:23-58](file://vllm_metal/paged_attention_backend/mha.py#L23-L58)

### 线性注意力路径（GDN）
- 包装器逻辑
  - is_linear_attention 通过存在 conv1d 且不存在 q_proj 判定线性注意力。
  - GDNPagedAttentionWrapper 将 GDN 前向分解为：投影、卷积、Q/K/V 分割与归一化、门控、批处理递推更新（C++/Metal 内核）、输出归一化与投影。
- 递推内核
  - C++/Metal 内核 gdn_linear_attention 接收 q/k/v/g/beta、cu_seqlens、slot_mapping 与状态池，执行按请求的递推更新。
  - 内核模板实例化支持 float、half、bfloat16。

```mermaid
sequenceDiagram
participant Layer as "GDN 包装器<br/>attention_linear.py"
participant Conv as "卷积/状态管理"
participant Norm as "归一化/门控"
participant Kernel as "gdn_linear_attention.metal"
participant State as "GDNPagedStateCache"
Layer->>Conv : 混合投影 + 卷积每请求
Conv->>State : 读取/写入卷积状态与递推状态
Conv-->>Norm : Q/K/V + 归一化 + 门控
Norm->>Kernel : 批处理递推更新q/k/v/g/beta, cu_seqlens, slot_mapping
Kernel->>State : 原位更新递推状态
Kernel-->>Layer : 输出归一化 + 投影
```

**图示来源**
- [attention_linear.py:34-223](file://vllm_metal/metal_kernel_backend/attention_linear.py#L34-L223)
- [gdn_linear_attention.metal:1-124](file://vllm_metal/metal/kernels_v2/gdn_linear_attention.metal#L1-L124)
- [paged_ops.cpp:848-883](file://vllm_metal/metal/paged_ops.cpp#L848-L883)
- [gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)

**章节来源**
- [attention_linear.py:25-31](file://vllm_metal/metal_kernel_backend/attention_linear.py#L25-L31)
- [attention_linear.py:61-223](file://vllm_metal/metal_kernel_backend/attention_linear.py#L61-L223)
- [gdn_linear_attention.metal:1-124](file://vllm_metal/metal/kernels_v2/gdn_linear_attention.metal#L1-L124)
- [paged_ops.cpp:848-883](file://vllm_metal/metal/paged_ops.cpp#L848-L883)

### 运行期集成与配置
- CachePolicy 构建后端
  - 根据是否启用 TurboQuant，决定 SDPA 层是否使用量化 KV 缓存。
  - 传入 num_layers、full_attention_interval、max_num_seqs、SDPA 与线性层维度、块大小与 dtype。
- 模型生命周期
  - 解析混合模型参数：full_attention_interval、线性层 num_k/v 头数与 head_dim、conv 维度等。
- ModelRunner 协调
  - 调用后端 initialize 与 patch_model，统一 prepare_unified 生成上下文，调度 decode/prefill。

```mermaid
graph TB
CP["CachePolicy<br/>cache_policy.py"] --> |构建| Hybrid["HybridBackend"]
ML["ModelLifecycle<br/>model_lifecycle.py"] --> |解析参数| Hybrid
MR["ModelRunner<br/>model_runner.py"] --> |initialize/patch| Hybrid
MR --> |prepare_unified| Common["PagedAttentionContext"]
Hybrid --> |包装| SDPA["SDPA 包装器"]
Hybrid --> |包装| GDN["GDN 包装器"]
```

**图示来源**
- [cache_policy.py:396-432](file://vllm_metal/v1/cache_policy.py#L396-L432)
- [model_lifecycle.py:316-335](file://vllm_metal/v1/model_lifecycle.py#L316-L335)
- [model_runner.py:177-200](file://vllm_metal/v1/model_runner.py#L177-L200)
- [paged_attention_common.py:155-212](file://vllm_metal/paged_attention_common.py#L155-L212)

**章节来源**
- [cache_policy.py:396-432](file://vllm_metal/v1/cache_policy.py#L396-L432)
- [model_lifecycle.py:316-335](file://vllm_metal/v1/model_lifecycle.py#L316-L335)
- [model_runner.py:177-200](file://vllm_metal/v1/model_runner.py#L177-L200)

## 依赖分析
- 混合后端依赖
  - SDPA：is_sdpa、sdpa_forward、MetalPagedKVCache、TurboQuant（量化参数与内核调用）。
  - 线性注意力：is_linear_attention、GDNPagedAttentionWrapper、GDNPagedStateCache、gdn_linear_attention.metal、paged_ops.cpp。
- 协议与通用
  - PagedAttentionBackend 协议约束 initialize/patch/warm_up/num_blocks。
  - PagedAttentionContext 提供统一的上下文元数据。
- 运行期耦合
  - CachePolicy 与 ModelLifecycle 为后端提供参数与配置。
  - ModelRunner 负责调度与上下文准备。

```mermaid
graph TB
Proto["PagedAttentionBackend<br/>protocol.py"] --> H["HybridBackend"]
H --> SDPA["attention_sdpa.py"]
H --> GDN["attention_linear.py"]
SDPA --> MKC["cache.py"]
GDN --> GDNState["gdn_cache.py"]
SDPA --> Kernel["gdn_linear_attention.metal"]
GDN --> Cpp["paged_ops.cpp"]
H --> Common["paged_attention_common.py"]
CP["cache_policy.py"] --> H
ML["model_lifecycle.py"] --> H
MR["model_runner.py"] --> H
```

**图示来源**
- [protocol.py:7-13](file://vllm_metal/paged_attention_backend/protocol.py#L7-L13)
- [hybrid.py:20-31](file://vllm_metal/paged_attention_backend/hybrid.py#L20-L31)
- [attention_sdpa.py:330-545](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L330-L545)
- [attention_linear.py:34-223](file://vllm_metal/metal_kernel_backend/attention_linear.py#L34-L223)
- [cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)
- [gdn_linear_attention.metal:1-124](file://vllm_metal/metal/kernels_v2/gdn_linear_attention.metal#L1-L124)
- [paged_ops.cpp:848-883](file://vllm_metal/metal/paged_ops.cpp#L848-L883)
- [paged_attention_common.py:35-212](file://vllm_metal/paged_attention_common.py#L35-L212)
- [cache_policy.py:396-432](file://vllm_metal/v1/cache_policy.py#L396-L432)
- [model_lifecycle.py:316-335](file://vllm_metal/v1/model_lifecycle.py#L316-L335)
- [model_runner.py:177-200](file://vllm_metal/v1/model_runner.py#L177-L200)

**章节来源**
- [protocol.py:7-13](file://vllm_metal/paged_attention_backend/protocol.py#L7-L13)
- [hybrid.py:20-31](file://vllm_metal/paged_attention_backend/hybrid.py#L20-L31)
- [paged_attention_common.py:35-212](file://vllm_metal/paged_attention_common.py#L35-L212)

## 性能考量
- 按层间隔切换的优势
  - 将计算密集的全注意力层集中在 SDPA 路径，利用 Metal 内核与分页 KV 缓存的高吞吐；将长上下文与递推特性层放入线性注意力路径，避免 O(L^2) 复杂度。
- TurboQuant（SDPA 层）
  - 通过 K/V 量化与打包降低 KV 缓存带宽与内存占用，适合大头维与长上下文。
- 块大小与块表翻译
  - vLLM 块大小可大于内核支持的块大小，通过“块表翻译”将大块展开为多个小块，零拷贝重排缓存，减少碎片与提升缓存命中。
- 递推内核（线性注意力）
  - 将昂贵的递推更新批量化并由 C++/Metal 内核执行，避免 Python 循环开销，同时保持每请求固定大小状态。
- 预热与编译
  - warm_up_paged_cache 触发 Metal 内核编译，避免首次请求的编译延迟。

**章节来源**
- [attention_sdpa.py:73-122](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L73-L122)
- [attention_sdpa.py:480-545](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L480-L545)
- [cache.py:69-98](file://vllm_metal/metal_kernel_backend/cache.py#L69-L98)
- [mha.py:23-58](file://vllm_metal/paged_attention_backend/mha.py#L23-L58)
- [attention_linear.py:162-223](file://vllm_metal/metal_kernel_backend/attention_linear.py#L162-L223)

## 故障排查指南
- Metal 内核语言版本不兼容
  - warm_up_paged_cache 捕获 Metal 编译错误并提示 macOS 版本不兼容，需升级系统或使用兼容内核。
- 缓存未初始化
  - 若在 initialize 之前访问 kv_cache 或 state_cache，将抛出异常；确保先调用 initialize。
- 线性注意力上下文缺失
  - GDN 包装器要求上下文包含 cu_seqlens；若缺失将抛出异常。
- 块大小不支持
  - 当 vLLM 块大小不被内核支持时，_pick_kernel_block_size 抛出异常；需调整块大小或对齐策略。
- TurboQuant 参数不合法
  - k_quant/v_quant 不在支持集合或 head_dim 不满足要求时，MetalPagedKVCache 构造函数抛出异常。

**章节来源**
- [mha.py:31-58](file://vllm_metal/paged_attention_backend/mha.py#L31-L58)
- [hybrid.py:129-133](file://vllm_metal/paged_attention_backend/hybrid.py#L129-L133)
- [attention_linear.py:78-81](file://vllm_metal/metal_kernel_backend/attention_linear.py#L78-L81)
- [attention_sdpa.py:73-83](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L73-L83)
- [cache.py:69-98](file://vllm_metal/metal_kernel_backend/cache.py#L69-L98)

## 结论
混合注意力后端通过“按层间隔切换”的策略，将 SDPA 与线性注意力的优势结合：SDPA 层利用 Metal 内核与分页 KV 缓存实现高吞吐，线性注意力层利用递推更新与固定状态实现长上下文与高内存效率。配合 TurboQuant、块表翻译与统一上下文，混合后端在性能与资源占用之间取得良好平衡。运行期由 CachePolicy 与 ModelLifecycle 提供参数与配置，ModelRunner 负责调度与上下文准备，形成完整的端到端流水线。

## 附录

### 混合模式配置参数
- 模型级参数
  - full_attention_interval：全注意力层的间隔（按层序号每隔 N 层为 SDPA 层）。
  - linear_num_k_heads / linear_num_v_heads / linear_key_head_dim / linear_value_head_dim：线性层的头数与维度。
  - linear_conv_kernel_dim / linear_conv_dim：线性层卷积核维度与卷积输出维度。
- 后端级参数
  - num_layers / num_kv_heads / head_dim：SDPA 层的层数、KV 头数与头维。
  - block_size / dtype：块大小与数据类型。
  - turboquant / k_quant / v_quant：SDPA 层是否启用 TurboQuant 及量化参数。
- 运行期参数
  - max_num_seqs：最大并发请求数（用于线性层状态缓存）。
  - sliding_window_per_layer：每层滑动窗口（SDPA 层）。

**章节来源**
- [cache_policy.py:396-432](file://vllm_metal/v1/cache_policy.py#L396-L432)
- [model_lifecycle.py:316-335](file://vllm_metal/v1/model_lifecycle.py#L316-L335)
- [hybrid.py:74-116](file://vllm_metal/paged_attention_backend/hybrid.py#L74-L116)

### 适用场景分析
- SDPA 层（全注意力）
  - 适合中短上下文、需要高吞吐与低延迟的层。
  - 支持 GQA/MQA、RoPE、可变 head_dim、滑动窗口。
- 线性注意力层（递推）
  - 适合长上下文、需要线性复杂度与固定状态占用的层。
  - 适合 Gated DeltaNet（GDN）等线性注意力架构。

**章节来源**
- [attention_sdpa.py:15-26](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L15-L26)
- [attention_linear.py:25-32](file://vllm_metal/metal_kernel_backend/attention_linear.py#L25-L32)

### 性能调优方法
- 合理设置 full_attention_interval：在计算与内存之间权衡，避免过多 SDPA 层导致 KV 缓存压力过大。
- 启用 TurboQuant（SDPA 层）：在满足精度前提下降低 KV 带宽与内存占用。
- 调整块大小与对齐：确保块大小可被内核支持，必要时使用块表翻译。
- 预热内核：在首次请求前调用 warm_up，避免编译延迟。
- 控制并发请求数：max_num_seqs 与线性层状态缓存大小成正比，需与内存预算匹配。

**章节来源**
- [attention_sdpa.py:73-122](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L73-L122)
- [cache.py:69-98](file://vllm_metal/metal_kernel_backend/cache.py#L69-L98)
- [mha.py:23-58](file://vllm_metal/paged_attention_backend/mha.py#L23-L58)
- [hybrid.py:158-165](file://vllm_metal/paged_attention_backend/hybrid.py#L158-L165)

### 使用示例与最佳实践
- 使用示例（路径引用）
  - 构建混合后端：[cache_policy.py:396-432](file://vllm_metal/v1/cache_policy.py#L396-L432)
  - 解析混合模型参数：[model_lifecycle.py:316-335](file://vllm_metal/v1/model_lifecycle.py#L316-L335)
  - 初始化与包装模型：[hybrid.py:134-217](file://vllm_metal/paged_attention_backend/hybrid.py#L134-L217)
  - 预热内核：[mha.py:23-58](file://vllm_metal/paged_attention_backend/mha.py#L23-L58)
  - 统一上下文准备：[paged_attention_common.py:155-212](file://vllm_metal/paged_attention_common.py#L155-L212)
- 最佳实践
  - 在部署前预热内核，避免首 token 延迟。
  - 根据模型与硬件选择合适的 full_attention_interval，平衡吞吐与内存。
  - 对 SDPA 层启用 TurboQuant 以降低 KV 带宽，但需确保 head_dim 与量化参数满足要求。
  - 线性层状态缓存大小与 max_num_seqs 成正比，需结合系统内存预算进行配置。

**章节来源**
- [cache_policy.py:396-432](file://vllm_metal/v1/cache_policy.py#L396-L432)
- [model_lifecycle.py:316-335](file://vllm_metal/v1/model_lifecycle.py#L316-L335)
- [hybrid.py:134-217](file://vllm_metal/paged_attention_backend/hybrid.py#L134-L217)
- [mha.py:23-58](file://vllm_metal/paged_attention_backend/mha.py#L23-L58)
- [paged_attention_common.py:155-212](file://vllm_metal/paged_attention_common.py#L155-L212)