# GDN 线性注意力

<cite>
**本文引用的文件**
- [gdn_linear_attention.metal](file://vllm_metal/metal/kernels_v2/gdn_linear_attention.metal)
- [attention_linear.py](file://vllm_metal/metal_kernel_backend/attention_linear.py)
- [gdn_cache.py](file://vllm_metal/mlx_backend/gdn_cache.py)
- [paged_ops.cpp](file://vllm_metal/metal/paged_ops.cpp)
- [test_qwen3_next_gdn.py](file://tests/test_qwen3_next_gdn.py)
- [attention_benchmark.py](file://tools/benchmark/attention_benchmark.py)
- [config.py](file://vllm_metal/config.py)
- [model_runner.py](file://vllm_metal/v1/model_runner.py)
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
本文件为 vLLM Metal 插件中的 GDN（Gated DeltaNet）线性注意力提供系统化技术文档。GDN 线性注意力通过递归状态更新替代标准注意力中的全局 softmax，将注意力计算从 O(L^2) 的二次复杂度降低到 O(L) 的线性复杂度，显著提升长序列推理效率。本文从数学原理、实现细节、近似与精度控制、性能对比与调优建议等维度展开，并给出面向初学者的概念理解与面向高级用户的工程实现要点。

## 项目结构
GDN 线性注意力由三层协同实现：
- C++/Metal 桥接层：负责将 MLX 张量与 Metal 内核桥接，管理线程网格、参数绑定与内核调度。
- Metal 内核层：实现 GDN 递归更新、状态池读写与批内并行。
- MLX 包装层：将 GDN 模块前向分解为若干状态无关的投影与归一化步骤，以及状态相关的卷积与递归更新，并通过 C++ 桥接调用 Metal 内核。

```mermaid
graph TB
subgraph "MLX 包装层"
A["GDNPagedAttentionWrapper<br/>attention_linear.py"]
B["GDNPagedStateCache<br/>gdn_cache.py"]
end
subgraph "C++/Metal 桥接层"
C["gdn_linear_attention_impl<br/>paged_ops.cpp"]
end
subgraph "Metal 内核层"
D["gdn_linear_attention.metal"]
end
A --> C --> D
A --> B
```

**图表来源**
- [attention_linear.py:34-222](file://vllm_metal/metal_kernel_backend/attention_linear.py#L34-L222)
- [gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)
- [paged_ops.cpp:848-915](file://vllm_metal/metal/paged_ops.cpp#L848-L915)
- [gdn_linear_attention.metal:4-107](file://vllm_metal/metal/kernels_v2/gdn_linear_attention.metal#L4-L107)

**章节来源**
- [attention_linear.py:1-223](file://vllm_metal/metal_kernel_backend/attention_linear.py#L1-L223)
- [gdn_cache.py:1-59](file://vllm_metal/mlx_backend/gdn_cache.py#L1-L59)
- [paged_ops.cpp:836-915](file://vllm_metal/metal/paged_ops.cpp#L836-L915)
- [gdn_linear_attention.metal:1-125](file://vllm_metal/metal/kernels_v2/gdn_linear_attention.metal#L1-L125)

## 核心组件
- GDNPagedAttentionWrapper：将 GDN 模块的前向分解为投影、卷积、归一化、门控与递归更新五步，其中递归更新通过 C++ Metal 内核批量执行。
- GDNPagedStateCache：维护每层每请求的固定大小状态，包括卷积缓冲区与递归状态矩阵，支持稳定槽位映射与零化回收。
- C++ 桥接 gdn_linear_attention_impl：负责 dtype 推断、内核选择、参数绑定与线程网格调度。
- Metal 内核 gdn_linear_attention：实现按时间步的递归更新、状态池读写与 SIMD 并行。

**章节来源**
- [attention_linear.py:34-222](file://vllm_metal/metal_kernel_backend/attention_linear.py#L34-L222)
- [gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)
- [paged_ops.cpp:848-915](file://vllm_metal/metal/paged_ops.cpp#L848-L915)
- [gdn_linear_attention.metal:4-107](file://vllm_metal/metal/kernels_v2/gdn_linear_attention.metal#L4-L107)

## 架构总览
GDN 线性注意力的端到端流程如下：
1. 输入经投影与卷积得到 Q/K/V 与门控参数 g、β。
2. 递归更新：按时间步 t 对每个请求的每个 v 头，执行状态衰减、增量计算与输出投影。
3. 输出经归一化与投影得到最终结果。

```mermaid
sequenceDiagram
participant X as "调用方"
participant W as "GDNPagedAttentionWrapper<br/>attention_linear.py"
participant C as "C++桥接<br/>paged_ops.cpp"
participant K as "Metal内核<br/>gdn_linear_attention.metal"
participant S as "状态池<br/>GDNPagedStateCache"
X->>W : 前向输入 x, mask, cache
W->>W : 投影/卷积/归一化/门控
W->>C : 传入 q,k,v,g,beta, cu_seqlens, slot_mapping, Hk,Hv,Dk,Dv
C->>K : 调用 gdn_linear_attention_<dtype>
K->>S : 读取/写入递归状态
K-->>C : 输出 y
C-->>W : 返回 y
W-->>X : 归一化+输出投影
```

**图表来源**
- [attention_linear.py:85-222](file://vllm_metal/metal_kernel_backend/attention_linear.py#L85-L222)
- [paged_ops.cpp:848-915](file://vllm_metal/metal/paged_ops.cpp#L848-L915)
- [gdn_linear_attention.metal:4-107](file://vllm_metal/metal/kernels_v2/gdn_linear_attention.metal#L4-L107)
- [gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)

## 详细组件分析

### 数学原理与递归更新
GDN 线性注意力以递归形式维护状态向量 s_t∈R^{Dk}，在每个时间步 t：
- 状态衰减：s_t ← g · s_{t-1}
- 计算注意力记忆：kv_mem = k_t^T · s_t
- 增量 delta：delta = β · (v_t − kv_mem)
- 状态更新：s_t ← s_t + delta · k_t
- 输出投影：y_t = q_t^T · s_t

其中 g ∈ (0,1) 为衰减因子，β 为门控缩放，Q/K/V 经归一化后参与计算。该递归形式将注意力从二次复杂度降至线性。

```mermaid
flowchart TD
Start(["开始 t=1..T"]) --> Decay["衰减: s_t ← g ⊙ s_{t-1}"]
Decay --> Mem["kv_mem ← k_t^T · s_t"]
Mem --> Delta["delta ← β · (v_t − kv_mem)"]
Delta --> Update["s_t ← s_t + delta · k_t"]
Update --> Proj["y_t ← q_t^T · s_t"]
Proj --> Next{"t < T?"}
Next --> |是| Start
Next --> |否| End(["结束"])
```

**图表来源**
- [gdn_linear_attention.metal:60-98](file://vllm_metal/metal/kernels_v2/gdn_linear_attention.metal#L60-L98)

**章节来源**
- [gdn_linear_attention.metal:60-98](file://vllm_metal/metal/kernels_v2/gdn_linear_attention.metal#L60-L98)

### 实现细节与批内并行
- 线程组织：网格为 (Dv, 1, num_requests × Hv)，线程组大小为 (32, 1, 1)。每个线程负责 Dk 的 1/32 分块，使用 SIMD 聚合。
- 状态池：每个请求占用一个稳定槽位，状态形状为 [max_seqs, Hv, Dv, Dk]，按需读写。
- GQA 映射：v 头到 k 头的映射支持分组注意力（Hv/Hk）。
- 精度策略：内核参数以 kernel_dtype（通常为 float32）参与递归累加，避免半精度溢出；输出回写后转换回输入 dtype。

```mermaid
classDiagram
class GDNPagedAttentionWrapper {
+__call__(x, mask, cache, position_ids)
-_inner
-_gdn_layer_idx
-_gdn_cache_idx
-_gdn_state_cache
}
class GDNPagedStateCache {
+conv_states
+recurrent_states
+num_layers
+max_seqs
+dtype
}
class MetalOps {
+gdn_linear_attention(q,k,v,g,beta,state_pool,cu_seqlens,slot_mapping,y,Hk,Hv,Dk,Dv)
}
GDNPagedAttentionWrapper --> GDNPagedStateCache : "使用状态池"
GDNPagedAttentionWrapper --> MetalOps : "调用内核"
```

**图表来源**
- [attention_linear.py:34-222](file://vllm_metal/metal_kernel_backend/attention_linear.py#L34-L222)
- [gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)
- [paged_ops.cpp:848-915](file://vllm_metal/metal/paged_ops.cpp#L848-L915)

**章节来源**
- [gdn_linear_attention.metal:23-107](file://vllm_metal/metal/kernels_v2/gdn_linear_attention.metal#L23-L107)
- [attention_linear.py:162-217](file://vllm_metal/metal_kernel_backend/attention_linear.py#L162-L217)
- [gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)

### 近似与精度控制
- 内核 dtype：kernel_dtype 使用 float32 以避免递归累加溢出，输出再转回输入 dtype。
- 状态上限：Dk ≤ 256（state[8] × 32 线程），超出将触发错误。
- 门控与缩放：g 由模型计算得到，β 为 sigmoid(b)，二者共同控制递归步长与增量幅度。

**章节来源**
- [attention_linear.py:169-176](file://vllm_metal/metal_kernel_backend/attention_linear.py#L169-L176)
- [paged_ops.cpp:868-872](file://vllm_metal/metal/paged_ops.cpp#L868-L872)
- [gdn_linear_attention.metal:62-75](file://vllm_metal/metal/kernels_v2/gdn_linear_attention.metal#L62-L75)

### 参数配置与调优
- 关键参数
  - Hk/Hv：k 头与 v 头数量（支持分组注意力）
  - Dk/Dv：k 头与 v 头维度
  - cu_seqlens：累积序列长度，用于变长批处理
  - slot_mapping：稳定槽位映射，确保请求与状态槽位一一对应
- 调优建议
  - 控制 Dk ≤ 256，避免内核限制
  - 在半精度模型中，保持 kernel_dtype 为 float32 以稳定递归
  - 合理设置批内请求数量与 Hv，以充分利用 SIMD 并行

**章节来源**
- [attention_linear.py:200-215](file://vllm_metal/metal_kernel_backend/attention_linear.py#L200-L215)
- [gdn_linear_attention.metal:15-19](file://vllm_metal/metal/kernels_v2/gdn_linear_attention.metal#L15-L19)
- [paged_ops.cpp:899-904](file://vllm_metal/metal/paged_ops.cpp#L899-L904)

### 与标准注意力的差异
- 复杂度
  - 标准注意力：O(L^2)（全局 softmax）
  - GDN 线性注意力：O(L)（递归更新）
- 内存
  - 标准注意力：需存储注意力分数矩阵，内存 O(L^2)
  - GDN 线性注意力：仅需固定大小递归状态，内存 O(L)（按请求）
- 适用场景
  - 长序列推理、低延迟在线服务、资源受限设备

**章节来源**
- [gdn_linear_attention.metal:60-98](file://vllm_metal/metal/kernels_v2/gdn_linear_attention.metal#L60-L98)

### 性能对比与基准
- 基准工具支持多后端对比（v1、v2、textbook、sdpa-compute-only、sdpa），可按模式（decode、varlen）与规模（batch、head、head_dim、block 等）运行。
- GDN 线性注意力在长上下文与大 batch 场景下显著降低计算与内存开销，适合变长批处理。

**章节来源**
- [attention_benchmark.py:1-1086](file://tools/benchmark/attention_benchmark.py#L1-L1086)

## 依赖关系分析
- MLX 包装层依赖 C++ 桥接层提供的 gdn_linear_attention 接口。
- C++ 桥接层依赖 Metal 设备与内核库，按 dtype 选择内核实例。
- 状态池由 GDNPagedStateCache 维护，供多层与多请求共享。

```mermaid
graph LR
MLX["attention_linear.py"] --> CPP["paged_ops.cpp"]
CPP --> METAL["gdn_linear_attention.metal"]
MLX --> CACHE["gdn_cache.py"]
CPP --> CACHE
```

**图表来源**
- [attention_linear.py:200-215](file://vllm_metal/metal_kernel_backend/attention_linear.py#L200-L215)
- [paged_ops.cpp:848-915](file://vllm_metal/metal/paged_ops.cpp#L848-L915)
- [gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)

**章节来源**
- [attention_linear.py:200-215](file://vllm_metal/metal_kernel_backend/attention_linear.py#L200-L215)
- [gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)
- [paged_ops.cpp:848-915](file://vllm_metal/metal/paged_ops.cpp#L848-L915)

## 性能考量
- 线性复杂度优势：在长序列与大 batch 下，GDN 线性注意力显著降低计算时间与内存占用。
- 精度与稳定性：递归累加使用 float32，避免半精度溢出；Dk 上限为 256。
- 并行度：SIMD 线程组与批内请求并行，Dv 维度可进一步扩展并行。
- 变长批处理：通过 cu_seqlens 与 slot_mapping 支持不同长度请求的高效调度。

[本节为通用性能讨论，不直接分析具体文件]

## 故障排查指南
- Dk 超限：当 Dk > 256 时抛出异常，需调整模型头维度或分组策略。
- 缺少 cu_seqlens：GDN 包装器要求上下文提供累积序列长度，否则抛出错误。
- 状态槽位回收：释放请求后需零化槽位并确保后续分配时的零化行为，测试覆盖了槽位零化与回收一致性。
- 材料化状态：在执行模型流程中，需在槽位回收后材料化状态，避免状态未就绪导致的异常。

**章节来源**
- [paged_ops.cpp:868-872](file://vllm_metal/metal/paged_ops.cpp#L868-L872)
- [attention_linear.py:78-82](file://vllm_metal/metal_kernel_backend/attention_linear.py#L78-L82)
- [test_qwen3_next_gdn.py:56-152](file://tests/test_qwen3_next_gdn.py#L56-L152)
- [test_qwen3_next_gdn.py:154-401](file://tests/test_qwen3_next_gdn.py#L154-L401)
- [model_runner.py:383-412](file://vllm_metal/v1/model_runner.py#L383-L412)

## 结论
GDN 线性注意力通过递归状态更新将注意力计算从二次复杂度降至线性，显著提升长序列推理效率。其实现以 MLX 为前端、C++/Metal 为后端，结合稳定槽位映射与批内并行，兼顾了性能与工程可维护性。在实际部署中，需关注 Dk 上限、dtype 精度与变长批处理的参数配置，并结合基准工具进行场景化调优。

[本节为总结性内容，不直接分析具体文件]

## 附录
- 配置项（与 GDN 相关）
  - turboquant：启用 KV 缓存压缩（与 GDN 线性注意力并行层共存）
  - k_quant/v_quant：K/V 量化类型（仅影响 SDPA 层，GDN 层状态仍为 fp16）
- 使用建议
  - 在混合注意力模型中，仅 SDPA 层启用 TurboQuant，GDN 层保持 fp16 状态
  - 长上下文与高并发场景优先考虑 GDN 线性注意力

**章节来源**
- [config.py:37-105](file://vllm_metal/config.py#L37-L105)