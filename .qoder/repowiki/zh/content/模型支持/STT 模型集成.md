# STT 模型集成

<cite>
**本文引用的文件**
- [stt/__init__.py](file://vllm_metal/stt/__init__.py)
- [stt/registry.py](file://vllm_metal/stt/registry.py)
- [stt/loader.py](file://vllm_metal/stt/loader.py)
- [stt/detection.py](file://vllm_metal/stt/detection.py)
- [stt/protocol.py](file://vllm_metal/stt/protocol.py)
- [stt/audio.py](file://vllm_metal/stt/audio.py)
- [stt/runtime.py](file://vllm_metal/stt/runtime.py)
- [stt/policy.py](file://vllm_metal/stt/policy.py)
- [stt/qwen3_asr/config.py](file://vllm_metal/stt/qwen3_asr/config.py)
- [stt/qwen3_asr/model.py](file://vllm_metal/stt/qwen3_asr/model.py)
- [stt/qwen3_asr/transcriber.py](file://vllm_metal/stt/qwen3_asr/transcriber.py)
- [stt/whisper/config.py](file://vllm_metal/stt/whisper/config.py)
- [stt/whisper/model.py](file://vllm_metal/stt/whisper/model.py)
- [stt/whisper/transcriber.py](file://vllm_metal/stt/whisper/transcriber.py)
- [docs/stt.md](file://docs/stt.md)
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
10. [附录](#附录)

## 简介
本文件面向 vLLM Metal 的 STT（语音转文本）模型集成，系统性说明模型注册机制、检测策略与加载流程，解释 Qwen3 ASR 与 Whisper 的集成方式、配置选项与性能特征，并覆盖音频预处理、特征提取与转录过程、多语言支持、采样率处理与实时转录能力。文档同时提供配置示例、性能调优建议与故障排除指南，帮助开发者在 Apple Silicon 上高效部署与优化 STT 能力。

## 项目结构
STT 子系统位于 vllm_metal/stt 目录，采用“按模型分包 + 共享基础设施”的组织方式：
- 共享层：注册表、加载器、检测、协议、音频处理、运行时适配器、调度策略
- 模型层：qwen3_asr 与 whisper 两个子包，分别包含配置、模型、转录器与适配器
- 文档：STT 使用说明与 API 参考

```mermaid
graph TB
subgraph "共享层"
REG["registry.py<br/>注册表"]
LDR["loader.py<br/>加载器"]
DET["detection.py<br/>模型检测"]
PRO["protocol.py<br/>协议类型"]
AUD["audio.py<br/>音频处理"]
RT["runtime.py<br/>运行时适配器"]
POL["policy.py<br/>调度策略"]
end
subgraph "Qwen3 ASR"
QCFG["qwen3_asr/config.py"]
QMOD["qwen3_asr/model.py"]
QTR["qwen3_asr/transcriber.py"]
end
subgraph "Whisper"
WCFG["whisper/config.py"]
WMOD["whisper/model.py"]
WTR["whisper/transcriber.py"]
end
REG --> LDR
LDR --> QMOD
LDR --> WMOD
DET --> LDR
RT --> QTR
RT --> WTR
AUD --> WTR
PRO --> QTR
PRO --> WTR
QTR --> QMOD
WTR --> WMOD
```

**图表来源**
- [stt/registry.py:1-47](file://vllm_metal/stt/registry.py#L1-L47)
- [stt/loader.py:1-105](file://vllm_metal/stt/loader.py#L1-L105)
- [stt/detection.py:1-71](file://vllm_metal/stt/detection.py#L1-L71)
- [stt/protocol.py:1-31](file://vllm_metal/stt/protocol.py#L1-L31)
- [stt/audio.py:1-420](file://vllm_metal/stt/audio.py#L1-L420)
- [stt/runtime.py:1-78](file://vllm_metal/stt/runtime.py#L1-L78)
- [stt/policy.py:1-41](file://vllm_metal/stt/policy.py#L1-L41)
- [stt/qwen3_asr/config.py:1-135](file://vllm_metal/stt/qwen3_asr/config.py#L1-L135)
- [stt/qwen3_asr/model.py:1-606](file://vllm_metal/stt/qwen3_asr/model.py#L1-L606)
- [stt/qwen3_asr/transcriber.py:1-86](file://vllm_metal/stt/qwen3_asr/transcriber.py#L1-L86)
- [stt/whisper/config.py:1-69](file://vllm_metal/stt/whisper/config.py#L1-L69)
- [stt/whisper/model.py:1-391](file://vllm_metal/stt/whisper/model.py#L1-L391)
- [stt/whisper/transcriber.py:1-378](file://vllm_metal/stt/whisper/transcriber.py#L1-L378)

**章节来源**
- [stt/__init__.py:1-16](file://vllm_metal/stt/__init__.py#L1-L16)
- [docs/stt.md:1-103](file://docs/stt.md#L1-L103)

## 核心组件
- 注册表与加载器：通过模型类型分发到具体构造函数，统一加载权重与初始化流程
- 模型检测：基于 config.json 的 model_type 自动识别 STT 模型
- 音频处理：统一采样率、梅尔谱计算、长音频切分与能量静音点检测
- 转录器：封装贪心解码、提示词处理、时间戳提取与多语言支持
- 运行时适配器：为 vLLM 适配模型输入、特征提取与解码策略
- 协议与调度策略：定义输出结构与调度兼容性

**章节来源**
- [stt/registry.py:1-47](file://vllm_metal/stt/registry.py#L1-L47)
- [stt/loader.py:1-105](file://vllm_metal/stt/loader.py#L1-L105)
- [stt/detection.py:1-71](file://vllm_metal/stt/detection.py#L1-L71)
- [stt/audio.py:1-420](file://vllm_metal/stt/audio.py#L1-L420)
- [stt/whisper/transcriber.py:1-378](file://vllm_metal/stt/whisper/transcriber.py#L1-L378)
- [stt/qwen3_asr/transcriber.py:1-86](file://vllm_metal/stt/qwen3_asr/transcriber.py#L1-L86)
- [stt/runtime.py:1-78](file://vllm_metal/stt/runtime.py#L1-L78)
- [stt/policy.py:1-41](file://vllm_metal/stt/policy.py#L1-L41)
- [stt/protocol.py:1-31](file://vllm_metal/stt/protocol.py#L1-L31)

## 架构总览
STT 集成采用“共享基础设施 + 模型专用实现”的分层架构。加载器根据 config.json 的 model_type 选择构造函数，构造模型后加载权重并初始化。转录器负责将音频输入转换为文本，Whisper 支持多语言与时间戳，Qwen3-ASR 为纯转录模型。

```mermaid
sequenceDiagram
participant Client as "客户端"
participant Loader as "加载器(load_model)"
participant Registry as "注册表(get_stt_model_constructor)"
participant Model as "模型(Whisper/Qwen3ASR)"
participant Adapter as "运行时适配器"
participant Transcriber as "转录器"
Client->>Loader : "load_model(model_path, dtype)"
Loader->>Registry : "get_stt_model_constructor(model_type)"
Registry-->>Loader : "构造函数"
Loader->>Model : "构造模型(config, dtype)"
Loader->>Model : "sanitizer + load_weights + eval"
Client->>Adapter : "warm_up / extract_audio_features"
Adapter->>Transcriber : "decode_tokens(audio_features, prompt)"
Transcriber-->>Client : "TranscriptionResult"
```

**图表来源**
- [stt/loader.py:21-36](file://vllm_metal/stt/loader.py#L21-L36)
- [stt/registry.py:19-46](file://vllm_metal/stt/registry.py#L19-L46)
- [stt/runtime.py:36-78](file://vllm_metal/stt/runtime.py#L36-L78)
- [stt/whisper/transcriber.py:106-159](file://vllm_metal/stt/whisper/transcriber.py#L106-L159)
- [stt/qwen3_asr/transcriber.py:39-72](file://vllm_metal/stt/qwen3_asr/transcriber.py#L39-L72)

## 详细组件分析

### 模型注册机制与加载流程
- 注册表：根据 model_type 返回构造函数，支持空字符串、whisper、qwen3_asr
- 加载器：校验 dtype、解析路径、读取 config.json、构造模型、加载权重、量化与参数 eval
- 模型检测：从本地或远端下载 config.json，读取 model_type 并判断是否为 STT 模型

```mermaid
flowchart TD
Start(["开始"]) --> Validate["校验 dtype 与路径"]
Validate --> Resolve["解析模型路径(本地/下载)"]
Resolve --> ReadCfg["读取 config.json"]
ReadCfg --> DetectType["读取 model_type"]
DetectType --> Dispatch{"构造函数存在?"}
Dispatch --> |是| Construct["构造模型(config, dtype)"]
Dispatch --> |否| Error["抛出不支持错误"]
Construct --> Sanitize["sanitizer 处理权重键/形状/类型"]
Sanitize --> LoadW["加载权重并 strict=False"]
LoadW --> Eval["mx.eval 参数"]
Eval --> End(["完成"])
```

**图表来源**
- [stt/loader.py:21-105](file://vllm_metal/stt/loader.py#L21-L105)
- [stt/registry.py:19-46](file://vllm_metal/stt/registry.py#L19-L46)
- [stt/detection.py:60-71](file://vllm_metal/stt/detection.py#L60-L71)

**章节来源**
- [stt/registry.py:1-47](file://vllm_metal/stt/registry.py#L1-L47)
- [stt/loader.py:1-105](file://vllm_metal/stt/loader.py#L1-L105)
- [stt/detection.py:1-71](file://vllm_metal/stt/detection.py#L1-L71)

### Qwen3 ASR 集成
- 配置：包含音频编码器与文本解码器（Qwen3）的结构参数，兼容上游 vLLM 配置
- 模型：音频编码器（Conv2d + Transformer）+ Qwen3 语言模型，支持 KV 缓存与音频占位符注入
- 转录器：贪心解码、提示词处理、后处理去除标记，支持最大解码长度限制

```mermaid
classDiagram
class Qwen3ASRAudioConfig {
+num_mel_bins
+d_model
+encoder_layers
+...
}
class Qwen3ASRTextConfig {
+hidden_size
+num_hidden_layers
+num_attention_heads
+...
}
class Qwen3ASRConfig {
+audio_config : Qwen3ASRAudioConfig
+text_config : Qwen3ASRTextConfig
+audio_token_id
+eos_token_id
+from_dict(d)
}
class AudioEncoder {
+__call__(mel)
+sinusoidal_position_embedding(...)
}
class Qwen3LM {
+embed(token_ids)
+forward_embeds(embeds, cache)
}
class Qwen3ASRModel {
+encode(mel)
+prefill(token_ids, audio_embeddings)
+decode_step(token_id, cache)
+create_runtime_adapter(model_path)
+sanitize(weights)
}
class Qwen3ASRTranscriber {
+greedy_decode_tokens(...)
+post_process_output(text)
}
Qwen3ASRConfig --> Qwen3ASRAudioConfig
Qwen3ASRConfig --> Qwen3ASRTextConfig
Qwen3ASRModel --> AudioEncoder
Qwen3ASRModel --> Qwen3LM
Qwen3ASRTranscriber --> Qwen3ASRModel
```

**图表来源**
- [stt/qwen3_asr/config.py:20-135](file://vllm_metal/stt/qwen3_asr/config.py#L20-L135)
- [stt/qwen3_asr/model.py:474-606](file://vllm_metal/stt/qwen3_asr/model.py#L474-L606)
- [stt/qwen3_asr/transcriber.py:18-86](file://vllm_metal/stt/qwen3_asr/transcriber.py#L18-L86)

**章节来源**
- [stt/qwen3_asr/config.py:1-135](file://vllm_metal/stt/qwen3_asr/config.py#L1-L135)
- [stt/qwen3_asr/model.py:1-606](file://vllm_metal/stt/qwen3_asr/model.py#L1-L606)
- [stt/qwen3_asr/transcriber.py:1-86](file://vllm_metal/stt/qwen3_asr/transcriber.py#L1-L86)

### Whisper 集成
- 配置：支持 HuggingFace 与 MLX 两种格式，自动字段映射
- 模型：编码器（Conv1d + Transformer）+ 解码器（交叉注意力），支持 KV 缓存与对齐头
- 转录器：多语言校验、强制解码提示、贪心解码、时间戳提取、分段输出

```mermaid
classDiagram
class WhisperConfig {
+n_mels
+n_audio_ctx
+n_audio_state
+n_audio_head
+n_audio_layer
+n_vocab
+n_text_ctx
+n_text_state
+n_text_head
+n_text_layer
+from_dict(config)
}
class AudioEncoder {
+__call__(x)
+sinusoids(length, channels, ...)
}
class TextDecoder {
+__call__(x, xa, kv_cache)
}
class WhisperModel {
+encode(mel)
+decode(tokens, audio_features, kv_cache)
+__call__(mel, tokens)
+is_multilingual
+num_languages
+sanitize(weights)
+create_runtime_adapter(model_path)
}
class WhisperTranscriber {
+validate_language(code, default)
+transcribe(audio, language, task, prompt, with_timestamps)
+greedy_decode_tokens(...)
+_extract_segments(...)
}
WhisperConfig --> WhisperModel
AudioEncoder <.. WhisperModel
TextDecoder <.. WhisperModel
WhisperTranscriber --> WhisperModel
```

**图表来源**
- [stt/whisper/config.py:16-69](file://vllm_metal/stt/whisper/config.py#L16-L69)
- [stt/whisper/model.py:239-391](file://vllm_metal/stt/whisper/model.py#L239-L391)
- [stt/whisper/transcriber.py:43-378](file://vllm_metal/stt/whisper/transcriber.py#L43-L378)

**章节来源**
- [stt/whisper/config.py:1-69](file://vllm_metal/stt/whisper/config.py#L1-L69)
- [stt/whisper/model.py:1-391](file://vllm_metal/stt/whisper/model.py#L1-L391)
- [stt/whisper/transcriber.py:1-378](file://vllm_metal/stt/whisper/transcriber.py#L1-L378)

### 音频预处理、特征提取与转录流程
- 采样率与梅尔谱：统一 16kHz 采样，STFT + 梅尔滤波器 + 对数归一化
- 长音频切分：基于滑动 RMS 能量的静音点检测，按窗口大小与重叠切分
- Whisper 特征：对齐到固定帧数，转置为模型输入形状
- 转录：贪心解码，Whisper 支持时间戳与多语言，Qwen3-ASR 为纯转录

```mermaid
flowchart TD
A["输入音频"] --> B["采样到 16kHz"]
B --> C["STFT + 梅尔滤波器"]
C --> D["对数归一化"]
D --> E{"是否超过窗口?"}
E --> |是| F["按能量静音点切分"]
E --> |否| G["直接编码"]
F --> G
G --> H["Whisper: 对齐帧数/转置"]
H --> I["模型编码器输出"]
I --> J["贪心解码(提示词/时间戳)"]
J --> K["输出文本/分段"]
```

**图表来源**
- [stt/audio.py:55-282](file://vllm_metal/stt/audio.py#L55-L282)
- [stt/audio.py:371-420](file://vllm_metal/stt/audio.py#L371-L420)
- [stt/whisper/transcriber.py:106-159](file://vllm_metal/stt/whisper/transcriber.py#L106-L159)
- [stt/qwen3_asr/transcriber.py:39-72](file://vllm_metal/stt/qwen3_asr/transcriber.py#L39-L72)

**章节来源**
- [stt/audio.py:1-420](file://vllm_metal/stt/audio.py#L1-L420)
- [stt/whisper/transcriber.py:1-378](file://vllm_metal/stt/whisper/transcriber.py#L1-L378)
- [stt/qwen3_asr/transcriber.py:1-86](file://vllm_metal/stt/qwen3_asr/transcriber.py#L1-L86)

### 多语言支持、采样率处理与实时转录
- 多语言：Whisper 支持 ISO 639-1 语言代码与翻译任务；Qwen3-ASR 为纯转录
- 采样率：统一 16kHz，自动重采样；ffmpeg 用于非 WAV 格式
- 实时转录：Whisper 支持分段与时间戳；Qwen3-ASR 通过提示词与最大解码长度控制

**章节来源**
- [stt/whisper/transcriber.py:43-68](file://vllm_metal/stt/whisper/transcriber.py#L43-L68)
- [stt/audio.py:55-134](file://vllm_metal/stt/audio.py#L55-L134)
- [stt/qwen3_asr/transcriber.py:39-72](file://vllm_metal/stt/qwen3_asr/transcriber.py#L39-L72)

## 依赖关系分析
- 模块耦合：加载器依赖注册表；转录器依赖模型与音频工具；运行时适配器桥接 vLLM 与模型
- 外部依赖：huggingface_hub（下载）、librosa/ffmpeg（音频解码）、transformers（分词器）
- 潜在循环：通过延迟导入避免模型与适配器之间的循环依赖

```mermaid
graph LR
Loader["loader.py"] --> Registry["registry.py"]
Loader --> QModel["qwen3_asr/model.py"]
Loader --> WModel["whisper/model.py"]
TranscriberW["whisper/transcriber.py"] --> WModel
TranscriberQ["qwen3_asr/transcriber.py"] --> QModel
Audio["audio.py"] --> TranscriberW
Runtime["runtime.py"] --> TranscriberW
Runtime --> TranscriberQ
```

**图表来源**
- [stt/loader.py:1-105](file://vllm_metal/stt/loader.py#L1-L105)
- [stt/registry.py:1-47](file://vllm_metal/stt/registry.py#L1-L47)
- [stt/whisper/transcriber.py:1-378](file://vllm_metal/stt/whisper/transcriber.py#L1-L378)
- [stt/qwen3_asr/transcriber.py:1-86](file://vllm_metal/stt/qwen3_asr/transcriber.py#L1-L86)
- [stt/audio.py:1-420](file://vllm_metal/stt/audio.py#L1-L420)
- [stt/runtime.py:1-78](file://vllm_metal/stt/runtime.py#L1-L78)

**章节来源**
- [stt/loader.py:1-105](file://vllm_metal/stt/loader.py#L1-L105)
- [stt/registry.py:1-47](file://vllm_metal/stt/registry.py#L1-L47)
- [stt/whisper/transcriber.py:1-378](file://vllm_metal/stt/whisper/transcriber.py#L1-L378)
- [stt/qwen3_asr/transcriber.py:1-86](file://vllm_metal/stt/qwen3_asr/transcriber.py#L1-L86)
- [stt/audio.py:1-420](file://vllm_metal/stt/audio.py#L1-L420)
- [stt/runtime.py:1-78](file://vllm_metal/stt/runtime.py#L1-L78)

## 性能考虑
- dtype 选择：支持 float16/bfloat16/float32，优先 float16 以提升吞吐
- 量化：按需量化线性层与嵌入层的 scales，减少显存占用
- KV 缓存：Whisper 支持增量解码，减少重复计算
- 分段策略：长音频切分降低内存峰值，结合重叠提升连续性
- JIT 预热：运行时适配器提供 warm_up，触发编译与内核启动

**章节来源**
- [stt/loader.py:17-18](file://vllm_metal/stt/loader.py#L17-L18)
- [stt/loader.py:94-100](file://vllm_metal/stt/loader.py#L94-L100)
- [stt/whisper/model.py:293-310](file://vllm_metal/stt/whisper/model.py#L293-L310)
- [stt/runtime.py:75-77](file://vllm_metal/stt/runtime.py#L75-L77)

## 故障排除指南
- 不支持的 dtype：检查传入的浮点类型是否在允许集合内
- 缺少 config.json：确认模型目录包含配置文件或可从远端下载
- ffmpeg 未安装：非 WAV 格式需安装 ffmpeg；WAV 可用 librosa 直接解码
- 语言不支持：Whisper 需使用 ISO 639-1 代码；英文模型不支持翻译
- 超过上下文窗口：提示词与上下文长度超过限制时需缩短或切分
- 无法下载模型：检查网络与 huggingface_hub 安装状态

**章节来源**
- [stt/loader.py:38-44](file://vllm_metal/stt/loader.py#L38-L44)
- [stt/loader.py:47-53](file://vllm_metal/stt/loader.py#L47-L53)
- [stt/audio.py:106-107](file://vllm_metal/stt/audio.py#L106-L107)
- [stt/whisper/transcriber.py:64-67](file://vllm_metal/stt/whisper/transcriber.py#L64-L67)
- [stt/whisper/transcriber.py:168-183](file://vllm_metal/stt/whisper/transcriber.py#L168-L183)

## 结论
vLLM Metal 的 STT 集成通过统一的注册、加载与运行时适配机制，实现了 Whisper 与 Qwen3-ASR 的无缝接入。共享的音频处理与调度策略确保了跨模型的一致性与可扩展性。开发者可依据本文档完成模型选择、配置与部署，并结合性能与故障排除建议获得稳定高效的转录体验。

## 附录

### 配置示例与最佳实践
- Whisper
  - 选择模型：openai/whisper-small 等
  - 语言与任务：多语言模型支持翻译，英文模型仅支持转录
  - 时间戳：开启 with_timestamps 获取分段时间
- Qwen3-ASR
  - 仅支持转录，自动检测语言
  - 需提供本地分词器路径
  - 控制最大解码长度避免超时

**章节来源**
- [docs/stt.md:42-103](file://docs/stt.md#L42-L103)
- [stt/whisper/transcriber.py:43-68](file://vllm_metal/stt/whisper/transcriber.py#L43-L68)
- [stt/qwen3_asr/transcriber.py:31-37](file://vllm_metal/stt/qwen3_asr/transcriber.py#L31-L37)

### API 与响应格式
- POST /v1/audio/transcriptions：支持 json、text、verbose_json 响应
- POST /v1/audio/translations：与转录相同参数，但不支持 Qwen3-ASR

**章节来源**
- [docs/stt.md:68-103](file://docs/stt.md#L68-L103)
- [stt/protocol.py:9-31](file://vllm_metal/stt/protocol.py#L9-L31)