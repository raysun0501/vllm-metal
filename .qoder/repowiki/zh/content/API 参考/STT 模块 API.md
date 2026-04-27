# STT 模块 API

<cite>
**本文引用的文件**
- [__init__.py](file://vllm_metal/stt/__init__.py)
- [protocol.py](file://vllm_metal/stt/protocol.py)
- [loader.py](file://vllm_metal/stt/loader.py)
- [registry.py](file://vllm_metal/stt/registry.py)
- [audio.py](file://vllm_metal/stt/audio.py)
- [detection.py](file://vllm_metal/stt/detection.py)
- [runtime.py](file://vllm_metal/stt/runtime.py)
- [serve.py](file://vllm_metal/stt/serve.py)
- [qwen3_asr/transcriber.py](file://vllm_metal/stt/qwen3_asr/transcriber.py)
- [whisper/transcriber.py](file://vllm_metal/stt/whisper/transcriber.py)
- [qwen3_asr/config.py](file://vllm_metal/stt/qwen3_asr/config.py)
- [whisper/config.py](file://vllm_metal/stt/whisper/config.py)
- [qwen3_asr/model.py](file://vllm_metal/stt/qwen3_asr/model.py)
- [whisper/model.py](file://vllm_metal/stt/whisper/model.py)
- [qwen3_asr/adapter.py](file://vllm_metal/stt/qwen3_asr/adapter.py)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖分析](#依赖分析)
7. [性能考虑](#性能考虑)
8. [故障排查指南](#故障排查指南)
9. [结论](#结论)
10. [附录](#附录)

## 简介
本文件为 vLLM Metal 中 STT（语音转文本）模块的全面 API 文档，覆盖语音检测、音频处理、模型加载与推理接口，统一支持 Qwen3 ASR 与 Whisper STT。文档包含：
- 统一接口设计与配置选项
- 运行时管理与服务边界协议
- 语音输入处理的完整示例与性能优化建议

## 项目结构
STT 模块位于 vllm_metal/stt，采用按模型分目录的组织方式，统一通过协议、加载器、注册表、运行时适配器与转录器进行编排。

```mermaid
graph TB
subgraph "STT 核心"
A["protocol.py<br/>结果与片段协议"]
B["loader.py<br/>模型加载与权重处理"]
C["registry.py<br/>模型构造器注册"]
D["runtime.py<br/>运行时适配器抽象"]
E["serve.py<br/>服务边界请求适配"]
F["detection.py<br/>模型类型检测"]
G["audio.py<br/>音频 I/O 与特征提取"]
end
subgraph "Qwen3 ASR"
QA["qwen3_asr/config.py"]
QB["qwen3_asr/model.py"]
QC["qwen3_asr/transcriber.py"]
QD["qwen3_asr/adapter.py"]
end
subgraph "Whisper"
WA["whisper/config.py"]
WB["whisper/model.py"]
WC["whisper/transcriber.py"]
end
A --> QC
A --> WC
B --> C
C --> QB
C --> WB
D --> QD
D --> WB
E --> D
F --> C
G --> WC
QB --> QC
WB --> WC
```

**图表来源**
- [protocol.py:9-31](file://vllm_metal/stt/protocol.py#L9-L31)
- [loader.py:21-36](file://vllm_metal/stt/loader.py#L21-L36)
- [registry.py:19-47](file://vllm_metal/stt/registry.py#L19-L47)
- [runtime.py:28-78](file://vllm_metal/stt/runtime.py#L28-L78)
- [serve.py:10-61](file://vllm_metal/stt/serve.py#L10-L61)
- [detection.py:60-71](file://vllm_metal/stt/detection.py#L60-L71)
- [audio.py:55-282](file://vllm_metal/stt/audio.py#L55-L282)
- [qwen3_asr/config.py:72-135](file://vllm_metal/stt/qwen3_asr/config.py#L72-L135)
- [qwen3_asr/model.py:474-566](file://vllm_metal/stt/qwen3_asr/model.py#L474-L566)
- [qwen3_asr/transcriber.py:18-86](file://vllm_metal/stt/qwen3_asr/transcriber.py#L18-L86)
- [qwen3_asr/adapter.py:14-94](file://vllm_metal/stt/qwen3_asr/adapter.py#L14-L94)
- [whisper/config.py:16-69](file://vllm_metal/stt/whisper/config.py#L16-L69)
- [whisper/model.py:239-391](file://vllm_metal/stt/whisper/model.py#L239-L391)
- [whisper/transcriber.py:43-378](file://vllm_metal/stt/whisper/transcriber.py#L43-L378)

**章节来源**
- [__init__.py:4-15](file://vllm_metal/stt/__init__.py#L4-L15)

## 核心组件
- 统一协议与结果模型
  - TranscriptionSegment：带时间戳的单段转录
  - TranscriptionResult：转录结果，包含文本、语言、片段列表与总时长
- 模型加载与注册
  - load_model：从本地目录或 HuggingFace 仓库加载，支持 dtype 校验、权重加载与量化
  - get_stt_model_constructor：按 model_type 返回构造器（whisper/qwen3_asr）
- 运行时适配器
  - STTRuntimeAdapter：抽象模型到 vLLM 的运行时桥接，定义特征提取、解码与预热
- 服务边界
  - STTRequestInput：标准化请求输入
  - VLLMSTTRequestAdapter：将 vLLM 请求适配为 STT 运行时输入
- 音频处理
  - load_audio、log_mel_spectrogram、split_audio 等，支持 ffmpeg/librosa、能量静音点切分与对齐

**章节来源**
- [protocol.py:9-31](file://vllm_metal/stt/protocol.py#L9-L31)
- [loader.py:21-105](file://vllm_metal/stt/loader.py#L21-L105)
- [registry.py:19-47](file://vllm_metal/stt/registry.py#L19-L47)
- [runtime.py:28-78](file://vllm_metal/stt/runtime.py#L28-L78)
- [serve.py:10-61](file://vllm_metal/stt/serve.py#L10-L61)
- [audio.py:55-420](file://vllm_metal/stt/audio.py#L55-L420)

## 架构总览
统一的 STT 流程：请求进入服务边界，经运行时适配器标准化输入，提取音频特征，调用模型进行解码，最终产出统一的转录结果。

```mermaid
sequenceDiagram
participant Client as "客户端"
participant Serve as "VLLMSTTRequestAdapter"
participant RT as "STTRuntimeAdapter"
participant Model as "模型(Whisper/Qwen3)"
participant Trans as "Transcriber"
participant Proto as "协议(结果/片段)"
Client->>Serve : "STT 请求(含 mm_features)"
Serve->>Serve : "校验并提取 input_features"
Serve-->>RT : "STTRequestInput(req_id, prompt_token_ids, input_features)"
RT->>RT : "extract_audio_features()"
RT->>Model : "encode/decode"
Model-->>RT : "logits/特征"
RT->>Trans : "greedy_decode_tokens()"
Trans-->>RT : "token 列表"
RT-->>Proto : "构建 TranscriptionResult"
Proto-->>Client : "统一结果"
```

**图表来源**
- [serve.py:19-61](file://vllm_metal/stt/serve.py#L19-L61)
- [runtime.py:28-78](file://vllm_metal/stt/runtime.py#L28-L78)
- [whisper/transcriber.py:106-160](file://vllm_metal/stt/whisper/transcriber.py#L106-L160)
- [qwen3_asr/transcriber.py:39-73](file://vllm_metal/stt/qwen3_asr/transcriber.py#L39-L73)
- [protocol.py:23-31](file://vllm_metal/stt/protocol.py#L23-L31)

## 详细组件分析

### 统一协议与结果模型
- TranscriptionSegment
  - 字段：id、seek、start、end、text、tokens、avg_logprob、compression_ratio、no_speech_prob
- TranscriptionResult
  - 字段：text、language、segments、duration

```mermaid
classDiagram
class TranscriptionSegment {
+int id
+int seek
+float start
+float end
+string text
+int[] tokens
+float avg_logprob
+float compression_ratio
+float no_speech_prob
}
class TranscriptionResult {
+string text
+string language
+TranscriptionSegment[] segments
+float duration
}
TranscriptionResult --> TranscriptionSegment : "包含"
```

**图表来源**
- [protocol.py:9-31](file://vllm_metal/stt/protocol.py#L9-L31)

**章节来源**
- [protocol.py:9-31](file://vllm_metal/stt/protocol.py#L9-L31)

### 模型加载与注册
- load_model
  - 校验 dtype、解析路径、读取 config、构造模型并加载权重，支持量化与 eval
- get_stt_model_constructor
  - 根据 model_type 返回 Whisper 或 Qwen3ASR 构造器，默认回退到 Whisper

```mermaid
flowchart TD
Start(["入口: load_model"]) --> Validate["校验 dtype"]
Validate --> Resolve["解析模型路径(本地/HF)"]
Resolve --> ReadCfg["读取 config.json"]
ReadCfg --> Type["读取 model_type"]
Type --> Dispatch{"构造器注册表"}
Dispatch --> |whisper| BuildW["构造 WhisperModel"]
Dispatch --> |qwen3_asr| BuildQ["构造 Qwen3ASRModel"]
BuildW --> LoadW["加载权重/量化/eval"]
BuildQ --> LoadQ["加载权重/量化/eval"]
LoadW --> End(["返回模型"])
LoadQ --> End
```

**图表来源**
- [loader.py:21-105](file://vllm_metal/stt/loader.py#L21-L105)
- [registry.py:19-47](file://vllm_metal/stt/registry.py#L19-L47)

**章节来源**
- [loader.py:21-105](file://vllm_metal/stt/loader.py#L21-L105)
- [registry.py:19-47](file://vllm_metal/stt/registry.py#L19-L47)

### 运行时适配器与服务边界
- STTRuntimeAdapter
  - 抽象：transcriber、eot_token、extract_audio_features、decode_tokens、warm_up
  - 输入类型：STTAudioInput（支持 mx.array、torch.Tensor、numpy、序列）
- VLLMSTTRequestAdapter
  - 从 vLLM 请求中提取 input_features，校验必填字段
- STTRequestInput
  - 标准化请求：req_id、prompt_token_ids、input_features

```mermaid
classDiagram
class STTRuntimeAdapter {
+model
+transcriber()*
+eot_token* int
+extract_audio_features(input_features) mx.array*
+decode_tokens(audio_features, prompt_token_ids) int[]*
+warm_up()*
-_to_mx_float16(value) mx.array
}
class VLLMSTTRequestAdapter {
+from_vllm_request(request) STTRequestInput
-_extract_input_features(req_id, mm_features) Any
}
class STTRequestInput {
+string req_id
+tuple~int~ prompt_token_ids
+Any input_features
}
STTRuntimeAdapter <|-- Qwen3ASRRuntimeAdapter
STTRuntimeAdapter <|-- WhisperRuntimeAdapter
VLLMSTTRequestAdapter --> STTRequestInput : "生成"
```

**图表来源**
- [runtime.py:28-78](file://vllm_metal/stt/runtime.py#L28-L78)
- [serve.py:19-61](file://vllm_metal/stt/serve.py#L19-L61)
- [qwen3_asr/adapter.py:14-94](file://vllm_metal/stt/qwen3_asr/adapter.py#L14-L94)

**章节来源**
- [runtime.py:19-78](file://vllm_metal/stt/runtime.py#L19-L78)
- [serve.py:10-61](file://vllm_metal/stt/serve.py#L10-L61)

### 音频处理与特征提取
- load_audio
  - 优先 librosa，回退 ffmpeg；支持超时与错误处理
- log_mel_spectrogram
  - STFT + Mel 滤波器 + 对数归一化
- split_audio
  - 基于滑动 RMS 能量的静音点切分，支持重叠与窗口大小控制
- 常量与默认
  - 采样率、FFT/步长、Mel 维度、动态范围与偏移等

```mermaid
flowchart TD
In(["输入: 音频文件/数组"]) --> TryLib["尝试 librosa.load"]
TryLib --> |成功| ToMX["转为 mx.array(float32)"]
TryLib --> |失败| FF["ffmpeg 解码"]
FF --> ToMX
ToMX --> STFT["短时傅里叶变换"]
STFT --> Mel["Mel 滤波器"]
Mel --> Log["对数归一化"]
Log --> Out(["输出: log-mel 谱"])
```

**图表来源**
- [audio.py:55-282](file://vllm_metal/stt/audio.py#L55-L282)

**章节来源**
- [audio.py:55-420](file://vllm_metal/stt/audio.py#L55-L420)

### Whisper STT
- Transcriber
  - transcribe：支持语言/任务校验、长音频切分、贪心解码、时间戳片段提取
  - greedy_decode_tokens：基于 KV 缓存的自回归解码
  - _extract_segments：从时间戳 token 中提取片段
- Model
  - AudioEncoder/TextDecoder + 权重清洗（HF->MLX 映射）
  - is_multilingual/num_languages 属性
- Config
  - 支持 HF/MLX 两种格式的字段映射

```mermaid
classDiagram
class WhisperTranscriber {
+transcribe(audio, language, task, prompt, with_timestamps) TranscriptionResult
+greedy_decode_tokens(audio_features, prompt_token_ids, max_tokens) int[]
-_prepare_audio_chunks(audio) tuple[]
-_encode_chunk(audio_chunk) mx.array
-_extract_segments(token_ids, time_offset, segment_id_offset) TranscriptionSegment[]
-_resolve_decode_options(language, task) (str|None, str)
}
class WhisperModel {
+encode(mel) mx.array
+decode(tokens, audio_features, kv_cache) (mx.array, list)
+create_runtime_adapter(model_path) STTRuntimeAdapter
+sanitize(weights) dict
+is_multilingual bool
+num_languages int
}
class WhisperConfig {
+int n_mels
+int n_audio_ctx
+int n_audio_state
+int n_audio_head
+int n_audio_layer
+int n_vocab
+int n_text_ctx
+int n_text_state
+int n_text_head
+int n_text_layer
+from_dict(dict) WhisperConfig
}
WhisperTranscriber --> WhisperModel : "使用"
WhisperModel --> WhisperConfig : "配置"
```

**图表来源**
- [whisper/transcriber.py:43-378](file://vllm_metal/stt/whisper/transcriber.py#L43-L378)
- [whisper/model.py:239-391](file://vllm_metal/stt/whisper/model.py#L239-L391)
- [whisper/config.py:16-69](file://vllm_metal/stt/whisper/config.py#L16-L69)

**章节来源**
- [whisper/transcriber.py:106-378](file://vllm_metal/stt/whisper/transcriber.py#L106-L378)
- [whisper/model.py:239-391](file://vllm_metal/stt/whisper/model.py#L239-L391)
- [whisper/config.py:35-69](file://vllm_metal/stt/whisper/config.py#L35-L69)

### Qwen3 ASR
- Transcriber
  - greedy_decode_tokens：prefill + autoregressive decode，支持最大解码长度
  - post_process_output：提取 <asr_text> 标记内的文本
- Model
  - AudioEncoder（Conv2d + Transformer）+ Qwen3 LM Decoder
  - prefill/decode_step：KV 缓存与音频嵌入注入
  - sanitize：HF 权重键名映射与 dtype/卷积权重转置
- Adapter
  - extract_audio_features：2D/3D Mel 输入适配
  - decode_tokens：提取 ASR 文本片段并追加 EOT

```mermaid
classDiagram
class Qwen3ASRTranscriber {
+greedy_decode_tokens(audio_features, prompt_token_ids, max_tokens) int[]
+post_process_output(text) string
+load_tokenizer(model_path) TokenizerLike
}
class Qwen3ASRModel {
+encode(mel) mx.array
+prefill(token_ids, audio_embeddings) (mx.array, list)
+decode_step(token_id, cache) (mx.array, list)
+create_runtime_adapter(model_path) STTRuntimeAdapter
+sanitize(weights) dict
}
class Qwen3ASRRuntimeAdapter {
+extract_audio_features(input_features) mx.array
+decode_tokens(audio_features, prompt_token_ids) int[]
+warm_up() void
+eot_token int
}
Qwen3ASRTranscriber --> Qwen3ASRModel : "使用"
Qwen3ASRRuntimeAdapter --> Qwen3ASRModel : "持有"
```

**图表来源**
- [qwen3_asr/transcriber.py:18-86](file://vllm_metal/stt/qwen3_asr/transcriber.py#L18-L86)
- [qwen3_asr/model.py:474-606](file://vllm_metal/stt/qwen3_asr/model.py#L474-L606)
- [qwen3_asr/adapter.py:14-94](file://vllm_metal/stt/qwen3_asr/adapter.py#L14-L94)

**章节来源**
- [qwen3_asr/transcriber.py:39-86](file://vllm_metal/stt/qwen3_asr/transcriber.py#L39-L86)
- [qwen3_asr/model.py:474-606](file://vllm_metal/stt/qwen3_asr/model.py#L474-L606)
- [qwen3_asr/adapter.py:33-94](file://vllm_metal/stt/qwen3_asr/adapter.py#L33-L94)

### 语音输入处理示例（流程）
- 服务边界
  - 从 vLLM 请求中提取 mm_features[0].data["input_features"].data
  - 校验必填字段，构造 STTRequestInput
- 运行时适配器
  - 将输入转换为 mx.float16，提取音频特征（Whisper: (B, T, F)；Qwen3: (F, T)）
  - 调用模型解码，生成 token 列表
- 转录器
  - Whisper：贪心解码 + 可选时间戳片段提取
  - Qwen3：prefill + autoregressive + 文本片段后处理
- 结果
  - 统一 TranscriptionResult 返回

```mermaid
sequenceDiagram
participant VLLM as "vLLM"
participant Adapter as "VLLMSTTRequestAdapter"
participant RT as "STTRuntimeAdapter"
participant T as "Transcriber"
participant R as "TranscriptionResult"
VLLM->>Adapter : "请求(含 mm_features)"
Adapter-->>RT : "STTRequestInput"
RT->>RT : "extract_audio_features()"
RT->>T : "greedy_decode_tokens()"
T-->>RT : "tokens"
RT-->>R : "构建结果"
R-->>VLLM : "统一输出"
```

**图表来源**
- [serve.py:19-61](file://vllm_metal/stt/serve.py#L19-L61)
- [runtime.py:28-78](file://vllm_metal/stt/runtime.py#L28-L78)
- [whisper/transcriber.py:106-160](file://vllm_metal/stt/whisper/transcriber.py#L106-L160)
- [qwen3_asr/transcriber.py:39-73](file://vllm_metal/stt/qwen3_asr/transcriber.py#L39-L73)
- [protocol.py:23-31](file://vllm_metal/stt/protocol.py#L23-L31)

## 依赖分析
- 模块耦合
  - loader 依赖 registry 与模型实现，统一构造路径
  - transcriber 依赖 audio 特征与 tokenizer，输出统一协议
  - adapter 依赖具体模型与 transcriber，屏蔽模型差异
- 外部依赖
  - huggingface_hub：模型下载
  - librosa/ffmpeg：音频解码
  - transformers：tokenizer
  - mlx：张量与神经网络

```mermaid
graph TB
Loader["loader.py"] --> Registry["registry.py"]
Registry --> WModel["whisper/model.py"]
Registry --> QModel["qwen3_asr/model.py"]
Loader --> WModel
Loader --> QModel
WTrans["whisper/transcriber.py"] --> Audio["audio.py"]
WTrans --> WModel
QTrans["qwen3_asr/transcriber.py"] --> QModel
Adapter["qwen3_asr/adapter.py"] --> QTrans
Adapter --> QModel
RT["runtime.py"] --> Adapter
RT --> WTrans
Serve["serve.py"] --> RT
```

**图表来源**
- [loader.py:13-35](file://vllm_metal/stt/loader.py#L13-L35)
- [registry.py:10-38](file://vllm_metal/stt/registry.py#L10-L38)
- [whisper/model.py:239-281](file://vllm_metal/stt/whisper/model.py#L239-L281)
- [qwen3_asr/model.py:560-566](file://vllm_metal/stt/qwen3_asr/model.py#L560-L566)
- [whisper/transcriber.py:17-31](file://vllm_metal/stt/whisper/transcriber.py#L17-L31)
- [qwen3_asr/transcriber.py:12-28](file://vllm_metal/stt/qwen3_asr/transcriber.py#L12-L28)
- [qwen3_asr/adapter.py:14-27](file://vllm_metal/stt/qwen3_asr/adapter.py#L14-L27)
- [runtime.py:28-78](file://vllm_metal/stt/runtime.py#L28-L78)
- [serve.py:19-61](file://vllm_metal/stt/serve.py#L19-L61)

**章节来源**
- [loader.py:13-35](file://vllm_metal/stt/loader.py#L13-L35)
- [registry.py:19-47](file://vllm_metal/stt/registry.py#L19-L47)
- [runtime.py:28-78](file://vllm_metal/stt/runtime.py#L28-L78)

## 性能考虑
- dtype 与量化
  - 支持 float16/bfloat16/float32，优先 float16；可按配置进行量化（线性/Embedding）
- 特征提取
  - 使用向量化 STFT 与 Mel 滤波器，避免 Python 循环；Mel 滤波器结果缓存
- 长音频切分
  - 基于滑动 RMS 能量的静音点切分，控制窗口大小与重叠，减少跨段噪声
- 解码优化
  - Whisper：KV 缓存自回归解码；Qwen3：prefill + 步进 decode；预热（warm_up）触发 JIT 编译
- I/O 与格式
  - 优先 librosa，回退 ffmpeg；ffmpeg 超时可配置

[本节为通用性能建议，不直接分析具体文件]

## 故障排查指南
- 模型加载
  - 缺少 config.json 或权重文件：检查路径与下载状态
  - dtype 不支持：确认传入 dtype 在允许集合内
- 音频解码
  - ffmpeg 未安装或超时：安装 ffmpeg 并调整超时参数
  - librosa 导入失败：检查 librosa 安装与格式支持
- 请求适配
  - 缺少 mm_features 或 input_features：确保 vLLM 提供正确的多模态特征
- Whisper 解码
  - 语言/任务不支持：检查语言代码与任务是否在支持集合
  - 上下文窗口不足：减少提示长度或增加上下文
- Qwen3 ASR
  - 缺少提示 token：确保 prompt_token_ids 非空
  - 文本片段提取失败：确认 tokenizer 中的标记存在

**章节来源**
- [loader.py:23-86](file://vllm_metal/stt/loader.py#L23-L86)
- [audio.py:84-134](file://vllm_metal/stt/audio.py#L84-L134)
- [serve.py:51-60](file://vllm_metal/stt/serve.py#L51-L60)
- [whisper/transcriber.py:234-256](file://vllm_metal/stt/whisper/transcriber.py#L234-L256)
- [qwen3_asr/transcriber.py:48-50](file://vllm_metal/stt/qwen3_asr/transcriber.py#L48-L50)
- [qwen3_asr/adapter.py:58-64](file://vllm_metal/stt/qwen3_asr/adapter.py#L58-L64)

## 结论
STT 模块通过统一协议、运行时适配器与服务边界，实现了 Whisper 与 Qwen3 ASR 的无缝集成。其核心优势在于：
- 统一的输入/输出协议，简化上层集成
- 模型无关的运行时桥接，降低耦合
- 完整的音频处理管线与长音频切分策略
- 可扩展的配置与加载机制，支持量化与多 dtype

[本节为总结性内容，不直接分析具体文件]

## 附录

### API 一览（按文件）
- 协议与结果
  - [protocol.py:9-31](file://vllm_metal/stt/protocol.py#L9-L31)
- 加载与注册
  - [loader.py:21-105](file://vllm_metal/stt/loader.py#L21-L105)
  - [registry.py:19-47](file://vllm_metal/stt/registry.py#L19-L47)
- 运行时与服务
  - [runtime.py:28-78](file://vllm_metal/stt/runtime.py#L28-L78)
  - [serve.py:10-61](file://vllm_metal/stt/serve.py#L10-L61)
- 音频处理
  - [audio.py:55-420](file://vllm_metal/stt/audio.py#L55-L420)
- Whisper
  - [whisper/config.py:16-69](file://vllm_metal/stt/whisper/config.py#L16-L69)
  - [whisper/model.py:239-391](file://vllm_metal/stt/whisper/model.py#L239-L391)
  - [whisper/transcriber.py:43-378](file://vllm_metal/stt/whisper/transcriber.py#L43-L378)
- Qwen3 ASR
  - [qwen3_asr/config.py:72-135](file://vllm_metal/stt/qwen3_asr/config.py#L72-L135)
  - [qwen3_asr/model.py:474-606](file://vllm_metal/stt/qwen3_asr/model.py#L474-L606)
  - [qwen3_asr/transcriber.py:18-86](file://vllm_metal/stt/qwen3_asr/transcriber.py#L18-L86)
  - [qwen3_asr/adapter.py:14-94](file://vllm_metal/stt/qwen3_asr/adapter.py#L14-L94)