# 基于 Sherpa-onnx 的船舱驾驶室语音唤醒（KWS）与 VAD POC 技术架构与配置规范设计

## 1. 文档信息与设计原则

| 属性 | 内容 |
|---|---|
| 文档名称 | 语音唤醒（KWS）与 VAD POC 技术架构与配置规范设计 |
| 版本 | v1.0 |
| 日期 | 2026-12-04 |
| 关联前置文档 | [POC_PRD.md](./POC_PRD.md) |
| POC 开发与验证环境 | Windows 64 位 + Python 3.10+ |
| 生产迁移目标环境 | RK3588（64 位 Linux OS，4GB RAM，USB 麦克风） |

### 1.1 核心设计原则

1. **实时拾音与离线评测共用同一套流式核心引擎**：
   无论音频来自 USB 麦克风实时流还是本地 WAV 离线回放，统一经由相同的 `AudioPreprocessor → StreamingEngine（VAD + KWS + 状态机）` 处理，保证离线 72 小时批测调出的阈值和模型结论与实船/桌面实时表现 1:1 一致。
2. **流式零边界失真原则**：
   针对分片流式输入，重采样、高通滤波（HPF）及 VAD 窗口切分均严格维护跨帧状态（`soxr.ResampleStream`、有状态 `scipy.signal.sosfilt`、VAD `window_size` 余量缓冲），杜绝因每帧独立滤波或截断导致的爆音、频响畸变及语音首字漏检。
3. **配置驱动与模型可插拔原则**：
   模型注册表（含商用合规标签）、业务关键词与独立阈值、流水线模式（并行直通 vs. VAD 门控）及矩阵评测参数网格全部外置为 YAML 配置，并通过 Pydantic v2 在启动期强制校验，做到“零改代码切换模型与调参”。
4. **RK3588 跨平台无痛迁移原则**：
   音频采集严格选用跨平台 `sounddevice`（PortAudio），严禁引入 Windows 专属音频 API；推理层严格锁定 `sherpa-onnx` 纯 CPU ONNX Runtime 并暴露 `num_threads`，使核心代码可直接拷贝至 RK3588 Linux 环境复测。

---

## 2. 总体技术架构与流式数据流

### 2.1 分层技术架构

系统采用五层解耦架构：入口交互层、配置与注册表层、音频输入与预处理层、统一流式推理核心层、可观测性与批测引擎层。

```mermaid
flowchart TB
    subgraph L1["1. 入口交互与配套工具层"]
        CLI["CLI 入口 (realtime / benchmark / list-devices / validate-config)"]
        Tools["配套数据工具 (record_samples / mix_noise)"]
    end

    subgraph L2["2. 配置与模型注册表层"]
        CfgLoader["YAML 加载与 Pydantic v2 强校验"]
        ModelsCfg["models.yaml (KWS/VAD 路径、参数与商用合规标签)"]
        AppCfg["app.yaml (实时模式与状态机配置)"]
        BenchCfg["benchmark.yaml (矩阵组合、数据集与 KPI 门槛)"]
    end

    subgraph L3["3. 音频输入与预处理层"]
        MicSrc["MicAudioSource (sounddevice 实时采集)"]
        WavSrc["WavStreamAudioSource (soundfile 离线 100ms 切片)"]
        Preproc["AudioPreprocessor (混单声道 -> 16kHz 流式重采样 -> 有状态 SOS HPF)"]
    end

    subgraph L4["4. 统一流式推理核心 (StreamingEngine)"]
        PreRoll["PreRollBuffer (300~500ms 环形缓冲)"]
        VAD["VadAdapter (Silero v4/v5 / TEN VAD + 余量切窗)"]
        KWS["KwsAdapter (sherpa_onnx.KeywordSpotter + KeywordCompiler)"]
        FSM["VoiceStateMachine (IDLE <-> ACTIVE 双态流转 + 冷却防抖)"]
    end

    subgraph L5["5. 可观测性与矩阵评测层"]
        EvRec["AudioEvidenceRecorder (前 2s ~ 后 1s 现场切片留存)"]
        EvLog["EventLogger (events.jsonl + events.csv)"]
        ResMon["ResourceMonitor (RTF + 峰值 RSS 监控)"]
        Bench["BenchmarkRunner (ProcessPoolExecutor 多进程批测) + ReportGenerator"]
    end

    CLI --> CfgLoader
    CfgLoader --> ModelsCfg
    CfgLoader --> AppCfg
    CfgLoader --> BenchCfg

    MicSrc --> Preproc
    WavSrc --> Preproc

    Preproc --> PreRoll
    Preproc --> VAD
    Preproc --> KWS
    Preproc --> EvRec

    PreRoll --> KWS
    VAD --> FSM
    KWS --> FSM
    FSM --> EvRec
    FSM --> EvLog

    Bench --> WavSrc
    Bench --> ResMon
    EvLog --> Bench
    ResMon --> Bench
```

### 2.2 双链路流式数据流对比（模式 A vs. 模式 B）

`StreamingEngine` 支持在配置文件中按需切换 **模式 A（并行直通）** 与 **模式 B（VAD 门控 + Pre-roll）**。需要特别注意：**无论哪种模式，一旦状态机进入 `ACTIVE` 态，KWS 必须保持全量连续流式输入**，防止用户整句夹带退出词（如 `"好了没事了你退下退下吧"`）因 VAD 门控切换间隙或起振延迟而漏检。

```mermaid
flowchart LR
    AudioIn["预处理后音频帧 (16kHz / Mono / Float32)"] --> Split{"流水线模式"}

    Split -->|"模式 A: 并行直通"| EvBufA["EvidenceRingBuffer (始终留存最近 2.0s)"]
    Split -->|"模式 A: 并行直通"| KwsA["KwsAdapter (IDLE/ACTIVE 全程常驻流式解码)"]
    Split -->|"模式 A: 并行直通"| VadA["VadAdapter (ACTIVE 态切分模拟 ASR 语音段)"]

    Split -->|"模式 B: VAD 门控 + Pre-roll"| EvBufB["EvidenceRingBuffer (始终留存最近 2.0s)"]
    Split -->|"模式 B: VAD 门控 + Pre-roll"| PreBufB["PreRollBuffer (300~500ms 环形缓冲)"]
    Split -->|"模式 B: VAD 门控 + Pre-roll"| VadB["VadAdapter (全时检测语音起止)"]

    VadB -->|"IDLE 态且 VAD 刚起振"| FlushPre["先补送 PreRollBuffer 历史音频至 KWS"]
    VadB -->|"IDLE 态持续有声 或 ACTIVE 态全程"| FeedKwsB["持续送入当前帧至 KwsAdapter"]
    FlushPre --> FeedKwsB

    KwsA --> Fsm["VoiceStateMachine"]
    VadA --> Fsm
    FeedKwsB --> Fsm
    VadB --> Fsm
    Fsm -->|"命中唤醒/退出"| EvBufA
    Fsm -->|"命中唤醒/退出"| EvBufB
```

---

## 3. 工程目录结构与核心模块设计

### 3.1 推荐工程目录结构

```text
voice-cmd/
├── docs/
│   ├── POC_PRD.md                 # POC 需求规格文档
│   └── TECH_DESIGN.md             # 本文档：技术架构与配置规范设计
├── configs/
│   ├── models.yaml                # KWS/VAD 模型注册表与合规元数据
│   ├── app.yaml                   # 单组合实时/调试默认运行配置
│   └── benchmark.yaml             # 矩阵批测组合、数据集与 KPI 门槛配置
├── models/                        # 预训练模型权重目录（按 model_id 分目录存放）
│   ├── .gitkeep
│   ├── README.md                  # 模型下载指引与官方校验信息
│   ├── silero_vad_v4/
│   ├── silero_vad_v5/
│   ├── ten_vad/
│   ├── kws-zh-en-3M-fp32/
│   ├── kws-zh-en-3M-int8/
│   └── kws-wenetspeech-3.3M/
├── datasets/                      # 测试样本与清单文件目录
│   ├── positive/
│   ├── negative/
│   ├── cabin_noise/
│   └── manifests/
│       ├── positive_manifest.csv
│       └── negative_manifest.csv
├── src/
│   └── voice_cmd/
│       ├── __init__.py
│       ├── cli.py                 # 统一 CLI 命令行入口
│       ├── config/
│       │   ├── schema.py          # Pydantic v2 配置模型与启动校验
│       │   └── loader.py          # YAML 加载与路径解析器
│       ├── audio/
│       │   ├── source.py          # MicAudioSource & WavStreamAudioSource
│       │   ├── preprocess.py      # 混单声道、流式重采样、有状态 SOS HPF
│       │   └── ring_buffer.py     # 定长 Float32 环形缓冲区
│       ├── engines/
│       │   ├── vad.py             # VadAdapter（Silero v4/v5 & TEN VAD）
│       │   ├── kws.py             # KwsAdapter（sherpa_onnx.KeywordSpotter）
│       │   └── keyword_compiler.py # 中文词 -> tokens 转换与 tokens.txt 合法性校验
│       ├── pipeline/
│       │   ├── state_machine.py   # VoiceStateMachine（IDLE <-> ACTIVE 状态机）
│       │   └── streaming_engine.py # 模式 A/B 流式调度核心
│       ├── observability/
│       │   ├── logger.py          # EventLogger（JSONL/CSV）与终端状态渲染
│       │   ├── evidence.py        # AudioEvidenceRecorder（前 2s ~ 后 1s 切片）
│       │   └── metrics.py         # ResourceMonitor（RTF & RSS）
│       └── benchmark/
│           ├── manifest.py        # Manifest CSV 解析与校验
│           ├── evaluator.py       # 正样本命中判定与 72h 误唤醒统计口径
│           ├── runner.py          # ProcessPoolExecutor 矩阵调度执行器
│           └── report.py          # Markdown + CSV 横向对比报告生成器
├── tools/
│   ├── record_samples.py          # 交互式 USB 麦样本采集与 manifest 生成工具
│   └── mix_noise.py               # 船舱底噪按指定 SNR 混噪工具
├── outputs/
│   ├── logs/
│   ├── clips/
│   └── reports/
├── tests/
│   ├── test_preprocess.py         # HPF 跨帧连续性与重采样精度测试
│   ├── test_vad_adapter.py        # VAD window_size 余量切分测试
│   ├── test_keyword_compiler.py   # 词表校验与无效 token 拦截测试
│   ├── test_state_machine.py      # IDLE/ACTIVE 转移、冷却期与夹带退出测试
│   └── test_evaluator.py          # 唤醒率、夹带召回率与 72h 误唤醒公式测试
└── pyproject.toml
```

### 3.2 音频采集与预处理模块（`audio/`）

#### 统一帧数据结构
```python
@dataclass(slots=True)
class AudioFrame:
    samples: np.ndarray   # 1D float32, 值域 [-1.0, 1.0]
    sample_rate: int      # 原始采样率（预处理后固定为 16000）
    pts_ms: float         # 当前帧起始时间戳（相对会话/文件起点的毫秒数）
    eof: bool = False     # 是否为离线文件最后一帧
```

#### 核心组件职责
1. **`AudioSource` 抽象与实现（`audio/source.py`）**：
   - `MicAudioSource`：基于 `sounddevice.InputStream` 在音频回调线程中将采集块非阻塞推入有界 `queue.Queue`，主循环按配置帧长（默认 `100ms`）消费；支持通过设备索引或名称关键字匹配 USB 麦克风，并提供 `list_input_devices()` 列出系统设备。
   - `WavStreamAudioSource`：基于 `soundfile.SoundFile` 流式按块读取本地 `.wav`（等效 `100ms` 帧长，若原生为 48kHz 则每块读取 `4800` 帧），**全速读取不调用 `time.sleep`**，为 72 小时负样本高速跑批提供基础吞吐。
2. **`AudioPreprocessor`（`audio/preprocess.py`）**：
   - **混单声道**：若通道数 `C > 1`，按 `samples.mean(axis=1)` 转为单声道 `float32`。
   - **16kHz 流式重采样**：当输入采样率 `!= 16000` 时，优先使用 `soxr.ResampleStream(in_rate, 16000, num_channels=1, dtype="float32")`（若目标平台未安装 `soxr`，回退至 `scipy.signal.resample_poly`）。流式 `ResampleStream` 在每个会话/文件结束时通过 `reset()` 清空内部历史状态。
   - **有状态高通滤波（HPF）**：当 `hpf.enabled = true` 时，初始化阶段调用 `scipy.signal.butter(order, cutoff_hz, btype="highpass", fs=16000, output="sos")` 生成二阶节系数 `sos` 和初始状态 `zi = scipy.signal.sosfilt_zi(sos) * 0.0`；每帧执行 `filtered, self._zi = scipy.signal.sosfilt(self._sos, frame, zi=self._zi)`，并在切换文件或重置会话时调用 `reset()`。**严禁对每个 100ms 分片单独无状态滤波**，以消除帧边界脉冲爆音。

### 3.3 VAD 适配器模块（`engines/vad.py`）

#### 对齐 `sherpa-onnx` Python API
`VadAdapter` 统一封装 `sherpa_onnx.VoiceActivityDetector`，自动映射不同引擎的原生参数：
- **Silero VAD（v4 / v5）**：填充 `vad_config.silero_vad`（`model`, `threshold`, `neg_threshold`, `min_silence_duration`, `min_speech_duration`, `max_speech_duration`, `window_size=512`）。
- **TEN VAD**：填充 `vad_config.ten_vad`（`model`, `threshold`, `min_silence_duration`, `min_speech_duration`, `max_speech_duration`, `window_size=256`）。
- 通用设置：`vad_config.sample_rate = 16000`、`vad_config.num_threads`、`vad_config.provider = "cpu"`、`vad_config.debug = False`，实例创建为 `sherpa_onnx.VoiceActivityDetector(vad_config, buffer_size_in_seconds=30)`。

#### 精确 `window_size` 余量缓冲与输出契约
上游预处理帧通常为 `100ms`（1600 采样点），但 `1600 % 512 != 0`（Silero 默认 `window_size=512`）。`VadAdapter` 内部必须维护 `_remainder: np.ndarray`：
1. 每次收到新音频先与 `_remainder` 拼接；
2. 仅将 `N * window_size` 个整窗采样点切片送入 `vad.accept_waveform(chunk)`，不足一个 `window_size` 的尾部样本留在 `_remainder` 等待下一帧；
3. 会话或文件 `eof=True` 时，可对尾部不足一窗的余量补零冲刷（`vad.flush()`）；
4. 每次推理返回结构化结果 `VadStepResult(is_speech: bool, speech_just_started: bool, segments: list[np.ndarray])`：
   - `is_speech` 读取 `vad.is_speech_detected()`；
   - 循环 `while not vad.empty(): segments.append(vad.front.samples); vad.pop()` 取出所有已闭合语音段；
5. 提供 `clear()` / `reset()` 方法：在退出 `ACTIVE` 态时立即清空内部缓冲语音段与 `_remainder`，避免退出词后的尾音（如 `"吧"`）泄漏。

### 3.4 KWS 适配器与词表编译器（`engines/kws.py`, `engines/keyword_compiler.py`）

#### 对齐 `sherpa-onnx` Python API
`KwsAdapter` 封装 `sherpa_onnx.KeywordSpotter`：
- 初始化：
  ```python
  kws = sherpa_onnx.KeywordSpotter(
      tokens=model_cfg.tokens,
      encoder=model_cfg.encoder,
      decoder=model_cfg.decoder,
      joiner=model_cfg.joiner,
      num_threads=model_cfg.num_threads,
      provider="cpu",
      keywords_file=compiled_keywords_path,
  )
  stream = kws.create_stream()
  ```
- 流式推理循环：
  1. 送入音频：`stream.accept_waveform(16000, samples)`；
  2. 解码：`while kws.is_ready(stream): kws.decode_stream(stream)`；
  3. 读出结果：`res = kws.get_result(stream)`（兼容字符串或含 `.keyword` 属性的对象，去除空白后判非空）；
  4. **命中后立即重置流**：一旦识别到有效关键词，**必须立即调用 `kws.reset_stream(stream)`**，清空解码器束搜索残留状态，防止同一句触发多次或影响后续整句夹带识别；
  5. 通过反查编译器维护的 `label -> KeywordSpec` 映射表，确定命中的业务词角色（`wake` 或 `exit`）。

#### `KeywordCompiler` 词表编译与启动期硬校验
不同模型的 `tokens.txt` 切分粒度不同（如 `ppinyin` 声母韵母、`phone+ppinyin` 中英混合音素、或字/BPE）。`KeywordCompiler` 负责在模型加载前完成以下流水线：
1. 读取目标模型的 `tokens.txt`，构建合法 token 集合 `valid_tokens: set[str]`。
2. 对配置中的每条关键词（唤醒词和退出词）：
   - 若配置了 `tokens_override`（例如处理多音字 `"长"` 或特殊模型音素），直接使用覆写串并按空白分词；
   - 否则按模型的 `tokens_type`（如 `ppinyin` / `phone+ppinyin`）调用 `pypinyin` 将中文词自动转为带声调声韵母序列（例如 `"小智小智"` → `x iǎo zh ì x iǎo zh ì`）。
3. **严格逐 token 校验**：检查展开后的每个 token 是否均在 `valid_tokens` 中。若发现任一未知 token，**立即抛出 `KeywordValidationError`**（输出模型 ID、原词与非法 token 详情）并中止程序启动，杜绝模型加载后“静默不唤醒”。
4. 生成标准 `sherpa-onnx` `keywords.txt` 临时/缓存文件，单行语法严格对齐官方格式：
   ```text
   <token_1> <token_2> ... <token_n> :<boosting_score> #<trigger_threshold> @<label>
   ```
   示例：
   ```text
   x iǎo zh ì x iǎo zh ì :1.5 #0.25 @小智小智
   t uì x ià t uì x ià :1.2 #0.20 @退下退下
   ```

### 3.5 双态状态机（`pipeline/state_machine.py`）

#### 状态流转图

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> ACTIVE: "WAKE_DETECTED (非冷却期)"
    IDLE --> IDLE: "EXIT_DETECTED (忽略并记调试日志)"
    ACTIVE --> IDLE: "EXIT_DETECTED (孤立或整句夹带，非冷却期)"
    ACTIVE --> IDLE: "SILENCE_TIMEOUT (静音超时兜底，可关闭)"
    ACTIVE --> ACTIVE: "WAKE_DETECTED (忽略或刷新活跃计时)"
```

#### 完整状态转移规范表

| 当前状态 | 触发事件 | 前置条件 | 状态迁移 | 原子执行动作 |
|---|---|---|---|---|
| `IDLE` | `WAKE_DETECTED` | `pts_ms >= cooldown_until_ms` | `IDLE → ACTIVE` | 记录唤醒事件日志；触发 `EvidenceRecorder`；更新 `cooldown_until_ms = pts_ms + cooldown_ms`；重置活跃静音计时器 `last_speech_ms = pts_ms`；可选播放提示音 |
| `IDLE` | `WAKE_DETECTED` | `pts_ms < cooldown_until_ms` | 保持 `IDLE` | 记入调试日志 `suppressed_by_cooldown`（不计入有效事件） |
| `IDLE` | `EXIT_DETECTED` | 任意 | 保持 `IDLE` | 不切态；记录 `ignored_exit_in_idle` 调试事件供误检分析 |
| `ACTIVE` | `EXIT_DETECTED` | `pts_ms >= cooldown_until_ms` | `ACTIVE → IDLE` | **立即停止模拟识别语音捕获**；调用 `vad.clear()` 清空残余语音段；记录退出事件日志；触发 `EvidenceRecorder`；更新 `cooldown_until_ms = pts_ms + cooldown_ms`；可选播放提示音 |
| `ACTIVE` | `VAD_SEGMENT_READY` | 未触发退出 | 保持 `ACTIVE` | 输出模拟识别语音段起止时间与时长日志（可选落盘语音段 `.wav`）；刷新 `last_speech_ms` |
| `ACTIVE` | `WAKE_DETECTED` | 任意 | 保持 `ACTIVE` | 按 `active_wake_policy`（`ignore` 或 `refresh_timer`）处理 |
| `ACTIVE` | `TICK`（静音超时检查） | `silence_timeout_s > 0` 且持续无声超阈值 | `ACTIVE → IDLE` | 记录 `silence_timeout_exit` 事件并清空 VAD 缓存（**纯退出词评测时置 `silence_timeout_s: 0` 关闭**） |

### 3.6 可观测性与音频现场留存（`observability/`）

1. **`AudioEvidenceRecorder`（`observability/evidence.py`）**：
   - 内部维持定长 `2.0s`（`32000` 采样点，可配置）的 `RingBuffer`，每一帧经过预处理后的 16kHz 音频均无条件写入。
   - 当状态机发出有效 `WAKE_DETECTED` 或 `EXIT_DETECTED` 事件时：
     - 立即从 `RingBuffer` 拷贝触发时刻前 `pre_trigger_s`（默认 `2.0s`）音频；
     - 在 `_pending_clips` 中注册一个 `PendingClip` 任务，继续收集触发时刻后 `post_trigger_s`（默认 `1.0s`）音频；
     - 后置时长收满后，将 `[前 2s + 后 1s]` 拼接写盘为 16kHz/16-bit PCM `.wav`；
     - **EOF 强制刷盘**：离线单个 WAV 结束时，若 `_pending_clips` 仍有未收满 1.0s 的切片，立即将已收集样本直接落盘，保证文件末尾处的触发也能完整留档。
2. **`EventLogger`（`observability/logger.py`）**：
   - 同步写入结构化 `events.jsonl`（全字段追溯）和汇总 `events.csv`（便于表格筛选分析）。
   - 实时模式下通过 `rich` 在终端动态刷新当前状态（`IDLE` / `ACTIVE`）、实时 RMS 音量电平条、VAD 状态指示及最近 5 条命中事件。
3. **`ResourceMonitor`（`observability/metrics.py`）**：
   - 精确累计音频送入 VAD + KWS 的纯推理耗时 `infer_time_s`，结合总音频时长计算 `RTF = infer_time_s / total_audio_duration_s`；
   - 在每次批测组合运行期间周期性读取 `psutil.Process().memory_info().rss`，记录模型加载后与运行期间峰值内存（MB）。

### 3.7 矩阵批测与报告引擎（`benchmark/`）

1. **进程级模型复用并发（`benchmark/runner.py`）**：
   - 将 `benchmark.yaml` 展开为待评测组合列表 `ComboSpec = (kws_id, vad_id, pipeline_mode, hpf_enabled, wake_score, wake_threshold, exit_score, exit_threshold, vad_threshold)`。
   - 为避免多进程反复加载 ONNX 模型权重，每个组合内采用 `ProcessPoolExecutor(max_workers=num_workers)` 并使用进程池 `initializer` 在每个 Worker 进程启动时**一次性加载该组合的 `KwsAdapter` 与 `VadAdapter`**；Worker 处理每个分片 WAV 前仅执行轻量级 `preprocessor.reset()`、`vad.clear()` 与 `kws.reset_stream()`，确保 **≥ 72 小时**负样本集可在较短时间内完成全量流式评测且结果与单进程完全一致。
2. **评测判定口径（`benchmark/evaluator.py`）**：
   - **正样本匹配**：对每条正样本（含唤醒词、孤立退出词、整句夹带退出词），若在 `[keyword_start_s, keyword_end_s + match_tolerance_s]`（默认容差 `1.5s`，若清单未标注起止时间则放宽至整条音频范围）内检出目标词，记为命中（TP=1，单条样本上限为 1）；否则记为漏检（FN）并记录文件 ID。
   - **退出词前置进入态**：评测退出词正样本时，每条样本起始前状态机预置为 `ACTIVE` 态，专门验证在模拟识别态下的孤立及整句夹带检出能力。
   - **负样本误唤醒折算**：负样本集评测全程起始于 `IDLE` 态；在冷却期去抖下统计总触发次数 `FA_count` 与有效总时长 `total_hours`，计算 `FA_per_72h = (FA_count / total_hours) * 72`。
3. **报告生成（`benchmark/report.py`）**：
   - 自动生成机器可读的 `summary.csv` 与人类可读的 `report.md`；
   - 按 `commercial_status` 与 `KPI_PASS` 状态分组排序，直接给出“商用合规且全部指标达标的推荐组合清单”及“漏检样本与误唤醒切片索引”。

### 3.8 CLI 与配套工具规范

| 命令 / 工具 | 核心参数 | 功能说明 |
|---|---|---|
| `voice-cmd list-devices` | 无 | 枚举当前系统可用音频输入设备（索引、名称、默认采样率、通道数） |
| `voice-cmd validate-config` | `--app`, `--models`, `--benchmark` | 静态校验所有 YAML 配置、模型文件存在性及所有模型的关键词 token 合法性 |
| `voice-cmd realtime` | `--app`, `--kws-id`, `--vad-id`, `--mode`, `--device` | 启动 USB 麦实时流式交互与终端面板，支持命令行快速覆写模型与流水线模式 |
| `voice-cmd benchmark` | `--benchmark`, `--models`, `--workers`, `--output-dir` | 运行全量矩阵对比评测，保存事件日志、现场切片与 Markdown/CSV 对比报告 |
| `tools/record_samples.py` | `--device`, `--category`, `--speaker`, `--env`, `--out-dir` | 交互式按回车录制正样本/近音词/船舱底噪，自动归一化或存为 WAV 并追加写入 `manifest.csv` |
| `tools/mix_noise.py` | `--clean-manifest`, `--noise-dir`, `--snr-list`, `--out-dir` | 将干净近场人声与船舱实录底噪按指定 SNR（如 `15,10,5` dB）随机段混合，生成轻噪测试集与对应清单 |

---

## 4. 配置文件规范（YAML Schema 与完整示例）

配置拆分为三份独立 YAML 文件，实现**“静态资产与合规档案（`models.yaml`）”、“单次运行参数（`app.yaml`）”和“矩阵实验定义（`benchmark.yaml`）”**三者职责解耦，便于版本管理与反复对比调参。

### 4.1 模型注册表配置（`configs/models.yaml`）

```yaml
version: 1

vad_models:
  silero_vad_v4:
    engine: "silero_vad"
    model_path: "models/silero_vad_v4/silero_vad.onnx"
    window_size: 512                  # 32ms @ 16kHz
    default_threshold: 0.50
    default_min_speech_duration: 0.25
    default_min_silence_duration: 0.25
    default_max_speech_duration: 15.0
    num_threads: 1
    license: "MIT"
    commercial_status: "commercial_approved"
    license_notes: "snakers4/silero-vad 官方 MIT 许可，无附加商用限制"

  silero_vad_v5:
    engine: "silero_vad"
    model_path: "models/silero_vad_v5/silero_vad_v5.onnx"
    window_size: 512
    default_threshold: 0.50
    default_min_speech_duration: 0.25
    default_min_silence_duration: 0.25
    default_max_speech_duration: 15.0
    num_threads: 1
    license: "MIT"
    commercial_status: "commercial_approved"
    license_notes: "Silero VAD v5，MIT 许可，重点对比低频船舱噪声下抑制效果"

  ten_vad:
    engine: "ten_vad"
    model_path: "models/ten_vad/ten-vad.onnx"
    window_size: 256                  # 16ms @ 16kHz
    default_threshold: 0.50
    default_min_speech_duration: 0.25
    default_min_silence_duration: 0.25
    default_max_speech_duration: 15.0
    num_threads: 1
    license: "Modified-Apache-2.0"
    commercial_status: "legal_review_required"
    license_notes: "含不得与 Agora 竞争及赋能竞品条款，量产前需法务确认"

kws_models:
  kws_zh_en_3m_fp32:
    precision: "fp32"
    encoder: "models/kws-zh-en-3M-fp32/encoder-epoch-12-avg-2-chunk-16-left-64.onnx"
    decoder: "models/kws-zh-en-3M-fp32/decoder-epoch-12-avg-2-chunk-16-left-64.onnx"
    joiner: "models/kws-zh-en-3M-fp32/joiner-epoch-12-avg-2-chunk-16-left-64.onnx"
    tokens: "models/kws-zh-en-3M-fp32/tokens.txt"
    tokens_type: "ppinyin"             # ppinyin | phone+ppinyin | raw_tokens
    num_threads: 1
    license: "Apache-2.0"
    commercial_status: "legal_review_required"
    license_notes: "sherpa-onnx 官方标注权重为 Apache-2.0，建议法务留存仓库协议快照并复核训练数据风险"

  kws_zh_en_3m_int8:
    precision: "int8"
    encoder: "models/kws-zh-en-3M-int8/encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
    decoder: "models/kws-zh-en-3M-int8/decoder-epoch-12-avg-2-chunk-16-left-64.onnx"
    joiner: "models/kws-zh-en-3M-int8/joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
    tokens: "models/kws-zh-en-3M-int8/tokens.txt"
    tokens_type: "ppinyin"
    num_threads: 1
    license: "Apache-2.0"
    commercial_status: "legal_review_required"
    license_notes: "zh-en-3M int8 量化版，重点对比与 fp32 的误唤醒率及 RK3588 CPU RTF"

  kws_wenetspeech_3_3m_int8:
    precision: "int8"
    encoder: "models/kws-wenetspeech-3.3M/encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
    decoder: "models/kws-wenetspeech-3.3M/decoder-epoch-12-avg-2-chunk-16-left-64.onnx"
    joiner: "models/kws-wenetspeech-3.3M/joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
    tokens: "models/kws-wenetspeech-3.3M/tokens.txt"
    tokens_type: "ppinyin"
    num_threads: 1
    license: "Unspecified (WenetSpeech-derived)"
    commercial_status: "baseline_only"
    license_notes: "基于 WenetSpeech L 训练，未附独立商用授权，仅作效果对比基准"
```

### 4.2 单次运行与实时模式配置（`configs/app.yaml`）

```yaml
version: 1
models_registry: "configs/models.yaml"

runtime:
  kws_model_id: "kws_zh_en_3m_int8"
  vad_model_id: "silero_vad_v5"
  pipeline_mode: "parallel"           # parallel (模式A) | vad_gated (模式B)
  pre_roll_ms: 400                    # 仅 mode=vad_gated 生效，建议 300~500ms

audio:
  device: null                        # null 表示系统默认，也可填设备索引或名称子串（如 "USB"）
  target_sample_rate: 16000
  frame_duration_ms: 100              # 每帧 1600 samples @ 16kHz
  hpf:
    enabled: true                     # 船舱低频引擎轰鸣高通滤波开关
    cutoff_hz: 90.0                   # 建议 80~100Hz
    order: 2                          # Butterworth SOS 阶数

vad_params:
  threshold: 0.50
  min_speech_duration: 0.25
  min_silence_duration: 0.30
  max_speech_duration: 15.0

keywords:
  wake:
    - text: "小智小智"
      boosting_score: 1.50
      trigger_threshold: 0.30         # 唤醒词偏严格，压低 72h 误唤醒
      tokens_override: null           # 可选显式指定 token 串，如 "x iǎo zh ì x iǎo zh ì"
  exit:
    - text: "退下退下"
      boosting_score: 1.80
      trigger_threshold: 0.20         # 退出词适度放宽，保障整句夹带连读召回
      tokens_override: null

state_machine:
  cooldown_ms: 1200                   # 防抖冷却期（1.2s）
  silence_timeout_s: 0                # 0 表示关闭；实际可配如 30s
  active_wake_policy: "refresh_timer" # ignore | refresh_timer
  save_asr_segments: false            # ACTIVE 态下是否保存 VAD 切分语音段（调试用）
  play_beep: true                     # 实时模式下是否播放状态切换提示音

observability:
  log_dir: "outputs/logs"
  clips_dir: "outputs/clips"
  save_evidence_clips: true
  clip_pre_seconds: 2.0               # 触发前留存 2s
  clip_post_seconds: 1.0              # 触发后留存 1s
```

### 4.3 矩阵批测配置（`configs/benchmark.yaml`）

```yaml
version: 1
models_registry: "configs/models.yaml"
base_app_config: "configs/app.yaml"

datasets:
  positive_manifest: "datasets/manifests/positive_manifest.csv"
  negative_manifest: "datasets/manifests/negative_manifest.csv"
  match_tolerance_s: 1.5              # 正样本关键词结束后的匹配容差窗口

execution:
  num_workers: 4                      # 并发 Worker 进程数（按可用 CPU 核调整）
  num_threads_per_worker: 1           # 每个 Worker 内部 ONNX 线程数，防止核争抢
  output_dir: "outputs/reports"
  save_false_alarm_clips: true        # 仅对负样本误唤醒与调试样本留存切片，节省磁盘
  save_missed_positive_list: true

matrix:
  kws_models:
    - "kws_zh_en_3m_fp32"
    - "kws_zh_en_3m_int8"
    - "kws_wenetspeech_3_3m_int8"
  vad_models:
    - "silero_vad_v4"
    - "silero_vad_v5"
    - "ten_vad"
  pipeline_modes:
    - "parallel"
    - "vad_gated"
  hpf_enabled:
    - false
    - true
  param_grid:
    - name: "strict_wake_loose_exit"
      wake_boosting_score: 1.50
      wake_trigger_threshold: 0.35
      exit_boosting_score: 1.80
      exit_trigger_threshold: 0.20
      vad_threshold: 0.50
    - name: "balanced"
      wake_boosting_score: 1.50
      wake_trigger_threshold: 0.30
      exit_boosting_score: 1.80
      exit_trigger_threshold: 0.22
      vad_threshold: 0.50
    - name: "high_recall"
      wake_boosting_score: 1.60
      wake_trigger_threshold: 0.25
      exit_boosting_score: 2.00
      exit_trigger_threshold: 0.18
      vad_threshold: 0.45

kpi_targets:
  min_quiet_wake_tpr: 0.95            # 安静近场唤醒率 >= 95%
  min_noisy_wake_tpr: 0.90            # 轻度噪声唤醒率 >= 90%
  min_isolated_exit_recall: 0.95      # 孤立退出词召回率 >= 95%
  min_embedded_exit_recall: 0.90      # 整句夹带退出词召回率 >= 90%
  max_fa_per_72h: 1.0                 # 误唤醒率 <= 1 次 / 72 小时
  max_latency_ms: 500.0               # 端到端延迟 <= 500ms
  max_rtf: 0.30                       # 纯 CPU RTF < 0.30
  max_rss_mb: 300.0                   # 峰值内存 < 300MB
```

### 4.4 配置字段约束与 Pydantic v2 启动前校验规则

系统在加载配置时使用 Pydantic v2 执行强类型与语义校验，任何不合规项在推理开始前直接拦截：
1. **模型文件存在性校验**：检查所有被选中或参与批测模型的 `model_path`、`encoder`、`decoder`、`joiner`、`tokens` 文件在本地存在。
2. **合规枚举校验**：`commercial_status` 仅允许 `commercial_approved`、`legal_review_required`、`baseline_only` 三种取值。
3. **VAD 窗口对齐校验**：`Silero VAD` 强制要求 `window_size` 为合法值（16kHz 下为 `512`），`TEN VAD` 默认 `256`；`pre_roll_ms` 取值范围限定 `[100, 2000]`。
4. **参数合法范围校验**：`trigger_threshold` 限定 `(0.0, 1.0]`，`hpf.cutoff_hz` 限定 `[20.0, 500.0]`，`frame_duration_ms` 限定 `[10, 500]`。
5. **词表编译校验**：加载配置后立即实例化 `KeywordCompiler` 对每个参与运行的 KWS 模型完成词表解析与 `tokens.txt` 存在性校验。

---

## 5. 数据与输出格式规范

### 5.1 正样本清单（`positive_manifest.csv`）

| 字段名 | 类型 | 必填 | 示例值 | 说明 |
|---|---|---|---|---|
| `sample_id` | string | 是 | `pos_0001` | 全局唯一编号 |
| `wav_path` | string | 是 | `datasets/positive/wake_quiet_01.wav` | 音频路径（相对工程根目录或绝对路径） |
| `category` | enum | 是 | `wake_quiet` | `wake_quiet` / `wake_noisy` / `exit_isolated` / `exit_embedded` |
| `expected_keyword` | string | 是 | `小智小智` | 期望命中的业务关键词 |
| `keyword_role` | enum | 是 | `wake` | `wake` / `exit` |
| `acoustic_env` | string | 是 | `quiet` | `quiet` / `cabin_snr15` / `cabin_snr10` / `real_cabin` |
| `snr_db` | float | 否 | `15.0` | 混噪样本的信噪比（dB），纯实录留空 |
| `speaker_id` | string | 是 | `spk_01_m` | 说话人标识 |
| `keyword_start_s` | float | 否 | `1.20` | 关键词起始时间（秒），用于精确计算延迟与匹配窗 |
| `keyword_end_s` | float | 否 | `2.15` | 关键词结束时间（秒） |
| `notes` | string | 否 | `整句: 好了没事了你退下退下吧` | 原始文本或语速/口音备注 |

### 5.2 负样本清单（`negative_manifest.csv`）

| 字段名 | 类型 | 必填 | 示例值 | 说明 |
|---|---|---|---|---|
| `sample_id` | string | 是 | `neg_0001` | 全局唯一编号 |
| `wav_path` | string | 是 | `datasets/negative/cabin_vhf_01.wav` | 负样本音频路径 |
| `category` | enum | 是 | `cabin_real` | `cabin_real` / `vhf_radio` / `mandarin_speech` / `confusable_words` |
| `duration_s` | float | 否 | `1800.0` | 音频时长（秒）；若留空则在扫描阶段自动读取 WAV 头填充 |
| `notes` | string | 否 | `驾驶室航行实录含VHF电台与主机轰鸣` | 场景说明 |

### 5.3 结构化事件日志（`events.jsonl`）

每行一条 JSON 记录，实时模式与离线批测使用同一 Schema：

```json
{
  "run_id": "20261204_230012",
  "combo_id": "kws_zh_en_3m_int8__silero_vad_v5__parallel__hpf_on__balanced",
  "source_type": "offline",
  "sample_id": "pos_0042",
  "wav_path": "datasets/positive/exit_emb_042.wav",
  "pts_ms": 2300.0,
  "event_type": "EXIT_DETECTED",
  "state_before": "ACTIVE",
  "state_after": "IDLE",
  "keyword": "退下退下",
  "keyword_role": "exit",
  "trigger_threshold": 0.22,
  "boosting_score": 1.8,
  "estimated_latency_ms": 180.0,
  "evidence_clip_path": "outputs/clips/20261204_230012/kws_zh_en_3m_int8__silero_vad_v5__parallel__hpf_on__balanced/EXIT_DETECTED_退下退下_pos_0042_2300ms.wav"
}
```

### 5.4 现场切片命名规范

所有留存音频统一写为 `16kHz / 16-bit PCM / Mono` 格式 WAV，存储路径结构如下：
```text
outputs/clips/{run_id}/{combo_id}/{event_type}_{keyword}_{sample_id}_{pts_ms}ms.wav
```
- 实时模式 `sample_id` 固定记为 `realtime`，`pts_ms` 为自会话启动起的毫秒偏移。

### 5.5 横向评测汇总表（`summary.csv` 字段列表）

| 字段 | 说明 |
|---|---|
| `combo_id` | 实验组合唯一标识 |
| `kws_model_id` / `kws_precision` / `kws_commercial_status` | KWS 模型、精度与商用合规标签 |
| `vad_model_id` / `vad_commercial_status` | VAD 模型与商用合规标签 |
| `pipeline_mode` / `hpf_enabled` / `param_preset` | 流水线模式、高通滤波开关与参数预设名 |
| `quiet_wake_tpr` / `noisy_wake_tpr` | 安静近场与轻噪唤醒率 |
| `isolated_exit_recall` / `embedded_exit_recall` | 退出词孤立与整句夹带召回率 |
| `neg_total_hours` / `fa_count` / `fa_per_72h` | 负样本总时长（小时）、误唤醒总次数及折算 72h 误唤醒率 |
| `avg_latency_ms` / `p95_latency_ms` | 触发延迟均值与 P95（毫秒） |
| `rtf` / `peak_rss_mb` | 纯 CPU 实时率与峰值常驻内存（MB） |
| `kpi_pass` | 是否全部满足第 3 章 KPI 门槛（`PASS` / `FAIL`） |
| `commercial_ready` | 所选 `(KWS + VAD)` 是否无 `baseline_only` 阻断项（`YES` / `LEGAL_REVIEW` / `NO`） |

---

## 6. 技术栈选型、RK3588 迁移清单与关键避坑指南

### 6.1 依赖库与双平台（Windows x64 / RK3588 ARM64 Linux）兼容矩阵

| 组件 / 库 | 用途 | Windows x64 | RK3588 ARM64 Linux | 选型理由 |
|---|---|---|---|---|
| `sherpa-onnx` | KWS & VAD 核心推理引擎 | 原生支持 wheel | 原生提供 `aarch64` wheel | Apache-2.0，纯 C++ ONNX Runtime 封装，API 全平台一致 |
| `sounddevice` | USB 麦克风实时采集 | PortAudio (WASAPI/MME) | PortAudio (ALSA/PulseAudio) | 零平台分支代码，最易在 Linux/Windows 间无缝迁移 |
| `soundfile` | 离线 WAV 流式读写与切片落盘 | libsndfile wheel | libsndfile wheel | 支持按块逐帧流式读取大文件（低内存占用） |
| `soxr`（主）/ `scipy`（备） | 44.1/48kHz → 16kHz 流式重采样 & HPF | 原生 wheel | 原生 `aarch64` wheel | `soxr.ResampleStream` 适合流式抗混叠重采样；`scipy.signal.sosfilt` 支撑有状态滤波器 |
| `numpy` | 音频数组、环形缓冲与混噪运算 | 原生 wheel | 原生 `aarch64` wheel | 基础数值计算标准库 |
| `pypinyin` | 中文关键词转带声调拼音 token | 纯 Python | 纯 Python | 支持将配置文件中的 `"小智小智"` 自动映射到模型拼音词表 |
| `pydantic` & `pyyaml` | YAML 加载与强类型校验 | 原生 wheel | 原生 wheel | 启动期拦截模型路径缺失、无效阈值与非法配置 |
| `psutil` | 进程 RSS 峰值内存采样 | 原生 wheel | 原生 `aarch64` wheel | 用于采集资源基线指标 |
| `rich` | 终端实时状态面板与报告美化 | 纯 Python | 纯 Python | 无需 GUI 即可实现清晰的实时交互界面与进度条 |

### 6.2 RK3588 迁移检查清单

1. **音频后端与权限**：在 RK3588（Ubuntu/Debian ARM64）安装系统级 `libportaudio2` 与 `libsndfile1`，并将运行用户加入 `audio` 用户组（`usermod -aG audio $USER`），通过 `voice-cmd list-devices` 确认目标 USB 麦克风在 ALSA 中正确识别且默认采样率（通常 48kHz）可正常重采样。
2. **CPU 大小核调度与线程数**：RK3588 为 `4×Cortex-A76 + 4×Cortex-A55` 架构。生产部署时优先保持 `num_threads=1`（或 `2`），必要时通过 `taskset` 绑定 A76 核心测试延迟抖动，验证 `RTF` 与功耗表现。
3. **量化精度复测**：在 x86 Windows 与 ARM64 RK3588 上分别跑同一段样本，核对 `int8` 模型在 ARM64 NEON 指令集下的加速收益及与 `fp32` 之间的数值一致性。
4. **日志与切片磁盘控制**：RK3588 板载 eMMC 空间有限，迁移生产环境时按配置关闭全量语音段落盘，仅保留告警/触发切片并设置最大留存滚动上限。

### 6.3 关键工程避坑指南

1. **有状态高通滤波不可逐帧重置**：必须持久化 `sosfilt` 的状态向量 `zi`，仅在切换 WAV 文件或重启会话时重置，否则每 100ms 会产生明显阶跃噪声，直接推高误唤醒率。
2. **VAD `window_size` 严格对齐**：Silero VAD 固定以 `512` 样本（32ms）为步进，TEN VAD 以 `256` 样本（16ms）为步进；上游 `100ms`（1600 样本）帧不可直接假设整除，必须通过 `_remainder` 缓冲做整数窗切分。
3. **KWS 命中后必须立即 `reset_stream`**：`sherpa_onnx.KeywordSpotter` 在命中关键词后不会自动清除解码流内部路径状态，不调用 `reset_stream(stream)` 会导致同一段话在后续数帧内反复上报同一关键词。
4. **模式 B（VAD 门控）在 `ACTIVE` 态必须解除门控**：若 `ACTIVE` 态仍依赖 VAD 起振后再向 KWS 送流，当用户用平稳连贯语调说出 `"好了没事了你退下退下吧"` 时，若此前处于讲话持续态或短暂微停顿可能导致退出词响应滞后甚至漏检；因此模式 B 仅在 `IDLE` 态做门控节电/降噪，一旦进入 `ACTIVE` 态需全量持续送入 KWS。
5. **退出 `ACTIVE` 态瞬间同步清理 VAD 缓存**：检出 `"退下退下"` 后若不调用 `vad.clear()`，用户紧随其后的尾音（如 `"吧"`）或后续背景对话仍可能作为闭合语音段被吐出给模拟识别器。
6. **批测多进程按组合复用模型实例**：72 小时负样本若包含数千个音频分片，切忌对每个 WAV 文件重新加载一次 `.onnx` 模型，必须采用 Worker 进程级模型驻留 + 单文件间轻量 `reset()`，以保证批测吞吐效率。
