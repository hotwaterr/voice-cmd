# voice-cmd：基于 Sherpa-onnx 的船舱语音唤醒（KWS）与 VAD POC

本仓库用于验证船舱驾驶室近场场景下的语音唤醒与退下控制链路（Windows + Python 验证，平滑迁移至 RK3588 ARM64 Linux + USB 麦克风）。

- 需求规格说明书：[docs/POC_PRD.md](docs/POC_PRD.md)
- 技术架构与配置规范：[docs/TECH_DESIGN.md](docs/TECH_DESIGN.md)
- 预训练模型放置说明：[models/README.md](models/README.md)

---

## 1. 环境准备与安装

### 1.1 Windows（POC 开发与验证环境）

建议使用 Python 3.10 ~ 3.13（64 位）：

```powershell
# 1. 创建并激活虚拟环境（可选）
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. 安装依赖并可编辑安装本工程
pip install -r requirements.txt
pip install -e .
```

> 说明：如果不执行 `pip install -e .`，也可直接在命令前设置 `PYTHONPATH=src`，通过 `python -m voice_cmd ...` 运行所有功能。

### 1.2 RK3588（64 位 ARM64 Linux 迁移环境）

```bash
# 1. 安装 PortAudio 与 libsndfile 系统库，并将当前用户加入 audio 组
sudo apt-get update
sudo apt-get install -y libportaudio2 libsndfile1
sudo usermod -aG audio $USER

# 2. 安装 Python 依赖（sherpa-onnx 官方提供 linux-aarch64 wheel）
pip install -r requirements.txt
pip install -e .
```

---

## 2. 下载并放置预训练模型

将模型下载并解压到 `models/` 目录下（详细目录结构与官方链接见 [models/README.md](models/README.md)）：

| 模型 ID（对应 `configs/models.yaml`） | 类型 | 协议 | 商用合规标签 | 对比用途 |
|---|---|---|---|---|
| `silero_vad_v4` | VAD | MIT | `commercial_approved` | 核心无障碍商用基线 |
| `silero_vad_v5` | VAD | MIT | `commercial_approved` | 对比低频船舱噪声下 VAD 表现 |
| `ten_vad` | VAD | Modified Apache-2.0 | `legal_review_required` | 含反竞争条款，量产前需法务确认 |
| `kws_zh_en_3m_fp32` | KWS (`fp32`) | Apache-2.0 | `legal_review_required` | 主力商用候选（全精度） |
| `kws_zh_en_3m_int8` | KWS (`int8`) | Apache-2.0 | `legal_review_required` | 主力商用候选（量化，重点测 RK3588 速度与 72h 误唤醒） |
| `kws_wenetspeech_3_3m_int8` | KWS (`int8`) | 未单附独立商用授权 | `baseline_only` | 仅作效果对比基准，不用于量产 |

---

## 3. 快速上手

### 3.1 查看 USB 麦克风设备

```powershell
voice-cmd list-devices
```

记录目标 USB 麦克风的设备 `ID` 或名称关键字（如 `"USB"`）。

### 3.2 校验配置文件与词表

仅校验 YAML 语法、参数范围和模型引用关系：

```powershell
voice-cmd validate-config
```

模型权重和测试清单就绪后，加上 `--check-files` 连同本地 `.onnx` 文件、`tokens.txt` 词表与所有关键词 token 合法性一起校验：

```powershell
voice-cmd validate-config --check-files
```

### 3.3 实时上麦体验（USB 麦克风）

使用 `configs/app.yaml` 中的默认组合直接开麦测试：

```powershell
voice-cmd realtime
```

通过命令行临时切换模型、流水线模式、麦克风或高通滤波（**无需改配置文件**）：

```powershell
# 指定 USB 麦克风，使用 zh-en-3M fp32 + TEN VAD + 模式B（VAD 门控）+ 关闭高通滤波
voice-cmd realtime --device USB --kws-id kws_zh_en_3m_fp32 --vad-id ten_vad --mode vad_gated --hpf off
```

测试交互：
1. 启动后处于 `IDLE`（待机态），此时说 `"退下退下"` 不会切态（仅记录调试日志）。
2. 说出 `"小智小智"` → 切入 `ACTIVE`（模拟识别态），终端实时打印 VAD 切分出的语音段时长。
3. 在 `ACTIVE` 态下单独说 `"退下退下"`，或说整句夹带 `"好了没事了你退下退下吧"` → 立即退回 `IDLE` 态并终止当前语音捕获。

### 3.4 运行多模型矩阵离线评测

准备好 `datasets/manifests/positive_manifest.csv` 和 `negative_manifest.csv` 后，运行：

```powershell
voice-cmd benchmark
```

可临时指定并发进程数或输出目录：

```powershell
voice-cmd benchmark --workers 4 --output-dir outputs/reports
```

评测结束后会在 `outputs/reports/<run_id>/` 生成：
- `summary.csv`：全部实验组合的机器可读汇总指标表
- `report.md`：包含 KPI 达标判定、商用合规筛选、漏检正样本 ID 与误唤醒切片路径的完整报告

---

## 4. 配置与调参实战指南（如何改模型、改词、改参数）

本项目所有配置均集中在 `configs/` 目录下的三份 YAML 文件，**改完即可直接生效，不需要修改 Python 代码**。

### 4.1 如何新增或替换 KWS / VAD 模型

编辑 `configs/models.yaml`：

#### 新增一个 KWS 模型（例如替换成你自己的微调/自训模型）
在 `kws_models:` 下新增一个自定义 ID（如 `kws_custom_cabin_int8`）：

```yaml
kws_models:
  kws_custom_cabin_int8:
    precision: "int8"                                  # fp32 | int8
    encoder: "models/kws-custom/encoder.int8.onnx"
    decoder: "models/kws-custom/decoder.onnx"
    joiner: "models/kws-custom/joiner.int8.onnx"
    tokens: "models/kws-custom/tokens.txt"
    tokens_type: "ppinyin"                             # ppinyin | fpinyin | cjkchar | phone+ppinyin | raw_tokens
    lexicon: null                                      # 仅 tokens_type=phone+ppinyin 时需要
    num_threads: 1
    license: "Proprietary"
    commercial_status: "commercial_approved"           # commercial_approved | legal_review_required | baseline_only
    license_notes: "自训合规商用权重"
```

#### 新增一个 VAD 模型
在 `vad_models:` 下新增条目：

```yaml
vad_models:
  my_silero_v5:
    engine: "silero_vad"                               # silero_vad | ten_vad
    model_path: "models/silero_vad_v5/silero_vad_v5.onnx"
    window_size: 512                                   # Silero@16kHz=512，TEN-VAD=256
    default_threshold: 0.50
    num_threads: 1
    license: "MIT"
    commercial_status: "commercial_approved"
```

添加后，先运行 `voice-cmd validate-config --check-files` 确认路径和词表校验通过，即可在 `app.yaml` 或 `benchmark.yaml` 中引用新模型 ID。

---

### 4.2 如何在实时模式与矩阵批测中切换对比模型

- **临时实时切换（推荐调试用）**：
  `voice-cmd realtime --kws-id kws_zh_en_3m_fp32 --vad-id silero_vad_v4`
- **固定默认实时模型**：修改 `configs/app.yaml` 的 `runtime` 段：
  ```yaml
  runtime:
    kws_model_id: "kws_zh_en_3m_int8"
    vad_model_id: "silero_vad_v5"
    pipeline_mode: "parallel"   # 改为 vad_gated 即切换模式B
    pre_roll_ms: 400            # 模式B的前置缓冲时长（100~2000ms）
  ```
- **增减矩阵批测参与对比的模型**：修改 `configs/benchmark.yaml` 的 `matrix` 段（只保留你想跑的组合可大幅缩短 72h 批测耗时）：
  ```yaml
  matrix:
    kws_models:
      - "kws_zh_en_3m_fp32"
      - "kws_zh_en_3m_int8"
    vad_models:
      - "silero_vad_v5"
      - "ten_vad"
    pipeline_modes:
      - "parallel"
      - "vad_gated"
    hpf_enabled:
      - true
      - false
  ```

---

### 4.3 如何修改唤醒词、退出词及各自阈值

编辑 `configs/app.yaml` 的 `keywords` 段（支持配置多个唤醒词或多个退出词）：

```yaml
keywords:
  wake:
    - text: "小智小智"
      boosting_score: 1.50
      trigger_threshold: 0.30     # 范围 (0, 1]，越大越严格（误唤醒更少，但可能掉唤醒率）
      tokens_override: null
    - text: "小航小航"            # 可同时支持多个叠词唤醒词
      boosting_score: 1.50
      trigger_threshold: 0.32
      tokens_override: null
  exit:
    - text: "退下退下"
      boosting_score: 1.80        # 提高 boosting_score 有助于在整句夹带中存活路径
      trigger_threshold: 0.20     # 适当降低 threshold 有助于连读召回
      tokens_override: null
```

#### 调参经验与多音字处理
1. **压低 72 小时误唤醒率**：优先调大 `wake[*].trigger_threshold`（如 `0.25 -> 0.30 -> 0.35 -> 0.40`），同时适当降低 `boosting_score`（如 `1.6 -> 1.4`）。
2. **提升整句夹带“退下退下”召回率**：优先调大 `exit[*].boosting_score`（如 `1.5 -> 1.8 -> 2.0`），并适度降低 `exit[*].trigger_threshold`（如 `0.25 -> 0.20 -> 0.18`）。
3. **遇到多音字或声调不匹配时**：使用 `tokens_override` 手动精确指定模型的 `tokens.txt` 单元（空格分隔），例如：
   ```yaml
   - text: "长航小智"
     boosting_score: 1.50
     trigger_threshold: 0.30
     tokens_override: "ch áng h áng x iǎo zh ì"
   ```
   如果不确定某个词拆出来的 token 是否在模型词表中，修改后跑一次 `voice-cmd validate-config --check-files`，系统会明确提示是否有未登录 token。

---

### 4.4 如何调整船舱高通滤波（HPF）、VAD 参数与状态机

均在 `configs/app.yaml` 中修改：

1. **船舱低频引擎轰鸣高通滤波（`audio.hpf`）**：
   ```yaml
   audio:
     device: "USB"               # 也可填设备索引如 1，或 null 用系统默认
     frame_duration_ms: 100
     hpf:
       enabled: true             # false 可关闭滤波对比
       cutoff_hz: 90.0           # 截止频率(Hz)，船舱建议尝试 80 / 90 / 100 / 120
       order: 2                  # 滤波器阶数，支持 1 / 2 / 4（越高滚降越陡）
   ```
2. **VAD 参数（`vad_params`）**：
   ```yaml
   vad_params:
     threshold: 0.50             # 提高（如 0.60）可减少引擎/风机背景噪声误判为人声
     min_speech_duration: 0.25   # 最短有效人声（秒）
     min_silence_duration: 0.30  # 判定语音结束所需静音时长（秒）
     max_speech_duration: 15.0   # 单段最长切分时长（秒）
   ```
3. **状态机行为（`state_machine`）**：
   ```yaml
   state_machine:
     cooldown_ms: 1200           # 触发后的冷却防抖时间（毫秒），避免一句话连续触发两次
     silence_timeout_s: 0        # 0=关闭静音自动退下；实船产品可设为如 30.0
     active_wake_policy: "refresh_timer"  # ACTIVE态下再喊唤醒词：ignore | refresh_timer
     save_asr_segments: false    # 设为 true 可把 ACTIVE 态 VAD 切分出的语音段存成 WAV
     play_beep: true             # Windows 实时模式下状态切换是否播放提示音
   ```
4. **批测参数网格与 KPI 门槛（`configs/benchmark.yaml`）**：
   在 `matrix.param_grid` 中增减参数预设点即可一次性批量扫描对比：
   ```yaml
   matrix:
     param_grid:
       - name: "custom_strict"
         wake_boosting_score: 1.40
         wake_trigger_threshold: 0.38
         exit_boosting_score: 1.90
         exit_trigger_threshold: 0.19
         vad_threshold: 0.55
   ```

---

## 5. 测试数据采集与混噪工具

### 5.1 交互式采集真实样本（`tools/record_samples.py`）

使用目标 USB 麦克风采集安静正样本、整句夹带退出词、近音混淆词或驾驶室纯底噪，并自动追加到 manifest CSV：

```powershell
# 采集安静近场唤醒词正样本
python tools/record_samples.py --device USB --category wake_quiet --expected-keyword 小智小智 --speaker spk_01 --env quiet

# 采集整句夹带退出词正样本（如说出 "好了没事了你退下退下吧"）
python tools/record_samples.py --device USB --category exit_embedded --expected-keyword 退下退下 --speaker spk_01 --env quiet

# 采集 60 秒一段的实船驾驶室纯底噪
python tools/record_samples.py --device USB --category cabin_real --duration 60 --env real_cabin
```

### 5.2 船舱轻噪合成工具（`tools/mix_noise.py`）

将干净近场正样本与实录船舱底噪按指定信噪比（如 `15dB`、`10dB`、`5dB`）混合生成轻度噪声测试集：

```powershell
python tools/mix_noise.py `
  --clean-manifest datasets/manifests/positive_manifest.csv `
  --noise-dir datasets/cabin_noise `
  --snr-list 15,10 `
  --out-dir datasets/positive/cabin_mixed `
  --out-manifest datasets/manifests/positive_noisy_manifest.csv
```

> 合并 `positive_manifest.csv` 与 `positive_noisy_manifest.csv`（或直接把其中一条配置到 `benchmark.yaml` 的 `datasets.positive_manifest`）即可同时评测安静与轻噪指标。

---

## 6. 输出产物与“案发现场”排查

每次运行 `realtime` 或 `benchmark` 后：
- **结构化事件日志**：`outputs/logs/<run_id>/events.jsonl` 与 `events.csv`，记录每次唤醒、退出、被冷却抑制、待机态误检退出词的时间偏移和参数快照。
- **触发前后音频切片**：`outputs/clips/<run_id>/<combo_id>/<EVENT>_<KEYWORD>_<SAMPLE_ID>_<PTS>ms.wav`（默认保留**触发前 2 秒 ~ 触发后 1 秒**）。
  - 跑完 72 小时负样本后，如出现误唤醒，直接回听 `outputs/clips/` 对应 `.wav` 即可快速判断是 VHF 电台语音、船员近音词还是高频报警音导致的误触发。
- **横向对比报告**：`outputs/reports/<run_id>/report.md` 与 `summary.csv`。

---

## 7. 单元测试与代码验证

```powershell
# 运行全部单元测试与端到端模拟评测测试
python -m pytest -v
```

---

## 8. RK3588 迁移与常见问题 FAQ

1. **直接迁移代码**：将本仓库源码、`configs/`、`models/`（及可选样本）拷贝至 RK3588（ARM64 Linux）即可运行 `voice-cmd list-devices` 与 `voice-cmd realtime`；建议将 `num_threads` 保持在 `1` 或 `2`，并用 `taskset` 观察绑定 Cortex-A76 大核后的 `RTF` 与延迟表现。
2. **USB 麦克风不支持 16kHz 采集怎么办？**
   无需手工改驱动，`MicAudioSource` 会自动协商硬件支持的采样率（如 48kHz）并在 `AudioPreprocessor` 中实时流式重采样为 `16kHz / Mono / Float32`。
3. **为什么不直接给每 100ms 语音做单独高通滤波？**
   独立滤波会在每帧边界引入阶跃瞬态脉冲，大幅推高误唤醒率。本工程内置了跨帧有状态二阶节滤波器（`StatefulHighPassFilter`），切勿自行在循环中重置。
4. **如何确认模型能否闭源商用？**
   查看 `configs/models.yaml` 与 `report.md` 中的 `commercial_ready` 列：
   - `YES`：全部所选组件无附加限制（例如纯 MIT 的 Silero VAD）。
   - `LEGAL_REVIEW`：允许商用但含反竞争条款或需保留协议与数据审核记录（如 `ten_vad`、`kws_zh_en_3m_*`），量产前请法务书面确认。
   - `NO`：包含 `baseline_only` 模型（如 `kws_wenetspeech_3_3m_int8`），仅用于 POC 对照参考。
