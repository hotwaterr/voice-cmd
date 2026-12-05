# 预训练模型目录说明与商用合规速查

请将下载并解压后的 `sherpa-onnx` 官方预训练模型按以下目录结构放置，或修改 `configs/models.yaml` 中的路径映射：

```text
models/
├── silero_vad_v4/
│   └── silero_vad.onnx
├── silero_vad_v5/
│   └── silero_vad_v5.onnx
├── ten_vad/
│   └── ten-vad.onnx
├── kws-zh-en-3M-fp32/
│   ├── encoder-epoch-13-avg-2-chunk-16-left-64.onnx
│   ├── decoder-epoch-13-avg-2-chunk-16-left-64.onnx
│   ├── joiner-epoch-13-avg-2-chunk-16-left-64.onnx
│   ├── tokens.txt
│   └── en.phone
├── kws-zh-en-3M-int8/
│   ├── encoder-epoch-13-avg-2-chunk-16-left-64.int8.onnx
│   ├── decoder-epoch-13-avg-2-chunk-16-left-64.onnx
│   ├── joiner-epoch-13-avg-2-chunk-16-left-64.int8.onnx
│   ├── tokens.txt
│   └── en.phone
└── kws-wenetspeech-3.3M/
    ├── encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx
    ├── decoder-epoch-12-avg-2-chunk-16-left-64.onnx
    ├── joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx
    └── tokens.txt
```

## 官方下载参考

- **VAD 模型**（来自 `k2-fsa/sherpa-onnx` Releases `asr-models`）：
  - Silero VAD v4: `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx`
  - Silero VAD v5: `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad_v5.onnx`
  - TEN VAD: `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx`
- **KWS 模型**（来自 `k2-fsa/sherpa-onnx` Releases `kws-models`）：
  - `sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20.tar.bz2`（同时包含 `fp32` 与 `int8` 权重，可复制或软链到 `kws-zh-en-3M-fp32` / `kws-zh-en-3M-int8`）
  - `sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2`（仅作效果对比基准）

## 闭源商用合规速查

| 模型 ID | 开源协议 | 默认合规标签 | 说明 |
|---|---|---|---|
| `silero_vad_v4` / `silero_vad_v5` | MIT | `commercial_approved` | 可直接闭源商用 |
| `ten_vad` | Modified Apache-2.0 | `legal_review_required` | 含不得与 Agora 竞争及赋能竞品条款，量产前请法务确认 |
| `kws_zh_en_3m_fp32` / `int8` | Apache-2.0 | `legal_review_required` | 官方标注 Apache-2.0，建议法务留存协议快照并复核数据风险 |
| `kws_wenetspeech_3_3m_int8` | 未明确单附商用授权 | `baseline_only` | 基于 WenetSpeech 训练，仅作 POC 对比基准 |
