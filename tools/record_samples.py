"""Interactive USB microphone sample recorder for positive, confusable, and cabin noise clips."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys
from typing import Optional

import numpy as np

# Allow running directly as ``python tools/record_samples.py``
_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from voice_cmd.audio.preprocess import AudioPreprocessor  # noqa: E402
from voice_cmd.audio.source import resolve_input_device  # noqa: E402
from voice_cmd.audio.wav_io import write_wav_int16  # noqa: E402


def _append_positive_manifest(
    manifest_path: Path,
    sample_id: str,
    wav_path: Path,
    category: str,
    expected_keyword: str,
    keyword_role: str,
    acoustic_env: str,
    speaker_id: str,
    notes: str,
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "sample_id",
        "wav_path",
        "category",
        "expected_keyword",
        "keyword_role",
        "acoustic_env",
        "snr_db",
        "speaker_id",
        "keyword_start_s",
        "keyword_end_s",
        "notes",
    ]
    write_header = not manifest_path.exists() or manifest_path.stat().st_size == 0
    with manifest_path.open("a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "sample_id": sample_id,
                "wav_path": str(wav_path),
                "category": category,
                "expected_keyword": expected_keyword,
                "keyword_role": keyword_role,
                "acoustic_env": acoustic_env,
                "snr_db": "",
                "speaker_id": speaker_id,
                "keyword_start_s": "",
                "keyword_end_s": "",
                "notes": notes,
            }
        )


def _append_negative_manifest(
    manifest_path: Path,
    sample_id: str,
    wav_path: Path,
    category: str,
    duration_s: float,
    notes: str,
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["sample_id", "wav_path", "category", "duration_s", "notes"]
    write_header = not manifest_path.exists() or manifest_path.stat().st_size == 0
    with manifest_path.open("a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "sample_id": sample_id,
                "wav_path": str(wav_path),
                "category": category,
                "duration_s": f"{duration_s:.3f}",
                "notes": notes,
            }
        )


def record_one_clip(
    device_index: Optional[int],
    duration_s: Optional[float],
    target_sample_rate: int = 16000,
) -> np.ndarray:
    """Record from sounddevice until duration expires or user presses Enter."""
    import sounddevice as sd

    try:
        sd.check_input_settings(device=device_index, channels=1, samplerate=target_sample_rate)
        capture_sr = target_sample_rate
    except Exception:
        dev = sd.query_devices(device_index, "input")
        capture_sr = int(round(float(dev.get("default_samplerate", 48000.0))))

    preproc = AudioPreprocessor(target_sample_rate=target_sample_rate, hpf_enabled=False)

    if duration_s is not None and duration_s > 0:
        frames = int(round(capture_sr * duration_s))
        print(f"正在录音 {duration_s:.1f}s (capture_sr={capture_sr}Hz)...")
        raw = sd.rec(frames, samplerate=capture_sr, channels=1, dtype="float32", device=device_index)
        sd.wait()
        return preproc.process(raw, sample_rate=capture_sr, eof=True)

    chunks: list[np.ndarray] = []

    def _cb(indata, _frames, _time, _status):
        chunks.append(np.asarray(indata, dtype=np.float32).copy())

    with sd.InputStream(
        device=device_index,
        channels=1,
        samplerate=capture_sr,
        dtype="float32",
        callback=_cb,
    ):
        input("录音中... 请说话，结束后按 Enter 停止: ")

    if not chunks:
        return np.empty(0, dtype=np.float32)
    raw = np.concatenate(chunks, axis=0)
    return preproc.process(raw, sample_rate=capture_sr, eof=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="USB 麦克风测试样本采集工具")
    parser.add_argument("--device", default=None, help="输入设备索引或名称关键字")
    parser.add_argument(
        "--category",
        required=True,
        choices=[
            "wake_quiet",
            "wake_noisy",
            "exit_isolated",
            "exit_embedded",
            "cabin_real",
            "confusable_words",
        ],
        help="样本类别",
    )
    parser.add_argument("--expected-keyword", default="小智小智", help="期望命中的关键词（正样本用）")
    parser.add_argument("--speaker", default="spk_01", help="说话人 ID")
    parser.add_argument("--env", default="quiet", help="声学环境标签，如 quiet / real_cabin")
    parser.add_argument("--out-dir", default="datasets/recorded", help="WAV 输出目录")
    parser.add_argument("--manifest", default=None, help="追加写入的 manifest CSV 路径")
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="固定录音秒数；不传则按 Enter 开始/停止",
    )
    parser.add_argument("--notes", default="", help="备注")
    args = parser.parse_args()

    device_idx = resolve_input_device(args.device)
    is_negative = args.category in ("cabin_real", "confusable_words")
    keyword_role = "exit" if args.category.startswith("exit_") else "wake"
    default_manifest = (
        "datasets/manifests/negative_manifest.csv"
        if is_negative
        else "datasets/manifests/positive_manifest.csv"
    )
    manifest_path = Path(args.manifest or default_manifest)
    out_dir = Path(args.out_dir) / args.category
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[样本采集] category={args.category} speaker={args.speaker} "
        f"env={args.env} manifest={manifest_path}"
    )
    idx = 0
    while True:
        cmd = input("\n按 Enter 开始录制一条样本（输入 q 后回车退出）: ").strip().lower()
        if cmd == "q":
            break
        idx += 1
        audio = record_one_clip(device_idx, duration_s=args.duration)
        if audio.size == 0:
            print("未采集到音频，已跳过。")
            continue
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        sample_id = f"{args.category}_{args.speaker}_{ts}_{idx:03d}"
        wav_path = out_dir / f"{sample_id}.wav"
        write_wav_int16(wav_path, audio, sample_rate=16000)
        dur_s = audio.size / 16000.0
        if is_negative:
            _append_negative_manifest(
                manifest_path,
                sample_id=sample_id,
                wav_path=wav_path,
                category=args.category,
                duration_s=dur_s,
                notes=args.notes,
            )
        else:
            _append_positive_manifest(
                manifest_path,
                sample_id=sample_id,
                wav_path=wav_path,
                category=args.category,
                expected_keyword=args.expected_keyword,
                keyword_role=keyword_role,
                acoustic_env=args.env,
                speaker_id=args.speaker,
                notes=args.notes,
            )
        print(f"已保存: {wav_path} ({dur_s:.2f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
