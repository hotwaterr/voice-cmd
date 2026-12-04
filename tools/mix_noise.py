"""Mix clean speech samples with real marine cabin noise at target SNR levels."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import random
import sys
from typing import Optional

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from voice_cmd.audio.preprocess import AudioPreprocessor  # noqa: E402
from voice_cmd.audio.wav_io import read_wav_float32, write_wav_int16  # noqa: E402
from voice_cmd.benchmark.manifest import load_positive_manifest  # noqa: E402


def mix_audio_with_snr(
    clean: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    rng: Optional[random.Random] = None,
) -> np.ndarray:
    """Scale ``noise`` to match target ``snr_db`` relative to active ``clean`` power."""
    clean_1d = np.asarray(clean, dtype=np.float32).reshape(-1)
    noise_1d = np.asarray(noise, dtype=np.float32).reshape(-1)
    if clean_1d.size == 0:
        return clean_1d
    if noise_1d.size == 0:
        return clean_1d.copy()

    if noise_1d.size < clean_1d.size:
        repeats = int(np.ceil(clean_1d.size / float(noise_1d.size)))
        noise_seg = np.tile(noise_1d, repeats)[: clean_1d.size]
    elif noise_1d.size == clean_1d.size:
        noise_seg = noise_1d
    else:
        max_start = noise_1d.size - clean_1d.size
        start = (rng or random).randint(0, max_start)
        noise_seg = noise_1d[start : start + clean_1d.size]

    # Measure clean power over active 20ms frames to avoid silence bias without cutting sine zero-crossings
    frame_len = 320
    n_frames = clean_1d.size // frame_len
    if n_frames > 0:
        frames = clean_1d[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        rms_thresh = float(np.max(frame_rms)) * 0.05
        active_frames = frames[frame_rms >= rms_thresh]
        sig_power = (
            float(np.mean(active_frames * active_frames))
            if active_frames.size > 0
            else float(np.mean(clean_1d * clean_1d))
        )
    else:
        sig_power = float(np.mean(clean_1d * clean_1d))
    noise_power = float(np.mean(noise_seg * noise_seg))

    if sig_power <= 1e-12 or noise_power <= 1e-12:
        return clean_1d.copy()

    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scale = float(np.sqrt(target_noise_power / noise_power))
    mixed = clean_1d + noise_seg * scale

    peak = float(np.max(np.abs(mixed)))
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return np.asarray(mixed, dtype=np.float32)


def _load_mono_16k(path: Path) -> np.ndarray:
    samples, sr = read_wav_float32(path)
    preproc = AudioPreprocessor(target_sample_rate=16000, hpf_enabled=False)
    return preproc.process(samples, sample_rate=sr, eof=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="船舱底噪按指定 SNR 混噪工具")
    parser.add_argument("--clean-manifest", required=True, help="干净正样本 manifest CSV")
    parser.add_argument("--noise-dir", required=True, help="船舱实录底噪 WAV 目录")
    parser.add_argument("--snr-list", default="15,10,5", help="目标信噪比列表（逗号分隔 dB）")
    parser.add_argument("--out-dir", default="datasets/positive/cabin_mixed", help="混噪 WAV 输出目录")
    parser.add_argument(
        "--out-manifest",
        default="datasets/manifests/positive_noisy_manifest.csv",
        help="生成的混噪正样本 manifest CSV",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    clean_samples = load_positive_manifest(args.clean_manifest)
    noise_files = sorted(Path(args.noise_dir).rglob("*.wav"))
    if not noise_files:
        raise FileNotFoundError(f"噪声目录中没有找到 .wav 文件: {args.noise_dir}")

    snr_values = [float(x.strip()) for x in args.snr_list.split(",") if x.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_manifest = Path(args.out_manifest)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)

    noise_cache = [_load_mono_16k(nf) for nf in noise_files]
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

    rows_written = 0
    with out_manifest.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for sample in clean_samples:
            clean_audio = _load_mono_16k(Path(sample.wav_path))
            for snr_db in snr_values:
                noise_audio = rng.choice(noise_cache)
                mixed = mix_audio_with_snr(clean_audio, noise_audio, snr_db=snr_db, rng=rng)
                snr_tag = f"snr{int(snr_db) if snr_db.is_integer() else snr_db}"
                new_id = f"{sample.sample_id}_{snr_tag}"
                out_wav = out_dir / f"{new_id}.wav"
                write_wav_int16(out_wav, mixed, sample_rate=16000)

                new_cat = (
                    "wake_noisy"
                    if sample.category == "wake_quiet"
                    else sample.category
                )
                writer.writerow(
                    {
                        "sample_id": new_id,
                        "wav_path": str(out_wav),
                        "category": new_cat,
                        "expected_keyword": sample.expected_keyword,
                        "keyword_role": sample.keyword_role,
                        "acoustic_env": f"cabin_{snr_tag}",
                        "snr_db": snr_db,
                        "speaker_id": sample.speaker_id,
                        "keyword_start_s": (
                            sample.keyword_start_s if sample.keyword_start_s is not None else ""
                        ),
                        "keyword_end_s": (
                            sample.keyword_end_s if sample.keyword_end_s is not None else ""
                        ),
                        "notes": f"mixed_from={sample.sample_id}; {sample.notes}".strip(),
                    }
                )
                rows_written += 1

    print(f"[混噪完成] 共生成 {rows_written} 条样本 -> {out_manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
