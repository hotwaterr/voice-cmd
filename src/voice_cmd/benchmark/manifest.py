"""CSV manifest loaders for positive and negative benchmark datasets."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from voice_cmd.audio.wav_io import get_wav_info


@dataclass(frozen=True, slots=True)
class PositiveSample:
    """Single labeled positive sample (wake or isolated/embedded exit)."""

    sample_id: str
    wav_path: str
    category: str
    expected_keyword: str
    keyword_role: str
    acoustic_env: str
    snr_db: Optional[float]
    speaker_id: str
    keyword_start_s: Optional[float]
    keyword_end_s: Optional[float]
    notes: str


@dataclass(frozen=True, slots=True)
class NegativeSample:
    """Single negative sample used for 72h false-alarm rate evaluation."""

    sample_id: str
    wav_path: str
    category: str
    duration_s: float
    notes: str


def _resolve_wav_path(raw_path: str, base_dir: Path) -> str:
    p = Path(raw_path.strip())
    if p.is_absolute():
        return str(p)
    return str((base_dir / p).resolve())


def _opt_float(val: str | None) -> Optional[float]:
    if val is None:
        return None
    s = val.strip()
    return float(s) if s else None


def load_positive_manifest(
    manifest_path: str | Path,
    base_dir: Optional[Path] = None,
) -> list[PositiveSample]:
    """Load and validate ``positive_manifest.csv``."""
    p = Path(manifest_path).resolve()
    root = base_dir or (p.parent.parent.parent if p.parent.name == "manifests" else p.parent)
    samples: list[PositiveSample] = []
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row or not (row.get("sample_id") or "").strip():
                continue
            wav_path = _resolve_wav_path(row["wav_path"], root)
            samples.append(
                PositiveSample(
                    sample_id=row["sample_id"].strip(),
                    wav_path=wav_path,
                    category=row["category"].strip(),
                    expected_keyword=row["expected_keyword"].strip(),
                    keyword_role=row["keyword_role"].strip(),
                    acoustic_env=(row.get("acoustic_env") or "quiet").strip(),
                    snr_db=_opt_float(row.get("snr_db")),
                    speaker_id=(row.get("speaker_id") or "unknown").strip(),
                    keyword_start_s=_opt_float(row.get("keyword_start_s")),
                    keyword_end_s=_opt_float(row.get("keyword_end_s")),
                    notes=(row.get("notes") or "").strip(),
                )
            )
    return samples


def load_negative_manifest(
    manifest_path: str | Path,
    base_dir: Optional[Path] = None,
    auto_probe_duration: bool = True,
) -> list[NegativeSample]:
    """Load ``negative_manifest.csv`` and auto-fill duration_s from WAV headers if missing."""
    p = Path(manifest_path).resolve()
    root = base_dir or (p.parent.parent.parent if p.parent.name == "manifests" else p.parent)
    samples: list[NegativeSample] = []
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row or not (row.get("sample_id") or "").strip():
                continue
            wav_path = _resolve_wav_path(row["wav_path"], root)
            dur = _opt_float(row.get("duration_s"))
            if dur is None:
                dur = get_wav_info(wav_path).duration_s if auto_probe_duration else 0.0
            samples.append(
                NegativeSample(
                    sample_id=row["sample_id"].strip(),
                    wav_path=wav_path,
                    category=(row.get("category") or "negative").strip(),
                    duration_s=float(dur),
                    notes=(row.get("notes") or "").strip(),
                )
            )
    return samples
