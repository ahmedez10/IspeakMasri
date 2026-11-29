"""Phase 1: Dataset CSV audit, audio quality checks, grouped split, and plots."""

from __future__ import annotations

import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from pipeline.config_loader import load_config, set_seed
from pipeline.text_normalizer import normalize_egyptian_text


def parse_source_id(audio_file: str) -> str:
    """Extract source audio ID from e.g. 'wavs/general_1_00041.wav' -> 'general_1'."""
    stem = Path(audio_file).stem
    parts = stem.rsplit("_", 1)
    return parts[0] if len(parts) == 2 else stem


def parse_domain(audio_file: str) -> str:
    """Extract domain prefix from e.g. 'wavs/general_1_00041.wav' -> 'general'."""
    stem = Path(audio_file).stem
    return stem.split("_", 1)[0]


def load_csv_safely(csv_path: Path) -> Tuple[List[Dict[str, str]], List[Dict[str, Any]]]:
    """Load pipe-delimited UTF-8 CSV without quote parsing; report malformed rows."""
    rows: List[Dict[str, str]] = []
    malformed: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        header = f.readline().rstrip("\r\n").split("|")
        if header != ["audio_file", "text", "speaker_name"]:
            malformed.append({"line": 1, "reason": f"unexpected_header: {header}"})
        for line_no, raw in enumerate(f, start=2):
            line = raw.rstrip("\r\n")
            if not line.strip():
                malformed.append({"line": line_no, "reason": "blank_line", "raw": raw})
                continue
            parts = line.split("|")
            if len(parts) != 3:
                malformed.append({"line": line_no, "reason": f"expected_3_cols_got_{len(parts)}", "raw": line})
                continue
            audio_file, text, speaker = parts[0].strip(), parts[1].strip(), parts[2].strip()
            if not audio_file or not speaker:
                malformed.append({"line": line_no, "reason": "missing_audio_or_speaker", "raw": line})
                continue
            rows.append({
                "audio_file": audio_file,
                "text": text,
                "speaker_name": speaker,
                "source_id": parse_source_id(audio_file),
                "domain": parse_domain(audio_file),
            })
    return rows, malformed


def compute_silence_metrics(wav_mono: np.ndarray, sr: int, db_thresh: float) -> Tuple[float, float]:
    """Return (silence_ratio, max_contiguous_silence_sec) using 20 ms frames."""
    frame_len = max(1, int(0.02 * sr))
    n_frames = len(wav_mono) // frame_len
    if n_frames == 0:
        return 0.0, 0.0
    frames = wav_mono[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    rms_db = 20.0 * np.log10(rms)
    silent = rms_db < db_thresh
    silence_ratio = float(np.mean(silent))
    max_run = 0
    cur_run = 0
    for is_sil in silent:
        if is_sil:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0
    return silence_ratio, max_run * 0.02


def find_pause_split_points(
    wav_mono: np.ndarray, sr: int, max_dur_sec: float, db_thresh: float
) -> List[Tuple[int, int]]:
    """Split long audio at lowest-energy pause near target duration."""
    total_samples = len(wav_mono)
    max_samples = int(max_dur_sec * sr)
    if total_samples <= max_samples:
        return [(0, total_samples)]

    segments: List[Tuple[int, int]] = []
    start = 0
    win = int(0.02 * sr)
    while start + max_samples < total_samples:
        search_lo = start + int(0.6 * max_samples)
        search_hi = min(total_samples, start + max_samples)
        region = wav_mono[search_lo:search_hi]
        n_frames = len(region) // win
        if n_frames > 0:
            frames = region[: n_frames * win].reshape(n_frames, win)
            energies = np.mean(frames ** 2, axis=1)
            best_idx = int(np.argmin(energies))
            split_pt = search_lo + best_idx * win + win // 2
        else:
            split_pt = search_hi
        segments.append((start, split_pt))
        start = split_pt
    if start < total_samples:
        segments.append((start, total_samples))
    return segments


def audit_split(
    split_name: str, rows: List[Dict[str, str]], dataset_dir: Path, cfg: Dict[str, Any]
) -> Dict[str, Any]:
    """Audit audio files and text for a CSV split."""
    data_cfg = cfg["data"]
    missing = []
    corrupt = []
    empty_text = []
    clipped = []
    long_silence = []
    cps_outliers = []
    over_max_dur = []
    valid_records = []

    seen_files = Counter(r["audio_file"] for r in rows)
    dup_files = [k for k, v in seen_files.items() if v > 1]
    seen_texts = Counter(r["text"] for r in rows if r["text"])
    dup_texts = {k: v for k, v in seen_texts.items() if v > 1}

    sample_rates = Counter()
    channels_count = Counter()

    for r in rows:
        if not r["text"]:
            empty_text.append(r["audio_file"])
        wav_path = dataset_dir / r["audio_file"]
        if not wav_path.exists():
            missing.append(r["audio_file"])
            continue
        try:
            info = sf.info(str(wav_path))
            wav, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        except Exception as e:
            corrupt.append({"audio_file": r["audio_file"], "error": str(e)})
            continue

        sample_rates[sr] += 1
        channels_count[wav.shape[1]] += 1
        wav_mono = wav.mean(axis=1)
        dur = len(wav_mono) / sr
        norm_text = normalize_egyptian_text(r["text"])
        peak = float(np.max(np.abs(wav_mono))) if len(wav_mono) else 0.0
        rms = float(np.sqrt(np.mean(wav_mono ** 2) + 1e-12))
        sil_ratio, max_sil_sec = compute_silence_metrics(
            wav_mono, sr, data_cfg["silence_db_threshold"]
        )
        cps = len(norm_text) / dur if dur > 0 else 0.0

        if peak >= data_cfg["clipping_threshold"]:
            clipped.append({"audio_file": r["audio_file"], "peak": round(peak, 4)})
        if max_sil_sec >= data_cfg["long_silence_sec"]:
            long_silence.append({"audio_file": r["audio_file"], "max_silence_sec": round(max_sil_sec, 2)})
        if cps < data_cfg["cps_min"] or cps > data_cfg["cps_max"]:
            cps_outliers.append({"audio_file": r["audio_file"], "cps": round(cps, 2), "dur": round(dur, 2)})
        if dur > data_cfg["max_clip_duration_sec"]:
            over_max_dur.append({"audio_file": r["audio_file"], "dur": round(dur, 2)})

        valid_records.append({
            **r,
            "norm_text": norm_text,
            "duration_sec": round(dur, 4),
            "orig_sr": sr,
            "orig_channels": wav.shape[1],
            "peak": round(peak, 4),
            "rms": round(rms, 5),
            "silence_ratio": round(sil_ratio, 4),
            "max_silence_sec": round(max_sil_sec, 3),
            "cps": round(cps, 2),
        })

    total_hours = sum(x["duration_sec"] for x in valid_records) / 3600.0
    return {
        "split": split_name,
        "csv_rows": len(rows),
        "existing_wavs": len(valid_records),
        "missing_wavs_count": len(missing),
        "corrupt_count": len(corrupt),
        "corrupt_samples": corrupt[:10],
        "duplicate_files": dup_files,
        "duplicate_texts_count": len(dup_texts),
        "empty_text_count": len(empty_text),
        "clipped_count": len(clipped),
        "long_silence_count": len(long_silence),
        "cps_outlier_count": len(cps_outliers),
        "cps_outliers_sample": cps_outliers[:10],
        "over_max_duration_count": len(over_max_dur),
        "sample_rates": dict(sample_rates),
        "channels": dict(channels_count),
        "total_hours_existing": round(total_hours, 4),
        "hours_lost_to_truncation_or_drop": 0.0,
        "records": valid_records,
    }


def make_grouped_val_split(
    train_records: List[Dict[str, Any]], val_ratio: float, seed: int
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Group train records by source_id so no source audio spans train and val."""
    by_source: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in train_records:
        by_source[rec["source_id"]].append(rec)

    source_ids = sorted(by_source.keys())
    rng = random.Random(seed)
    rng.shuffle(source_ids)

    n_val_groups = max(1, int(round(len(source_ids) * val_ratio))) if len(source_ids) > 1 else 0
    val_sources = set(source_ids[:n_val_groups])

    train_out, val_out = [], []
    for sid in source_ids:
        target = val_out if sid in val_sources else train_out
        target.extend(by_source[sid])
    return train_out, val_out


def plot_distributions(
    train_records: List[Dict[str, Any]],
    eval_records: List[Dict[str, Any]],
    all_csv_rows: List[Dict[str, str]],
    out_path: Path,
) -> None:
    """Plot duration, text length, speaker, and domain distributions."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = train_records + eval_records
    durations = [r["duration_sec"] for r in existing]
    text_lens = [len(r["norm_text"]) for r in existing]

    spk_counts = Counter(r["speaker_name"] for r in existing)
    dom_counts_existing = Counter(r["domain"] for r in existing)
    dom_counts_csv = Counter(r["domain"] for r in all_csv_rows)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("NileTTS Local Dataset Distributions", fontsize=14, fontweight="bold")

    axes[0, 0].hist(durations, bins=25, color="#2563eb", edgecolor="white")
    axes[0, 0].set_title(f"Audio Duration (n={len(durations)})")
    axes[0, 0].set_xlabel("Seconds")
    axes[0, 0].set_ylabel("Count")

    axes[0, 1].hist(text_lens, bins=25, color="#059669", edgecolor="white")
    axes[0, 1].set_title("Normalized Text Length (chars)")
    axes[0, 1].set_xlabel("Characters")
    axes[0, 1].set_ylabel("Count")

    axes[1, 0].bar(list(spk_counts.keys()), list(spk_counts.values()), color=["#7c3aed", "#db2777"])
    axes[1, 0].set_title("Speaker Distribution (Existing WAVs)")
    axes[1, 0].set_ylabel("Utterances")

    domains = sorted(set(dom_counts_csv.keys()) | set(dom_counts_existing.keys()))
    x = np.arange(len(domains))
    w = 0.35
    axes[1, 1].bar(x - w / 2, [dom_counts_csv[d] for d in domains], width=w, label="CSV Total", color="#94a3b8")
    axes[1, 1].bar(x + w / 2, [dom_counts_existing[d] for d in domains], width=w, label="Existing WAVs", color="#ea580c")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(domains)
    axes[1, 1].set_title("Domain Distribution (CSV vs Local WAVs)")
    axes[1, 1].set_ylabel("Utterances")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def run_audit(config_path: str = "config.yaml") -> Dict[str, Any]:
    cfg = load_config(config_path)
    set_seed(cfg["seed"])

    dataset_dir = Path(cfg["paths"]["dataset_dir"])
    train_rows, train_malformed = load_csv_safely(Path(cfg["paths"]["train_csv"]))
    eval_rows, eval_malformed = load_csv_safely(Path(cfg["paths"]["eval_csv"]))

    train_sources_csv = {r["source_id"] for r in train_rows}
    eval_sources_csv = {r["source_id"] for r in eval_rows}
    shared_sources_csv = sorted(train_sources_csv & eval_sources_csv)

    train_audit = audit_split("train", train_rows, dataset_dir, cfg)
    eval_audit = audit_split("eval", eval_rows, dataset_dir, cfg)

    train_split, val_split = make_grouped_val_split(
        train_audit["records"], cfg["data"]["val_ratio"], cfg["seed"]
    )
    eval_split = eval_audit["records"]

    train_sources_existing = {r["source_id"] for r in train_split}
    val_sources_existing = {r["source_id"] for r in val_split}
    assert not (train_sources_existing & val_sources_existing), "Leakage between train and val!"

    out_dir = Path(cfg["paths"]["outputs_dir"]) / "phase1"
    out_dir.mkdir(parents=True, exist_ok=True)
    processed_dir = Path(cfg["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    plot_path = out_dir / "distributions.png"
    plot_distributions(train_audit["records"], eval_audit["records"], train_rows + eval_rows, plot_path)

    for fname, data in [("train_split.json", train_split), ("val_split.json", val_split), ("eval_split.json", eval_split)]:
        with (processed_dir / fname).open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    summary = {
        "train_malformed": train_malformed,
        "eval_malformed": eval_malformed,
        "shared_source_ids_train_vs_eval_csv_count": len(shared_sources_csv),
        "shared_source_ids_train_vs_eval_csv_sample": shared_sources_csv[:20],
        "train_split_count": len(train_split),
        "val_split_count": len(val_split),
        "eval_split_count": len(eval_split),
        "train_audit": {k: v for k, v in train_audit.items() if k != "records"},
        "eval_audit": {k: v for k, v in eval_audit.items() if k != "records"},
        "plot_path": str(plot_path),
    }
    with (out_dir / "audit_report.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


if __name__ == "__main__":
    report = run_audit()
    print(json.dumps(report, ensure_ascii=False, indent=2))
