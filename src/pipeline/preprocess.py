"""Phase 1: Preprocess NileTTS audio & text for Chatterbox Multilingual training."""

from __future__ import annotations

import html
import json
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm

from chatterbox.mtl_tts import ChatterboxMultilingualTTS, punc_norm
from pipeline.config_loader import load_config, set_seed


def resample_to_24k_mono(src_path: Path, dst_path: Path, target_sr: int = 24000) -> float:
    """Load WAV, downmix to mono, resample to 24 kHz, and save to processed folder."""
    wav, sr = sf.read(str(src_path), dtype="float32", always_2d=True)
    wav_mono = wav.mean(axis=1)
    tensor = torch.from_numpy(wav_mono).unsqueeze(0)
    if sr != target_sr:
        tensor = torchaudio.functional.resample(tensor, sr, target_sr)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    out_np = np.clip(tensor.squeeze(0).numpy(), -1.0, 1.0)
    sf.write(str(dst_path), out_np, target_sr, subtype="PCM_16")
    return len(out_np) / target_sr


def pick_reference_clips(records: List[Dict[str, Any]], cfg: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Select the cleanest 6-10s reference clip per speaker from train records."""
    min_s = cfg["data"]["ref_clip_min_sec"]
    max_s = cfg["data"]["ref_clip_max_sec"]
    by_spk: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_spk.setdefault(r["speaker_name"], []).append(r)

    refs: Dict[str, Dict[str, Any]] = {}
    for spk, items in sorted(by_spk.items()):
        candidates = [
            x for x in items
            if min_s <= x["duration_sec"] <= max_s
            and x["peak"] < cfg["data"]["clipping_threshold"]
        ]
        if not candidates:
            candidates = [x for x in items if x["peak"] < cfg["data"]["clipping_threshold"]] or items
        # Rank by lowest silence_ratio, then highest RMS
        best = min(candidates, key=lambda x: (x["silence_ratio"], -x["rms"]))
        refs[spk] = {
            "audio_file": best["audio_file"],
            "processed_wav": best["processed_wav"],
            "duration_sec": best["duration_sec"],
            "silence_ratio": best["silence_ratio"],
            "rms": best["rms"],
            "text": best["norm_text"],
        }
    return refs


def build_review_html(records: List[Dict[str, Any]], out_html: Path, sample_size: int, seed: int) -> None:
    """Create a standalone HTML page with up to 100 random audio+text pairs."""
    rng = random.Random(seed)
    sample = rng.sample(records, min(sample_size, len(records)))
    out_html.parent.mkdir(parents=True, exist_ok=True)

    rows_html = []
    for i, rec in enumerate(sample, 1):
        rel_audio = "../../" + rec["processed_wav"].replace("\\", "/")
        rows_html.append(
            f"<tr>"
            f"<td>{i}</td>"
            f"<td>{html.escape(rec['speaker_name'])}<br><small>{html.escape(rec['domain'])}</small></td>"
            f"<td>{rec['duration_sec']:.2f}s<br><small>CPS: {rec['cps']:.1f}</small></td>"
            f"<td><audio controls preload='none' src='{html.escape(rel_audio)}'></audio><br>"
            f"<small>{html.escape(rec['audio_file'])}</small></td>"
            f"<td dir='rtl' style='text-align:right;font-size:1.05em;'>"
            f"<div><b>Norm:</b> {html.escape(rec['norm_text'])}</div>"
            f"<div style='color:#64748b;margin-top:4px;'><small><b>Raw:</b> {html.escape(rec['text'])}</small></div>"
            f"</td>"
            f"</tr>"
        )

    doc = f"""<!doctype html>
<html lang="ar">
<head>
<meta charset="utf-8">
<title>NileTTS Phase 1 Audio & Text Review ({len(sample)} clips)</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #f8fafc; color: #0f172a; }}
  h1 {{ margin-bottom: 8px; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  th, td {{ border: 1px solid #e2e8f0; padding: 10px; vertical-align: top; }}
  th {{ background: #1e293b; color: #fff; text-align: left; }}
  audio {{ width: 260px; }}
</style>
</head>
<body>
<h1>NileTTS Phase 1 Review ({len(sample)} Random Clips)</h1>
<p>Check pronunciation, text normalization, speaker labels, and audio quality by ear.</p>
<table>
<thead><tr><th>#</th><th>Speaker / Domain</th><th>Dur / CPS</th><th>Audio (24 kHz Mono)</th><th>Normalized & Raw Text</th></tr></thead>
<tbody>
{''.join(rows_html)}
</tbody>
</table>
</body>
</html>
"""
    out_html.write_text(doc, encoding="utf-8")


def preprocess_all(config_path: str = "config.yaml") -> Dict[str, Any]:
    cfg = load_config(config_path)
    set_seed(cfg["seed"])

    dataset_dir = Path(cfg["paths"]["dataset_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    wavs_out_dir = Path(cfg["paths"]["processed_wavs_dir"])
    pt_out_dir = Path(cfg["paths"]["preprocessed_pt_dir"])
    pt_out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    engine = ChatterboxMultilingualTTS.from_local(cfg["paths"]["checkpoint_dir"], device=device)
    engine.ve.eval()
    engine.s3gen.eval()

    lang_id = cfg["model"]["language_id"]
    s3_sr = cfg["model"]["s3_sample_rate"]
    s3gen_sr = cfg["model"]["s3gen_sample_rate"]
    stop_speech_id = cfg["model"]["stop_speech_token"]
    prompt_samples = int(cfg["data"]["prompt_duration_sec"] * s3_sr)
    max_text_len = cfg["data"]["max_text_len"]
    max_speech_len = cfg["data"]["max_speech_len"]

    manifests: Dict[str, List[Dict[str, Any]]] = {}
    stats = {"processed": 0, "skipped_over_limit": 0}

    for split in ("train", "val", "eval"):
        split_file = processed_dir / f"{split}_split.json"
        records = json.loads(split_file.read_text(encoding="utf-8"))
        out_records: List[Dict[str, Any]] = []

        for rec in tqdm(records, desc=f"Preprocessing {split}"):
            src_wav = dataset_dir / rec["audio_file"]
            rel_name = Path(rec["audio_file"]).name
            dst_wav = wavs_out_dir / rel_name
            dur_24k = resample_to_24k_mono(src_wav, dst_wav, target_sr=s3gen_sr)

            # Load 24kHz mono and resample to 16kHz for VoiceEncoder and S3Tokenizer
            wav_24k, _ = sf.read(str(dst_wav), dtype="float32")
            wav_16k = torchaudio.functional.resample(
                torch.from_numpy(wav_24k).unsqueeze(0), s3gen_sr, s3_sr
            ).to(device)

            with torch.no_grad():
                wav_np = wav_16k.squeeze(0).cpu().numpy()
                spk_emb_np = engine.ve.embeds_from_wavs([wav_np], sample_rate=s3_sr)
                speaker_emb = torch.from_numpy(spk_emb_np[0]).cpu()

                s_tokens, _ = engine.s3gen.tokenizer(wav_16k)
                raw_speech_tokens = s_tokens.squeeze(0).cpu()
                speech_tokens = torch.cat(
                    [raw_speech_tokens, torch.tensor([stop_speech_id], dtype=raw_speech_tokens.dtype)],
                    dim=0,
                )

                if wav_16k.shape[1] < prompt_samples:
                    prompt_wav = torch.nn.functional.pad(wav_16k, (0, prompt_samples - wav_16k.shape[1]))
                else:
                    prompt_wav = wav_16k[:, :prompt_samples]
                p_tokens, _ = engine.s3gen.tokenizer(prompt_wav)
                prompt_tokens = p_tokens.squeeze(0).cpu()

            clean_text = punc_norm(rec["norm_text"])
            text_tokens = engine.tokenizer.text_to_tokens(
                clean_text, language_id=lang_id
            ).squeeze(0).cpu()

            if speech_tokens.size(0) > max_speech_len or text_tokens.size(0) > max_text_len - 2:
                stats["skipped_over_limit"] += 1
                continue

            pt_name = rel_name.replace(".wav", ".pt")
            pt_path = pt_out_dir / split / pt_name
            pt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "speech_tokens": speech_tokens,
                "speaker_emb": speaker_emb,
                "prompt_tokens": prompt_tokens,
                "text_tokens": text_tokens,
                "speaker_name": rec["speaker_name"],
                "language_id": lang_id,
            }, pt_path)

            out_rec = {
                **rec,
                "processed_wav": str(dst_wav).replace("\\", "/"),
                "pt_path": str(pt_path).replace("\\", "/"),
                "duration_sec": round(dur_24k, 4),
                "num_text_tokens": int(text_tokens.size(0)),
                "num_speech_tokens": int(speech_tokens.size(0)),
            }
            out_records.append(out_rec)
            stats["processed"] += 1

        manifests[split] = out_records
        (processed_dir / f"{split}_manifest.json").write_text(
            json.dumps(out_records, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    refs = pick_reference_clips(manifests["train"], cfg)
    (processed_dir / "reference_clips.json").write_text(
        json.dumps(refs, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    review_html = Path(cfg["paths"]["outputs_dir"]) / "phase1" / "review_100.html"
    build_review_html(
        manifests["train"] + manifests["val"],
        review_html,
        cfg["data"]["review_sample_size"],
        cfg["seed"],
    )

    return {
        "counts": {k: len(v) for k, v in manifests.items()},
        "stats": stats,
        "reference_clips": refs,
        "review_html": str(review_html),
    }


if __name__ == "__main__":
    res = preprocess_all()
    print(json.dumps(res, ensure_ascii=False, indent=2))
