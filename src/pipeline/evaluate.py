"""Phase 5: Fair evaluation comparing Base Chatterbox, NAMAA-Egyptian-TTS, and our model."""

from __future__ import annotations

import argparse
import csv
import html
import json
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from huggingface_hub import hf_hub_download
from jiwer import cer as compute_cer
from jiwer import wer as compute_wer
from peft import PeftModel
from safetensors.torch import load_file
from tqdm import tqdm

from chatterbox.models.s3tokenizer import S3_SR
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from pipeline.config_loader import load_config, set_seed
from pipeline.text_normalizer import normalize_egyptian_text


def clean_arabic_for_wer(text: str) -> str:
    """Normalize Arabic text consistently for fair WER/CER comparison."""
    text = normalize_egyptian_text(text)
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)  # Strip diacritics
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.lower().split())


def load_model_variant(
    variant: str,
    cfg: Dict[str, Any],
    device: torch.device,
    ours_t3_path: Optional[str] = None,
    ours_adapter_dir: Optional[str] = None,
) -> ChatterboxMultilingualTTS:
    """Load 'base', 'namaa', or 'ours' ChatterboxMultilingualTTS."""
    engine = ChatterboxMultilingualTTS.from_local(cfg["paths"]["checkpoint_dir"], device=device)
    if variant == "base":
        pass
    elif variant == "namaa":
        namaa_t3 = hf_hub_download(
            repo_id=cfg["evaluation"]["namaa_repo_id"],
            filename="t3_mtl23ls_v2.safetensors",
        )
        sd = load_file(namaa_t3, device=str(device))
        engine.t3.load_state_dict(sd)
    elif variant == "ours":
        if ours_t3_path:
            sd = load_file(ours_t3_path, device=str(device))
            engine.t3.load_state_dict(sd)
        elif ours_adapter_dir:
            engine.t3 = PeftModel.from_pretrained(engine.t3, ours_adapter_dir)
        else:
            raise ValueError("Provide --ours-t3 or --ours-adapter for 'ours' evaluation.")
    else:
        raise ValueError(f"Unknown variant: {variant}")
    engine.t3.eval()
    return engine


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a) + 1e-12
    nb = np.linalg.norm(b) + 1e-12
    return float(np.dot(a, b) / (na * nb))


def build_blind_test(
    records: List[Dict[str, Any]],
    audio_map: Dict[str, Dict[str, str]],
    out_dir: Path,
    n_samples: int,
    seed: int,
) -> None:
    """Create randomized blind A/B/C listening HTML + CSV score sheet."""
    rng = random.Random(seed)
    chosen = rng.sample(records, min(n_samples, len(records)))
    variants = ["base", "namaa", "ours"]
    blind_key = []
    rows_html = []

    for idx, rec in enumerate(chosen, 1):
        uid = rec["id"]
        order = variants.copy()
        rng.shuffle(order)
        blind_key.append({"item": idx, "id": uid, "A": order[0], "B": order[1], "C": order[2]})
        players = []
        for label, var in zip(("A", "B", "C"), order):
            rel = Path(audio_map[var][uid]).relative_to(out_dir).as_posix()
            players.append(f"<td><b>Sample {label}</b><br><audio controls preload='none' src='{html.escape(rel)}'></audio></td>")
        rows_html.append(
            f"<tr><td>{idx}<br><small>{html.escape(uid)}</small></td>"
            f"<td dir='rtl' style='text-align:right'>{html.escape(rec['text'])}</td>"
            + "".join(players)
            + "</tr>"
        )

    html_doc = f"""<!doctype html>
<html lang="ar">
<head><meta charset="utf-8"><title>Phase 5 Blind Listening Test</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 24px; background: #f8fafc; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 10px; vertical-align: top; }}
  th {{ background: #0f172a; color: #fff; }}
  audio {{ width: 220px; }}
</style>
</head>
<body>
<h1>Blind Listening Test (Base vs. NAMAA vs. Ours)</h1>
<p>Rate each sample (A, B, C) from 1 (bad) to 5 (natural Egyptian Arabic) in <code>score_sheet.csv</code>.</p>
<table>
<thead><tr><th>Item</th><th>Text</th><th>Sample A</th><th>Sample B</th><th>Sample C</th></tr></thead>
<tbody>{''.join(rows_html)}</tbody>
</table>
</body></html>"""
    (out_dir / "blind_listening_test.html").write_text(html_doc, encoding="utf-8")
    (out_dir / "blind_key.json").write_text(json.dumps(blind_key, indent=2), encoding="utf-8")

    with (out_dir / "score_sheet.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "id", "score_A_1to5", "score_B_1to5", "score_C_1to5", "preferred_ABC", "notes"])
        for entry in blind_key:
            w.writerow([entry["item"], entry["id"], "", "", "", "", ""])


def run_evaluation(
    config_path: str = "config.yaml",
    ours_t3_path: Optional[str] = None,
    ours_adapter_dir: Optional[str] = None,
    out_dir_override: Optional[str] = None,
) -> Dict[str, Any]:
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ev_cfg = cfg["evaluation"]
    out_dir = Path(out_dir_override or ev_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    processed_dir = Path(cfg["paths"]["processed_dir"])
    eval_manifest = json.loads((processed_dir / "eval_manifest.json").read_text(encoding="utf-8"))
    if ev_cfg.get("max_eval_samples"):
        eval_manifest = eval_manifest[: int(ev_cfg["max_eval_samples"])]
    refs = json.loads((processed_dir / "reference_clips.json").read_text(encoding="utf-8"))
    extra_50 = json.loads(Path(ev_cfg["extra_sentences_file"]).read_text(encoding="utf-8"))

    test_items: List[Dict[str, Any]] = []
    for i, r in enumerate(eval_manifest):
        test_items.append({
            "id": f"eval_{i:04d}",
            "split": "eval",
            "text": r["norm_text"],
            "speaker": r["speaker_name"],
            "ref_wav": refs[r["speaker_name"]]["processed_wav"],
        })
    speakers = sorted(refs.keys())
    for i, item in enumerate(extra_50):
        spk = speakers[i % len(speakers)]
        test_items.append({
            "id": item["id"],
            "split": "extra_50",
            "text": normalize_egyptian_text(item["text"]),
            "speaker": spk,
            "ref_wav": refs[spk]["processed_wav"],
        })

    asr_model_name = ev_cfg["asr_model"]
    asr = WhisperModel(asr_model_name, device="cuda" if torch.cuda.is_available() else "cpu", compute_type="float16" if torch.cuda.is_available() else "int8")

    # Precompute reference speaker embeddings using VoiceEncoder
    ve_engine = ChatterboxMultilingualTTS.from_local(cfg["paths"]["checkpoint_dir"], device=device)
    import librosa
    ref_embeds = {}
    for spk, info in refs.items():
        w16, _ = librosa.load(info["processed_wav"], sr=S3_SR)
        ref_embeds[spk] = ve_engine.ve.embeds_from_wavs([w16], sample_rate=S3_SR)[0]
    del ve_engine
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    results_summary: Dict[str, Any] = {"asr_model": f"faster-whisper-{asr_model_name}", "models": {}}
    audio_map: Dict[str, Dict[str, str]] = {"base": {}, "namaa": {}, "ours": {}}

    for variant in ("base", "namaa", "ours"):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
        engine = load_model_variant(variant, cfg, device, ours_t3_path, ours_adapter_dir)
        var_dir = out_dir / "audio" / variant
        var_dir.mkdir(parents=True, exist_ok=True)

        refs_txt, hyps_txt, sims, rtfs = [], [], [], []
        for item in tqdm(test_items, desc=f"Eval {variant}"):
            t0 = time.time()
            wav = engine.generate(
                text=item["text"],
                language_id=cfg["model"]["language_id"],
                audio_prompt_path=item["ref_wav"],
                temperature=cfg["inference"]["temperature"],
                repetition_penalty=cfg["inference"]["repetition_penalty"],
            )
            gen_time = time.time() - t0
            wav_np = wav.squeeze(0).cpu().numpy()
            dur = max(1e-3, len(wav_np) / cfg["model"]["s3gen_sample_rate"])
            rtfs.append(gen_time / dur)

            wav_path = var_dir / f"{item['id']}.wav"
            sf.write(str(wav_path), wav_np, cfg["model"]["s3gen_sample_rate"])
            audio_map[variant][item["id"]] = str(wav_path)

            segments, _ = asr.transcribe(str(wav_path), language="ar", beam_size=5)
            hyp = " ".join(seg.text for seg in segments)
            refs_txt.append(clean_arabic_for_wer(item["text"]))
            hyps_txt.append(clean_arabic_for_wer(hyp))

            w16, _ = librosa.load(str(wav_path), sr=S3_SR)
            emb = engine.ve.embeds_from_wavs([w16], sample_rate=S3_SR)[0]
            sims.append(cosine_sim(ref_embeds[item["speaker"]], emb))

        peak_vram = torch.cuda.max_memory_allocated(device) / 1e9 if torch.cuda.is_available() else 0.0
        results_summary["models"][variant] = {
            "wer": round(float(compute_wer(refs_txt, hyps_txt)), 4),
            "cer": round(float(compute_cer(refs_txt, hyps_txt)), 4),
            "speaker_similarity": round(float(np.mean(sims)), 4),
            "rtf": round(float(np.mean(rtfs)), 3),
            "peak_vram_gb": round(peak_vram, 2),
            "n_utterances": len(test_items),
        }
        del engine
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    build_blind_test(test_items, audio_map, out_dir, ev_cfg["blind_listening_samples"], cfg["seed"])
    (out_dir / "eval_metrics.json").write_text(json.dumps(results_summary, indent=2), encoding="utf-8")

    # Write RESULTS.md
    m = results_summary["models"]
    md_lines = [
        "# Evaluation Results (`RESULTS.md`)",
        "",
        f"- **ASR Model**: `{results_summary['asr_model']}` (`language=\"ar\"`)",
        f"- **Test Set**: `{len(eval_manifest)}` NileTTS eval utterances + `50` new unseen Egyptian Arabic sentences",
        "",
        "| Model | WER ↓ | CER ↓ | Speaker Sim ↑ | RTF ↓ | Peak VRAM (GB) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, label in [("base", "Base Chatterbox Multilingual"), ("namaa", "NAMAA-Egyptian-TTS"), ("ours", "Ours (NileTTS Fine-Tuned)")]:
        v = m[k]
        md_lines.append(f"| {label} | {v['wer']:.4f} | {v['cer']:.4f} | {v['speaker_similarity']:.4f} | {v['rtf']:.3f} | {v['peak_vram_gb']:.2f} |")

    md_lines.append("")
    md_lines.append("## Honest Comparison vs. NAMAA-Egyptian-TTS")
    losses = []
    if m["ours"]["wer"] > m["namaa"]["wer"]:
        losses.append(f"- **WER**: Ours ({m['ours']['wer']:.4f}) trailed NAMAA ({m['namaa']['wer']:.4f}).")
    if m["ours"]["cer"] > m["namaa"]["cer"]:
        losses.append(f"- **CER**: Ours ({m['ours']['cer']:.4f}) trailed NAMAA ({m['namaa']['cer']:.4f}).")
    if m["ours"]["speaker_similarity"] < m["namaa"]["speaker_similarity"]:
        losses.append(f"- **Speaker Similarity**: Ours ({m['ours']['speaker_similarity']:.4f}) trailed NAMAA ({m['namaa']['speaker_similarity']:.4f}).")
    md_lines.extend(losses if losses else ["- Our model matched or beat NAMAA across all automated metrics."])
    md_lines.append("")
    md_lines.append("## Blind Listening Test")
    md_lines.append(f"- Open `{out_dir / 'blind_listening_test.html'}` and record scores in `{out_dir / 'score_sheet.csv'}`.")
    Path("RESULTS.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return results_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--ours-t3", default=None)
    parser.add_argument("--ours-adapter", default=None)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    print(json.dumps(run_evaluation(args.config, args.ours_t3, args.ours_adapter, args.out_dir), indent=2))
