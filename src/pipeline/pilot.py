"""Phase 3: Balanced 3-5h LoRA pilot run tuned for 8 GB VRAM."""

from __future__ import annotations

import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import soundfile as sf
import torch
import torchaudio
from peft import PeftModel
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from chatterbox.mtl_tts import ChatterboxMultilingualTTS, punc_norm
from pipeline.config_loader import load_config, set_seed
from pipeline.dataset import ChatterboxNileDataset, collate_t3_batch
from pipeline.preprocess import pick_reference_clips, resample_to_24k_mono
from pipeline.text_normalizer import normalize_egyptian_text
from pipeline.train_t3 import build_lora_engine, compute_t3_loss, load_training_checkpoint, save_training_checkpoint


def select_balanced_subset(
    records: List[Dict[str, Any]], target_hours: float, seed: int
) -> List[Dict[str, Any]]:
    """Round-robin sample across (speaker_name, domain) buckets up to target_hours."""
    buckets: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        buckets[(r["speaker_name"], r["domain"])].append(r)

    rng = random.Random(seed)
    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])

    target_sec = target_hours * 3600.0
    selected: List[Dict[str, Any]] = []
    total_sec = 0.0
    idx_map = {k: 0 for k in keys}

    while total_sec < target_sec:
        added_any = False
        for k in keys:
            i = idx_map[k]
            if i < len(buckets[k]):
                rec = buckets[k][i]
                idx_map[k] = i + 1
                selected.append(rec)
                total_sec += rec["duration_sec"]
                added_any = True
                if total_sec >= target_sec:
                    break
        if not added_any:
            break
    return selected


def preprocess_subset(
    records: List[Dict[str, Any]],
    split_name: str,
    cfg: Dict[str, Any],
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Preprocess only the selected subset, reusing existing .pt files when present."""
    dataset_dir = Path(cfg["paths"]["dataset_dir"])
    wavs_out_dir = Path(cfg["paths"]["processed_wavs_dir"])
    pt_out_dir = Path(cfg["paths"]["preprocessed_pt_dir"]) / f"pilot_{split_name}"
    pt_out_dir.mkdir(parents=True, exist_ok=True)

    lang_id = cfg["model"]["language_id"]
    s3_sr = cfg["model"]["s3_sample_rate"]
    s3gen_sr = cfg["model"]["s3gen_sample_rate"]
    stop_speech_id = cfg["model"]["stop_speech_token"]
    prompt_samples = int(cfg["data"]["prompt_duration_sec"] * s3_sr)
    max_text_len = cfg["data"]["max_text_len"]
    max_speech_len = cfg["data"]["max_speech_len"]

    engine = None
    out_records: List[Dict[str, Any]] = []
    for rec in tqdm(records, desc=f"Preparing pilot_{split_name}"):
        rel_name = Path(rec["audio_file"]).name
        dst_wav = wavs_out_dir / rel_name
        pt_path = pt_out_dir / rel_name.replace(".wav", ".pt")

        if dst_wav.exists() and pt_path.exists():
            out_records.append({
                **rec,
                "processed_wav": str(dst_wav).replace("\\", "/"),
                "pt_path": str(pt_path).replace("\\", "/"),
            })
            continue

        if engine is None:
            engine = ChatterboxMultilingualTTS.from_local(cfg["paths"]["checkpoint_dir"], device=device)
            engine.ve.eval()
            engine.s3gen.eval()

        src_wav = dataset_dir / rec["audio_file"]
        dur_24k = resample_to_24k_mono(src_wav, dst_wav, target_sr=s3gen_sr)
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
            prompt_wav = (
                torch.nn.functional.pad(wav_16k, (0, prompt_samples - wav_16k.shape[1]))
                if wav_16k.shape[1] < prompt_samples
                else wav_16k[:, :prompt_samples]
            )
            p_tokens, _ = engine.s3gen.tokenizer(prompt_wav)
            prompt_tokens = p_tokens.squeeze(0).cpu()

        clean_text = punc_norm(rec["norm_text"])
        text_tokens = engine.tokenizer.text_to_tokens(clean_text, language_id=lang_id).squeeze(0).cpu()
        if speech_tokens.size(0) > max_speech_len or text_tokens.size(0) > max_text_len - 2:
            continue

        torch.save({
            "speech_tokens": speech_tokens,
            "speaker_emb": speaker_emb,
            "prompt_tokens": prompt_tokens,
            "text_tokens": text_tokens,
            "speaker_name": rec["speaker_name"],
            "language_id": lang_id,
        }, pt_path)

        out_records.append({
            **rec,
            "processed_wav": str(dst_wav).replace("\\", "/"),
            "pt_path": str(pt_path).replace("\\", "/"),
            "duration_sec": round(dur_24k, 4),
        })

    if engine is not None:
        del engine
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out_records


@torch.no_grad()
def evaluate_val_loss(engine: ChatterboxMultilingualTTS, val_loader: DataLoader, device: torch.device, bf16: bool) -> float:
    engine.t3.eval()
    losses = []
    for batch in val_loader:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            loss, _, _ = compute_t3_loss(engine.t3, batch, device)
        losses.append(float(loss.item()))
    engine.t3.train()
    return sum(losses) / max(1, len(losses))


@torch.no_grad()
def generate_unseen_samples(
    engine: ChatterboxMultilingualTTS,
    sentences: List[str],
    refs: Dict[str, Dict[str, Any]],
    out_dir: Path,
    cfg: Dict[str, Any],
) -> List[str]:
    engine.t3.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    speakers = sorted(refs.keys())
    files = []
    for idx, raw_sent in enumerate(sentences):
        spk = speakers[idx % len(speakers)]
        norm_sent = normalize_egyptian_text(raw_sent)
        wav = engine.generate(
            text=norm_sent,
            language_id=cfg["model"]["language_id"],
            audio_prompt_path=refs[spk]["processed_wav"],
            temperature=0.7,
            repetition_penalty=2.0,
        )
        out_wav = out_dir / f"sent_{idx+1:02d}_{spk}.wav"
        sf.write(str(out_wav), wav.squeeze(0).cpu().numpy(), cfg["model"]["s3gen_sample_rate"])
        files.append(str(out_wav).replace("\\", "/"))
    engine.t3.train()
    return files


def run_pilot(config_path: str = "config.yaml") -> Dict[str, Any]:
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    p_cfg = cfg["pilot"]
    processed_dir = Path(cfg["paths"]["processed_dir"])
    out_dir = Path(p_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_all = json.loads((processed_dir / "train_split.json").read_text(encoding="utf-8"))
    val_all = json.loads((processed_dir / "val_split.json").read_text(encoding="utf-8"))

    train_sub = select_balanced_subset(train_all, p_cfg["target_hours"], cfg["seed"])
    val_sub = select_balanced_subset(val_all, p_cfg["val_target_hours"], cfg["seed"])

    train_prep = preprocess_subset(train_sub, "train", cfg, device)
    val_prep = preprocess_subset(val_sub, "val", cfg, device)

    train_manifest = processed_dir / "pilot_train_manifest.json"
    val_manifest = processed_dir / "pilot_val_manifest.json"
    train_manifest.write_text(json.dumps(train_prep, ensure_ascii=False, indent=2), encoding="utf-8")
    val_manifest.write_text(json.dumps(val_prep, ensure_ascii=False, indent=2), encoding="utf-8")

    refs = pick_reference_clips(train_prep, cfg)
    (processed_dir / "pilot_reference_clips.json").write_text(
        json.dumps(refs, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    train_ds = ChatterboxNileDataset(
        train_manifest,
        start_text_token=cfg["model"]["start_text_token"],
        stop_text_token=cfg["model"]["stop_text_token"],
        start_speech_token=cfg["model"]["start_speech_token"],
        max_text_len=cfg["data"]["max_text_len"],
        max_speech_len=cfg["data"]["max_speech_len"],
        drop_cond_prob=p_cfg["drop_cond_prob"],
    )
    val_ds = ChatterboxNileDataset(
        val_manifest,
        start_text_token=cfg["model"]["start_text_token"],
        stop_text_token=cfg["model"]["stop_text_token"],
        start_speech_token=cfg["model"]["start_speech_token"],
        max_text_len=cfg["data"]["max_text_len"],
        max_speech_len=cfg["data"]["max_speech_len"],
        drop_cond_prob=0.0,
    )
    train_loader = DataLoader(train_ds, batch_size=p_cfg["batch_size"], shuffle=True, collate_fn=collate_t3_batch)
    val_loader = DataLoader(val_ds, batch_size=p_cfg["batch_size"], shuffle=False, collate_fn=collate_t3_batch)

    engine = build_lora_engine(cfg, device)
    optimizer = torch.optim.AdamW(
        [p for p in engine.t3.parameters() if p.requires_grad],
        lr=p_cfg["learning_rate"],
        weight_decay=0.01,
    )
    max_steps = p_cfg["max_steps"]
    warmup = p_cfg["warmup_steps"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min(1.0, (s + 1) / max(1, warmup))
        if s < warmup
        else max(0.1, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, max_steps - warmup)))),
    )

    writer = SummaryWriter(log_dir=str(out_dir / "tb"))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    history = []
    val_history = []
    start_step = 0
    ckpt_50 = out_dir / "ckpt_step_50"
    if ckpt_50.exists():
        start_step, history = load_training_checkpoint(ckpt_50, engine.t3, optimizer, device)
        for _ in range(start_step):
            scheduler.step()
        print(f"Resumed pilot from {ckpt_50} at step {start_step}", flush=True)

    data_iter = iter(train_loader)
    t_start = time.time()
    train_time_only = 0.0

    for step in range(start_step + 1, max_steps + 1):
        step_t0 = time.time()
        engine.t3.train()
        optimizer.zero_grad(set_to_none=True)
        accum_loss = accum_sp = accum_tx = 0.0
        for _ in range(p_cfg["grad_accum"]):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["training"]["bf16"]):
                loss, l_sp, l_tx = compute_t3_loss(engine.t3, batch, device)
                scaled = loss / p_cfg["grad_accum"]
            scaled.backward()
            accum_loss += float(loss.item()) / p_cfg["grad_accum"]
            accum_sp += l_sp / p_cfg["grad_accum"]
            accum_tx += l_tx / p_cfg["grad_accum"]

        torch.nn.utils.clip_grad_norm_(engine.t3.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        train_time_only += time.time() - step_t0

        history.append({"step": step, "loss": accum_loss, "speech_loss": accum_sp, "text_loss": accum_tx})
        writer.add_scalar("pilot/train_loss", accum_loss, step)
        writer.add_scalar("pilot/speech_loss", accum_sp, step)
        writer.add_scalar("pilot/lr", scheduler.get_last_lr()[0], step)

        if step % 10 == 0 or step == start_step + 1:
            sps = (step - start_step) / max(1e-6, train_time_only)
            print(f"Step {step:3d}/{max_steps} | loss={accum_loss:.4f} speech={accum_sp:.4f} | {sps:.2f} steps/s", flush=True)

        if step % p_cfg["eval_every_steps"] == 0 or step == max_steps:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            val_loss = evaluate_val_loss(engine, val_loader, device, cfg["training"]["bf16"])
            val_history.append({"step": step, "val_loss": val_loss})
            writer.add_scalar("pilot/val_loss", val_loss, step)
            print(f"  [Eval step {step}] val_loss={val_loss:.4f}", flush=True)
            save_training_checkpoint(out_dir / f"ckpt_step_{step}", engine.t3, optimizer, step, history)
            generate_unseen_samples(
                engine, p_cfg["unseen_sentences"], refs, out_dir / "samples" / f"step_{step:03d}", cfg
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    peak_vram_gb = torch.cuda.max_memory_allocated(device) / 1e9 if torch.cuda.is_available() else 0.0
    steps_per_sec = (max_steps - start_step) / max(1e-6, train_time_only)
    writer.add_scalar("perf/peak_vram_gb", peak_vram_gb, max_steps)
    writer.add_scalar("perf/steps_per_sec", steps_per_sec, max_steps)
    writer.close()

    # Plot train vs val loss
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot([x["step"] for x in history], [x["loss"] for x in history], label="Train Loss", alpha=0.8)
    ax.plot([x["step"] for x in val_history], [x["val_loss"] for x in val_history], "o-", label="Val Loss", linewidth=2)
    ax.set_title("Phase 3 Pilot: Balanced LoRA Training vs Validation Loss")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    loss_plot = out_dir / "loss_curve.png"
    plt.savefig(loss_plot, dpi=150)
    plt.close(fig)

    summary = {
        "train_clips": len(train_prep),
        "train_hours": round(sum(r["duration_sec"] for r in train_prep) / 3600, 3),
        "val_clips": len(val_prep),
        "val_hours": round(sum(r["duration_sec"] for r in val_prep) / 3600, 3),
        "steps_per_sec": round(steps_per_sec, 3),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "total_wall_sec": round(time.time() - t_start, 1),
        "final_train_loss": round(history[-1]["loss"], 4),
        "val_history": val_history,
        "loss_plot": str(loss_plot).replace("\\", "/"),
    }
    (out_dir / "pilot_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_pilot(), ensure_ascii=False, indent=2))
