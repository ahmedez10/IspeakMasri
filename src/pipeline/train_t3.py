"""LoRA training and Phase 2 smoke-test script for Chatterbox Multilingual T3."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import soundfile as sf
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from chatterbox.models.t3.modules.cond_enc import T3Cond
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from pipeline.config_loader import load_config, set_seed
from pipeline.dataset import ChatterboxNileDataset, collate_t3_batch


def compute_t3_loss(t3_model: torch.nn.Module, batch: Dict[str, torch.Tensor], device: torch.device) -> Tuple[torch.Tensor, float, float]:
    """Compute next-token cross-entropy for text and speech tokens."""
    text_tokens = batch["text_tokens"].to(device)
    text_lens = batch["text_token_lens"].to(device)
    speech_tokens = batch["speech_tokens"].to(device)
    speech_lens = batch["speech_token_lens"].to(device)
    speaker_emb = batch["speaker_emb"].to(device)
    prompt_tokens = batch["prompt_tokens"].to(device)

    bsz = text_tokens.size(0)
    t3_cond = T3Cond(
        speaker_emb=speaker_emb,
        cond_prompt_speech_tokens=prompt_tokens,
        emotion_adv=0.5 * torch.ones(bsz, 1, 1, device=device),
    )

    out = t3_model(
        t3_cond=t3_cond,
        text_tokens=text_tokens,
        text_token_lens=text_lens,
        speech_tokens=speech_tokens,
        speech_token_lens=speech_lens,
        training=True,
    )

    ignore_id = -100
    speech_logits = out.speech_logits[:, :-1, :].transpose(1, 2)
    speech_labels = speech_tokens[:, 1:].clone()
    s_len = speech_labels.size(1)
    s_pad_mask = torch.arange(s_len, device=device)[None, :] >= (speech_lens[:, None] - 1)
    speech_labels = speech_labels.masked_fill(s_pad_mask, ignore_id)
    loss_speech = F.cross_entropy(speech_logits, speech_labels, ignore_index=ignore_id)

    text_logits = out.text_logits[:, :-1, :].transpose(1, 2)
    text_labels = text_tokens[:, 1:].clone()
    t_len = text_labels.size(1)
    t_pad_mask = torch.arange(t_len, device=device)[None, :] >= (text_lens[:, None] - 1)
    text_labels = text_labels.masked_fill(t_pad_mask, ignore_id)
    loss_text = F.cross_entropy(text_logits, text_labels, ignore_index=ignore_id)

    total_loss = loss_speech + 0.1 * loss_text
    return total_loss, float(loss_speech.item()), float(loss_text.item())


def build_lora_engine(cfg: Dict[str, Any], device: torch.device) -> ChatterboxMultilingualTTS:
    """Load ChatterboxMultilingualTTS and wrap T3 with LoRA."""
    engine = ChatterboxMultilingualTTS.from_local(cfg["paths"]["checkpoint_dir"], device="cpu")
    for p in engine.ve.parameters():
        p.requires_grad = False
    for p in engine.s3gen.parameters():
        p.requires_grad = False
    for p in engine.t3.parameters():
        p.requires_grad = False

    engine.t3.cfg.use_cache = False
    if cfg["training"]["gradient_checkpointing"]:
        engine.t3.tfmr.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        engine.t3.tfmr.enable_input_require_grads()

    t_cfg = cfg["training"]
    peft_cfg = LoraConfig(
        r=t_cfg["lora_r"],
        lora_alpha=t_cfg["lora_alpha"],
        target_modules=t_cfg["lora_target_modules"],
        lora_dropout=t_cfg["lora_dropout"],
        bias="none",
        modules_to_save=t_cfg["lora_modules_to_save"],
    )
    engine.t3 = get_peft_model(engine.t3, peft_cfg)
    engine.device = str(device)
    engine.t3.to(device)
    engine.ve.to(device).eval()
    engine.s3gen.to(device).eval()
    return engine


def save_training_checkpoint(
    ckpt_dir: Path,
    t3_peft: PeftModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    losses: List[Dict[str, float]],
) -> Path:
    """Save PEFT adapter + optimizer state for exact resume."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t3_peft.save_pretrained(ckpt_dir / "adapter")
    torch.save(
        {"step": step, "optimizer": optimizer.state_dict(), "losses": losses},
        ckpt_dir / "trainer_state.pt",
    )
    return ckpt_dir


def load_training_checkpoint(
    ckpt_dir: Path,
    t3_peft: PeftModel,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[int, List[Dict[str, float]]]:
    """Restore PEFT adapter weights and optimizer state."""
    adapter_dir = ckpt_dir / "adapter"
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    st_path = adapter_dir / "adapter_model.safetensors"
    adapter_state = load_file(str(st_path), device=str(device))
    set_peft_model_state_dict(t3_peft, adapter_state)

    state = torch.load(ckpt_dir / "trainer_state.pt", map_location=device, weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    return int(state["step"]), list(state["losses"])


def run_smoke_test(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Phase 2: Overfit 20 clips, verify checkpoint save/resume/reload and audio output."""
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    smk = cfg["smoke_test"]
    out_dir = Path(smk["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(out_dir / "tb"))

    train_manifest = Path(cfg["paths"]["processed_dir"]) / "train_manifest.json"
    ds = ChatterboxNileDataset(
        manifest_path=train_manifest,
        start_text_token=cfg["model"]["start_text_token"],
        stop_text_token=cfg["model"]["stop_text_token"],
        start_speech_token=cfg["model"]["start_speech_token"],
        max_text_len=cfg["data"]["max_text_len"],
        max_speech_len=cfg["data"]["max_speech_len"],
        drop_cond_prob=smk["drop_cond_prob"],
        max_items=smk["num_clips"],
    )
    loader = DataLoader(
        ds,
        batch_size=smk["batch_size"],
        shuffle=True,
        collate_fn=collate_t3_batch,
        num_workers=0,
    )

    engine = build_lora_engine(cfg, device)
    trainable = sum(p.numel() for p in engine.t3.parameters() if p.requires_grad)
    total = sum(p.numel() for p in engine.t3.parameters())
    print(f"Trainable T3 params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    optimizer = torch.optim.AdamW(
        [p for p in engine.t3.parameters() if p.requires_grad],
        lr=smk["learning_rate"],
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    def train_until(target_step: int, start_step: int, losses: List[Dict[str, float]]) -> List[Dict[str, float]]:
        engine.t3.train()
        step = start_step
        data_iter = iter(loader)
        optimizer.zero_grad(set_to_none=True)
        while step < target_step:
            accum_loss = 0.0
            accum_sp = 0.0
            accum_tx = 0.0
            for _ in range(smk["grad_accum"]):
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(loader)
                    batch = next(data_iter)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["training"]["bf16"]):
                    loss, l_sp, l_tx = compute_t3_loss(engine.t3, batch, device)
                    scaled = loss / smk["grad_accum"]
                scaled.backward()
                accum_loss += float(loss.item()) / smk["grad_accum"]
                accum_sp += l_sp / smk["grad_accum"]
                accum_tx += l_tx / smk["grad_accum"]
            torch.nn.utils.clip_grad_norm_(engine.t3.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            losses.append({"step": step, "loss": accum_loss, "speech_loss": accum_sp, "text_loss": accum_tx})
            writer.add_scalar("smoke/total_loss", accum_loss, step)
            writer.add_scalar("smoke/speech_loss", accum_sp, step)
            if step % 20 == 0 or step == 1:
                print(f"Step {step:3d}/{target_step} | total={accum_loss:.4f} speech={accum_sp:.4f} text={accum_tx:.4f}")
        return losses

    t0 = time.time()
    losses = train_until(smk["steps_before_resume"], 0, [])
    ckpt_mid = save_training_checkpoint(out_dir / "ckpt_mid", engine.t3, optimizer, smk["steps_before_resume"], losses)
    print(f"Saved mid checkpoint to {ckpt_mid}; testing resume...")

    # Fresh optimizer + reload checkpoint to verify resume works identically
    optimizer = torch.optim.AdamW(
        [p for p in engine.t3.parameters() if p.requires_grad],
        lr=smk["learning_rate"],
    )
    resumed_step, losses = load_training_checkpoint(ckpt_mid, engine.t3, optimizer, device)
    assert resumed_step == smk["steps_before_resume"], f"Resume step mismatch: {resumed_step}"
    losses = train_until(smk["total_steps"], resumed_step, losses)

    final_adapter_dir = out_dir / "final_adapter"
    engine.t3.save_pretrained(final_adapter_dir)
    writer.close()

    elapsed = time.time() - t0
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / 1e9 if torch.cuda.is_available() else 0.0

    # Plot loss curve
    steps = [x["step"] for x in losses]
    tot_l = [x["loss"] for x in losses]
    sp_l = [x["speech_loss"] for x in losses]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, tot_l, label="Total Loss")
    ax.plot(steps, sp_l, label="Speech Loss", alpha=0.8)
    ax.axvline(smk["steps_before_resume"], color="gray", linestyle="--", label="Resume Checkpoint")
    ax.set_title("Phase 2 Smoke Test: 20-Clip Overfit Loss")
    ax.set_xlabel("Step")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    loss_plot = out_dir / "loss_curve.png"
    plt.savefig(loss_plot, dpi=150)
    plt.close(fig)

    # Free training engine and reload fresh engine + adapter to verify reload & synthesis
    del engine, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    eval_engine = ChatterboxMultilingualTTS.from_local(cfg["paths"]["checkpoint_dir"], device=device)
    eval_engine.t3 = PeftModel.from_pretrained(eval_engine.t3, str(final_adapter_dir))
    eval_engine.t3.eval()

    refs = json.loads((Path(cfg["paths"]["processed_dir"]) / "reference_clips.json").read_text(encoding="utf-8"))
    audio_out_dir = out_dir / "samples"
    audio_out_dir.mkdir(parents=True, exist_ok=True)
    synth_results = []
    for i, rec in enumerate(ds.records[: smk["num_eval_samples"]]):
        ref_wav = refs[rec["speaker_name"]]["processed_wav"]
        wav = eval_engine.generate(
            text=rec["norm_text"],
            language_id=cfg["model"]["language_id"],
            audio_prompt_path=ref_wav,
            temperature=0.6,
            repetition_penalty=2.0,
        )
        out_wav = audio_out_dir / f"smoke_{i+1}_{rec['speaker_name']}.wav"
        wav_np = wav.squeeze(0).cpu().numpy()
        sf.write(str(out_wav), wav_np, cfg["model"]["s3gen_sample_rate"])
        synth_results.append({
            "file": str(out_wav).replace("\\", "/"),
            "speaker": rec["speaker_name"],
            "duration_sec": round(len(wav_np) / cfg["model"]["s3gen_sample_rate"], 2),
            "target_duration_sec": rec["duration_sec"],
            "text": rec["norm_text"],
        })

    summary = {
        "trainable_params": trainable,
        "total_t3_params": total,
        "trainable_pct": round(100 * trainable / total, 2),
        "initial_loss": round(losses[0]["loss"], 4),
        "mid_loss_at_resume": round(losses[smk["steps_before_resume"] - 1]["loss"], 4),
        "final_loss": round(losses[-1]["loss"], 4),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "elapsed_sec": round(elapsed, 1),
        "loss_plot": str(loss_plot).replace("\\", "/"),
        "final_adapter_dir": str(final_adapter_dir).replace("\\", "/"),
        "synthesized_samples": synth_results,
    }
    (out_dir / "smoke_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    res = run_smoke_test()
    print(json.dumps(res, ensure_ascii=False, indent=2))
