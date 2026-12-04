"""Phase 4: Full training with checkpoint resume, validation, early stopping, and cleanup."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from peft import LoraConfig, PeftModel, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from pipeline.config_loader import load_config, set_seed
from pipeline.dataset import ChatterboxNileDataset, collate_t3_batch
from pipeline.pilot import evaluate_val_loss, generate_unseen_samples
from pipeline.train_t3 import compute_t3_loss


def configure_t3_strategy(
    engine: ChatterboxMultilingualTTS, cfg: Dict[str, Any], device: torch.device
) -> str:
    """Configure T3 for 'lora', 'partial', or 'full' fine-tuning."""
    ft_cfg = cfg["full_training"]
    t_cfg = cfg["training"]
    strategy = ft_cfg["strategy"].lower()

    for p in engine.ve.parameters():
        p.requires_grad = False
    for p in engine.s3gen.parameters():
        p.requires_grad = False

    engine.t3.cfg.use_cache = False
    if t_cfg["gradient_checkpointing"]:
        engine.t3.tfmr.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        engine.t3.tfmr.enable_input_require_grads()

    if strategy == "lora":
        for p in engine.t3.parameters():
            p.requires_grad = False
        peft_cfg = LoraConfig(
            r=t_cfg["lora_r"],
            lora_alpha=t_cfg["lora_alpha"],
            target_modules=t_cfg["lora_target_modules"],
            lora_dropout=t_cfg["lora_dropout"],
            bias="none",
            modules_to_save=t_cfg["lora_modules_to_save"],
        )
        engine.t3 = get_peft_model(engine.t3, peft_cfg)
    elif strategy == "partial":
        for p in engine.t3.parameters():
            p.requires_grad = False
        n_layers = int(ft_cfg["partial_unfreeze_layers"])
        total_layers = len(engine.t3.tfmr.layers)
        for layer in engine.t3.tfmr.layers[max(0, total_layers - n_layers) :]:
            for p in layer.parameters():
                p.requires_grad = True
        for mod in (engine.t3.tfmr.norm, engine.t3.text_emb, engine.t3.text_head, engine.t3.speech_head, engine.t3.cond_enc):
            for p in mod.parameters():
                p.requires_grad = True
    elif strategy == "full":
        for p in engine.t3.parameters():
            p.requires_grad = True
    else:
        raise ValueError(f"Unknown strategy '{strategy}'. Expected 'lora', 'partial', or 'full'.")

    engine.device = str(device)
    engine.t3.to(device)
    engine.ve.to(device).eval()
    engine.s3gen.to(device).eval()
    return strategy


def find_latest_checkpoint(out_dir: Path) -> Optional[Path]:
    """Return the highest-step ckpt_step_* directory if any exists."""
    ckpts = []
    for p in out_dir.glob("ckpt_step_*"):
        m = re.match(r"ckpt_step_(\d+)$", p.name)
        if m and (p / "trainer_state.pt").exists():
            ckpts.append((int(m.group(1)), p))
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return ckpts[-1][1]


def cleanup_old_checkpoints(out_dir: Path, keep_limit: int) -> None:
    """Delete oldest rolling ckpt_step_* folders beyond keep_limit (never touches best_model)."""
    ckpts = []
    for p in out_dir.glob("ckpt_step_*"):
        m = re.match(r"ckpt_step_(\d+)$", p.name)
        if m:
            ckpts.append((int(m.group(1)), p))
    ckpts.sort(key=lambda x: x[0])
    while len(ckpts) > keep_limit:
        _, oldest = ckpts.pop(0)
        shutil.rmtree(oldest, ignore_errors=True)


def save_full_checkpoint(
    ckpt_dir: Path,
    t3_model: torch.nn.Module,
    strategy: str,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    state_meta: Dict[str, Any],
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if strategy == "lora":
        t3_model.save_pretrained(ckpt_dir / "adapter")
    else:
        save_file({k: v.cpu() for k, v in t3_model.state_dict().items()}, str(ckpt_dir / "t3_weights.safetensors"))
    torch.save(
        {
            **state_meta,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        },
        ckpt_dir / "trainer_state.pt",
    )


def load_full_checkpoint(
    ckpt_dir: Path,
    t3_model: torch.nn.Module,
    strategy: str,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
) -> Dict[str, Any]:
    if strategy == "lora":
        adapter_state = load_file(str(ckpt_dir / "adapter" / "adapter_model.safetensors"), device=str(device))
        set_peft_model_state_dict(t3_model, adapter_state)
    else:
        sd = load_file(str(ckpt_dir / "t3_weights.safetensors"), device=str(device))
        t3_model.load_state_dict(sd)

    state = torch.load(ckpt_dir / "trainer_state.pt", map_location=device, weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    return state


def run_full_training(config_path: str = "config.yaml", drive_out_dir: Optional[str] = None) -> Dict[str, Any]:
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ft_cfg = cfg["full_training"]
    processed_dir = Path(cfg["paths"]["processed_dir"])
    out_dir = Path(drive_out_dir) if drive_out_dir else Path(ft_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = ChatterboxNileDataset(
        processed_dir / "train_manifest.json",
        start_text_token=cfg["model"]["start_text_token"],
        stop_text_token=cfg["model"]["stop_text_token"],
        start_speech_token=cfg["model"]["start_speech_token"],
        max_text_len=cfg["data"]["max_text_len"],
        max_speech_len=cfg["data"]["max_speech_len"],
        drop_cond_prob=ft_cfg["drop_cond_prob"],
    )
    val_ds = ChatterboxNileDataset(
        processed_dir / "val_manifest.json",
        start_text_token=cfg["model"]["start_text_token"],
        stop_text_token=cfg["model"]["stop_text_token"],
        start_speech_token=cfg["model"]["start_speech_token"],
        max_text_len=cfg["data"]["max_text_len"],
        max_speech_len=cfg["data"]["max_speech_len"],
        drop_cond_prob=0.0,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=ft_cfg["batch_size"],
        shuffle=True,
        collate_fn=collate_t3_batch,
        num_workers=cfg["training"]["dataloader_num_workers"],
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_t3_batch,
        num_workers=0,
    )

    refs = json.loads((processed_dir / "reference_clips.json").read_text(encoding="utf-8"))
    engine = ChatterboxMultilingualTTS.from_local(cfg["paths"]["checkpoint_dir"], device="cpu")
    strategy = configure_t3_strategy(engine, cfg, device)

    trainable = sum(p.numel() for p in engine.t3.parameters() if p.requires_grad)
    total = sum(p.numel() for p in engine.t3.parameters())
    print(f"Strategy={strategy} | Trainable={trainable:,}/{total:,} ({100*trainable/total:.2f}%)", flush=True)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / ft_cfg["grad_accum"]))
    total_steps = steps_per_epoch * ft_cfg["num_epochs"]
    warmup = ft_cfg["warmup_steps"]

    optimizer = torch.optim.AdamW(
        [p for p in engine.t3.parameters() if p.requires_grad],
        lr=ft_cfg["learning_rate"],
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min(1.0, (s + 1) / max(1, warmup))
        if s < warmup
        else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup)))),
    )

    step = 0
    best_val_loss = float("inf")
    patience_counter = 0
    history: List[Dict[str, float]] = []
    val_history: List[Dict[str, float]] = []

    latest_ckpt = find_latest_checkpoint(out_dir)
    if latest_ckpt is not None:
        state = load_full_checkpoint(latest_ckpt, engine.t3, strategy, optimizer, scheduler, device)
        step = int(state["step"])
        best_val_loss = float(state["best_val_loss"])
        patience_counter = int(state["patience_counter"])
        history = list(state["history"])
        val_history = list(state["val_history"])
        print(f"Resumed from {latest_ckpt} at step {step}/{total_steps} (best_val={best_val_loss:.4f})", flush=True)

    writer = SummaryWriter(log_dir=str(out_dir / "tb"))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    data_iter = iter(train_loader)
    t_start = time.time()

    while step < total_steps:
        engine.t3.train()
        optimizer.zero_grad(set_to_none=True)
        accum_loss = accum_sp = accum_tx = 0.0

        for _ in range(ft_cfg["grad_accum"]):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["training"]["bf16"]):
                loss, l_sp, l_tx = compute_t3_loss(engine.t3, batch, device)
                scaled = loss / ft_cfg["grad_accum"]
            scaled.backward()
            accum_loss += float(loss.item()) / ft_cfg["grad_accum"]
            accum_sp += l_sp / ft_cfg["grad_accum"]
            accum_tx += l_tx / ft_cfg["grad_accum"]

        torch.nn.utils.clip_grad_norm_(engine.t3.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        step += 1

        history.append({"step": step, "loss": accum_loss, "speech_loss": accum_sp, "text_loss": accum_tx})
        writer.add_scalar("train/loss", accum_loss, step)
        writer.add_scalar("train/speech_loss", accum_sp, step)
        writer.add_scalar("train/lr", scheduler.get_last_lr()[0], step)

        if step % cfg["training"]["logging_steps"] == 0 or step == 1:
            print(f"Step {step:5d}/{total_steps} | loss={accum_loss:.4f} speech={accum_sp:.4f}", flush=True)

        is_eval = (step % ft_cfg["eval_every_steps"] == 0) or (step == total_steps)
        if is_eval:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            val_loss = evaluate_val_loss(engine, val_loader, device, cfg["training"]["bf16"])
            val_history.append({"step": step, "val_loss": val_loss})
            writer.add_scalar("val/loss", val_loss, step)
            print(f"  [Val step {step}] val_loss={val_loss:.4f} (best={best_val_loss:.4f})", flush=True)

            generate_unseen_samples(
                engine,
                cfg["pilot"]["unseen_sentences"],
                refs,
                out_dir / "samples" / f"step_{step:05d}",
                cfg,
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                save_full_checkpoint(
                    out_dir / "best_model",
                    engine.t3,
                    strategy,
                    optimizer,
                    scheduler,
                    {
                        "step": step,
                        "best_val_loss": best_val_loss,
                        "patience_counter": patience_counter,
                        "history": history,
                        "val_history": val_history,
                    },
                )
                print(f"  -> New best_model saved (val_loss={best_val_loss:.4f})", flush=True)
            else:
                patience_counter += 1

        if (step % ft_cfg["save_every_steps"] == 0) or is_eval:
            save_full_checkpoint(
                out_dir / f"ckpt_step_{step}",
                engine.t3,
                strategy,
                optimizer,
                scheduler,
                {
                    "step": step,
                    "best_val_loss": best_val_loss,
                    "patience_counter": patience_counter,
                    "history": history,
                    "val_history": val_history,
                },
            )
            cleanup_old_checkpoints(out_dir, ft_cfg["save_total_limit"])

        if patience_counter >= ft_cfg["early_stopping_patience"]:
            print(f"Early stopping triggered at step {step} (patience={patience_counter})", flush=True)
            break

    writer.close()
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / 1e9 if torch.cuda.is_available() else 0.0

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot([x["step"] for x in history], [x["loss"] for x in history], label="Train Loss", alpha=0.8)
    if val_history:
        ax.plot([x["step"] for x in val_history], [x["val_loss"] for x in val_history], "o-", label="Val Loss", linewidth=2)
    ax.set_title(f"Phase 4 Full Training ({strategy})")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    loss_plot = out_dir / "loss_curve.png"
    plt.savefig(loss_plot, dpi=150)
    plt.close(fig)

    summary = {
        "strategy": strategy,
        "trainable_params": trainable,
        "total_params": total,
        "final_step": step,
        "best_val_loss": round(best_val_loss, 4),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
        "best_model_dir": str(out_dir / "best_model").replace("\\", "/"),
        "loss_plot": str(loss_plot).replace("\\", "/"),
    }
    (out_dir / "full_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--drive-out-dir", default=None)
    args = parser.parse_args()
    print(json.dumps(run_full_training(args.config, args.drive_out_dir), indent=2))
