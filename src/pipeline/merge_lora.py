"""Phase 6A: Merge trained LoRA adapter into standalone T3 safetensors weights."""

from __future__ import annotations

import argparse
from pathlib import Path

from peft import PeftModel
from safetensors.torch import save_file

from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from pipeline.config_loader import load_config


def merge_lora_to_safetensors(
    adapter_dir: str | Path,
    out_path: str | Path,
    config_path: str | Path = "config.yaml",
) -> Path:
    """Load base T3, merge LoRA + modules_to_save, and export safetensors."""
    cfg = load_config(config_path)
    engine = ChatterboxMultilingualTTS.from_local(cfg["paths"]["checkpoint_dir"], device="cpu")
    peft_t3 = PeftModel.from_pretrained(engine.t3, str(adapter_dir))
    merged_t3 = peft_t3.merge_and_unload()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.cpu().contiguous() for k, v in merged_t3.state_dict().items()}, str(out))
    print(f"Merged T3 saved to {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--adapter", required=True, help="Path to PEFT adapter directory")
    parser.add_argument("--out", default="outputs/phase6_delivery/t3_egyptian_merged.safetensors")
    args = parser.parse_args()
    merge_lora_to_safetensors(args.adapter, args.out, args.config)
