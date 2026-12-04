"""Phase 6B: Clean Python API and CLI for Egyptian Arabic TTS synthesis."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from peft import PeftModel
from safetensors.torch import load_file

from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from pipeline.config_loader import load_config
from pipeline.text_normalizer import normalize_egyptian_text

_ENGINE_CACHE: Optional["EgyptianTTS"] = None


def split_sentences(text: str, max_chars: int = 180) -> List[str]:
    """Split long text on punctuation boundaries up to max_chars per chunk."""
    text = " ".join(text.split()).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?\u061f\u060c,])\s+", text)
    chunks: List[str] = []
    cur = ""
    for part in parts:
        if len(cur) + len(part) + 1 <= max_chars:
            cur = f"{cur} {part}".strip()
        else:
            if cur:
                chunks.append(cur)
            if len(part) <= max_chars:
                cur = part
            else:
                # Hard wrap very long clause on spaces
                words = part.split()
                cur = ""
                for w in words:
                    if len(cur) + len(w) + 1 <= max_chars:
                        cur = f"{cur} {w}".strip()
                    else:
                        if cur:
                            chunks.append(cur)
                        cur = w
    if cur:
        chunks.append(cur)
    return chunks


def crossfade_chunks(chunks: List[np.ndarray], sr: int, crossfade_ms: int = 25) -> np.ndarray:
    """Concatenate audio chunks with a smooth linear crossfade."""
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    if len(chunks) == 1:
        return chunks[0]
    fade_len = int(sr * crossfade_ms / 1000.0)
    out = chunks[0].astype(np.float32)
    for nxt in chunks[1:]:
        nxt = nxt.astype(np.float32)
        if fade_len > 0 and len(out) > fade_len and len(nxt) > fade_len:
            fade_out = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
            fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
            overlap = out[-fade_len:] * fade_out + nxt[:fade_len] * fade_in
            out = np.concatenate([out[:-fade_len], overlap, nxt[fade_len:]])
        else:
            out = np.concatenate([out, nxt])
    return out


class EgyptianTTS:
    """Reusable Egyptian Arabic Chatterbox Multilingual synthesizer."""

    def __init__(
        self,
        config_path: str | Path = "config.yaml",
        t3_weights_path: Optional[str | Path] = None,
        adapter_dir: Optional[str | Path] = None,
        device: Optional[str] = None,
    ) -> None:
        self.cfg = load_config(config_path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.engine = ChatterboxMultilingualTTS.from_local(
            self.cfg["paths"]["checkpoint_dir"], device=self.device
        )

        merged_default = Path(self.cfg["inference"]["merged_t3_path"])
        chosen_t3 = Path(t3_weights_path) if t3_weights_path else (merged_default if merged_default.exists() else None)
        if chosen_t3 is not None and chosen_t3.exists():
            sd = load_file(str(chosen_t3), device=self.device)
            self.engine.t3.load_state_dict(sd)
        elif adapter_dir is not None:
            self.engine.t3 = PeftModel.from_pretrained(self.engine.t3, str(adapter_dir))
        self.engine.t3.eval()
        self.sr = self.cfg["model"]["s3gen_sample_rate"]

    def synthesize(
        self,
        text: str,
        reference_audio: str | Path,
        temperature: Optional[float] = None,
        cfg_weight: Optional[float] = None,
        exaggeration: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        min_p: Optional[float] = None,
    ) -> Tuple[np.ndarray, int]:
        """Normalize text, split long passages, synthesize chunks, and crossfade."""
        inf = self.cfg["inference"]
        norm_text = normalize_egyptian_text(text)
        chunks = split_sentences(norm_text, max_chars=inf["max_chunk_chars"])
        if not chunks:
            raise ValueError("Input text is empty after normalization.")

        wav_chunks: List[np.ndarray] = []
        for chunk in chunks:
            wav = self.engine.generate(
                text=chunk,
                language_id=self.cfg["model"]["language_id"],
                audio_prompt_path=str(reference_audio),
                temperature=temperature if temperature is not None else inf["temperature"],
                cfg_weight=cfg_weight if cfg_weight is not None else inf["cfg_weight"],
                exaggeration=exaggeration if exaggeration is not None else inf["exaggeration"],
                repetition_penalty=repetition_penalty if repetition_penalty is not None else inf["repetition_penalty"],
                min_p=min_p if min_p is not None else inf["min_p"],
            )
            wav_chunks.append(wav.squeeze(0).cpu().numpy())

        combined = crossfade_chunks(wav_chunks, self.sr, crossfade_ms=inf["crossfade_ms"])
        return combined, self.sr


def synthesize(
    text: str,
    reference_audio: str | Path,
    output_path: Optional[str | Path] = None,
    config_path: str | Path = "config.yaml",
    t3_weights_path: Optional[str | Path] = None,
    adapter_dir: Optional[str | Path] = None,
    **kwargs,
) -> Tuple[np.ndarray, int]:
    """Web-UI-friendly synthesis function (caches loaded model)."""
    global _ENGINE_CACHE
    if _ENGINE_CACHE is None:
        _ENGINE_CACHE = EgyptianTTS(
            config_path=config_path,
            t3_weights_path=t3_weights_path,
            adapter_dir=adapter_dir,
        )
    wav, sr = _ENGINE_CACHE.synthesize(text=text, reference_audio=reference_audio, **kwargs)
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), wav, sr)
    return wav, sr


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Synthesize Egyptian Arabic speech.")
    parser.add_argument("--text", required=True, help="Input Egyptian Arabic text")
    parser.add_argument("--ref", required=True, help="Reference speaker WAV path")
    parser.add_argument("--out", default="outputs/phase6_delivery/output.wav", help="Output WAV path")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--t3", default=None, help="Optional merged T3 safetensors path")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter dir")
    args = parser.parse_args()

    wav, sr = synthesize(
        text=args.text,
        reference_audio=args.ref,
        output_path=args.out,
        config_path=args.config,
        t3_weights_path=args.t3,
        adapter_dir=args.adapter,
    )
    print(f"Saved {len(wav)/sr:.2f}s audio to {args.out}")
