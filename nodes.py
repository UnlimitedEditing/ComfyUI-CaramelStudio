"""One node: a marked-up script in, mastered 48 kHz speech out."""
import subprocess
from pathlib import Path

import folder_paths
import numpy as np
import torch
from comfy import model_management as mm

from .caramel import settings
from .caramel.speech import _master_audio, _score_candidates
from .caramel.torch_engine import CaramelEngine
from .script import parse

RATE = settings.SAMPLE_RATE
_CACHE = {}


def _engine():
    if "engine" not in _CACHE:
        root = Path(folder_paths.models_dir) / "caramel2"
        device = mm.get_torch_device()
        bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        _CACHE["engine"] = CaramelEngine(root, device, torch.bfloat16 if bf16 else torch.float32)
    return _CACHE["engine"]


def _ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def _retime(audio, speed, semitones):
    """Speed without changing pitch, and pitch without changing speed."""
    ratio = 2.0 ** (semitones / 12.0)
    tempo = speed / ratio
    if abs(speed - 1.0) < 1e-3 and abs(semitones) < 1e-3:
        return audio
    filters = [f"asetrate={int(round(RATE * ratio))}", f"aresample={RATE}"]
    while tempo < 0.5:
        filters.append("atempo=0.5")
        tempo /= 0.5
    while tempo > 2.0:
        filters.append("atempo=2.0")
        tempo /= 2.0
    filters.append(f"atempo={tempo:.6f}")
    fmt = ["-f", "f32le", "-ar", str(RATE), "-ac", "1"]
    out = subprocess.run([_ffmpeg(), "-loglevel", "error", *fmt, "-i", "-", "-af", ",".join(filters), *fmt, "-"],
                         input=audio.astype("<f4").tobytes(), capture_output=True, check=True, timeout=60).stdout
    return np.frombuffer(out, "<f4").copy()


class CaramelStudioSpeak:
    CATEGORY = "audio/Caramel-2"
    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "speak"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "script": ("STRING", {"multiline": True, "default": "Hey, this is Caramel."}),
            "voice": ("STRING", {"default": "female"}),
            "tone": ("STRING", {"default": "normal"}),
            "curve": ("STRING", {"default": "cosine"}),
            "guidance_end": ("FLOAT", {"default": 1.8, "min": 1.0, "max": 3.0, "step": 0.05}),
            "guidance_start": ("FLOAT", {"default": 1.25, "min": 1.0, "max": 3.0, "step": 0.05}),
            "gap_ms": ("INT", {"default": 250, "min": 0, "max": 3000}),
            "takes": ("INT", {"default": 4, "min": 1, "max": 4}),
            "speed": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.05}),
            "pitch": ("FLOAT", {"default": 0.0, "min": -6.0, "max": 6.0, "step": 0.5}),
            "steps": ("INT", {"default": 16, "min": 2, "max": 64}),
            "seed": ("INT", {"default": 697, "min": 0, "max": 0xffffffff}),
        }}

    @torch.inference_mode()
    def speak(self, script, voice, tone, curve, guidance_end, guidance_start, gap_ms, takes, speed, pitch,
              steps, seed):
        curve = curve.strip().lower() or "cosine"
        if curve not in ("cosine", "linear", "flat"):
            raise ValueError("curve must be cosine, linear or flat.")
        takes = max(1, min(4, int(takes)))
        steps = max(2, min(64, int(steps)))
        schedule = f"{curve}_{guidance_start:.3f}_{guidance_end:.3f}"
        settings.SCHEDULES[schedule] = (curve, float(guidance_start), float(guidance_end))
        events = parse(script, voice, tone)
        engine = _engine()

        parts, spoken, index, gap_due = [], 0.0, 0, False
        for event in events:
            mm.throw_exception_if_processing_interrupted()
            if event[0] == "silence":
                parts.append(np.zeros(int(event[1] * RATE), np.float32))
                gap_due = False  # an explicit pause replaces the automatic gap
                continue
            _, voice_id, style, text = event
            key = style if style in settings.STYLES else f"custom:{style}"
            settings.STYLES.setdefault(key, style)
            takes_out = engine._patches_batch(text, voice_id, (seed + index * 4) % (2 ** 32), steps, key,
                                              schedule, takes)
            decoded = [(p.float().cpu().numpy(), engine.vocoder.decode(p), done) for p, done in takes_out]
            best = _score_candidates(decoded, engine.voices[voice_id]["vec"], RATE)
            audio = decoded[best][1]
            print(f"[CaramelStudio] {index}: {voice_id} ({style}) {len(audio) / RATE:.2f}s "
                  f"take {best + 1}/{takes} stopped={decoded[best][2]} :: {text}")
            if gap_due:
                parts.append(np.zeros(int(gap_ms / 1000 * RATE), np.float32))
            parts.append(audio)
            index, gap_due, spoken = index + 1, True, spoken + len(audio) / RATE

        out = _master_audio(_retime(np.concatenate(parts), speed, pitch), RATE)
        print(f"[CaramelStudio] {index} lines, {spoken:.1f}s speech, {len(out) / RATE:.1f}s output")
        waveform = torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32)).reshape(1, 1, -1)
        return ({"waveform": waveform, "sample_rate": RATE},)


NODE_CLASS_MAPPINGS = {"CaramelStudioSpeak": CaramelStudioSpeak}
NODE_DISPLAY_NAME_MAPPINGS = {"CaramelStudioSpeak": "Caramel-2 Studio Speak"}
