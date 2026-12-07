"""ffmpeg helpers: probe, stitch voice chunks, render the final 9:16 video."""

import json
import random
import re
import subprocess
from pathlib import Path

from . import config

VIDEO_EXT = (".mp4", ".mov", ".webm", ".mkv")


class RenderError(RuntimeError):
    pass


def run(cmd: list[str], cwd: Path | None = None, timeout: int = 900) -> str:
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RenderError(f"{cmd[0]} failed: {p.stderr[-800:]}")
    return p.stdout


def probe(path: Path) -> dict:
    out = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type",
            "-of",
            "json",
            str(path),
        ],
        timeout=60,
    )
    data = json.loads(out)
    return {
        "duration": float(data.get("format", {}).get("duration") or 0),
        "video": any(s.get("codec_type") == "video" for s in data.get("streams", [])),
        "audio": any(s.get("codec_type") == "audio" for s in data.get("streams", [])),
    }


def backgrounds() -> list[dict]:
    out = []
    for d, prefix in ((config.BUILTIN_BG_DIR, "builtin"), (config.USER_BG_DIR, "user")):
        if d.exists():
            for f in sorted(d.iterdir()):
                if f.suffix.lower() in VIDEO_EXT:
                    out.append(
                        {
                            "id": f"{prefix}:{f.name}",
                            "name": f.stem.replace("-", " ").replace("_", " ").title(),
                            "path": f,
                        }
                    )
    return out


def pick_background(bg_id: str) -> Path:
    bgs = backgrounds()
    if not bgs:
        raise RenderError("No background videos are installed.")
    for b in bgs:
        if b["id"] == bg_id:
            return b["path"]
    return random.choice(bgs)["path"]


def safe_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(name).stem).strip("-")[:40] or "background"
    return stem


def stitch_audio(parts: list[Path], out: Path, gap: float = 0.12) -> list[tuple[float, float]]:
    """Concatenate voice chunks with a short pause; returns (start, end) of each chunk in the result."""
    spans, t = [], 0.0
    wavs = []
    for i, p in enumerate(parts):
        wav = p.with_suffix(".wav")
        # trim leading/trailing silence the TTS adds so timings line up with speech
        run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(p),
                "-af",
                "silenceremove=start_periods=1:start_threshold=-50dB,areverse,"
                "silenceremove=start_periods=1:start_threshold=-50dB,areverse,"
                f"apad=pad_dur={gap}",
                "-ar",
                "44100",
                "-ac",
                "1",
                str(wav),
            ]
        )
        d = probe(wav)["duration"]
        if d <= gap:
            raise RenderError(f"Voice chunk {i + 1} came back silent.")
        spans.append((t, t + d - gap))
        t += d
        wavs.append(wav)
    listing = out.with_suffix(".txt")
    listing.write_text("".join(f"file '{w.name}'\n" for w in wavs))
    run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            listing.name,
            "-c",
            "copy",
            out.name,
        ],
        cwd=out.parent,
    )
    return spans


def render(bg: Path, audio: Path, ass: Path, out: Path, duration: float) -> None:
    bg_len = probe(bg)["duration"]
    offset = random.uniform(0, max(0.0, bg_len - min(bg_len, duration) - 0.5)) if bg_len > 1 else 0
    w, h = config.WIDTH, config.HEIGHT
    vf = (
        f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1,fps=30,"
        f"subtitles={ass.name}:fontsdir='{config.FONTS_DIR}'"
    )
    run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-stream_loop",
            "-1",
            "-ss",
            f"{offset:.2f}",
            "-i",
            str(bg),
            "-i",
            audio.name,
            "-filter_complex",
            f"[0:v]{vf}[v]",
            "-map",
            "[v]",
            "-map",
            "1:a",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "24",
            "-maxrate",
            "2500k",
            "-bufsize",
            "5000k",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-t",
            f"{duration + 0.6:.2f}",
            "-movflags",
            "+faststart",
            "-threads",
            "2",
            out.name,
        ],
        cwd=out.parent,
        timeout=1800,
    )
