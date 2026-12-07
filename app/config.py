import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

API_KEY = os.environ.get("ONEROUTER_API_KEY") or os.environ.get("ONEROUTER_TEACHTOK", "")
BASE_URL = os.environ.get("ONEROUTER_BASE_URL", "https://llm.onerouter.pro/v1").rstrip("/")
ORCHESTRATOR_MODEL = os.environ.get("ORCHESTRATOR_MODEL", "moonshotai/kimi-k3.1-pro:free")
WORKER_MODEL = os.environ.get("WORKER_MODEL", "z-ai/glm-5.3:free")
TTS_MODEL = os.environ.get("TTS_MODEL", "fish-audio/s2.1-pro-free/text-to-audio")

# Fish Audio voice reference IDs (fish.audio voice library), "id:Label" comma-separated; first is the default.
VOICES = [
    {"id": v.split(":", 1)[0].strip(), "name": (v.split(":", 1)[1:] or ["Voice"])[0].strip()}
    for v in os.environ.get("VOICES", "802e3bc2b27e49c2995d23ef70e6ac89:Default").split(",")
    if v.strip()
]

DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
JOBS_DIR = DATA_DIR / "jobs"
USER_BG_DIR = DATA_DIR / "backgrounds"
BUILTIN_BG_DIR = ROOT / "assets" / "backgrounds"
FONTS_DIR = ROOT / "assets" / "fonts"

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "20"))
MAX_BG_UPLOAD_MB = int(os.environ.get("MAX_BG_UPLOAD_MB", "200"))
MAX_SOURCE_CHARS = int(os.environ.get("MAX_SOURCE_CHARS", "120000"))
MAX_VIDEOS = 3
KEEP_DAYS = int(os.environ.get("KEEP_DAYS", "14"))
WIDTH, HEIGHT = 720, 1280
