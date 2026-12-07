# TeachTok

Turn course material into short TikTok-style study videos: gameplay background, big word-by-word captions and an AI voice-over. A Turing Council (DTU Compute) project, idea from the Ordinary Meeting of 25/11/2026.

Live (Turing Council tech team, behind Cloudflare Access): <https://tt.turingcouncil.com>

## How it works

```
text / PDF / link ──► ingest ──► study notes ──► scripts ──► voice-over ──► captions + render ──► 9:16 MP4
                     (pypdf,     (GLM 5.3,       (Kimi K3.1   (Fish Audio    (ffmpeg + libass,
                      html)       parallel        Pro, JSON)   S2.1 Pro,      Poppins, gameplay
                                  per chunk)                   per sentence)  loop, 720x1280)
```

- **Ingest** (`app/ingest.py`): pasted text, `.pdf/.txt/.md` upload or an http(s) link. Links to private addresses are refused. Scanned PDFs and JS-only pages give a clear "paste the text instead" error.
- **Study notes** (`app/pipeline.py`): short material goes straight to the orchestrator. Long material (over 14k characters) is split into up to 12 chunks and summarised in parallel by `z-ai/glm-5.3:free`. Failed chunks are skipped; if all fail, the start of the raw text is used.
- **Scripts**: `moonshotai/kimi-k3.1-pro:free` writes 1–3 scripts as JSON (hook, one idea, example, recap). If Kimi fails, GLM takes over. The material is treated as untrusted data (prompt-injection guard). Scripts are cleaned (no markdown, emoji or URLs) and capped in length.
- **Voice** (`app/llm.py`): `fish-audio/s2.1-pro-free/text-to-audio` via OneRouter's `/v1/audio/speech`, one request per ~350-character chunk of whole sentences. Silence is trimmed and the chunks stitched.
- **Captions** (`app/captions.py`): the TTS gives no timestamps, so word timings are estimated inside each chunk by word length. Each chunk is anchored to its real audio span, so drift can't build up. Captions show up to 3 words with the current word in TC orange, plus a title card.
- **Render** (`app/render.py`): random start in a looping background, crop to 9:16, burn the captions, H.264/AAC with faststart.
- **Jobs** (`app/jobs.py`): JSON files on the `/data` volume, one worker thread (one render at a time, kind to the VM). Restarted jobs are marked failed. Jobs older than 14 days are deleted.

Backgrounds: `assets/backgrounds/runner.mp4` and `parkour.mp4` are original procedural loops made by `tools/make_background.py` (no game assets). You can upload your own clips in the UI; they go to `/data/backgrounds`. Only upload footage you have the right to use.

## Run locally

Needs Docker (the Homebrew ffmpeg has no libass, so captions only render in the image).

```bash
docker build -t teachtok .
docker run --rm -p 8000:8000 -e ONEROUTER_API_KEY="$ONEROUTER_TEACHTOK" -v teachtok-data:/data teachtok
```

Open <http://localhost:8000>. Tests and lint: `uv run pytest -q && uv run ruff check app tests`.

## Configuration

| Env var | Default | What |
| --- | --- | --- |
| `ONEROUTER_API_KEY` | (required) | OneRouter/Infron key. Lives in the Dokploy app's Environment tab |
| `ORCHESTRATOR_MODEL` | `moonshotai/kimi-k3.1-pro:free` | Script writer |
| `WORKER_MODEL` | `z-ai/glm-5.3:free` | Chunk summariser, fallback writer |
| `TTS_MODEL` | `fish-audio/s2.1-pro-free/text-to-audio` | Voice |
| `VOICES` | `802e3bc2b27e49c2995d23ef70e6ac89:Default` | Fish Audio voice IDs as `id:Label,id:Label` (find IDs on fish.audio) |
| `DATA_DIR` | `/data` | Jobs and uploaded backgrounds |
| `KEEP_DAYS` | `14` | Jobs older than this are deleted |
| `MAX_UPLOAD_MB` | `20` | Course file upload limit |

## Limits and costs

- `:free` chat models: 1000 requests/day per OneRouter account (shared across all free models) and the account needs at least $5 balance (not spent). One video uses 1–13 chat requests plus 1 request per ~350 characters of script.
- The Fish voice model is **not free** despite the name: about $15 per million characters, so roughly $0.01 per 60-second video.
- Rendering runs on the council VM: about 20–40 s of CPU per video at 720p.

## Deploy

GitHub Actions builds `ghcr.io/turing-council/teachtok:main` (amd64) on every push to `main`. Dokploy Compose app `teachtok` (project `teachtok`, file `deploy/docker-compose.yml`) pulls it, with the volume `teachtok-data` on `/data`. `ONEROUTER_API_KEY` is set in that app's Environment tab. Host `tt.turingcouncil.com` runs through the Cloudflare Tunnel, with an Access app limited to the `tech-team` group. To deploy automatically after each build, set the `production` environment secrets `DOKPLOY_API_KEY`, `DOKPLOY_COMPOSE_ID`, `CF_ACCESS_CLIENT_ID` and `CF_ACCESS_CLIENT_SECRET`. Without them, redeploy in Dokploy by hand.
