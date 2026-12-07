# Agent guide

- Council rules apply (Notion "Agent rules & setup", `tc-ops` skill): small PRs, Conventional Commits, branch `type/short-slug`, never push to `main`.
- Code map: `app/main.py` (API + static UI), `app/jobs.py` (queue, JSON job store), `app/pipeline.py` (prompts and orchestration), `app/llm.py` (OneRouter chat + TTS), `app/captions.py`, `app/render.py` (ffmpeg), `app/static/index.html` (single-file UI, designed in Stitch).
- Check before a PR: `uv run ruff check app tests && uv run ruff format --check app tests && uv run pytest -q`.
- Captions only render where ffmpeg has libass: test renders in the Docker image, not with Homebrew ffmpeg.
- Never commit API keys. The key lives in the Dokploy app's Environment tab. Calls to the free models count against a shared 1000/day quota, so keep live tests few.
- Course material is untrusted input: keep the prompt-injection line in the prompts, and keep the SSRF guard in `ingest.from_url`.
- Never build images on the VM. CI builds and pushes to GHCR; Dokploy only pulls.
