# ADR-0001: Prototype architecture

Date: 07/12/2026 · Status: accepted (prototype)

## Context

The council wants to see what "course content in, TikTok-style study video out" looks like, using free OneRouter models: Kimi K3.1 Pro (orchestrator/writer), GLM 5.3 (cheap sub-tasks) and Fish Audio S2.1 Pro (voice). It runs on the council Dokploy VM, which is shared and burstable.

## Decision

- One Python container (FastAPI + one worker thread), with job state as JSON files on a volume. No database, no queue service, no auth code: Cloudflare Access (`tech-team`) guards the host.
- Two model tiers: GLM summarises long material in parallel chunks; Kimi writes the final scripts in one JSON call, with GLM as the fallback.
- No forced alignment: word timings are estimated within each TTS chunk (sentence groups of up to ~350 characters), which keeps captions within a fraction of a second.
- ffmpeg + libass burns the captions. Output is 720x1280 to keep CPU use on the VM low.
- Default backgrounds are original procedural loops (`tools/make_background.py`), so we ship no third-party gameplay footage. Users can upload their own clips.

## Consequences

- Only one render at a time; a restart fails running jobs (the user retries).
- Moving to many users would need: a real queue, per-user auth, object storage for videos, and forced alignment if caption drift shows up.
