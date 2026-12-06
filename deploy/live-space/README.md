---
title: Qwen4-35B-A3B live
emoji: 🔦
colorFrom: gray
colorTo: yellow
sdk: docker
app_port: 7860
suggested_hardware: a100-large
suggested_storage: medium
startup_duration_timeout: 1h
pinned: false
---

# Qwen4-35B-A3B, live

Every weight of Qwen4-35B-A3B (FP8), lit by how much it mattered for each token
the model chooses. Everyone on this page watches one shared run: type a prompt
and it joins the queue (one waiting prompt per visitor). *Pause*, *Step* and
*speed* act on your own view only.

Served by [modelweightvis](https://github.com/znation/modelweightvis)
`--live --live-public`, on an 80 GB GPU through Vulkan.

## Deploying this folder

The Space builds the binary from source (`MODELWEIGHTVIS_REV` in the
Dockerfile) and, on first boot, downloads the checkpoint (~56 GB) and renders
the viewer into persistent storage, which takes on the order of 15–30
minutes. Later boots load from there.

- Hardware: an 80 GB NVIDIA GPU (A100 80 GB or H100). The Space bills per hour
  while it is awake, so set a sleep time in its settings.
- Storage: persistent storage of at least 100 GB (`/data`).
- Variables: `LIVE_3D=1` serves the 3D viewer instead of the 2D one;
  `LIVE_MAX_TOKENS` caps each reply (default 300); `LIVE_MODEL` names another
  Qwen4 checkpoint.

```bash
hf repo create you/qwen4-live --repo-type space --space-sdk docker
hf upload you/qwen4-live deploy/live-space . --repo-type space
```
