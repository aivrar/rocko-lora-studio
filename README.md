# Rocko LoRA Studio

[![Agent Rocko App](https://img.shields.io/badge/Agent%20Rocko-App%20v1.5-3159ff?style=flat-square)](https://github.com/aivrar/AgentRocko)
[![License: MIT](https://img.shields.io/badge/license-MIT-22c55e?style=flat-square)](LICENSE)

Local LoRA training studio for [**Agent Rocko**](https://github.com/aivrar/AgentRocko) ([agentrocko.com](https://agentrocko.com)), wrapping [`ostris/ai-toolkit`](https://github.com/ostris/ai-toolkit) for **Flux**, **Wan 2.1**, and **SDXL** LoRA training with dataset captioning, preflight checks, and GPU-leased background jobs.

## Features

- **Flux, Wan 2.1 & SDXL Training:** Prepare image/video datasets, manage captions, validate configs, and launch tracked GPU training jobs from Canvas or agent chat.
- **Zero-Bloat Base Install:** The controller uses Python stdlib only and installs in seconds.
- **Isolated App-Local GPU Runtime:** PyTorch, CUDA wheels, and `ostris/ai-toolkit` stay strictly inside the app's own `data/runtime/` folder when you choose to set them up — keeping Agent Rocko's core clean.
- **ComfyUI & VME Ready:** Trained `.safetensors` LoRA weights are exported with SHA-256 verification under `data/outputs/`, ready for ComfyUI or creative workflows.

## Install in Agent Rocko

1. Open [**Agent Rocko**](https://github.com/aivrar/AgentRocko) → **Apps → Discover**.
2. Search `rocko-lora-studio` (or `topic:agent-rocko-app`) and click **Install**.
3. Click **Open in Canvas** to configure datasets and set up the isolated training runtime.

Learn more at [agentrocko.com](https://agentrocko.com) · [Agent Rocko](https://github.com/aivrar/AgentRocko).
