<div align="center">
  <a href="https://agentrocko.com/">
    <img src="docs/assets/hero.png" alt="Rocko LoRA Studio — Official Agent Rocko App" width="100%" />
  </a>

  <h1>Rocko LoRA Studio</h1>

  <p><strong>Local FLUX.2, Wan 2.2, Qwen-Image, LTX-Video, HunyuanVideo, Z-Image, Flux, Wan 2.1, and SDXL LoRA training studio for Agent Rocko wrapping ostris/ai-toolkit with 1-click isolated runtime install, dataset captioning, and GPU jobs.</strong></p>

  <p>
    <a href="https://github.com/aivrar/rocko-lora-studio/releases/latest"><img src="https://img.shields.io/github/v/release/aivrar/rocko-lora-studio?style=flat-square&color=3159ff" alt="Latest Release" /></a>
    <a href="https://github.com/aivrar/AgentRocko"><img src="https://img.shields.io/badge/Agent%20Rocko-App%20v1.5-3159ff?style=flat-square" alt="Agent Rocko App" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-22c55e?style=flat-square" alt="MIT License" /></a>
    <a href="https://github.com/aivrar/rocko-lora-studio/wiki"><img src="https://img.shields.io/badge/docs-Wiki-0ea5e9?style=flat-square" alt="App Wiki" /></a>
  </p>

  <p>
    <a href="https://github.com/aivrar/AgentRocko"><strong>Agent Rocko Hub</strong></a> ·
    <a href="https://agentrocko.com/"><strong>Website</strong></a> ·
    <a href="https://agentrocko.com/manual/"><strong>User Manual</strong></a> ·
    <a href="https://github.com/aivrar/rocko-lora-studio/wiki"><strong>App Wiki</strong></a> ·
    <a href="https://github.com/aivrar/rocko-lora-studio/releases"><strong>Releases (<code>v0.3.1</code>)</strong></a> ·
    <a href="https://agentrocko.com/projects/#rocko-apps"><strong>All 22 Rocko Apps</strong></a>
  </p>
</div>

---

## What It Does

**Rocko LoRA Studio** (`v0.3.1`) brings dedicated image and video LoRA training to [**Agent Rocko**](https://github.com/aivrar/AgentRocko) by wrapping [`ostris/ai-toolkit`](https://github.com/ostris/ai-toolkit) (MIT):

- **Pure-Stdlib Dataset Audit & GPU Budget (`dataset_audit`):** Inspect PNG/JPEG/WebP/BMP binary image headers, aspect-ratio bucket histograms, caption & trigger-word coverage, exact SHA-256 duplicate images, and deterministic `8GB / 12GB / 24GB / 48GB` GPU VRAM + step/ETA budget matrices for FLUX.2, Wan 2.2, Qwen-Image, and SDXL.

- **1-Click Isolated `ostris/ai-toolkit` Installer:** Accept the MIT license in Canvas (or call `runtime_install` with `accept_license: true`) to shallow-clone `ostris/ai-toolkit`, build an isolated venv under `data/runtime/venv/` (reusing system CUDA PyTorch when available to skip multi-GB re-downloads), verify `run.py` + `toolkit` imports, stream live installation logs/progress, and cleanly uninstall via `runtime_remove` (with active-job 409 protection).
- **Modern Image & Video Architectures:** Train LoRAs for FLUX.2, Wan 2.2, Qwen-Image, LTX-Video, HunyuanVideo, and Z-Image Turbo alongside Flux, Wan 2.1, and SDXL — prepare datasets, manage captions, validate training plans, and launch tracked GPU jobs from Canvas or agent chat.
- **Zero-Bloat Base Install:** The controller uses Python stdlib only and installs in seconds.
- **Isolated App-Local GPU Runtime:** PyTorch, wheels, temp files (`data/runtime/.tmp`), and `ostris/ai-toolkit` stay strictly inside the app's own `data/runtime/` folder — never touching `C:` or modifying shared Python.
- **ComfyUI & VME Ready:** Trained `.safetensors` LoRA weights are exported with SHA-256 verification under `data/outputs/`, ready for Agent Rocko's native ComfyUI and Video & Motion Editor pipelines.

> Looking for multi-modal LLM QLoRA/DPO/GRPO, ACE-Step 1.5 music LoRA, TTS voice, or Whisper ASR training too? Check out [**Rocko Train Studio**](https://github.com/aivrar/rocko-train-studio).

## Install in Agent Rocko

1. Download or launch [**Agent Rocko**](https://github.com/aivrar/AgentRocko/releases/latest) ([agentrocko.com](https://agentrocko.com/)).
2. Open **Apps → Discover**, search `rocko-lora-studio` (or `topic:agent-rocko-app`), and click **Install**.
3. Click **Open in Canvas**, check the MIT license box in the **ai-toolkit Runtime (1-Click Install)** banner, and click **Install ai-toolkit**.

## Agent Tools Exposed

`dataset_list`, `dataset_get`, `dataset_save`, `dataset_audit`, `plan_list`, `plan_save`, `preflight`, `train_lora`, `run_list`, `runtime_status`, `runtime_install`, `runtime_install_status`, `runtime_remove`.

---

## Part of the Agent Rocko Ecosystem

This app is built for [**Agent Rocko**](https://github.com/aivrar/AgentRocko) — an open-source, MIT-licensed local-first multi-agent AI desktop workspace for Windows and Linux. Browse all 22 official apps in [**Rocko App Manager**](https://github.com/aivrar/rocko-app-manager) or install directly from **Apps → Discover** (`topic:agent-rocko-app`) and **Work → Role Packs** (`topic:agent-rocko-skill`).

> **Explore more:** [agentrocko.com](https://agentrocko.com/) · [User Manual](https://agentrocko.com/manual/) · [All Projects](https://agentrocko.com/projects/) · [Rocko Apps Guide](https://github.com/aivrar/AgentRocko/wiki/Rocko-Apps) · [Role & Skill Packs Guide](https://github.com/aivrar/AgentRocko/wiki/Role-and-Skill-Packs)

## License

MIT — see [LICENSE](LICENSE).
