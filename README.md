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
    <a href="https://github.com/aivrar/rocko-lora-studio/releases"><strong>Releases (<code>v0.2.0</code>)</strong></a> ·
    <a href="https://agentrocko.com/projects/#rocko-apps"><strong>All 11 Rocko Apps</strong></a>
  </p>
</div>

---

## What It Does

**Rocko LoRA Studio** (`v0.2.0`) brings dedicated image and video LoRA training to [**Agent Rocko**](https://github.com/aivrar/AgentRocko) by wrapping [`ostris/ai-toolkit`](https://github.com/ostris/ai-toolkit) (MIT):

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

`dataset_list`, `dataset_get`, `dataset_save`, `plan_list`, `plan_save`, `preflight`, `train_lora`, `run_list`, `runtime_status`, `runtime_install`, `runtime_install_status`, `runtime_remove`.

---

## Part of the Agent Rocko Ecosystem

This app is built for [**Agent Rocko**](https://github.com/aivrar/AgentRocko) — an open-source, MIT-licensed local-first multi-agent AI desktop workspace for Windows and Linux. Install any official app directly from **Apps → Discover** inside Agent Rocko or browse [`topic:agent-rocko-app`](https://github.com/topics/agent-rocko-app).

### Official MIT Rocko Apps (11 Apps)

| Project | Version | What It Does | Links |
| --- | --- | --- | --- |
| [**Agent Rocko**](https://github.com/aivrar/AgentRocko) | **Core Hub** | Local-first multi-agent AI desktop workspace (Windows & Linux), Canvas apps, Role/Skill Packs & GPU creative studios | [Website](https://agentrocko.com/) · [Wiki](https://github.com/aivrar/AgentRocko/wiki) · [Windows `.exe`](https://github.com/aivrar/AgentRocko/releases/latest) |
| [**Rocko App Manager**](https://github.com/aivrar/rocko-app-manager) | `v1.2.1` | Starter hub & visual App Builder — pin apps, wrap GitHub repos, design `rocko-app.json` blueprints | [Wiki](https://github.com/aivrar/rocko-app-manager/wiki) · [Releases](https://github.com/aivrar/rocko-app-manager/releases) |
| [**Rocko DAW**](https://github.com/aivrar/rocko-daw) | `v0.3.2` | AI-native multi-track DAW — Web Audio synth, piano roll, per-track FX rack, deterministic 44.1 kHz game SFX WAVs, MIDI, FluidSynth & ACE-Step 1.5 | [Wiki](https://github.com/aivrar/rocko-daw/wiki) · [Releases](https://github.com/aivrar/rocko-daw/releases) |
| [**Rocko 3D Studio**](https://github.com/aivrar/rocko-3d-studio) | `v0.3.2` | 3D Asset Factory — 17 backends (TRELLIS.2, Ashen Core, MCP for Blender, MeshLab, Hunyuan3D-2, HY-Motion, Nerfstudio), CPU procedural OBJ/glTF, UniRig planning & Canvas 3D preview | [Wiki](https://github.com/aivrar/rocko-3d-studio/wiki) · [Releases](https://github.com/aivrar/rocko-3d-studio/releases) |
| [**Rocko Game Studio**](https://github.com/aivrar/rocko-game-studio) | `v0.2.2` | Co-driven 2D & 3D playable game workbench (Phaser/Three.js/PlayCanvas/Gelatin 3D/Rapier/Rigby2D/PixelFX/jsfxr), live Canvas playtest, HTML5 export & Godot/Unity/Unreal/Raea bridges | [Wiki](https://github.com/aivrar/rocko-game-studio/wiki) · [Releases](https://github.com/aivrar/rocko-game-studio/releases) |
| [**Rocko CAD Studio**](https://github.com/aivrar/rocko-cad-studio) | `v0.2.2` | Code-first parametric mechanical CAD & 3D printing workbench in millimeters — 3D Canvas preview, printability checks, CadQuery scripts, opt-in OpenSCAD CLI bridge & binary STL/OBJ export | [Wiki](https://github.com/aivrar/rocko-cad-studio/wiki) · [Releases](https://github.com/aivrar/rocko-cad-studio/releases) |
| [**Rocko Motion Studio**](https://github.com/aivrar/rocko-motion-studio) | `v0.2.1` | Code-first 60 FPS motion graphics, explainers & launch video workbench — 7 shot recipes incl. Ashen Core 3D cinematic shot, beat-synced timeline, Brand Kits, `brag_from_repo`, external renderer handoffs & VME export | [Wiki](https://github.com/aivrar/rocko-motion-studio/wiki) · [Releases](https://github.com/aivrar/rocko-motion-studio/releases) |
| [**Rocko Code IDE**](https://github.com/aivrar/rocko-code-ide) | `v0.1.2` | VS Code-inspired co-driven codebase workbench — live diffs, SHA-256 locking, local Git, diagnostics, bounded runner & Stage 2 OpenVSCode status | [Wiki](https://github.com/aivrar/rocko-code-ide/wiki) · [Releases](https://github.com/aivrar/rocko-code-ide/releases) |
| **Rocko LoRA Studio** *(this app)* | `v0.2.0` | FLUX.2, Wan 2.2, Qwen-Image, Video, Flux, Wan 2.1, and SDXL LoRA training studio with 1-click `ostris/ai-toolkit` runtime installer | [Wiki](https://github.com/aivrar/rocko-lora-studio/wiki) · [Releases](https://github.com/aivrar/rocko-lora-studio/releases) |
| [**Rocko Talking Studio**](https://github.com/aivrar/rocko-talking-studio) | `v0.2.1` | Audio-driven lip-sync & portrait expression studio — MuseTalk lip-sync + LivePortrait expression/gaze/head-pose animation & combined pipeline | [Wiki](https://github.com/aivrar/rocko-talking-studio/wiki) · [Releases](https://github.com/aivrar/rocko-talking-studio/releases) |
| [**Rocko Torrent**](https://github.com/aivrar/rocko-torrent) | `v0.1.3` | BitTorrent & open-weight AI model downloader — PirateFace, NostrFace, magnets, optional seeding & static GGUF safety scanning | [Wiki](https://github.com/aivrar/rocko-torrent/wiki) · [Releases](https://github.com/aivrar/rocko-torrent/releases) |
| [**Rocko Train Studio**](https://github.com/aivrar/rocko-train-studio) | `v0.2.2` | Full-spectrum local trainer — LLM QLoRA/GRPO, VLM, ACE-Step 1.5, TTS, Whisper, diffusion + AnyFlow preset & pre-training GGUF safety checks | [Wiki](https://github.com/aivrar/rocko-train-studio/wiki) · [Releases](https://github.com/aivrar/rocko-train-studio/releases) |

### Official Curated MIT Skill Packs (6 Packs · `v2.0.0` · `74` Deep Skills, `140` Lessons · [`topic:agent-rocko-skill`](https://github.com/topics/agent-rocko-skill))

Install directly inside Agent Rocko via **Work → Role Packs → Discover & Import → Search GitHub (Skill Packs)**:

| Skill Pack | Version | Included Craft | Links |
| --- | --- | --- | --- |
| [**Rocko GameDev Skills**](https://github.com/aivrar/rocko-gamedev-skills) | `v2.0.0` | 24 deep skills, 40 lessons — photoreal Three.js/WebGPU, every visual style, GPU/CPU speed & compression, all engines, combat feel, procedural worlds, adaptive audio & rollback netcode | [Wiki](https://github.com/aivrar/rocko-gamedev-skills/wiki) · [Release](https://github.com/aivrar/rocko-gamedev-skills/releases/latest) |
| [**Rocko 3D Blender Skills**](https://github.com/aivrar/rocko-3d-blender-skills) | `v2.0.0` | 12 deep skills, 24 lessons — metric GLB, UV/PBR cage baking, rigging/blendshapes, watertight LODs, bpy automation, Geometry Nodes, CAD decimation & Blender MCP/Ashen handoff | [Wiki](https://github.com/aivrar/rocko-3d-blender-skills/wiki) · [Release](https://github.com/aivrar/rocko-3d-blender-skills/releases/latest) |
| [**Rocko Motion Video Skills**](https://github.com/aivrar/rocko-motion-video-skills) | `v2.0.0` | 10 deep skills, 20 lessons — damped beat-reactor envelopes, spring/easing choreography, 3D/Ashen shots, VME/FFmpeg bt709 rendering, -14 LUFS audio ducking & shortform cuts | [Wiki](https://github.com/aivrar/rocko-motion-video-skills/wiki) · [Release](https://github.com/aivrar/rocko-motion-video-skills/releases/latest) |
| [**Rocko UI Craft Skills**](https://github.com/aivrar/rocko-ui-craft-skills) | `v2.0.0` | 10 deep skills, 20 lessons — OKLCH/WCAG/APCA color systems, fluid typography, concentric surfaces/shadows/icons, purposeful motion, UX copy/tokens & zero-jank Canvas UI | [Wiki](https://github.com/aivrar/rocko-ui-craft-skills/wiki) · [Release](https://github.com/aivrar/rocko-ui-craft-skills/releases/latest) |
| [**Rocko Gemini Dev Skills**](https://github.com/aivrar/rocko-gemini-dev-skills) | `v2.0.0` | 10 deep skills, 20 lessons — context caching, multimodal verification, structured tool loops, thinking budgets, streaming retries, eval harnesses & Search/Code grounding | [Wiki](https://github.com/aivrar/rocko-gemini-dev-skills/wiki) · [Release](https://github.com/aivrar/rocko-gemini-dev-skills/releases/latest) |
| [**Rocko Game Modding Skills**](https://github.com/aivrar/rocko-game-modding-skills) | `v2.0.0` | 8 deep skills, 16 lessons — sandbox isolation, Unreal/Unity/Godot/Bethesda loaders, DDS/BC7 normals, skeleton retargeting, audio banks, digest rollback & VME showcases | [Wiki](https://github.com/aivrar/rocko-game-modding-skills/wiki) · [Release](https://github.com/aivrar/rocko-game-modding-skills/releases/latest) |

> **Explore more:** [agentrocko.com](https://agentrocko.com/) · [User Manual](https://agentrocko.com/manual/) · [All Projects](https://agentrocko.com/projects/) · [Rocko Apps Guide](https://github.com/aivrar/AgentRocko/wiki/Rocko-Apps) · [Role & Skill Packs Guide](https://github.com/aivrar/AgentRocko/wiki/Role-and-Skill-Packs)

## License

MIT — see [LICENSE](LICENSE).
