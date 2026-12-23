# Rocko LoRA Studio

Community Rocko App wrapping [`ostris/ai-toolkit`](https://github.com/ostris/ai-toolkit) (MIT) for Flux, Wan 2.1, and SDXL LoRA training with dataset caption management, preflight checks, GPU-leased background jobs, and offline-first isolated runtimes on `E:`.

## Highlights
- **Zero-bloat install:** Base controller uses Python stdlib only and installs instantly.
- **Isolated GPU runtime:** Heavy PyTorch + `ostris/ai-toolkit` dependencies live strictly under `data/runtime/` when you choose to set them up.
- **ComfyUI ready:** Trained `.safetensors` weights are saved with SHA-256 verification under `data/outputs/` ready to drop into ComfyUI or VME workflows.
