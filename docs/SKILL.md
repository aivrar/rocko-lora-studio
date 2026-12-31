---
name: rocko-lora-studio
description: "Curate and audit captioned image/video datasets (stdlib header inspection, SHA-256 deduplication, 8/12/24/48 GB GPU budgets), 1-click install isolated ostris/ai-toolkit runtime, preflight FLUX.2, Wan 2.2, Qwen-Image, LTX-Video, HunyuanVideo, Z-Image, Flux, Wan 2.1 and SDXL plans, and track isolated GPU LoRA training."
---

# Rocko LoRA Studio (`v0.3.0`)

## Tool Side-Effect Matrix

| Tool | Permissions | Read-Only? | Side Effects & Concurrency |
| --- | --- | --- | --- |
| `dataset_list` | `data.read` | Yes | Lists saved datasets and current optimistic `revision` numbers from SQLite. |
| `dataset_get` | `data.read` | Yes | Reads one dataset, its folder, and its caption items; validates relative path safety. |
| `dataset_audit` | `data.read`, `workspace.read` | Yes | Scans `data/datasets/<folder>/` via stdlib binary image header inspection (PNG/JPEG/WebP/BMP), aspect buckets, caption/trigger checks, SHA-256 duplicates, and deterministic `8/12/24/48 GB` GPU VRAM + step/ETA budgets. Never writes files. |
| `dataset_save` | `data.read`, `data.write` | **No** | Creates/updates dataset metadata & captions in SQLite; requires `expected_revision` on updates (`409 lora.revision_conflict` on mismatch). |
| `plan_list` | `data.read` | Yes | Lists saved training plans and revisions from SQLite. |
| `plan_save` | `data.read`, `data.write` | **No** | Creates/updates a training plan in SQLite; validates `base_model` path confinement; requires `expected_revision` on updates. |
| `preflight` | `data.read` | Yes | Validates dataset files, caption stems, base model path, VRAM estimate, and live `install_status` without modifying state. |
| `run_list` | `data.read` | Yes (reaps stale PIDs when writable) | Lists active/completed/failed training runs with output path and SHA-256 receipt. |
| `runtime_status` | `data.read` | Yes | Checks `data/runtime/ai-toolkit/run.py`, isolated venv Python, and live `install_status`. Installs nothing. |
| `runtime_install_status` | `data.read` | Yes | Reads live background installer state (`not_installed\|installing\|ready\|failed`), phase, PID liveness, log tail, and commit SHA. |
| `runtime_install` | `data.read`, `data.write`, `network` | **No** | Requires explicit `accept_license: true` (MIT); spawns detached staged installer into `data/runtime/` off `C:`; refuses with `409 runtime.busy` if active install/run exists. |
| `runtime_remove` | `data.read`, `data.write` | **No** | Deletes `data/runtime/` under `data/.runtime.lock`; refuses with `409 runtime.busy` while an install or training run is active. |
| `train_lora` | `data.read`, `data.write`, `gpu.use` | **No (GPU Lease)** | Stages an isolated dataset copy under `data/outputs/<run_id>/dataset_staged`, launches offline `ostris/ai-toolkit` on GPU, and records `.safetensors` + SHA-256. |

## Co-Drive Workflow (Human + Agent in Canvas)

Treat the SQLite store and `data/datasets/` folder as shared state between the human user in Canvas and collaborating agents:

1. **Probe runtime first:** Call `runtime_status` (or `runtime_install_status`). Never assume `ostris/ai-toolkit` is installed. If missing, confirm the user accepts the MIT license of [`ostris/ai-toolkit`](https://github.com/ostris/ai-toolkit), invoke `runtime_install` with `{"accept_license": true, "reuse_system_torch": true}`, and poll `runtime_install_status` until `state == "ready"`.
2. **Inventory & curate datasets:** Call `dataset_list` and `dataset_get` before editing. Keep filenames relative to `data/datasets/<folder>/` (never `C:`, symlinks, or `..`). Choose a distinctive trigger word (e.g. `zqvessel`) and describe variable lighting/angles/backgrounds so the concept generalizes.
3. **Audit before planning (`dataset_audit`):** Run `dataset_audit` on the saved `dataset_id` with your intended `resolution` and `rank`:
   - Resolve `missing_images` and `unreadable_images` (corrupt or unsupported headers).
   - Fix `missing_captions`, `empty_captions`, and `short_captions` (`< min_caption_chars`).
   - Raise `trigger_coverage_pct` to `90–100%` and remove exact SHA-256 `duplicate_groups` to prevent memorization.
   - Inspect `aspect_buckets` and the `8/12/24/48 GB` `gpu_budget_matrix` (`FLUX.2`, `Wan 2.2`, `Qwen-Image`, `SDXL`) before picking resolution, rank, and steps.
4. **Save plan & preflight:** Call `plan_save` (with `plan_id` + `expected_revision` on updates) pointing to an approved local `base_model` under `data/models/` (or configured `models_dir`). Run `preflight` and confirm `ready: true`.
5. **Respect optimistic concurrency (`409`):** If `dataset_save` or `plan_save` returns `lora.revision_conflict`, reload with `dataset_get` or `plan_list`, merge non-conflicting changes, and retry with `current_revision` — never blind-overwrite a human collaborator's edits in Canvas.
6. **Launch once & verify receipt:** Confirm GPU authorization and active `run_list` state, then invoke `train_lora` once. Verify the returned `.safetensors` `relative_path` and `sha256` before handing off to ComfyUI or VME.

## Role Guidance

- **Dataset Curator:** Owns `dataset_save` and `dataset_audit`. Aims for 12–30 diverse images, balanced aspect buckets, `>= 90%` trigger coverage, zero SHA-256 duplicates, and descriptive captions (`>= 20` chars) separating subject from background.
- **Training Engineer:** Owns `runtime_install`, `plan_save`, `preflight`, and `train_lora`. Picks architecture/resolution/rank using the `gpu_budget_matrix`, stages local base weights offline under `data/models/`, and changes one hyperparameter per trial.
- **QA / Read-Only Auditor:** Uses strictly read-only tools (`dataset_list`, `dataset_get`, `dataset_audit`, `plan_list`, `preflight`, `run_list`, `runtime_status`, `runtime_install_status`). In read-only host contexts, never retries rejected writes; reports exact findings and proposed payloads for an authorized operator.

## Engineering Lessons

- **Never overwrite user captions in place:** `train_lora` stages hard-linked/copied images and DB captions into `data/outputs/<run_id>/dataset_staged/` so handcrafted `.txt` sidecars in `data/datasets/` stay untouched.
- **Pure-stdlib binary inspection avoids heavy wheel bloat:** `dataset_audit` inspects PNG `IHDR`, JPEG `SOF*`, WebP `VP8/VP8L/VP8X`, and BMP DIB headers plus chunked SHA-256 digests with zero Pillow/OpenCV dependency.
- **Strict portable confinement:** `C:` / `/mnt/c`, `..` traversal, control characters, denied segments (`.git`, `.ssh`, `.env*`, `secrets`, `guardian-state`), and symlinks are blocked at both `dataset_audit` and `plan_save`/`train_lora` boundaries.
- **Staged atomic runtime installs:** `runtime_install` clones, creates the venv, installs filtered requirements (`PIP_CACHE_DIR` / `TMPDIR` pinned inside `data/runtime/.tmp`), and verifies `import toolkit` inside a staging directory before swapping under `data/.runtime.lock`, preserving any prior working runtime on failure.
- **Quadratic resolution cost:** Stepping from `512` to `1024` quadruples activation pixel area; drop resolution one step (`1024 -> 768 -> 512`) or lower rank before abandoning a GPU tier.

## Input Reference

Send one closed JSON object per call (`additionalProperties: false`). A question mark marks an optional key; omit question marks on the wire. Empty braces mean no inputs.

### dataset_list

List saved LoRA training datasets.

`{}`

### dataset_get

Read a dataset and its image/caption items.

`{dataset_id:text≤64}`

### dataset_save

Create or update a LoRA dataset and captions with optimistic revision check.

`{dataset_id?:text≤64, name:text≤120, trigger_word:text≤64, folder:text≤240, items:[{filename:text≤160, caption:text≤1000}]≤200, expected_revision?:integer 0..∞}`

### dataset_audit

Audit a registered dataset via stdlib binary image header inspection (PNG/JPEG/WebP/BMP), aspect buckets, caption/trigger checks, SHA-256 duplicates, and `8/12/24/48 GB` GPU VRAM + step/ETA budget matrix.

`{dataset_id:text≤64, arch?:flux2|flux|wan22|wan21|qwen_image|ltx_video|hunyuan_video|z_image|sdxl, rank?:integer 4..128, resolution?:512|768|1024, min_caption_chars?:integer 1..500}`

### plan_list

List saved LoRA training plans.

`{}`

### plan_save

Create or update a FLUX.2 / Wan 2.2 / Qwen-Image / LTX-Video / HunyuanVideo / Z-Image / Flux / Wan 2.1 / SDXL LoRA training plan.

`{plan_id?:text≤64, name:text≤120, dataset_id:text≤64, arch:flux2|flux|wan22|wan21|qwen_image|ltx_video|hunyuan_video|z_image|sdxl, base_model:text≤240, rank:integer 4..128, steps:integer 1..20000, learning_rate:number 1e-06..0.01, resolution:512|768|1024, expected_revision?:integer 0..∞}`

### preflight

Validate dataset files, caption stems, config, and ostris/ai-toolkit runtime (including live `install_status`) before training.

`{plan_id:text≤64}`

### train_lora

Launch ostris/ai-toolkit LoRA training in the isolated GPU runtime (long job; requires GPU lease).

`{plan_id:text≤64}`

### run_list

List completed and active LoRA training runs.

`{}`

### runtime_status

Check whether isolated ostris/ai-toolkit checkout and Python venv are installed, including live `install_status` (installs nothing).

`{}`

### runtime_install

Start 1-click isolated background installation of MIT-licensed `ostris/ai-toolkit` into `data/runtime/`. Requires `accept_license: true`; returns structured `license_required` error otherwise.

`{accept_license?:boolean, reuse_system_torch?:boolean}`

### runtime_install_status

Return live installation state (`not_installed|installing|ready|failed`), phase, progress percentage, PID liveness, recent log tail, and installed commit/path.

`{}`

### runtime_remove

Safely remove `data/runtime/` when idle (refuses with HTTP 409 `runtime.busy` if an installation or training run is currently active).

`{}`
