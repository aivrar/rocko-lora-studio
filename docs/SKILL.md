---
name: rocko-lora-studio
description: "Curate captioned image or video datasets, 1-click install isolated ostris/ai-toolkit runtime, preflight FLUX.2, Wan 2.2, Qwen-Image, LTX-Video, HunyuanVideo, Z-Image, Flux, Wan 2.1 and SDXL plans, and track isolated GPU LoRA training."
---

# Rocko LoRA Studio

## Decide whether the dataset and runtime are ready

Choose the base family and intended consumer before captioning. A Flux adapter needs a compatible Flux checkpoint at inference. Record the exact model identifier and permitted use. Check rights for training and redistribution separately, including consent for identifiable subjects. Keep a small held-out set outside the training folder so similar images cannot inflate the evaluation.

Call `runtime_status` or `runtime_install_status` to inspect the isolated Python environment and `ostris/ai-toolkit` checkout. The lightweight controller can answer even when CUDA dependencies are missing. If not installed:

1. Confirm with the user that they accept the MIT license of [`ostris/ai-toolkit`](https://github.com/ostris/ai-toolkit).
2. Call `runtime_install` with `{"accept_license": true, "reuse_system_torch": true}` (reusing system CUDA PyTorch via `--system-site-packages` avoids multi-GB re-downloads; all temp/cache directories stay inside `data/runtime/.tmp`, never on `C:`).
3. Poll `runtime_install_status` until `state` reaches `ready` (or `failed`, inspecting `log_tail` and `error_message`).
4. Use `runtime_remove` to cleanly remove `data/runtime/` when idle (refuses with 409 if an installation or training run is active).

Avoid changing the shared Python environment. A successful runtime check alone cannot promise available GPU memory.

## Build a caption set

1. Search `dataset_list` by name, then inspect candidates with `dataset_get`. Match folder, trigger and actual items. Reuse the ID only for an intended update. Similar names can belong to different shoots.
2. Inventory the approved folder. Pair each media filename with a unique caption stem. Watch for two extensions sharing the same stem or differences only in case. Resolve collisions before saving. Keep filenames relative to the selected folder and reject `C:` paths, symlinks, and `..` traversal. For video, check representative frames for scene cuts and avoid near-identical adjacent samples.
3. Pick a distinctive trigger such as `zqvessel`. Put it consistently in captions. Describe variable properties such as camera angle, light and surroundings so the model can separate them from the learned concept. If every view has the same background, diversify the source before increasing rank.
4. Send `dataset_save`. This example illustrates the structure for two already staged files. Use the actual approved folder and include the full intended item set.

```json
{"name":"Ceramic studies","trigger_word":"zqvessel","folder":"ceramics","items":[{"filename":"side.png","caption":"zqvessel vase, side view, diffuse window light"},{"filename":"top.png","caption":"zqvessel vase, overhead view on linen"}]}
```

For updates supply `dataset_id` and `expected_revision` from the current read. On conflict reload and compare captions by filename. Merge independent edits and resolve differing edits to the same caption before saving. Verify item count and trigger by reading back. If over 200 items, curate a smaller set or make separate named datasets. Repeated saves to one ID may replace previous items.

## Make and launch a plan

Read `plan_list` and compare existing plans by dataset ID, architecture and base model. For a new SDXL pilot call `plan_save` with the following values after substituting real identifiers.

```json
{"name":"Ceramic pilot","dataset_id":"<saved ID>","arch":"sdxl","base_model":"<approved SDXL checkpoint>","rank":16,"steps":300,"learning_rate":0.0001,"resolution":768}
```

These are trial settings. Use `flux2`, `wan22`, `qwen_image`, `ltx_video`, `hunyuan_video`, or `z_image` for modern 2025/2026 architectures, or `flux`, `wan21`, and `sdxl` for legacy checkpoints. Review resolution against source detail and memory. Moving from 512 to 1024 quadruples pixel count at constant aspect ratio. For a plan update include `plan_id` and its own latest revision. A dataset revision cannot stand in for it.

Run `preflight` on the saved `plan_id`. Resolve missing media in the dataset, mismatched stems in captions, invalid configuration in the plan and missing packages in the isolated runtime. Repeat after any change. Check `run_list` for existing work and confirm the user authorized GPU time. With a lease and clean checks call `train_lora` once. Capture the returned job identity and correlate with `run_list` after dispatch or a lost response. Avoid launching a duplicate when status is uncertain.

## Evaluate the adapter

If memory fails, reduce resolution one supported step or lower rank, save a distinct trial and preflight again. If results memorize backgrounds, inspect duplicates and captions and test fewer steps. Compare base and adapted outputs at matched seeds with and without the trigger, including a novel viewpoint. Change one variable per trial.

For a completed run verify the reported safetensors output and SHA-256 against the artifact before ComfyUI or VME use. Include the base family, trigger, plan ID, run ID and verification status in the handoff. If only progress is available, report that state and withhold claims about weight quality.

## Input reference

Send one closed JSON object per call. In the signatures below, a question mark marks an optional key. All other keys are required. Omit the question marks on the wire. Brackets denote arrays, ≤ limits item or character counts, two dots give inclusive bounds and vertical bars separate choices. Send enum labels as strings and numeric resolutions as integers. Empty braces mean no inputs.

### dataset_list

List saved LoRA training datasets.

`{}`

### dataset_get

Read a dataset and its image/caption items.

`{dataset_id:text≤64}`

### dataset_save

Create or update a LoRA dataset and captions with optimistic revision check.

`{dataset_id?:text≤64, name:text≤120, trigger_word:text≤64, folder:text≤240, items:[{filename:text≤160, caption:text≤1000}]≤200, expected_revision?:integer 0..∞}`

### plan_list

List saved LoRA training plans.

`{}`

### plan_save

Create or update a FLUX.2 / Wan 2.2 / Qwen-Image / LTX-Video / HunyuanVideo / Z-Image / Flux / Wan 2.1 / SDXL LoRA training plan.

`{plan_id?:text≤64, name:text≤120, dataset_id:text≤64, arch:flux2|flux|wan22|wan21|qwen_image|ltx_video|hunyuan_video|z_image|sdxl, base_model:text≤240, rank:integer 4..128, steps:integer 50..20000, learning_rate:number 1e-06..0.01, resolution:512|768|1024, expected_revision?:integer 0..∞}`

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
