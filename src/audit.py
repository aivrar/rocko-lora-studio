"""Pure-stdlib LoRA dataset auditor: binary image headers, captions, SHA-256 duplicates, and GPU budget matrix."""
from __future__ import annotations

import binascii
import json
import math
import os
from pathlib import Path
import re
import struct

import runner
import store
from store import Fail

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
MAX_SCAN_FILES = 500
MAX_REPORTED_FILES = 20
MAX_DUPLICATE_GROUPS = 20
DEFAULT_MIN_CAPTION_CHARS = 20
GPU_TIERS_GB = (8, 12, 24, 48)
DEFAULT_MATRIX_ARCHS = ("flux2", "wan22", "qwen_image", "sdxl")

ARCH_DISPLAY = {
    "flux2": "FLUX.2",
    "flux": "Flux",
    "wan22": "Wan 2.2",
    "wan21": "Wan 2.1",
    "qwen_image": "Qwen-Image",
    "ltx_video": "LTX-Video",
    "hunyuan_video": "HunyuanVideo",
    "z_image": "Z-Image",
    "sdxl": "SDXL",
}

# Deterministic baseline seconds/step at 1024px, rank 16, on a 24GB GPU.
_BASE_SEC_PER_STEP_24GB = {
    "flux2": 3.8,
    "flux": 3.4,
    "wan22": 6.5,
    "wan21": 6.0,
    "qwen_image": 3.6,
    "ltx_video": 4.2,
    "hunyuan_video": 5.8,
    "z_image": 2.4,
    "sdxl": 1.2,
}

# Recommended steps per training image for typical LoRA convergence.
_STEPS_PER_IMAGE = {
    "flux2": 75,
    "flux": 75,
    "wan22": 80,
    "wan21": 80,
    "qwen_image": 70,
    "ltx_video": 75,
    "hunyuan_video": 80,
    "z_image": 65,
    "sdxl": 60,
}

_GPU_SPEED_MULTIPLIER = {
    8: 2.1,
    12: 1.5,
    24: 1.0,
    48: 0.65,
}

_SOF_MARKERS = frozenset({
    0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
    0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
})


def inspect_image_header(path: Path) -> tuple[str, int, int] | None:
    """Parse PNG, JPEG, WebP, or BMP dimensions via stdlib binary header inspection.

    Returns (format_name, width, height) or None if unreadable/unsupported.
    """
    try:
        if path.is_symlink() or not path.is_file():
            return None
        with path.open("rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            head = fh.read(54)
            if len(head) < 10:
                return None

            # PNG: 8-byte signature + IHDR length(4) + 'IHDR'(4) + width(4) + height(4)
            if head[:8] == b"\x89PNG\r\n\x1a\n":
                if (len(head) >= 33 and head[8:16] == b"\0\0\0\rIHDR"
                        and binascii.crc32(head[12:29]) == struct.unpack_from(">I", head, 29)[0]):
                    w, h = struct.unpack_from(">II", head, 16)
                    depth, color, compression, filtering, interlace = head[24:29]
                    depths = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}
                    if (0 < w < 2**31 and 0 < h < 2**31 and depth in depths.get(color, ())
                            and compression == filtering == 0 and interlace <= 1):
                        return ("png", int(w), int(h))
                return None

            # BMP: 'BM' + 12-byte header + DIB header size (<I)
            if head[:2] == b"BM" and len(head) >= 22:
                dib_size = struct.unpack_from("<I", head, 14)[0]
                declared, offset = struct.unpack_from("<I4xI", head, 2)
                if not 14 + dib_size <= offset <= declared <= size:
                    return None
                if dib_size == 12:
                    w, h = struct.unpack_from("<HH", head, 18)
                    planes = struct.unpack_from("<H", head, 22)[0]
                elif dib_size >= 40 and len(head) >= 26:
                    w_raw, h_raw = struct.unpack_from("<ii", head, 18)
                    w, h = w_raw, abs(h_raw)
                    planes = struct.unpack_from("<H", head, 26)[0]
                else:
                    return None
                if planes == 1 and w > 0 and h > 0:
                    return ("bmp", int(w), int(h))
                return None

            # WebP: RIFF....WEBP + VP8X / VP8  / VP8L
            if head[:4] == b"RIFF" and head[8:12] == b"WEBP" and len(head) >= 25:
                chunk = head[12:16]
                riff_size, chunk_size = struct.unpack_from("<I8xI", head, 4)
                if not 20 + chunk_size + (chunk_size & 1) <= riff_size + 8 <= size:
                    return None
                if chunk == b"VP8X" and chunk_size == 10:
                    w = 1 + (head[24] | (head[25] << 8) | (head[26] << 16))
                    h = 1 + (head[27] | (head[28] << 8) | (head[29] << 16))
                    if w * h < 2**32:
                        return ("webp", int(w), int(h))
                elif chunk == b"VP8 " and chunk_size >= 10:
                    if not (head[20] & 1) and head[23:26] == b"\x9d\x01\x2a":
                        w_raw, h_raw = struct.unpack_from("<HH", head, 26)
                        w, h = w_raw & 0x3FFF, h_raw & 0x3FFF
                        if w > 0 and h > 0:
                            return ("webp", int(w), int(h))
                elif chunk == b"VP8L" and chunk_size >= 5 and head[20] == 0x2F:
                    bits = struct.unpack_from("<I", head, 21)[0]
                    w = (bits & 0x3FFF) + 1
                    h = ((bits >> 14) & 0x3FFF) + 1
                    if bits >> 29 == 0:
                        return ("webp", int(w), int(h))
                return None

            # JPEG: SOI 0xFFD8 followed by marker segments until SOF*
            if head[:2] == b"\xff\xd8":
                fh.seek(2)
                for _ in range(512):
                    b = fh.read(1)
                    if b != b"\xff":
                        return None
                    for _ in range(512):
                        b = fh.read(1)
                        if not b:
                            return None
                        if b != b"\xff":
                            break
                    else:
                        return None
                    marker = b[0]
                    if marker == 0 or 0xD0 <= marker <= 0xDA:
                        return None
                    if marker == 0x01:
                        continue
                    seg_len_bytes = fh.read(2)
                    if len(seg_len_bytes) < 2:
                        return None
                    seg_len = struct.unpack(">H", seg_len_bytes)[0]
                    if seg_len < 2 or fh.tell() + seg_len - 2 > size:
                        return None
                    if marker in _SOF_MARKERS:
                        sof = fh.read(6)
                        if len(sof) < 6 or not sof[5] or seg_len != 8 + 3 * sof[5]:
                            return None
                        if not 2 <= sof[0] <= 16 or (marker == 0xC0 and sof[0] != 8):
                            return None
                        h, w = struct.unpack_from(">HH", sof, 1)
                        if w > 0 and h > 0:
                            return ("jpeg", int(w), int(h))
                        return None
                    fh.seek(seg_len - 2, 1)
                return None
    except (OSError, IndexError, struct.error):
        return None
    return None


def classify_aspect_bucket(width: int, height: int) -> str:
    """Bucket image dimensions into standard LoRA training aspect-ratio bins."""
    if width <= 0 or height <= 0:
        return "unknown"
    ratio = width / float(height)
    if ratio > 2.05:
        return "21:9+"
    if ratio > 1.63:
        return "16:9"
    if ratio > 1.42:
        return "3:2"
    if ratio > 1.11:
        return "4:3"
    if ratio >= 0.90:
        return "1:1"
    if ratio >= 0.70:
        return "3:4"
    if ratio >= 0.61:
        return "2:3"
    if ratio >= 0.48:
        return "9:16"
    return "tall"


def _has_trigger(caption: str, trigger: str) -> bool:
    trig = trigger.strip()
    if not trig or not caption:
        return False
    if re.fullmatch(r"[A-Za-z0-9_]+", trig):
        return bool(re.search(rf"(?i)(?<![A-Za-z0-9_]){re.escape(trig)}(?![A-Za-z0-9_])", caption))
    return trig.lower() in caption.lower()


def _recommended_steps(arch: str, image_count: int) -> int:
    n = max(1, int(image_count))
    per_img = _STEPS_PER_IMAGE.get(arch, 70)
    raw = n * per_img
    rounded = int(round(raw / 50.0) * 50)
    floor = 400 if arch == "sdxl" else 500
    ceil = 4000 if arch in ("wan22", "wan21", "hunyuan_video") else 3500
    return max(floor, min(ceil, rounded))


def build_gpu_budget_matrix(
    *,
    image_count: int,
    resolution: int = 1024,
    rank: int = 16,
    focus_arch: str | None = None,
) -> list[dict]:
    """Deterministic VRAM + step/ETA budget matrix across 8/12/24/48GB GPUs."""
    archs = list(DEFAULT_MATRIX_ARCHS)
    if focus_arch and focus_arch in runner.SUPPORTED_ARCHS and focus_arch not in archs:
        archs.insert(0, focus_arch)

    matrix: list[dict] = []
    for arch in archs:
        target_vram = runner.estimate_vram_mb(arch, resolution, rank) or 0
        steps = _recommended_steps(arch, image_count)
        base_sps = _BASE_SEC_PER_STEP_24GB.get(arch, 3.5)

        for gpu_gb in GPU_TIERS_GB:
            gpu_mb = gpu_gb * 1024
            fits_target = target_vram <= gpu_mb
            headroom_mb = gpu_mb - target_vram
            rec_res = resolution
            rec_rank = rank
            if fits_target:
                status = "tight" if headroom_mb < max(1024, int(gpu_mb * 0.1)) else "fit"
                eff_vram = target_vram
                note = (
                    f"Fits {gpu_gb}GB @ {resolution}px (~{target_vram / 1024:.1f}GB, "
                    f"{headroom_mb / 1024:.1f}GB headroom)."
                    if status == "fit"
                    else f"Tight on {gpu_gb}GB @ {resolution}px (~{target_vram / 1024:.1f}GB); close other GPU tasks."
                )
            else:
                fallback_found = None
                for cand_res in (1024, 768, 512):
                    if cand_res > resolution:
                        continue
                    for cand_rank in dict.fromkeys((rank, min(rank, 8), 4)):
                        cand_vram = runner.estimate_vram_mb(arch, cand_res, cand_rank) or 0
                        if cand_vram <= gpu_mb:
                            fallback_found = (cand_res, cand_rank, cand_vram)
                            break
                    if fallback_found:
                        break
                if fallback_found is not None:
                    rec_res, rec_rank, eff_vram = fallback_found
                    status = "rank_only" if rec_res == resolution else "low_res_only"
                    note = (
                        f"Exceeds {gpu_gb}GB @ {resolution}px; try {rec_res}px "
                        f"(r={rec_rank}, ~{eff_vram / 1024:.1f}GB)."
                    )
                else:
                    rec_res = 512
                    rec_rank = 4
                    eff_vram = runner.estimate_vram_mb(arch, rec_res, rec_rank)
                    status = "oom"
                    min_gb = math.ceil(eff_vram / 1024)
                    note = f"OOM on {gpu_gb}GB (needs ~{target_vram / 1024:.1f}GB @ {resolution}px; min ~{min_gb}GB)."

            res_scale = (rec_res / 1024.0) ** 1.6
            rank_mult = 1.0 + max(0, rec_rank - 16) * 0.004
            sec_per_step = round(base_sps * res_scale * rank_mult * _GPU_SPEED_MULTIPLIER[gpu_gb], 2)
            if status == "oom":
                sec_per_step = 0.0
            eta_min = round((steps * sec_per_step) / 60.0, 1)
            matrix.append({
                "arch": arch,
                "label": ARCH_DISPLAY.get(arch, arch),
                "gpu_vram_gb": gpu_gb,
                "fits": fits_target,
                "status": status,
                "target_resolution": int(resolution),
                "target_rank": int(rank),
                "estimated_vram_mb": int(eff_vram),
                "recommended_resolution": int(rec_res),
                "recommended_rank": int(rec_rank),
                "recommended_steps": int(steps),
                "est_sec_per_step": float(sec_per_step),
                "eta_minutes": float(eta_min),
                "note": note,
            })
    return matrix


def _discover_folder_images(ds_dir: Path) -> list[str]:
    """Bounded, symlink-safe relative discovery of image files inside ds_dir."""
    base = ds_dir.resolve()
    found: list[str] = []
    if not base.is_dir():
        return found

    def _walk(cur: Path, depth: int) -> None:
        if depth > 4 or len(found) >= MAX_SCAN_FILES:
            return
        try:
            entries = sorted(cur.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return
        for entry in entries:
            if len(found) >= MAX_SCAN_FILES:
                return
            try:
                if entry.is_symlink() or (hasattr(entry, "is_junction") and entry.is_junction()):
                    raise runner.RuntimeSecurityError(f"Symlink rejected inside dataset folder: {entry.name}")
                resolved = entry.resolve()
                if runner.is_c_drive_path(resolved) or not resolved.is_relative_to(base):
                    raise runner.RuntimeSecurityError(f"Dataset entry escapes dataset folder: {entry.name}")
                if entry.is_dir():
                    _walk(entry, depth + 1)
                elif entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS:
                    found.append(resolved.relative_to(base).as_posix())
            except runner.RuntimeSecurityError:
                raise
            except OSError:
                continue

    _walk(base, 0)
    return found


def _read_sidecar_caption(img_path: Path, ds_base: Path) -> tuple[bool, str]:
    """Read <stem>.txt next to image safely without following symlinks."""
    txt_path = img_path.with_suffix(".txt")
    if txt_path.is_symlink():
        raise runner.RuntimeSecurityError(f"Caption sidecar must not be a symlink: {txt_path.name}")
    if not txt_path.is_file():
        return False, ""
    resolved = txt_path.resolve()
    if runner.is_c_drive_path(resolved) or not resolved.is_relative_to(ds_base):
        raise runner.RuntimeSecurityError(f"Caption sidecar escapes dataset folder: {txt_path.name}")
    try:
        return True, txt_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False, ""


def audit_dataset(
    app_dir: Path,
    dataset: dict,
    *,
    arch: str | None = None,
    rank: int = 16,
    resolution: int = 1024,
    min_caption_chars: int = DEFAULT_MIN_CAPTION_CHARS,
) -> dict:
    """Audit a registered LoRA dataset: image headers, aspect buckets, captions, SHA-256 duplicates, and GPU budgets."""
    folder = runner.dataset_relative(str(dataset.get("folder") or ""), folder=True)
    root = runner.dataset_child(app_dir, "data/datasets")
    ds_dir = runner.dataset_child(root, folder)
    if runner.is_c_drive_path(ds_dir) or ds_dir.resolve() == root.resolve():
        raise Fail("runtime.unsafe_path", "Unsafe dataset folder")

    # Map registered items safely
    registered: dict[str, str] = {}
    ordered_files: list[str] = []
    seen_lower: set[str] = set()
    for item in dataset.get("items") or []:
        rel = runner.dataset_relative(str(item.get("filename") or ""))
        runner.dataset_child(ds_dir, rel)
        key = rel.lower()
        registered[key] = str(item.get("caption") or "")
        if key not in seen_lower:
            seen_lower.add(key)
            ordered_files.append(rel)

    folder_exists = ds_dir.is_dir()
    ds_base = ds_dir.resolve() if folder_exists else ds_dir
    unregistered_count = 0
    if folder_exists:
        for disk_rel in _discover_folder_images(ds_dir):
            key = disk_rel.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                ordered_files.append(disk_rel)
                unregistered_count += 1

    trigger_word = str(dataset.get("trigger_word") or "").strip()
    missing_images: list[str] = []
    unreadable_images: list[str] = []
    format_counter: dict[str, int] = {}
    bucket_counter: dict[str, int] = {}
    widths: list[int] = []
    heights: list[int] = []
    low_res_count = 0
    hashes: dict[str, list[str]] = {}

    missing_caption_files: list[str] = []
    empty_caption_files: list[str] = []
    short_caption_files: list[str] = []
    missing_trigger_files: list[str] = []
    valid_captions = 0
    caption_lengths: list[int] = []
    trigger_hits = 0
    valid_images = 0

    for rel in ordered_files:
        img_path = runner.dataset_child(ds_dir, rel)
        key = rel.lower()
        in_db = key in registered
        db_cap = registered.get(key, "") if in_db else ""

        exists = folder_exists and img_path.is_file()
        has_sidecar = False
        sidecar_text = ""
        if folder_exists:
            has_sidecar, sidecar_text = _read_sidecar_caption(img_path, ds_base)

        # Effective caption check
        db_stripped = db_cap.strip()
        sidecar_stripped = sidecar_text.strip()
        if db_stripped:
            eff_caption = db_stripped
        elif has_sidecar:
            eff_caption = sidecar_stripped
        else:
            eff_caption = ""

        if not eff_caption:
            if (in_db and not has_sidecar and db_cap == "") or (not in_db and not has_sidecar):
                missing_caption_files.append(rel)
            else:
                empty_caption_files.append(rel)
            if trigger_word:
                missing_trigger_files.append(rel)
        else:
            caption_lengths.append(len(eff_caption))
            if len(eff_caption) < min_caption_chars:
                short_caption_files.append(rel)
            else:
                valid_captions += 1
            if trigger_word:
                if _has_trigger(eff_caption, trigger_word):
                    trigger_hits += 1
                else:
                    missing_trigger_files.append(rel)

        if not exists:
            missing_images.append(rel)
            continue

        header = inspect_image_header(img_path)
        try:
            digest = store.sha256_file(img_path)
        except OSError:
            unreadable_images.append(rel)
            continue
        hashes.setdefault(digest, []).append(rel)
        if header is None:
            unreadable_images.append(rel)
        else:
            fmt, w, h = header
            valid_images += 1
            format_counter[fmt] = format_counter.get(fmt, 0) + 1
            widths.append(w)
            heights.append(h)
            if min(w, h) < resolution:
                low_res_count += 1
            bucket = classify_aspect_bucket(w, h)
            bucket_counter[bucket] = bucket_counter.get(bucket, 0) + 1

    total_images = len(ordered_files)
    aspect_buckets = [
        {
            "bucket": b,
            "count": c,
            "pct": round(100.0 * c / valid_images, 1) if valid_images else 0.0,
        }
        for b, c in sorted(bucket_counter.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    format_counts = [
        {"format": f, "count": c}
        for f, c in sorted(format_counter.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    dup_groups_all = [
        {"sha256": h[:16], "count": len(files), "files": files[:10]}
        for h, files in sorted(hashes.items(), key=lambda kv: (-len(kv[1]), kv[1][0]))
        if len(files) > 1
    ]
    dup_file_count = sum(g["count"] - 1 for g in dup_groups_all)

    trigger_coverage_pct = (
        round(100.0 * trigger_hits / total_images, 1) if (total_images and trigger_word) else 0.0
    )
    avg_caption_chars = round(sum(caption_lengths) / len(caption_lengths), 1) if caption_lengths else 0.0

    budget_matrix = build_gpu_budget_matrix(
        image_count=valid_images,
        resolution=resolution,
        rank=rank,
        focus_arch=arch,
    )

    recommendations: list[str] = []
    if not folder_exists:
        recommendations.append(f"Create dataset folder data/datasets/{folder} and stage training images.")
    if total_images == 0:
        recommendations.append("Add at least 10-20 diverse captioned images before training a LoRA.")
    elif valid_images < 10:
        recommendations.append(f"Only {valid_images} valid image(s) detected; 12-30 varied shots reduce overfitting.")
    if missing_images:
        recommendations.append(f"{len(missing_images)} registered image file(s) are missing from data/datasets/{folder}.")
    if unreadable_images:
        recommendations.append(f"{len(unreadable_images)} file(s) failed PNG/JPEG/WebP/BMP header parsing; verify or re-export.")
    if missing_caption_files or empty_caption_files:
        recommendations.append(
            f"Fill {len(missing_caption_files)} missing and {len(empty_caption_files)} empty caption(s) before training."
        )
    if short_caption_files:
        recommendations.append(
            f"Expand {len(short_caption_files)} short caption(s) (<{min_caption_chars} chars) with lighting/angle/background details."
        )
    if trigger_word and total_images > 0 and trigger_coverage_pct < 90.0:
        recommendations.append(
            f"Trigger '{trigger_word}' appears in {trigger_coverage_pct}% of captions; include it consistently (90-100%)."
        )
    if dup_file_count > 0:
        recommendations.append(
            f"Remove {dup_file_count} exact SHA-256 duplicate image(s) across {len(dup_groups_all)} group(s) to prevent memorization."
        )
    if low_res_count > 0:
        recommendations.append(
            f"{low_res_count} image(s) have shortest side < {resolution}px; upscale or train at a lower resolution."
        )
    if unregistered_count > 0:
        recommendations.append(
            f"{unregistered_count} image(s) found on disk are not listed in saved dataset items; sync via dataset_save if intended."
        )
    if not recommendations:
        recommendations.append("Dataset images, captions, trigger coverage, and uniqueness checks are clean.")

    has_issues = (
        (not folder_exists)
        or total_images == 0
        or len(missing_images) > 0
        or len(unreadable_images) > 0
        or len(missing_caption_files) > 0
        or len(empty_caption_files) > 0
    )
    has_warnings = (
        len(short_caption_files) > 0
        or dup_file_count > 0
        or low_res_count > 0
        or (bool(trigger_word) and trigger_coverage_pct < 90.0)
        or valid_images < 10
    )
    status = "issues" if has_issues else ("warnings" if has_warnings else "ready")

    report = {
        "dataset_id": str(dataset["id"]),
        "dataset_name": str(dataset["name"]),
        "folder": folder,
        "folder_exists": folder_exists,
        "trigger_word": trigger_word,
        "status": status,
        "total_images": total_images,
        "valid_images": valid_images,
        "unregistered_images_count": unregistered_count,
        "missing_images": missing_images[:MAX_REPORTED_FILES],
        "unreadable_images": unreadable_images[:MAX_REPORTED_FILES],
        "format_counts": format_counts[:10],
        "resolution_summary": {
            "min_width": min(widths) if widths else 0,
            "max_width": max(widths) if widths else 0,
            "min_height": min(heights) if heights else 0,
            "max_height": max(heights) if heights else 0,
            "low_res_count": low_res_count,
            "target_resolution": int(resolution),
        },
        "aspect_buckets": aspect_buckets[:12],
        "caption_audit": {
            "total_checked": total_images,
            "valid_captions": valid_captions,
            "missing_captions": len(missing_caption_files),
            "empty_captions": len(empty_caption_files),
            "short_captions": len(short_caption_files),
            "min_caption_chars": int(min_caption_chars),
            "avg_caption_chars": float(avg_caption_chars),
            "trigger_hits": trigger_hits,
            "trigger_coverage_pct": float(trigger_coverage_pct),
            "missing_caption_files": missing_caption_files[:MAX_REPORTED_FILES],
            "empty_caption_files": empty_caption_files[:MAX_REPORTED_FILES],
            "short_caption_files": short_caption_files[:MAX_REPORTED_FILES],
            "missing_trigger_files": missing_trigger_files[:MAX_REPORTED_FILES],
        },
        "duplicate_summary": {
            "unique_hashes": len(hashes),
            "duplicate_groups_count": len(dup_groups_all),
            "duplicate_file_count": dup_file_count,
        },
        "duplicate_groups": dup_groups_all[:MAX_DUPLICATE_GROUPS],
        "gpu_budget_matrix": budget_matrix,
        "recommendations": recommendations[:12],
    }
    # Preserve aggregate counts when long filenames exceed the sync response budget.
    samples = [report["missing_images"], report["unreadable_images"]]
    samples.extend(v for k, v in report["caption_audit"].items() if k.endswith("_files"))
    samples.extend(group["files"] for group in report["duplicate_groups"])
    while len(json.dumps(report)) > 35_900 and any(samples):
        for names in samples:
            del names[len(names) // 2:]
    return report
