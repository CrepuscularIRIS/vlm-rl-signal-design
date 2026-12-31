"""formal_v1 view presentation (11-08): one function shared by SFT rendering, RL environment and evaluation.

Rules (caption v5.1 protocol text unchanged; only the presented size changes):
- every view comes from the full-resolution original; crops are cut from the original, never from a shown view;
- short side < 448 -> enlarge (<= 4x), as in the old environment (applies to the original too);
- area capped at 2,000,000 px (Mini-o3 max_pixels) and floored at 65,536 px (Qwen3-VL processor shortest_edge,
  so the processor never resizes again);
- both sides multiples of 32 (Qwen3-VL patch 16 x merge 2) after the cap/floor;
- the receipt / first-turn pixel note is written from the actual (source, shown) sizes.
Processor settings that keep the view untouched: min_pixels <= 65,536, max_pixels >= 2,000,000.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "ref"))
import caption_v51 as proto  # noqa: E402  (pixel_note, receipt_text, first_user_text, SYSTEM)

ALIGN = 32
AREA_MAX = 2_000_000
AREA_MIN = 65_536
MIN_SHOWN_SHORT = 448
MAX_UPSCALE = 4.0
MIN_CROP_PX = 56
MAX_CROPS = 8


def present_size(w: int, h: int) -> tuple[int, int]:
    fw, fh = float(w), float(h)
    if min(fw, fh) < MIN_SHOWN_SHORT:
        s = min(MIN_SHOWN_SHORT / min(fw, fh), MAX_UPSCALE)
        fw, fh = fw * s, fh * s
    area = fw * fh
    if area > AREA_MAX:
        s = math.sqrt(AREA_MAX / area)
        fw, fh = fw * s, fh * s
    elif area < AREA_MIN:
        s = math.sqrt(AREA_MIN / area)
        fw, fh = fw * s, fh * s
    tw, th = max(ALIGN, round(fw / ALIGN) * ALIGN), max(ALIGN, round(fh / ALIGN) * ALIGN)
    if tw * th > AREA_MAX:
        tw, th = max(ALIGN, math.floor(fw / ALIGN) * ALIGN), max(ALIGN, math.floor(fh / ALIGN) * ALIGN)
    elif tw * th < AREA_MIN:
        tw, th = math.ceil(fw / ALIGN) * ALIGN, math.ceil(fh / ALIGN) * ALIGN
    assert AREA_MIN <= tw * th <= AREA_MAX, (w, h, tw, th)
    return tw, th


def present(img: Image.Image) -> Image.Image:
    tw, th = present_size(img.width, img.height)
    return img if (tw, th) == img.size else img.resize((tw, th), Image.LANCZOS)


def qwen_smart_resize(h: int, w: int, factor: int = 32, min_pixels: int = AREA_MIN, max_pixels: int = AREA_MAX):
    """transformers Qwen2/3-VL smart_resize (copied logic) to assert the processor keeps our size."""
    hb, wb = round(h / factor) * factor, round(w / factor) * factor
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb, wb = max(factor, math.floor(h / beta / factor) * factor), max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = math.ceil(h * beta / factor) * factor, math.ceil(w * beta / factor) * factor
    return hb, wb


def crop_box(fov, W: int, H: int) -> tuple[int, int, int, int]:
    """Integer pixel box in the original from a normalized region (the receipt's fov)."""
    return round(fov[0] * W), round(fov[1] * H), round(fov[2] * W), round(fov[3] * H)


def pixel_note(src_wh, shown_wh) -> str:
    return proto.pixel_note(src_wh, shown_wh)
