"""formal_v1 InternVL adapter (11-09, user): shares the original image, the raw crop (cut from the original at the
executed box, never resized) and the crop geometry with the Qwen branch, but NOT Qwen's presented image.
The view goes to the InternVL processor unresized (loader bounds wide open); official dynamic tiling: up to 12 main
448x448 tiles chosen by aspect ratio (GotOcr2 get_optimal_tiled_canvas) plus a 448x448 thumbnail when tiles > 1.
The pixel note states the actual canvas, tile count and thumbnail. Used by SFT rendering and E1 alike.
"""
from __future__ import annotations

TILE = 448
MIN_TILES, MAX_TILES = 1, 12
TOKENS_PER_TILE = 256
LOADER_MAX_PIXELS = 1_000_000_000  # LF image_max_pixels: never resize before the processor
LOADER_MIN_PIXELS = 1


def _ratios(lo: int, hi: int) -> list[tuple[int, int]]:
    """transformers got_ocr2 get_all_supported_aspect_ratios (same order)."""
    out = []
    for width in range(1, hi + 1):
        for height in range(1, hi + 1):
            if lo <= width * height <= hi:
                out.append((width, height))
    return out


def layout(w: int, h: int) -> tuple[int, int]:
    """(columns, rows): transformers got_ocr2 get_optimal_tiled_canvas logic, tile 448, 1..12 tiles."""
    aspect, area = w / h, w * h
    best_diff, best = float("inf"), (1, 1)
    for g in _ratios(MIN_TILES, MAX_TILES):
        diff = abs(aspect - g[0] / g[1])
        if diff < best_diff:
            best_diff, best = diff, g
        elif diff == best_diff and area > 0.5 * TILE * TILE * g[0] * g[1]:
            best = g
    return best


def describe(w: int, h: int) -> dict:
    c, r = layout(w, h)
    n = c * r
    return {"cols": c, "rows": r, "canvas_wh": [TILE * c, TILE * r], "tiles": n, "thumbnail": n > 1,
            "visual_tokens": TOKENS_PER_TILE * (n + (n > 1))}


def pixel_note(src_wh) -> str:
    d = describe(*src_wh)
    cw, ch = d["canvas_wh"]
    tail = f" plus a {TILE}x{TILE} thumbnail." if d["thumbnail"] else "."
    return f"Source pixels: {src_wh[0]}x{src_wh[1]}, shown as a {cw}x{ch} canvas in {d['tiles']} tile{'s' if d['tiles'] > 1 else ''} of {TILE}x{TILE}{tail}"


if __name__ == "__main__":
    import random
    try:
        from transformers.models.got_ocr2.image_processing_got_ocr2 import get_optimal_tiled_canvas as ref
    except ImportError:
        ref = None
    rnd = random.Random(0)
    sizes = [(56, 56), (1500, 1500), (4000, 56), (56, 4000), (1920, 1080), (448, 448), (300, 900)]
    sizes += [(rnd.randint(32, 12000), rnd.randint(32, 12000)) for _ in range(20000)]
    for w, h in sizes:
        if ref is not None:
            assert tuple(ref((h, w), (TILE, TILE), MIN_TILES, MAX_TILES)) == layout(w, h), (w, h)
        d = describe(w, h)
        assert 1 <= d["tiles"] <= 12
    assert pixel_note((1500, 1500)) == "Source pixels: 1500x1500, shown as a 1344x1344 canvas in 9 tiles of 448x448 plus a 448x448 thumbnail."
    assert pixel_note((448, 448)) == "Source pixels: 448x448, shown as a 448x448 canvas in 1 tile of 448x448."
    print("ivl_adapter OK", "(checked against transformers)" if ref else "(transformers not available)")
