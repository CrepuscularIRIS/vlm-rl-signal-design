"""Caption 裁图环境（protocol v5.1），供 GRPO 多轮 rollout 使用。

呈现尺寸：formal_v1/present.py（11-08 起；下列旧规则已废弃）：
- obs0(原图)：面积 > 1400²=1.96M 时等比缩小，绝不放大；
- 裁图：短边补到 448（放大上限 4.0x），面积超 1.96M 同样缩小；
- 边长对齐 28 的倍数（Qwen 视觉 2x2 patch merge 对齐）。
文本渲染复用公开参考实现 caption_v51（SYSTEM/parse_step/first_user_text/receipt_text）。
"""
import functools
import re
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import present as FV1
from crop_geometry import executed_box

proto = FV1.proto

MAX_CROPS = int(__import__("os").environ.get("CAPTION_MAX_CROPS", FV1.MAX_CROPS))  # 11-10: RL uses 5 (6 turns, Mini-o3)
MIN_CROP_PX = FV1.MIN_CROP_PX


def present_size(w: int, h: int, is_original: bool = False) -> tuple[int, int]:
    return FV1.present_size(w, h)


def present(img: Image.Image, is_original: bool = False) -> tuple[Image.Image, tuple[int, int]]:
    out = FV1.present(img)
    return out, out.size


def resolve_source(source: str, n_boxes: int) -> int:
    if source == "original_image":
        return 0
    m = re.fullmatch(r"observation_(\d+)", source or "")
    if m and 1 <= int(m.group(1)) < n_boxes:
        return int(m.group(1))
    return -1


class CropEnv:
    """单条题目的裁图环境状态。full 为全分辨率原图，所有裁剪均从原图重切。"""

    def __init__(self, image_path: str):
        self.full = Image.open(image_path).convert("RGB")
        self.W, self.H = self.full.size
        self.boxes = [(0.0, 0.0, float(self.W), float(self.H))]
        img0, shown0 = present(self.full, is_original=True)
        self.images = [img0]           # 按序给模型的呈现图（PIL）
        self.available = ["original_image"]
        self.crops = 0

    def step(self, parsed: dict) -> dict | None:
        """parsed = proto.parse_step 的输出且 kind == 'grounding'。
        返回 {'head','tail','image'} 或 None（非法 source / 非法 bbox / 预算用完）。"""
        k = resolve_source(parsed.get("source", ""), len(self.boxes))
        if k < 0 or self.crops >= MAX_CROPS:
            return None
        try:
            ab = executed_box(parsed.get("bbox"), self.boxes[k], self.full.size, MIN_CROP_PX)
        except ValueError:
            return None
        crop = self.full.crop(ab)
        self.crops += 1
        obs_id = f"observation_{len(self.boxes)}"
        img, shown = present(crop, is_original=False)
        self.boxes.append(ab)
        self.images.append(img)
        self.available.append(obs_id)
        fov = [ab[0] / self.W, ab[1] / self.H, ab[2] / self.W, ab[3] / self.H]
        head, tail = proto.receipt_text(
            prev=parsed.get("step", 1), k=len(self.boxes) - 1, source=parsed.get("source", "original_image"),
            fov=fov, src_wh=crop.size, shown_wh=shown, available=list(self.available),
            crops_used=self.crops, budget=MAX_CROPS)
        return {"head": head, "tail": tail, "image": img, "obs_id": obs_id}

    @property
    def remaining(self) -> int:
        return MAX_CROPS - self.crops


def render_views(path: str, boxes, min_px: int, max_px: int) -> list:
    """Rebuild the exact processed views of one trajectory from its source path and executed crop boxes
    (CropEnv.boxes[1:], integer pixel boxes in original_image): original first, then crops in order. Same PIL ops as
    CropEnv + encode_initial / rollout receipts, so the processor grids must match the rollout ledger (checked)."""
    from verl.utils.dataset import process_image
    full = Image.open(path).convert("RGB")
    views = [present(full, is_original=True)[0]]
    views += [present(full.crop(tuple(int(v) for v in b)), is_original=False)[0] for b in boxes]
    return [process_image(v, min_px, max_px) for v in views]


@functools.lru_cache(maxsize=64)
def _decoded(path: str) -> Image.Image:
    """Decoded full-resolution RGB original, shared read-only by the views of one question (bounded: 64 images)."""
    return Image.open(path).convert("RGB")


def render_view(path: str, box, min_px: int, max_px: int):
    """One processed view: box None = original_image, else an executed crop box (same ops as render_views)."""
    from verl.utils.dataset import process_image
    full = _decoded(path)
    if box is not None and len(box)==5:
        assert box[-1]==-1
        from direct_r import blur
        overview=process_image(present(full, is_original=True)[0],min_px,max_px)
        rect=tuple(int(v) for v in box[:4])
        shown_size=present_size(rect[2]-rect[0],rect[3]-rect[1])
        return process_image(blur(overview,full.size,rect,shown_size),min_px,max_px)
    view = present(full, is_original=True)[0] if box is None else \
        present(full.crop(tuple(int(v) for v in box)), is_original=False)[0]
    return process_image(view, min_px, max_px)
