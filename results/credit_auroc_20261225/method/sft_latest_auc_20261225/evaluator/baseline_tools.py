"""Tool prompt and crop execution shared by the two baseline runners."""
import json
import os
import re

from crop_geometry import executed_box

ANSWER_FORMAT = "Give the final answer as one option letter inside <answer> and </answer>, for example <answer>B</answer>."
SUFFIX = {
    "direct": "\nThink step by step about the image. " + ANSWER_FORMAT,
    "answer": "\nAnswer directly. " + ANSWER_FORMAT,
}
NATIVE_SYSTEM = "Use tools to answer."
BBOX_SCALE = int(os.environ.get("FORMAL_V1_NATIVE_BBOX_SCALE", "1"))
if BBOX_SCALE not in (1, 1000):
    raise ValueError("FORMAL_V1_NATIVE_BBOX_SCALE must be 1 or 1000")
NATIVE_SUFFIX = "\nYou may zoom in on regions of the image with the tool when it helps. " + ANSWER_FORMAT
ZOOM_TOOL = {"type": "function", "function": {
    "name": "image_zoom_in_tool",
    "description": "Zoom in on a region of an image.",
    "parameters": {"type": "object", "properties": {
        "bbox_2d": {
            "type": "array", "items": {"type": "integer" if BBOX_SCALE == 1000 else "number",
                                       "minimum": 0, "maximum": BBOX_SCALE},
            "minItems": 4, "maxItems": 4,
            "description": f"Normalized [x1, y1, x2, y2] in [0,{BBOX_SCALE}], relative to the selected image. "
                           f"[0,0] is its top left and [{BBOX_SCALE},{BBOX_SCALE}] is its bottom right.",
        },
        "label": {"type": "string", "description": "Label for the region"},
        "img_idx": {"type": "integer", "minimum": 0, "description": "Zero-based index in the order images were shown, including previous crops."},
    }, "required": ["bbox_2d", "label", "img_idx"]},
}}
TOOL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
BUDGET_EXHAUSTED = "No crop calls remain. Give your final answer now."


def remaining_text(remaining):
    text = f"Remaining crop calls: {remaining}."
    if remaining == 0:
        text += " Give the final answer now."
    return text


def run_crop(raw, image, source_boxes, source_indices=None, *, min_px=32):
    call = json.loads(raw)
    if not isinstance(call, dict) or call.get("name") != ZOOM_TOOL["function"]["name"]:
        raise ValueError("Expected image_zoom_in_tool")
    args = call.get("arguments")
    if not isinstance(args, dict):
        raise ValueError("Expected a tool arguments object")
    idx = args.get("img_idx", 0)
    if type(idx) is not int or not 0 <= idx < len(source_boxes):
        raise ValueError("img_idx must refer to an available image")
    if source_indices is not None:
        image = image[source_indices[idx]]
    bbox = args.get("bbox_2d")
    if BBOX_SCALE == 1000:
        if not isinstance(bbox, list) or len(bbox) != 4 or any(
            type(v) not in (int, float) or not 0 <= v <= BBOX_SCALE or v != int(v) for v in bbox
        ):
            raise ValueError("bbox_2d must contain four integer coordinates in [0,1000]")
        normalized = [v / BBOX_SCALE for v in bbox]
    else:
        if isinstance(bbox, list) and any(type(v) in (int, float) and not 0 <= v <= 1 for v in bbox):
            raise ValueError("bbox_2d has coordinates outside [0,1]")
        normalized = bbox
    box = executed_box(normalized, source_boxes[idx], image.size, min_px=min_px)
    return idx, bbox, box, image.crop(box)
