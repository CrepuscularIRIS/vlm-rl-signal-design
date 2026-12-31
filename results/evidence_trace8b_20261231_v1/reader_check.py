"""Preflight only, check the reader against the locked 10 short-answer references."""

import sys, os, json
from pathlib import Path

sys.path.insert(0, "runtime/formal_v1/code_grpo")
from PIL import Image
from transformers import AutoProcessor
import torch, body_reader
from depth_body import suffix
from safetensors.torch import load_file

base = Path("parity_inputs")
p = json.loads((base / "histories.json").read_text())
os.environ["MODEL"] = p["model"]
proc = AutoProcessor.from_pretrained(p["model"], local_files_only=True)
index = json.loads((Path(p["model"]) / "model.safetensors.index.json").read_text())[
    "weight_map"
]
weights = {}
for shard in sorted(set(index.values())):
    part = load_file(str(Path(p["model"]) / shard), device="cpu")
    assert set(part) == {k for k, v in index.items() if v == shard}
    weights.update(
        {k: v.to(device="cuda", dtype=torch.bfloat16) for k, v in part.items()}
    )
assert len(weights) == 750 and set(weights) == set(index)
body_reader._MODEL = body_reader.build(weights)
from sg_image_cache import ImageCache

cache = ImageCache(proc.image_processor)
errors = []
for r, ref in zip(p["rows"], json.load(open("reference.json"))["rows"], strict=True):
    t = ref["target"]
    if t["group"] != "G4":
        continue
    pre, body, j = suffix(proc.tokenizer, r["depth"], t)
    images = [Image.open(base / name).convert("RGB") for name in r["images"]]
    orig = proc.image_processor(images=images, return_tensors="pt")
    prepared = cache(images)
    assert set(prepared) == set(orig) and all(
        torch.equal(orig[k], prepared[k]) for k in orig
    )
    v = body_reader.score(
        proc, images, r["grid"], r["ids"] + pre + body, body, cache=cache
    )
    errors.append(abs(ref["hf"] - v))
    checked_grid, checked_ids = r["grid"], r["ids"]
print("BG body calibration", len(errors), max(errors), flush=True)
assert len(errors) == 10 and max(errors) < 0.1

print("G4 cache exact", cache.hits, cache.misses, cache.peak)
assert cache.hits > 0
from collections import Counter
from trace_reader import probe_boundary
import math

stats = Counter()
real_errors = []
mask_errors = []
for r, ref in zip(p["rows"], json.load(open("reference.json"))["rows"], strict=True):
    assert (r["uid"], r["depth"]) == (ref["uid"], ref["depth"])
    images = [Image.open(base / name).convert("RGB") for name in r["images"]]
    s = probe_boundary(proc, images, r, ref["target"], cache, stats, validate=True)
    v = math.exp(s["real"]) if ref["target"]["group"] == "G2" else s["real"]
    real_errors.append(abs(v - ref["hf"]))
    if r["depth"]:
        mask_errors.append(abs(math.exp(s["mask"]) - math.exp(s["dense"])))
assert len(real_errors) == 29 and max(real_errors) < 0.1
# Archived BF16 cached vs dense 8B differences: mean .0071, max .0312.
print("dense errors in probability units", mask_errors, flush=True)
assert (
    mask_errors
    and max(mask_errors) < 0.05
    and sum(mask_errors) / len(mask_errors) < 0.015
), mask_errors
print(
    "Fast Mask reference passed", stats, max(real_errors), max(mask_errors), flush=True
)
