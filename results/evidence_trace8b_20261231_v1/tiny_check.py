"""Local CPU test in the server's exact Transformers and EasyR1 environment."""

import json
from collections import Counter
from pathlib import Path
from PIL import Image
import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration, AutoProcessor
from trace_reader import replay, queries, axes
from caption_contracts import positions_for_sequence
from sg_image_cache import ImageCache

assert not torch.cuda.is_available()
torch.manual_seed(420)
torch.set_num_threads(2)
path = json.loads(Path("LEDGER.jsonl").read_text())["initialization"]
proc = AutoProcessor.from_pretrained(path, local_files_only=True)
cfg = Qwen3VLConfig.from_pretrained(path, local_files_only=True)
t = cfg.text_config
t.hidden_size = 64
t.intermediate_size = 96
t.num_hidden_layers = 2
t.num_attention_heads = 2
t.num_key_value_heads = 1
t.head_dim = 32
t.rope_scaling["mrope_section"] = [6, 5, 5]
v = cfg.vision_config
v.hidden_size = 32
v.out_hidden_size = 64
v.intermediate_size = 64
v.num_heads = 2
v.depth = 2
v.deepstack_visual_indexes = [0]
model = (
    Qwen3VLForConditionalGeneration._from_config(
        cfg, dtype=torch.float32, attn_implementation="eager"
    )
    .float()
    .eval()
)
cache = ImageCache(proc.image_processor)
views = [Image.new("RGB", (256, 256), c) for c in ("red", "yellow", "green")]
grid = cache(views)["image_grid_thw"].tolist()
ids = []
cuts = []
stats = Counter()
for j, (nt, h, w) in enumerate(grid):
    ids.extend(
        [55 + j, cfg.vision_start_token_id]
        + [proc.image_token_id] * (nt * h * w // 4)
        + [cfg.vision_end_token_id, 21, 22]
    )
    cuts.append(len(ids))
err = {}
with torch.inference_mode():
    for target in (
        dict(
            group="G2", ground_truth="B", question="A. yes\nB. no\nC. maybe\nD. other"
        ),
        dict(group="G4", ground_truth="purple bicycle"),
    ):
        qs = queries(proc.tokenizer, target, cuts, 32768)
        result = replay(model, proc, ids, cuts, views, grid, qs, cache, stats)
        for j, n in enumerate(cuts):
            tail, body, label = qs[j]
            prefix = ids[:n] + tail
            f = cache(views[: j + 1])
            x = torch.tensor([prefix])
            pos = positions_for_sequence(proc, prefix, grid[: j + 1], 3).unsqueeze(1)
            for kind in ["real", "mask"] if j else ["real"]:
                a = torch.ones_like(x)
                if kind == "mask":
                    start = (
                        max(
                            i
                            for i, b in enumerate(prefix)
                            if b == cfg.vision_start_token_id
                        )
                        + 1
                    )
                    a[:, start : prefix.index(cfg.vision_end_token_id, start)] = 0
                logits = model(
                    input_ids=x,
                    attention_mask=a,
                    position_ids=axes(pos),
                    **f,
                    use_cache=False,
                ).logits[0]
                if label is not None:
                    ref = logits[-1, body].double().log_softmax(-1)[label]
                else:
                    ref = (
                        logits[-len(body) :]
                        .log_softmax(-1)
                        .gather(1, torch.tensor(body)[:, None])
                        .mean()
                    )
                err[f"{target['group']}.{kind}.{j}"] = abs(ref.item() - result[kind][j])
print(
    json.dumps(
        dict(
            cpu_tiny_random=True,
            stats=stats,
            abs_error=err,
            max_error=max(err.values()),
        )
    )
)
assert len(err) == 10 and max(err.values()) < 1e-5

assert stats["g4_full_real"] == 3 and stats["prefills"] == 4
again = Counter()
shared = replay(
    model, proc, ids, cuts, views, grid, qs, cache, again, initial=result["real"][0]
)
assert shared == result and again["g4_full_real"] == 2 and again["mask_reads"] == 2
print("G4 group reuse and multi-cut replay passed", again)
