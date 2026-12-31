"""One initial parity check on shared inputs. No test results enter calibration."""

from collections import Counter
import json, os, math
from pathlib import Path
from PIL import Image


def compare(engine, processor):
    import torch

    if torch.distributed.get_rank() != 0 or int(os.environ["SC_RESUMED_STEP"]) != 0:
        return
    work = Path(__file__).resolve().parents[3]
    out = work / "step1_parity.json"
    if out.exists():
        return
    base = work / "parity_inputs"
    panel = json.loads((base / "histories.json").read_text())
    refs = json.loads((work / "reference.json").read_text())["rows"]
    assert (
        panel["model"] == os.environ["MODEL"] and len(panel["rows"]) == len(refs) == 29
    )
    from trace_reader import probe_boundary
    from sg_image_cache import ImageCache

    cache = ImageCache(processor.image_processor)
    stats = Counter()
    result = []
    for r, ref in zip(panel["rows"], refs, strict=True):
        assert (r["uid"], r["depth"]) == (ref["uid"], ref["depth"])
        images = []
        for name in r["images"]:
            with Image.open(base / name) as im:
                images.append(im.convert("RGB"))
        logp = probe_boundary(processor, images, r, ref["target"], cache, stats)["real"]
        prob = math.exp(logp)
        v = prob if ref["target"]["group"] == "G2" else logp
        result.append(
            dict(
                uid=ref["uid"],
                depth=ref["depth"],
                kind=ref["target"]["group"],
                hf=ref["hf"],
                online=v,
                log_gold=logp,
                gold=prob,
            )
        )
    errors = {
        k: max(abs(r["hf"] - r["online"]) for r in result if r["kind"] == k)
        for k in ("G2", "G4")
    }
    bands = {k: max(0.01, 2 * e) for k, e in errors.items()}
    res = dict(
        model=panel["model"],
        families=len(set(r["uid"] for r in result)),
        histories=len(refs),
        max_abs_diff=max(errors.values()),
        errors=errors,
        bands=bands,
        stats=dict(stats),
        rows=result,
    )
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=2, allow_nan=False))
    assert res["max_abs_diff"] < 0.1, errors
    tmp.replace(out)
