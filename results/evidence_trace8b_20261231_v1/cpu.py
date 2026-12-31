from pathlib import Path
import os, json, hashlib, shutil, subprocess
from collections import Counter
from safetensors import safe_open
import sys

here = Path.cwd()
tag = here.name
root = here.parent.parent
old = here.parent / "relative_delay_51_20261225_v1"
prior = (
    here.parent
    / "Qwen3-VL-8B-step620-standard-GRPO-B5-20261123-train-keep-two/continuous_47_51_retry7_parking"
)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def check():
    assert __debug__ and not os.environ.get("CUDA_VISIBLE_DEVICES")
    assert (
        root == Path("@DATA_ROOT@/myproject")
        and tag
        == Path("package/RUN_TAG").read_text().strip()
        == "evidence_trace8b_20261231_v1"
    )
    cfg = read("LEDGER.jsonl")
    assert (
        cfg["planned_steps"] == [51]
        and cfg["planned_gpu"] == [0, 1, 2, 3]
        and cfg["tag"] == tag
        and cfg["overturn"]
        and not cfg["B0"]
        and cfg["alpha"] == 0
    )
    assert (
        read("sha.exit") == 0
        and sha("sft.sha256")
        == "231d348c60aa98fe31bc8c5bfc6a38c30554790c6304ab7cebc6d5e1e0f6d606"
    )
    assert (
        not (root / "outputs" / ("grpo_fv1_" + tag)).exists()
        and not (here.parent / "formal_v1_grpo" / tag).exists()
    )
    assert not (here / "stop_dispatch").exists()
    model = Path(cfg["initialization"])
    rc = read(model.parent / "sft_export_verified.json")
    assert (
        rc["global_step"] == 620
        and rc["epoch"] == 2
        and rc["export"] == str(model)
        and rc["vision_changed"] == []
    )
    ix = read(model / "model.safetensors.index.json")["weight_map"]
    assert len(ix) == 750 and len(set(ix.values())) == 8
    visual = [n for n in ix if ".visual." in n or n.startswith("visual.")]
    assert (
        len(visual) == 351
        and "len(names)==351 and all(not p.requires_grad and id(p) not in opt"
        in Path("runtime/formal_v1/code_grpo/frozen_vision_train.py").read_text()
    )
    for part in sorted(set(ix.values())):
        with safe_open(model / part, framework="pt", device="cpu") as f:
            assert set(f.keys()) == {k for k, v in ix.items() if v == part}
    hist = read(prior / "driver_effective_config.json")
    assert hist["worker"]["actor"]["model"]["model_path"] == str(model)
    assert (
        hist["worker"]["actor"]["model"]["freeze_vision_tower"]
        and hist["worker"]["rollout"]["seed"] == 1
        and hist["data"]["seed"] == 42
    )
    order = (
        root
        / "ideaspark_run/condition-continue-credit/preparation_20261130/pass1_uids.txt"
    )
    assert (
        sha(order) == "1c699d0b674c2126dc0c216fb3e3ccd0105f9c9ea2a355146eddfd23ad584e98"
    )
    ids = order.read_text().splitlines()
    assert len(ids) == len(set(ids)) == 12992
    batches = []
    for seg in read("masks_8b.json")["segments"]:
        folder = here.parent / seg["source"]
        assert sha(folder / "rollouts.jsonl") == seg["hash"]
        batches.extend(
            [
                json.loads(l)["qids"]
                for l in (folder / "updates.jsonl")
                .read_text()
                .splitlines()[: seg["steps"]]
            ]
        )
    assert len(batches) == 51
    assert all(
        set(batch) == set(ids[256 * i : 256 * (i + 1)])
        for i, batch in enumerate(batches)
    )
    assert read("headers.json")["headers"]["parsed"] > 3700
    launch = Path("package/launch_arm.sh").read_text()
    for s in (
        "CAPTION_SUCCESS_COST=0",
        "CAPTION_SUCCESS_COST_ALPHA=0",
        "CAPTION_MASK_OVERTURN=1",
        "CAPTION_EXCLUDE_GROUP_STATS=1",
        "CAPTION_MASK_TRUNCATED=1",
        "freeze_vision_tower=true",
        "worker.rollout.seed=1",
        "GPUS=0,1,2,3",
        "N=8",
        "MAX_CROPS=5",
        "FW_HORIZON=3 FW_DISCOUNT=0.8 FW_STRENGTH=0.10 FW_TAU_V=0.07 FW_PLACEMENT=joint",
        "MODEL=" + str(model),
        "STEPS=51",
    ):
        assert s in launch, s
    assert "trainer.load_checkpoint_path" not in launch
    assert "data.seed=42" in Path("runtime/launchers/grpo_fv1.sh").read_text()
    subprocess.run(["sha256sum", "--quiet", "-c", "parity.sha256"], cwd=old, check=True)
    inputs = read(old / "parity_inputs/histories.json")
    assert sha(Path(inputs["model"]) / "tokenizer.json") == sha(
        model / "tokenizer.json"
    )
    assert len(inputs["rows"]) == 29
    inputs["model"] = str(model)
    par = here / "parity_inputs"
    par.mkdir(exist_ok=True)
    for item in inputs["rows"]:
        item.pop("hf", None)
        for name in item["images"]:
            assert Path(name).name == name
            shutil.copyfile(old / "parity_inputs" / name, par / name)
    (par / "histories.json").write_text(json.dumps(inputs))
    sys.path.insert(0, "runtime/formal_v1/code_grpo")
    from path_credit import K, GAMMA, KAPPA, TAU_V

    assert (
        K == cfg["horizon"] == 3
        and GAMMA == cfg["discount"] == 0.8
        and KAPPA == cfg["kappa"] == 0.10
        and TAU_V == cfg["tau_v"] == 0.07
    )
    print(
        json.dumps(
            dict(
                status="cpu_checks_only",
                disk_ready=shutil.disk_usage(root).free > 235 * 2**30,
                batches=len(batches),
                qid_sha=sha(order),
                tag=tag,
                shards=8,
                tensors=len(ix),
                visual_tensors=len(visual),
                step=rc["global_step"],
                prior=hist["trainer"]["experiment_name"],
                gpu=cfg["planned_gpu"],
                B0=False,
                overturn=True,
                sft_manifest=sha("sft.sha256"),
                runtime=sha("runtime.sha256"),
                disk_gib=shutil.disk_usage(root).free / 2**30,
            )
        )
    )


if __name__ == "__main__":
    check()
