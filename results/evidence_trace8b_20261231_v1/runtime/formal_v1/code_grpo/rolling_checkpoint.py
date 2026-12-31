"""Run-local transactional rolling retention. Never remove an older complete checkpoint before a new one is structurally validated."""

import json, os, re, shutil, time, zipfile
from pathlib import Path

MARK = "RECOVERABLE.json"
TRACKER = "checkpoint_tracker.json"


def atomic_bytes(p, content):
    p = Path(p)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(content)
    os.replace(tmp, p)


def atomic_json(p, x):
    atomic_bytes(p, (json.dumps(x, indent=2, ensure_ascii=False) + "\n").encode())


def validate(folder, world):
    """Check successful synchronized save artifacts and complete archive central directory, without expensive full-shard read."""
    folder = Path(folder)
    a = folder / "actor"
    files = [folder / "dataloader.pt"] + [
        a / f"{kind}_world_size_{world}_rank_{i}.pt"
        for i in range(world)
        for kind in ("model", "optim", "extra_state")
    ]
    sizes = {}
    for p in files:
        assert p.is_file() and p.stat().st_size > 0, ("missing/no data", str(p))
        with zipfile.ZipFile(p) as z:
            assert any(
                n.endswith("/data.pkl") or n == "data.pkl" for n in z.namelist()
            ), str(p)
        sizes[str(p.relative_to(folder))] = p.stat().st_size
    assert (a / "huggingface/config.json").is_file() and (
        a / "huggingface/tokenizer.json"
    ).is_file()
    return sizes


def complete(root, world):
    root = Path(root)
    out = []
    for p in root.glob("global_step_*"):
        m = re.fullmatch(r"global_step_(\d+)", p.name)
        if not m or not p.is_dir() or p.is_symlink() or not (p / MARK).is_file():
            continue
        rec = json.loads((p / MARK).read_text())
        assert (
            rec["step"] == int(m[1])
            and rec["world"] == world
            and validate(p, world) == rec["files"]
        ), str(p)
        out.append((int(m[1]), p))
    return sorted(out)


def rotate(root, world, keep=2):
    """Only this run's previously marked valid complete dirs; never delete partial checkpoint or historical run."""
    assert keep == 1
    root = Path(root).resolve()
    items = complete(root, world)
    removed = []
    for step, p in items[:-keep]:
        assert (
            p.parent.resolve() == root and not p.is_symlink() and (p / MARK).is_file()
        )
        shutil.rmtree(p)
        removed.append(step)
    return {"removed": removed, "retained": [s for s, _ in complete(root, world)]}


def audit_step(step, root):
    if step not in (8, 16, 51):
        return
    e = Path(os.environ["SHADOW_EVIDENCE"])

    def read(p):
        return (
            [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
            if p.exists()
            else []
        )

    costs = read(e / "cost_steps.jsonl")
    assert [r["step"] for r in costs] == list(range(1, step + 1))
    assert all(
        m["variant"] == "evidence_trace"
        and not m["B0"]
        and m["requested"] == m["real_requested"] + m["mask_requested"]
        for m in costs
    )
    # Avoid loading GBs of rollout text into host RAM at checkpoint time.
    r = dict(
        step=step,
        scope="CPU credit audit only",
        steps=costs,
        rows=8 * sum(m["groups"] for m in costs),
    )
    assert r["rows"] == min(step * 2048, 103936)
    dest = e / "milestone_reports"
    dest.mkdir(exist_ok=True)
    atomic_json(dest / f"step{step:02d}.json", r)


def install(Trainer):
    if getattr(Trainer._save_checkpoint, "_cc_rolling2", False):
        return
    old_save = Trainer._save_checkpoint
    old_load = Trainer._load_checkpoint

    def save(self):
        cfg = self.config.trainer
        root = Path(cfg.save_checkpoint_path).resolve()
        world = self.actor_rollout_ref_wg.world_size
        assert cfg.save_limit == 1 and not cfg.save_model_only and not self.use_critic
        step = int(self.global_step)
        folder = root / f"global_step_{step}"
        tracker = root / TRACKER
        previous = tracker.read_bytes() if tracker.exists() else None
        assert not folder.exists(), ("refusing to overwrite checkpoint", str(folder))
        assert shutil.disk_usage(root.parent).free > 115 * 1024**3, (
            "insufficient space for staged 8B save"
        )
        cfg.save_limit = -1
        try:
            old_save(self)
            rec = {
                "step": step,
                "world": world,
                "files": validate(folder, world),
                "verified_at": time.time(),
                "verification": "synchronized split model and optimizer save returned; ZIP central directory + required shards + dataloader + HF config/tokenizer",
            }
            tr = json.loads(tracker.read_text())
            assert (
                tr["last_global_step"] == step
                and Path(tr["last_actor_path"]).resolve()
                == (folder / "actor").resolve()
            )
            # Step reports are saved before older weights may rotate.
            audit_step(step, root)
            atomic_json(folder / MARK, rec)
        except BaseException:
            if previous is not None:
                atomic_bytes(tracker, previous)
            elif tracker.exists():
                tracker.unlink()
            raise
        finally:
            cfg.save_limit = 1
        result = rotate(root, world, 1)
        e = Path(os.environ["SHADOW_EVIDENCE"])
        with_log = e / "rolling_checkpoint.jsonl"
        with with_log.open("a") as f:
            f.write(
                json.dumps(
                    dict(
                        step=step,
                        save_freq=cfg.save_freq,
                        **result,
                        verified_files=rec["files"],
                    )
                )
                + "\n"
            )
        print(
            f"[cc-rolling] step={step} complete={result['retained']} removed={result['removed']}",
            flush=True,
        )

    def load(self):
        cfg = self.config.trainer
        root = Path(cfg.save_checkpoint_path).resolve()
        world = self.actor_rollout_ref_wg.world_size
        if cfg.load_checkpoint_path is not None:
            p = Path(cfg.load_checkpoint_path).resolve()
            assert p.parent == root and (p / MARK).exists()
            validate(p, world)
        elif cfg.find_last_checkpoint and root.exists():
            items = complete(root, world)
            if items:
                # Tracker may point to unfinished save after hard interruption; resume only latest marked full.
                step, p = items[-1]
                cfg.load_checkpoint_path = str(p)
            elif (root / TRACKER).exists():
                raise RuntimeError(
                    "tracker exists but no validated complete checkpoint"
                )
        old_load(self)
        from paired_live import apply_live

        apply_live._call = int(self.global_step)
        if os.getenv("CAPTION_TREE_CREDIT") == "1":
            from tree_credit import apply_live as tree_live

            tree_live._call = int(self.global_step)

    save._cc_rolling2 = True
    Trainer._save_checkpoint = save
    Trainer._load_checkpoint = load
