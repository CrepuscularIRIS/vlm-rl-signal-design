"""The proposal alone never authorizes starting the GPU arm."""

import json, shutil, sys
from pathlib import Path

if not __debug__:
    sys.exit("optimized Python disables required checks")
cfg = json.loads(Path("LEDGER.jsonl").read_text())
if cfg["authorized_steps"] != [51] or cfg["gpu"] != [0, 1, 2, 3]:
    sys.exit("No training authorization recorded for this arm")
if not cfg.get("approved_single_arm_exception", False):
    sys.exit(
        "This recipe requires explicit single-arm authorization including engineering-only milestones"
    )
if (
    not json.loads(Path("PREFLIGHT.json").read_text())["disk_ready"]
    or shutil.disk_usage(".").free <= 235 * 2**30
):
    sys.exit("Insufficient disk headroom for rolling 8B checkpoints")
