"""Render the local progress index from observed manifest states."""
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / "manifest.json").read_text())
rows = []
for item in manifest["items"]:
    if not item["id"].startswith(("R1-", "R2-")):
        continue
    review = f"[评审]({item['report']})" if item.get("report") else "尚未形成评审"
    rows.append(f"| {item['id']} | {item['topic']} | {item['status']} | {review} |")
now = datetime.now(ZoneInfo("America/New_York")).isoformat(timespec="seconds")
text = "# 当前进度\n\n更新时间：" + now + "。\n\n"
text += "| 题号 | 范围 | 实际状态 | 评审 |\n|---|---|---|---|\n" + "\n".join(rows)
text += "\n\n初轮 Q01/Q02 单独保留，不计为经典理论两轮完成。"
text += "没有训练、测评或算法有效性证据。具体完成状态以 manifest 与网页回执为准。\n\n"
text += "对话：private-conversation-not-published ，Chrome，UI 模式 Pro。\n"
if (root / "SUMMARY.zh.md").exists():
    text += "\n[跨题汇总](SUMMARY.zh.md)。\n"
else:
    text += "\n跨题汇总尚未完成。\n"
(root / "PROGRESS.zh.md").write_text(text)
