"""Check archive consistency, not theoretical or experimental correctness."""
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT / "manifest.json").read_text())
errors = []
records = []
for job in manifest["jobs"]:
    jid = job["id"]
    raw_path = ROOT / "raw" / f"{jid}.md"
    html_path = ROOT / "evidence" / f"{jid}.response.html"
    ax_path = ROOT / "evidence" / f"{jid}.complete.ax.txt"
    if job["status"] != "complete":
        errors.append(f"{jid}: not complete")
        continue
    for p in (raw_path, html_path, ax_path, ROOT / job["prompt"]):
        if not p.is_file():
            errors.append(f"missing: {p.relative_to(ROOT)}")
    if not all(p.is_file() for p in (raw_path, html_path, ax_path)):
        continue
    raw, html, ax = (p.read_text() for p in (raw_path, html_path, ax_path))
    utf16_len = len(html.encode("utf-16-le")) // 2
    if utf16_len != job["html_utf16_length"]:
        errors.append(f"{jid}: DOM length mismatch")
    if "[Truncated]" in html or "[Truncated]" in raw:
        errors.append(f"{jid}: truncation marker")
    if "Response complete" not in ax or re.search(r"button Stop(?:\n|$)", ax):
        errors.append(f"{jid}: completion receipt mismatch")
    if len(raw) < 3000:
        errors.append(f"{jid}: unexpectedly short response")
    if not job.get("prompt_visible_match_ignoring_whitespace_and_collapse_controls"):
        errors.append(f"{jid}: sent prompt not verified")
    doc = BeautifulSoup(html, "html.parser")
    norm = lambda s: re.sub(r"\s+", "", s).replace(r"\|", "|")
    formulas = {n.get_text() for n in doc.find_all("annotation", encoding="application/x-tex")}
    # Formula-preservation check only: it cannot validate mathematics.
    missing = [s for s in formulas if norm(s) not in norm(raw)]
    if missing:
        errors.append(f"{jid}: {len(missing)} source formulas absent from Markdown")
    records.append({"id": jid, "raw_characters": len(raw), "html_utf16_length": utf16_len,
                    "source_tables": len(doc.find_all("table")), "unique_annotation_formulas": len(formulas),
                    "missing_formula_count": len(missing)})

local_links = 0
for path in ROOT.rglob("*.md"):
    content = path.read_text()
    # TeX and code may contain [x](y) without being Markdown links.
    content = re.sub(r"```[\s\S]*?```", "", content)
    content = re.sub(r"\\\[[\s\S]*?\\\]", "", content)
    content = re.sub(r"\\\([\s\S]*?\\\)", "", content)
    for target in re.findall(r"\]\(([^)]+)\)", content):
        target = target.strip().strip("<>")
        if re.match(r"[a-z][a-z0-9+.-]*:", target, re.I) or target.startswith("#"):
            continue
        target = unquote(target.split("#", 1)[0])
        local_links += 1
        if target and not (path.parent / target).exists():
            errors.append(f"{path.relative_to(ROOT)}: missing link {target}")

result = {"checked_at": datetime.now(timezone.utc).isoformat(),
          "scope": "Artifact consistency, completion receipts and formula preservation only; no experiment or theorem validation",
          "status": "passed" if not errors else "failed", "reports": records,
          "local_links_checked": local_links, "errors": errors}
(ROOT / "evidence" / "VALIDATION.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
          for p in sorted(ROOT.rglob("*")) if p.is_file() and p.name != "SHA256SUMS.json"}
(ROOT / "evidence" / "SHA256SUMS.json").write_text(json.dumps(hashes, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"status": result["status"], "reports": len(records),
                  "raw_characters": sum(r["raw_characters"] for r in records),
                  "files_hashed": len(hashes), "errors": errors}, ensure_ascii=False))
raise SystemExit(bool(errors))
