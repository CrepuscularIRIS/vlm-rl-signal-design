set -euo pipefail
for f in chain.sh prep.sh package/launch_arm.sh runtime/launchers/*.sh;do bash -n "$f";done
find runtime -type f \( -name '*.py' -o -name '*.sh' \) -print0 | sort -z | xargs -0 sha256sum >runtime.sha256
sha256sum PLAN.zh.md LEDGER.jsonl arm stages.json package/* *.py masks_8b.json runtime.sha256 sft.sha256 prep.sh chain.sh >runner.sha256
