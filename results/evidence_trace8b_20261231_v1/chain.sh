#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
@DATA_ROOT@/envs/easyr1/bin/python -B permission.py
exec 7>>sequence.lock
flock -n 7
echo $$ >chain.pid
[[ ! -e started && ! -e train51.exit && ! -e stop_dispatch && ! -e sequence.exit ]]
trap 'rc=$?; echo "$rc" >sequence.exit; if ((rc)); then date -Is >failure; cat state >>failure; fi' EXIT
status(){ echo "$(date -Is) $*" |tee -a timeline; echo "$*" >state; }
py=@DATA_ROOT@/envs/easyr1/bin/python
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false

status checking
sha256sum --quiet -c runner.sha256 runtime.sha256 parity8.sha256
[[ $(cat cpu.exit) == 0 && $(cat sha.exit) == 0 && $(cat tiny.exit) == 0 ]]
exec 8>>../../formal_v1/perf/ivl8b_speed_20261201/gpu.lock
while true; do
 [[ ! -e stop_dispatch ]]
 flock 8
 procs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
 mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
 if [[ -z "${procs//[[:space:]]/}" ]] && awk '($1+0)>256 {bad=1} END{exit(bad||NR!=4)}' <<<"$mem";then break;fi
 flock -u 8; sleep 10
done
[[ ! -e stop_dispatch ]]
nvidia-smi --query-gpu=index,name,memory.used --format=csv >free_cards.csv
status hf_reference
(
 export CUDA_VISIBLE_DEVICES=0 CAPTION_GRPO_CODE=$PWD/runtime/formal_v1/code_grpo
 export PYTHONPATH=$CAPTION_GRPO_CODE:$PWD/runtime/formal_v1:@EASYR1_ROOT@
 "$py" -Bu hf_reference.py >hf.log 2>&1
 status checking_reader
 "$py" -Bu reader_check.py >reader.log 2>&1
 grep -q 'BG body calibration 10 ' reader.log
 grep -q 'Fast Mask reference passed' reader.log
)
sha256sum reference.json reader.log hf.log PREFLIGHT.json >gpu_ref.sha256
sha256sum --quiet -c runner.sha256 runtime.sha256 parity8.sha256 gpu_ref.sha256
[[ ! -e stop_dispatch ]]
status train_to_51
date -Is >started
p=@DATA_ROOT@/myproject
e=$p/evidence/formal_v1_grpo/$(cat package/RUN_TAG)
echo train_to_51 >state
rc=0
bash package/launch_arm.sh 51 >launch_51.log 2>&1 || rc=$?
echo "$rc" >train51.exit
test "$rc" = 0
if [[ -s "$e/EARLY_STOP.json" ]]; then echo early_stop >state; exit 71; fi
"$py" -B verify_step.py 51 >check51.json
echo preserve_51 >state
"$py" -B preserve_checkpoint.py 51 >milestone51.path
(cd "$p/outputs/grpo_fv1_$(cat package/RUN_TAG)/ckpt/global_step_51" && find . -type f -print0 | sort -z | xargs -0 sha256sum) >checkpoint_51.sha256
echo complete_evidence_trace51 >state
"$py" -B - <<'PY'
import json
from pathlib import Path
stats=json.loads(Path('check51.json').read_text())
pinned=Path(Path('milestone51.path').read_text().strip())
assert stats['verified']==51 and stats['rows']==103936 and stats['tail_groups']==192
Path('COMPLETION_RECEIPT.json').write_text(json.dumps(dict(status='complete_51',train_exit=0,stats=stats,
    milestone51=str(pinned),final_checkpoint=str(pinned.parents[1]/'ckpt/global_step_51'))))
PY
