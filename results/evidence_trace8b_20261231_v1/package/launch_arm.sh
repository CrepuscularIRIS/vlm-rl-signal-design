#!/usr/bin/env bash
set -euo pipefail
work=$(cd "$(dirname "$0")/.." && pwd)
project=@DATA_ROOT@/myproject
experiment=$(cat "$work/package/RUN_TAG")
[[ $# == 1 ]]
stop=$1
[[ "$stop" == 51 ]]
resumed=0
cd "$work"
@DATA_ROOT@/envs/easyr1/bin/python -B permission.py
@DATA_ROOT@/envs/easyr1/bin/python -B -c 'import json,sys; assert int(sys.argv[1]) in json.load(open("stages.json"))' "$stop"
arm=$(cat arm)
[[ "$experiment" == evidence_trace8b_20261231_v1 && "$work" == "$project/evidence/$experiment" ]]
case "$arm" in
 evidence_trace) export BG_BODY_READER=1 FW_HORIZON=3 FW_DISCOUNT=0.8 FW_STRENGTH=0.10 FW_TAU_V=0.07 FW_PLACEMENT=joint ;;
 *) exit 74 ;;
esac
tag=$experiment
export SHADOW_EVIDENCE=$project/evidence/formal_v1_grpo/$tag
out=$project/outputs/grpo_fv1_$tag
[[ ! -e "$out" ]]
mkdir "$SHADOW_EVIDENCE"
[[ -s "$work/gpu_ref.sha256" && -s "$work/PREFLIGHT.json" && -s "$work/reference.json" && ! -e stop_dispatch ]]
[[ $(readlink /proc/$$/fd/8) == "$project/formal_v1/perf/ivl8b_speed_20261201/gpu.lock" ]]
export MICRO="worker.actor.micro_batch_size_per_device_for_update=1 worker.actor.micro_batch_size_per_device_for_experience=2"
export CAPTION_ACTOR_FORWARD_PREFETCH=0 CAPTION_VISION_CACHE_GB=8 MM_CACHE_GB=2
while true; do
    [[ ! -e stop_dispatch ]]
    flock 8
    usage=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
    if [[ -z "${usage//[[:space:]]/}" ]]; then break; fi
    flock -u 8; sleep 15
done
export PATH=@DATA_ROOT@/envs/easyr1/bin:$PATH
export CAPTION_GRPO_CODE=$work/runtime/formal_v1/code_grpo
export PYTHONPATH=$CAPTION_GRPO_CODE:$work/runtime/formal_v1:${PYTHONPATH:-}
export SHADOW_PASS_ORDER=$project/ideaspark_run/condition-continue-credit/preparation_20261130
export GPUS=0,1,2,3 RAY_ADDRESS=local
export FW_VARIANT=$arm FW_G4_KV=0 FW_MATCH_L1=0
export RAY_TMPDIR=$(mktemp -d @DATA_ROOT@/r/sc.XXXXXX)
export MODEL=@DATA_ROOT@/myproject/evidence/Qwen3-VL-8B-SFT-GRPO-B5-20261123/sft_hf ALGO=grpo N=8 ROLL_CHUNK=64 STEPS=51
export MC_SFT_SHA=231d348c60aa98fe31bc8c5bfc6a38c30554790c6304ab7cebc6d5e1e0f6d606
export POOL=@DATA_ROOT@/datasets/rl_pool_v2_c5_20261112
export MAX_CROPS=5 CAPTION_MAX_CROPS=5 MASK_TRUNCATED=1 CAPTION_MASK_OVERTURN=1 CAPTION_MASK_TRUNCATED=1 CAPTION_ONE_PASS=1 CAPTION_TWO_PASS=0 CAPTION_NATIVE_TOOL=0 CAPTION_TREE_CREDIT=0
export CAPTION_PAIRED_CONTINUE=0 CAPTION_SHADOW_COMMIT=0 CAPTION_PBRS_QS=0 CAPTION_BBOX_CREDIT=0 CAPTION_GAMMA_PBRS=0 CAPTION_TCR_PBRS=0 CAPTION_SPIN_CREDIT=0
export CAPTION_EXPECT_TEMPERATURE=1.0 CAPTION_SKIP_ZERO_ADV=1 CAPTION_EXCLUDE_GROUP_STATS=1 CAPTION_FAIL_NONFINITE=1
export CAPTION_SUCCESS_COST=0
export CAPTION_SUCCESS_COST_ALPHA=0 CAPTION_SUCCESS_COST_GATE=raw_all_correct

export SC_RESUMED_STEP=$resumed SHADOW_GATE_STOP_STEP=$stop
export CAPTION_UPDATE_PROBE_DIR="$SHADOW_EVIDENCE/probe" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$CAPTION_UPDATE_PROBE_DIR"
export SHADOW_GATE_START_EPOCH=$(date +%s)
env | grep -E '^(FW_|BG_BODY_READER=|CAPTION_|MASK_TRUNCATED=|MAX_CROPS=|GPUS=|N=|ALGO=|STEPS=|MODEL=|POOL=|SC_RESUMED_STEP=|SHADOW_GATE_STOP_STEP=)' | sort > "$SHADOW_EVIDENCE/launch_${resumed}.env"
(cd "$work"
@DATA_ROOT@/envs/easyr1/bin/python -B permission.py && sha256sum -c runtime.sha256) >/dev/null
[[ ! -e stop_dispatch ]]
exec bash "$work/runtime/launchers/grpo_fv1_fast_combined.sh" "$tag" data.rollout_batch_size=256 trainer.n_gpus_per_node=4 trainer.total_epochs=1 worker.actor.optim.lr_warmup_steps=1 worker.rollout.temperature=1.0 worker.rollout.seed=1 worker.actor.clip_ratio_high=0.3 worker.actor.model.freeze_vision_tower=true worker.actor.fsdp.use_orig_params=true trainer.save_limit=1 trainer.save_freq=2
