#!/bin/bash
# formal_v1 RL launcher (11-09). Two recipes selected by ALGO (user 11-09, a comparison of two recipes, not of one part):
#   ALGO=grpo  A: GRPO baseline, no KL - no dynamic sampling (256 raw question groups per step), clip .2/.2,
#              loss averaged inside each response then over responses (loss_avg_mode=seq)
#   ALGO=dapo  B: DAPO adapted as in Mini-o3 sec 4.1 - dynamic sampling (all-correct / all-wrong groups filtered and
#              refilled to 256), clip .2/.3, loss averaged over all valid tokens (loss_avg_mode=token)
# Common: same group-normalized advantage (adv_estimator grpo), n16, 256 q/step, mini 32, lr 1e-6 constant, warmup .05,
#   T .7, 32K (prompt 4096 + response 28672), per-turn 640 tokens, <= 8 crops, pixels [65,536, 2M]; truncation mask
#   (CAPTION_MASK_TRUNCATED=1: length / context_limit / no_answer trajectories get no policy update; invalid keeps its
#   gradient with reward 0); rule judge fv1_rule_v2 (code_grpo/reward_caption.py, no judge model); no extra length/crop
#   reward. STEPS = one pass over the pool. Full checkpoints every 2 completed steps by default (latest 2 verified recoverable saves), 8-question val only.
# usage: ALGO=grpo|dapo MODEL=dir STEPS=n [POOL=dir] bash grpo_fv1.sh TAG [extra overrides ...]
set -euo pipefail
TAG=$1; shift
P=@DATA_ROOT@/myproject; F=$P/formal_v1; C=$(cd "$(dirname "${BASH_SOURCE[0]}")/../formal_v1/code_grpo" && pwd); D=@DATA_ROOT@/datasets; POOL=${POOL:-$D/rl_pool_v2_c5_20261112}  # 11-12: pool v2 (ZwZ2 9,100 + MME 2,000 + VP 1,900, build_pool_v2.py); previous default $D/rl_pool_v51_13k_c5_20261112
case ${ALGO:-dapo} in
  grpo) ALG="algorithm.online_filtering=false worker.actor.clip_ratio_low=0.2 worker.actor.clip_ratio_high=0.2 worker.actor.loss_avg_mode=seq";;
  dapo) ALG="algorithm.online_filtering=true algorithm.filter_key=overall algorithm.filter_low=0.01 algorithm.filter_high=0.99 trainer.max_try_make_batch=100 worker.actor.clip_ratio_low=0.2 worker.actor.clip_ratio_high=0.3 worker.actor.loss_avg_mode=token";;
  *) echo "ALGO must be grpo or dapo"; exit 2;;
esac
E=$P/evidence/formal_v1_grpo; OUT=$P/outputs/grpo_fv1_$TAG; mkdir -p $OUT $E/$TAG
export CAPTION_ROLLING_CHECKPOINT=${CAPTION_ROLLING_CHECKPOINT:-1} CAPTION_CHECKPOINT_RECEIPT_DIR="$E/$TAG"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export HF_HOME=@DATA_ROOT@/cache/hf VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RAY_TMPDIR=${RAY_TMPDIR:-@DATA_ROOT@/r/$TAG}
export CAPTION_GRPO_CODE=$C CAPTION_LAZY_MM=1 CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3}
export CAPTION_ENGINE_KWARGS=${CAPTION_ENGINE_KWARGS:-enable_prefix_caching=true,disable_log_stats=false}  # optional benchmarked engine overrides; default unchanged
export CAPTION_MM_CACHE_GB=${MM_CACHE_GB:-8} CAPTION_MM_PREFETCH=16 CAPTION_MM_PREFETCH_WINDOW=${MM_WINDOW:-16}  # 11-09: 16/128 ran host memory to 436 of 440 GiB (anon 303) at 2M-pixel views
export CAPTION_LOGITS_RESPONSE_ONLY=1 CAPTION_LOGITS_CHECK=${CAPTION_LOGITS_CHECK:-2} CAPTION_MASK_TRUNCATED=${MASK_TRUNCATED:-1}
export CAPTION_ONE_PASS=${CAPTION_ONE_PASS:-0}
export CAPTION_MAX_CROPS=${MAX_CROPS:-5}  # 11-10 user: 5 (6 turns); the pool env_tail must state the same budget
export CAPTION_ROLLOUT_LOG=$OUT/rollouts.jsonl CAPTION_UPDATE_LOG=$OUT/updates.jsonl CAPTION_PILOT_ANSWER_LOG=$OUT/answers.jsonl
export PATH=@DATA_ROOT@/envs/easyr1/bin:$PATH
# 11-09 host-memory fix (no effect on values): glibc arenas capped (freed rollout buffers go back to the OS together
# with malloc_trim in easyr1_caption); Ray object store capped at 10% of memory (spills to RAY_TMPDIR on the data disk).
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2} RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION=${RAY_OBJ_FRAC:-0.1}
mkdir -p $RAY_TMPDIR
R=$E/$TAG
exec 9>"$R/.launcher.lock"
flock -n 9
for artifact in train.log exit_code dmon.txt mem.txt; do
  if [[ -e "$R/$artifact" ]]; then
    if [[ -z "${previous:-}" ]]; then
      previous=$(mktemp -d "$R/previous.XXXXXX")
    fi
    mv -- "$R/$artifact" "$previous/"
  fi
done
( nvidia-smi dmon -s um -d 5 > $R/dmon.txt 2>&1 ) & DMON=$!
( while true; do echo "$(date +%s) $(cat /sys/fs/cgroup/memory.current) $(awk '/^anon /{print $2}' /sys/fs/cgroup/memory.stat)" >> $R/mem.txt; sleep 30; done ) & MEMW=$!
cleanup_monitors() {
  kill "$DMON" "$MEMW" 2>/dev/null || true
}
trap cleanup_monitors EXIT

echo "$(date '+%F %T') start $TAG algo=${ALGO:-dapo} model=$MODEL steps=$STEPS pool=$POOL sha=$(sha256sum $POOL/train.parquet | cut -c1-16) code_sha=$(cat "$C"/*.py "$F"/{present,crop_geometry}.py "$F"/ref/*.py | sha256sum | cut -c1-16) mask_truncated=$CAPTION_MASK_TRUNCATED one_pass=$CAPTION_ONE_PASS n=${N:-16} max_crops=$CAPTION_MAX_CROPS chunk=${ROLL_CHUNK:-64} extra=$*" >> $E/launch.log
cd @EASYR1_ROOT@
RC=0
python $C/easyr1_caption.py config=examples/config.yaml \
  data.train_files=$POOL/train.parquet data.val_files=${VAL:-$POOL/val8.parquet} \
  data.prompt_key=prompt data.image_key=images data.answer_key=reward_model \
  data.max_prompt_length=4096 data.max_response_length=28672 data.max_pixels=2000000 data.min_pixels=65536 \
  data.rollout_batch_size=256 data.mini_rollout_batch_size=${ROLL_CHUNK:-64} data.val_batch_size=8 data.seed=42 data.filter_overlong_prompts=false \
  algorithm.adv_estimator=grpo algorithm.kl_coef=0.0 algorithm.disable_kl=true \
  worker.actor.global_batch_size=32 worker.actor.max_grad_norm=1.0 \
  worker.actor.model.model_path=$MODEL worker.actor.model.trust_remote_code=true \
  worker.actor.optim.lr=1.0e-6 worker.actor.optim.lr_warmup_ratio=0.05 worker.actor.optim.lr_scheduler_type=constant \
  worker.actor.on_policy_reuse_log_probs=false worker.actor.offload.offload_params=false worker.actor.offload.offload_optimizer=true \
  worker.rollout.n=${N:-16} worker.rollout.temperature=0.7 worker.rollout.top_p=1.0 worker.rollout.limit_images=10 \
  worker.rollout.gpu_memory_utilization=0.45 worker.rollout.tensor_parallel_size=1 worker.rollout.max_num_batched_tokens=32768 \
  worker.rollout.disable_tqdm=true worker.reward.reward_function=$C/reward_caption.py:compute_score \
  trainer.total_epochs=1 trainer.max_steps=$STEPS trainer.project_name=fv1grpo trainer.experiment_name=grpo_fv1_$TAG \
  trainer.logger='["console"]' trainer.n_gpus_per_node=4 trainer.nnodes=1 \
  trainer.val_freq=-1 trainer.val_before_train=false trainer.val_generations_to_log=0 \
  trainer.save_freq=${CAPTION_CHECKPOINT_FREQ:-2} trainer.save_limit=2 trainer.save_model_only=false trainer.save_checkpoint_path=$OUT/ckpt \
  $ALG ${MICRO:-worker.actor.micro_batch_size_per_device_for_update=2 worker.actor.micro_batch_size_per_device_for_experience=4} "$@" > "$R/train.log" 2>&1 || RC=$?
echo $RC > $R/exit_code
echo "$(date '+%F %T') $TAG exit=$RC" >> $E/launch.log
exit "$RC"
