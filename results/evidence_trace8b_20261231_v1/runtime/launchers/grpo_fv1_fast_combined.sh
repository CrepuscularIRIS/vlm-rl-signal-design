#!/bin/bash
# 8B transfer of 4B combined preset. Memory settings changed, not yet GPU validated.
set -euo pipefail
D=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
TAG=${1:?run tag required}
: "${MODEL:?8B model path required}"
@DATA_ROOT@/envs/easyr1/bin/python - "$MODEL" <<'PYCFG'
import json,sys
from pathlib import Path
cfg=json.loads((Path(sys.argv[1])/"config.json").read_text())
assert cfg.get("model_type")=="qwen3_vl" and cfg.get("text_config",{}).get("hidden_size")==4096,"this launch requires Qwen3-VL 8B"
PYCFG
# Validated exact old/actor predictor positions + actual dynamic microbatch-order prefetch.
export CAPTION_ORDERED_PREFETCH=${CAPTION_ORDERED_PREFETCH:-1} CAPTION_EXACT_OLD_MASK=${CAPTION_EXACT_OLD_MASK:-1} CAPTION_DIRECT_VISION_MISS=${CAPTION_DIRECT_VISION_MISS:-1}
export CAPTION_EXACT_ACTOR_MASK=${CAPTION_EXACT_ACTOR_MASK:-1} CAPTION_ACTOR_FORWARD_PREFETCH=${CAPTION_ACTOR_FORWARD_PREFETCH:-1}
export MICRO=${MICRO:-"worker.actor.micro_batch_size_per_device_for_update=2 worker.actor.micro_batch_size_per_device_for_experience=2"}
export CAPTION_LOGITS_CHECK=${CAPTION_LOGITS_CHECK:-0}
export CAPTION_FROZEN_VISION_CACHE=1 CAPTION_VISION_CACHE_GB=${CAPTION_VISION_CACHE_GB:-16}
R=@DATA_ROOT@/myproject/evidence/formal_v1_grpo/$TAG/vision_cache
mkdir -p "$R"
export CAPTION_VISION_CACHE_LOG_DIR=$(mktemp -d "$R/attempt.XXXXXX")
exec bash "$D/grpo_fv1_fast_processor.sh" "$@"
