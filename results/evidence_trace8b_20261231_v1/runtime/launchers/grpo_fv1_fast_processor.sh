#!/bin/bash
# Opt-in 4B processor-cache fast preset. Baseline GRPO launcher/recipe stays unchanged.
# Validated processor/cache configuration on full 256-group steps and isolated later-stage stress.
# The vLLM 0.11 request-local eviction fix avoids unsafe sender-cache eviction.
set -euo pipefail
D=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export CAPTION_MM_EVICTION_FIX=${CAPTION_MM_EVICTION_FIX:-1}
export CAPTION_ENGINE_KWARGS=${CAPTION_ENGINE_KWARGS:-enable_prefix_caching=true,disable_log_stats=false,max_num_batched_tokens=16384,disable_mm_preprocessor_cache=false,mm_processor_cache_gb=2}
exec bash "$D/grpo_fv1.sh" "$@" worker.rollout.gpu_memory_utilization=0.45
