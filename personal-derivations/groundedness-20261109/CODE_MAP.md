# Result-blind code map

Only source/config definitions. Do not inspect obs/runs, results, experiments, old reviews, memories, or upstream Pro conversations.

- `[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py`: actual multi-turn generation, sampled token segments, receipts, metadata, wrapper installation.
- `[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py`: token/image alignment, loss masks, legal terminal task reward.
- `[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py`: full-resolution source image, coordinate transforms, executed crops, presentation and budget.
- `[project]/obs/src/_archive_probe_20261108/grpo_credit/reward_caption.py`: final-answer scoring definition.
- `[project]/obs/src/_archive_probe_20261108/grpo_credit/credit_patches.py`: optional final-segment tilt, installer; inspect enabled/default distinction.
- `[project]/obs/src/_archive_probe_20261108/grpo_credit/sapc_patches.py`: optional cross-score mixture; do not treat optional variants as stock GRPO.
- `[project]/obs/src/_archive_probe_20261108/grpo_credit_a/closure_credit.py`: declared source/citation graph, turn weights.
- `[project]/obs/src/_archive_probe_20261108/grpo_sgv4/l2fact_adv.py`: optional fact-state comparison and advantage formula, not stock behavior.
- `[project]/external/repos/EasyR1/verl/trainer/core_algos.py`: outcome GRPO, std/baseline, PPO/dual clip definitions.
- `[project]/external/repos/EasyR1/verl/trainer/ray_trainer.py`: batching/reordering/compute_advantage/update order.
- `[project]/external/repos/EasyR1/verl/workers/actor/dp_actor.py`: effective token reduction, optimizer, gradient clipping.

These are source snapshots, not proof of current remote runtime. You may read their imports when they remain source-only. Never run them or initialize a model.
