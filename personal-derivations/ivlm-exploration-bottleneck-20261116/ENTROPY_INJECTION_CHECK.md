# Supplemental primary method reading

Read on 2026-11-16; supplements, never replaces, canonical Phase 0 admission and mandatory fulltext. Existing ADJACENT_PRIMARY_LEADS.md accurately records the earlier abstract-only read; the statements below have the additional section-level basis listed here.

## ARPO

Primary: https://arxiv.org/html/2507.19849v1 , §§2.2, 3.1–3.2.

Entropy is monitored after tool feedback and compared with initial generation; this governs partial branching within a total trajectory-slot budget. Missing branches are backfilled by full trajectories. Shared versus distinct prefix segments motivate advantage attribution; the paper defaults to its soft variant using the GRPO loss. The reward also includes correctness-conditioned multi-tool collaboration. Therefore this is not evidence that sampling alone explains its reported gain. The tools studied here are search/browser/code, so transfer to image cropping remains a hypothesis.

## AEPO

Primary: https://arxiv.org/html/2510.14545v1 , §§3.1–3.2.1 and opening of §3.2.2.

The paper allocates global versus branch slots from entropy monitoring and reduces consecutive branching on one chain. Separately, it changes the backward update through a stop-gradient clipping construction and introduces entropy-aware advantages. These are distinct injection points. Its claimed sampling and gradient limitations are evidence about its studied web-agent setting, not proof of the current iVLM bottleneck. No full proof, production implementation or compute-normalized transfer claim was validated in this check.

## Diagnosis consequence

Root inference: “increase exploration” does not uniquely specify a reward, sampler or update change. Token-distribution uncertainty, diversity of selected image regions, and useful evidence discovery are separate quantities. A diagnosis must identify which quantity is missing in current trajectories and where it ceases to influence learning. Neither paper supplies new project measurements.
