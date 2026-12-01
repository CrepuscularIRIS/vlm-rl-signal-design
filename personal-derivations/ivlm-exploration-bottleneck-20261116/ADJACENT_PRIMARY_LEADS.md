# Adjacent source reading (supplemental, not structured admission)

Root checked primary abstracts only on 2026-11-16. These are source leads for canonical Phase0 coverage, not new method proposals or current-project findings.

- ARPO: Agentic Reinforced Policy Optimization, https://arxiv.org/abs/2507.19849 . Abstract describes entropy increases after tool interaction, adaptive allocation between global and step-level rollout sampling, and advantage attribution. This differs from OPO's specifically bbox-token event uncertainty. Full estimator not read by root here.
- AEPO: Agentic Entropy-Balanced Policy Optimization, https://arxiv.org/abs/2510.14545 . Abstract separates entropy-balanced rollout allocation/over-branching control from changes to high-entropy token updates. It gives a literature lead for distinguishing where exploration data is collected from whether gradients preserve it; it does not establish either defect in the current VLM trainer. Root did not validate its algorithm or empirical claims.

OPO references both papers in its related work. Do not treat entropy-based sampling, entropy maximization and resulting crop diversity as interchangeable objects.
