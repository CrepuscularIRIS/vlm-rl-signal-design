# OPO primary-source check

Primary: https://arxiv.org/html/2611.04943v1 . Root read §§3.3–4.2, §5.3/Table 3, Appendices A.1–A.2/F/H on 2026-11-16. This supplemental reading does not replace canonical structured admission/fulltext.

- Default M=8 means B=2 base trajectories and P=6 branch/backfill slots. It is not a fixed six-tool/two-direct split. Bases may terminate without a tool event; ordinary rollouts fill missing slots (§4.1, H).
- Bbox-token entropy selects branch events; sibling crop IoU filters redundancy. The inspected objective does not add an entropy-maximization bonus (§4.1, A/H). Do not conflate token uncertainty, spatial diversity and reward.
- ELAA obtains three evidence-sufficiency labels from a frozen visual judge given question, gold answer and crop. Local sibling-normalized advantage replaces global advantage on image-index/region-label/bbox spans (§4.2/F).
- This local supervision is judge-generated, not a requirement for human ground-truth boxes on every example. Question-linked box supervision proposed for discussion by the user is a different supervision resource, with different semantics and acquisition cost.
- Appendix F already rewards tool use conditional on final correctness; it is a trajectory indicator, not a per-call bonus. Global weights are 0.8 accuracy, 1.2 tool-use, 0.2 format. These are paper settings, not proposed project settings.
- w/o ELAA retains branching and moves evidence feedback to trajectory level (§5.3). Therefore its comparison with the no-UOB/no-ELAA baseline does not cleanly isolate sampling from additional evidence supervision. This last attribution boundary is root inference.

Current project efficacy and actual deployed code were not tested. Paper facts above are not a selected mechanism or evidence that our binding bottleneck matches OPO.
