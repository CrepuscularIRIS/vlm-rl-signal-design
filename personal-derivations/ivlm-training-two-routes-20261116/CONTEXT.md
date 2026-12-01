# Shared context and provenance

This directory holds task coordination and the eventual comparison, NOT an Idea Spark run. Each route has a fresh run directory and its own run_contract, phase0, prepared requests, independent model calls and receipts. The prior failed run is retained unchanged, not resumed or copied as a new phase0.

Latest project context:
- [project]/.claude/skills/mainline-current/SKILL.md
- [project]/obs/notes/mainline/NOW.zh.md
- [project]/lark/Conversation.md (mentor original; contains some NUL bytes)
- [project]/obs/notes/mainline/20_导师会议_20261107_阶段结论.zh.md (meeting summary, NOT verbatim transcript; historical deployment rows are not current state)

Read the source_context copies and their manifest for a stable intake snapshot. Do not maintain a second authoritative current-status page. Tested SFT is fv2prim; 42/811 belongs to old fv1. Primary evaluation is RL-focus 270. G3/G4 rankings differ between RL-focus and old B11; G0@51 vs G3/G4@8 is not equal training-cost evidence. T2b and T2c differ; conditional valid-crop rates need their denominators. New SFT implies a matched new baseline. No live server state is established by these local notes.

User priorities and evidence cautions:
- Outcome labels alone do not distinguish a useful visual action from lucky answering or redundant actions, but this does not prove the cause of every failure. A signal must obtain its information from a specified source.
- Q_S is forced-STOP success, not Q_LOOK or on-policy continuation value. Full-return PBRS R-Q_S includes downstream success; a flat/negative immediate potential increment alone does not prove PBRS suppresses necessary recovery.
- Same optimal-policy set, same trajectory return and same expected policy gradient are distinct. Group std, clipping, length normalization and censoring require claim-specific handling, not a mandate to solve all theoretical issues before a useful proposal.
- Existing local TCR/EAT/SSG and Q_S work: personal-derivations/game-potential-credit-20261114/FABLE_DESIGN_fable-5-2.zh.md ; personal-derivations/game-potential-credit-20261114/PLAN_QS_credit_20261114.zh.md . These are prior internal designs, not new discoveries. Same-prefix real branching has also been discussed: personal-derivations/matched-prefix-pro-20261109/SUMMARY.zh.md . Do not rename it as new without a substantive distinction.

The prior run's candidate was a geometry-kernel leave-one-out sibling potential; it is NOT selected for either new run. Its report [project]/ideaspark_run/ivlm-grounding-recovery-credit/RESEARCH_ASSESSMENT.zh.md identifies unresolved information/identity and novelty assumptions. Retain it only as a negative/conditional comparison, not as a proved failure or a compulsory starting method.

Literature leads (not new-run retrieval records; resolve through the actual connector workflow and read methods where load-bearing):
- Mini-o3: arXiv 2509.07969, final OpenReview Zp2y9O3wEj. User's Figure16/17 claims were not verified against arXiv v1's shorter appendix. Do not misattribute the figure numbers to that version.
- TIPS: Turn-Level Information-Potential Reward Shaping for Search-Augmented LLMs, arXiv 2603.22293. Local primary text personal-derivations/game-potential-credit-20261114/sources/tips/2603.22293.txt . Structured admission is still required in each run.
- GraphHCA: Closed-Form Hindsight Credit Assignment for Long-Horizon LLM Agents, arXiv 2609.35084.
- Kernelized Advantage Estimation: From Nonparametric Statistics to LLM Reasoning, arXiv 2604.28005. Important prior if using kernel/value regression. It was present in the old raw OpenAlex collision file but missing from the top-240 auditor input; do not repeat that blind spot.
- RUDDER: Return Decomposition for Delayed Rewards (NeurIPS 2019), classic return-equivalent redistribution.
- GiGPO, VinePPO, TACA/TRACE and token/segment advantage methods are families to retrieve, not facts to invent. A crowded family does not eliminate the question but makes a concrete difference necessary.

Prior workflow defect to PREVENT at the authoring interface: post-revision reports must supply actual non-empty confirmed_terms.signature_terms and confirmed_terms.alias_terms when required. Empty lists in a schema/example are placeholders, not the reviewer answer. The model that reviews must confirm them against the revised mechanism; host must not fill them after receipt. Likewise parametric_family_concern is for unretrieved FAMILY vocabulary, not concrete paper IDs. Consume each navigator emission WHOLE, never grep-filter its input paths. Do not edit canonical outputs or bypass receipts/validators. No global skill modifications are authorized.
