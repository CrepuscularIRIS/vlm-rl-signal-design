# Annotation scope and user-example check (diagnosis only)

Read-only source check, 2026-11-16:

- `obs/src/formal_v1/sft/select_zwz2_reloc.py` obtains outline boxes using `zwz2_regions.boxes_coloured` and calls `region_scope(question, boxes)`.
- `obs/src/formal_v1/sft/zwz2_region_scope.py` is explicitly a conservative text heuristic. It removes answer options before binding color words to region nouns; generic marked-region questions can select all detected outlines; unresolved references are rejected.
- `obs/src/formal_v1/sft/gen_zwz2_prior.py` uses those detected boxes after question-scope resolution. This check did not inspect images, annotation accuracy, or the running RL reward implementation.

Consequently, existing detected colored outlines are not automatically a new, independently verified sufficient-evidence label. Question-linked region geometry can make target coverage computable where the link is valid; it does not by itself establish readability, correct entity binding, answer use, necessity of another look, or added information from repeating an already-covered region. These are distinctions in what labels observe, not a recommendation to annotate every item or predicate.

The user's phrase '只有再对的时候加入' remains ambiguous. For the final-answer-gated interpretation only, let Y be final correctness, U any-use and G a geometric target-hit indicator. The illustrative functions Y+0.2 Y U and Y+0.2 Y G both remain zero when all trajectories are wrong. When Y=1, an any-use bonus distinguishes U, not target identity or hit; a hit-gated bonus can distinguish G, subject to label validity. This is algebra of the user example, not a proposed new reward, selected coefficient, empirical bottleneck or rejection of outcome-gated rewards.

For a tool-correctness interpretation, a reward need not be gated by Y; that is a different supervision/objective choice and must not be silently substituted. Also separate once-per-trajectory from per-call bonuses, and raw-outcome group filtering from filtering after the actual reward: an existing filter may remove a distinction before the loss sees it. No production change or experiment is made here.
