The optimization chain: core problem, causal structure, and consolidated gaps

Core problem: the final 0/1 says too little about the intermediate process. Exploration and credit assignment are two links of one chain that both starve on that shortage; they are not separate directions.

The causal structure below is my reasoning from the records, not a measured result. Evidence is tagged E (own experiments, all pre-formal), L (Lark), IS (Idea Spark phase 1).

1. The chain

One training update passes through six links, and the result feeds back into the next update:

1. Item: can the answer be reached without the right observation?
2. Sampling (exploration): which decisions and views appear among the rollouts of one question.
3. Outcome: one 0/1 per rollout.
4. Group contrast: whether the rollouts of a question differ in outcome.
5. Credit: which tokens receive the contrast.
6. Realised update: what survives mini-batching and clipping.
7. Feedback: the updated policy decides what link 2 samples next time.

2. Where limits arise and how they propagate

- Link 1 sets the ceiling on information. When an answer is reachable by prior or by guessing, the outcome is only loosely tied to what was seen. On E1 V*, accuracy is about .90 with the target covered and .56–.63 without it (E).
- Link 3 compresses. Every intermediate difference that does not flip the answer is erased: a supported and an unsupported reading, a needed and a redundant look, stopping on evidence and stopping on a prior.
- Link 4 gates. A group with no outcome difference passes nothing on. That was 1,787 of 4,096 GRPO groups (E).
- Link 5 can only redistribute. A baseline or potential built from the same outcome adds no information; it changes variance.
- Link 7 closes the loop, and this is where exploration and credit meet.

3. How exploration and credit are causally related

They are the two factors of one product. A decision is learned only if both hold:

- Variation: the rollouts must differ at that decision (exploration supplies this).
- Selection: the signal must rank those differences correctly (credit supplies this).

If either is zero, the product is zero. The feedback loop then makes them interact:

- Where credit is uniform, nothing protects variation, and the policy drifts to whichever option is never punished.
- Looking is that option under a correctness-only reward. Direct answers fell from 4e first-crop rate reached 99.8% (E).
- Once variation at a decision is gone, no credit rule can teach it. This is my explanation for why first-action supervision had little to act on (tag probability near 0/1 at 64 states); it has not
  been tested.

Exploration here is wider than tool use. The decisions that need variation are:
- whether to look;
- where to look;
- what to read from a view;
- whether to revise after a look;
- when to stop.

Tool decisions are the most visible form of this. The others live in the reasoning text.

4. Consolidated gaps, by link

┌────────────┬────────────────────────────────────────────────────────────────────────────────────────┬─────────────────────────┬───────────────────┐
│    Link    │                                          Gap                         upport         │      Source       │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 1 Item     │ Answer reachable from text prior or guessing                                        │ E, IS             │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 1 Item     │ Unanswerable or mislabelled items enter updates (about 23% of updatinld pool        │ E                 │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 1 Item     │ Whether a look is necessary for a given item is unknown                             │ IS                │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 2 Sampling │ Looks miss the evidence (coverage .58 at SFT)                                       │ E, OPO            │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 2 Sampling │ No variation at the look/answer decision                                            │ E                 │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 2 Sampling │ No comparison set: sibling first crops coincide in 0.53% of pairs                   │ E, IS             │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 2 Sampling │ Repeated near-identical crops                                                       │ E                 │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 3 Outcome  │ Correct but unsupported observation, or wrong referent                cases         │ E, IS, L (Sep 13) │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 3 Outcome  │ Evidence in view but misread or mis-mapped (u39, u17; post-evidence p cases         │ E                 │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 3 Outcome  │ Stopping on evidence vs on prior not distinguished                                  │ IS                │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 3 Outcome  │ Whether a re-look changed anything; recovery                                        │ IS, L (Sep 27)    │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 3 Outcome  │ Redundant and useful looks score the same                                           │ E, L              │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 4 Contrast │ Uniform groups carry no signal                                                      │ E, L (L388)       │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 4 Contrast │ The supported-vs-guessed contrast sits inside all-correct groups                    │ IS                │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 5 Credit   │ One advantage for every token; no locus of failure                   variants null) │ E, L, IS          │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 5 Credit   │ Outcome fixes the sign of all credit (outcome dominance)                            │ IS                │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 5 Credit   │ Gold-likelihood gain used as the credit currency                                    │ IS                │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 5 Credit   │ Credit follows arrival order though views form a set                                │ E, IS             │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 5 Credit   │ Route labels alias different histories at small n                                   │ IS                │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 6 Update   │ Groups split across mini-batches; every step clipped                                │ E                 │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 7 Feedback │ Looking drifts upward; direct answers vanish                                        │ E, L (L34)        │
├────────────┼────────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────┼───────────────────┤
│ 7 Feedback │ Post-evidence errors become the larger share as training proceeds    * only         │ E                 │
└────────────┴────────────────────────────────────────────────────────────────────────────────────────┴─────────────────────────┴───────────────────┘

5. Bottleneck priority

1. Information at links 1 and 3. This is the root: everything downstream works with what survives the 0/1.
2. Variation at link 2 and contrast at link 4. These decide whether the surviving int all. They are the only links where a change moved E1 (dynamic sampling, replay).
3. Credit at link 5. It is a mechanism that pays off only once 1 and 2 supply something to distribute.
4. Reading and using evidence. This is the remaining ceiling: RL raised coverage to coverage stayed at .89–.94.

Intermediate supervision is therefore the right next stage, because it acts on the rk 2: a signal that differs between rollouts with the same outcome creates contrastinside uniform groups.

6. Caveats

- Pre-formal evidence. Every number above comes from the old presentation, single seed, 32 updates, with E1 reused. Your hypothesis that resolution compression and sample size caused many earlier
  limitations is untested until formal-v1 reports.
- Null results are weak. Intervals were about ±3 points, so "no credit variant won" does not rule the variants out.
- DAPO's gain by benchmark. In counts, 32 of the +54 E1 answers came from MME-RealWo. In points the gain was similar across benchmarks: MME +2.4, V* +2.9, WorldBench+1.2, MMMU-Pro +3.9. So it was not concentrated where cropping matters least.
- The V coverage analysis* rests on 99–150 pairs per method and uses geometric cover.
- Text-prior figures (335/934, 52/222) are quoted from the Idea Spark intake; I did not open the audits, and the RL pool was never measured.
- Formal-v1 changes link 1. Its answers are mostly open-ended and its pool was filteghter and several link-1 gaps may shrink.
- Idea Spark independence. The first-action and credit gaps were written from our own lens, so they are not independent literature support.
- Sibling comparison was already run (SP, CA) without beating DAPO; any design that count for that.

7. What the mechanism stage has to answer

These are requirements the chain implies, not a design:

- The signal must add information the 0/1 lacks, or it only reshuffles variance.
- It must be verifiable without a judge (Nov 7).
- It must differ among same-outcome rollouts, so it works inside uniform groups.
- It must not remove variation at the decision it teaches; the λ=0.01 collapse to 95% direct answers is the warning case.
- It needs a scale rule for zero outcome variance, since group normalisation turned se.

The classical frames that match the links are value of information for link 2, contrr link 5, and identifiability for link 3.

I can turn this into a shareable page or a file under personal-derivations/ if you w

Next: tell me which link to start the mechanism review on. I suggest link 3, listing quantities the protocol already exposes.