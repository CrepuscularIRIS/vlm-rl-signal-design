# Research questions from our own VLM trajectories (public derivation excerpt)

The original private communication quotations and source-alignment section are retained locally. The following analytical derivations, comparisons and research questions are preserved.

2. Three quantities: confirm the distinction, correct one equation.

┌──────────────────────────────┬────────────────────────────────────────────────────────────┐
│           Quantity           │                             Estimates                             │   Credit goes to    │
├──────────────────────────────┼────────────────────────────────────────────────────────────┤
│ Q_L(h) − Q_S(h)              │ Route difference at h; needs both arms sampled from h             │ The decision at h   │
├──────────────────────────────┼────────────────────────────────────────────────────────────┤
│ R − Q_S(h), one LOOK rollout │ One noisy draw of the above, including all downstream answer luck │ Everything after h  │
├──────────────────────────────┼────────────────────────────────────────────────────────────┤
│ Q_S(h_next) − Q_S(h)         │ Change in answer-now success from one crop and its receipt        │ That crop turn only │
└──────────────────────────────┴────────────────────────────────────────────────────────────┘

- The alignment note §2.2 writes "首动作价值差就是 R − Φ(h_0)". That holds only in e. For a rollout that stops, R − Q_S(h) is zero-mean noise.
- The four cases appear in three forms that should not be merged:
  - the mentor's paired binary outcomes (L145–147);
  - a frozen reader's before/after answers on 5,090 crops (.089/.466/.413/.031), where the reader is not the policy (report §3);
  - the policy's fork means thresholded at 0.5 (v51_fc).
- The rewards differ: v52_dl uses Y(1−λN) per fork, while v51_fc uses correctness share with −λ separately.
- The prefixes differ: v52_dl forks after the reasoning, while v51_fc forks at turn  | commit.

3. First-action supervision and an answer-now potential: qualify.
- With γ = 1, Σ_{k=t}^{T−1} δ_k = Φ(h_T) − Φ(h_t).
- Zero-terminal convention (the one the policy-invariance argument uses): shaped retis a history baseline.
- Convention Φ(h_T) = Q_S(h_T): the sum equals Q_S(h_T) − Q_S(h_t), and R − Φ(h_t) needs the residual R − Q_S(h_T). The invariance argument does not cover this convention as stated.
- v51_fc gave each crop turn only its own δ_t − λ as a replacement, with no sum overorm.
- The shared value source supports a common narrative. The loss, the gradient recipient and the guarantee are separate for each.

4. psi vs Q_S: confirm as two measurements.
- Annotation: L1 boxes cover 3,559 of 4,096 rl4k questions; on E1 only V* has offici
- D0's scale thresholds are uncalibrated, and the D0 report itself says "取到证据" does not equal "读对了".
- u39 and u37 show a legible, correctly read target followed by a wrong option.

5. Code and version binding.

┌─────────────────────────┬───────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│          Code           │                                                                Evidence I found                                                                │
├─────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│ v51_dv/dv_first_turn.py │ Code present; I opened no run record                                                                                                           │
├─────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│ v51_fc                  │ Completed 165 steps; E1 step 160: .667, 2.61 crops vs r1 .664, 2.08 (report §7.1)                                                              │
├─────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│ v51_fcz                 │ Completed; .639, 1.77 crops (§7.2)                                                                                                             │
├─────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│ v52_dl                  │ 20 updates from r1 step 40; 64-question eval; U_choice −.025 [−.034, −.018] (§7.3)                                                             │
├─────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│ grpo_v53_dl             │ Reviewed 10-27, run 10-29: 32 steps from A-SFT, control and decision arms; E1 .6318 (1395/2208), 1.992 crops vs .5919 (1307/2208), 1.372 crops │
└─────────────────────────┴───────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘

- The alignment note §3 says v53 was stopped and "只跑过 20 次更新". The 20 updates
- The v53 figures come from obs/notes/_archive_probe_20261108/rereview_20261104/FACTSHEET_runs.md L20–21 and obs/runs/_archive_probe_20261108/method_v53_20261029/. I did not recount the raw eval
  files.
- Report §5 planned "after" as the rollout's final correctness. The code uses the answer-now value after the crop.

6. Open choices and what would make each relevant.
- Zero-variance groups: formal-v1 filters on overall, which is correctness (caption_.sh:18). All-correct groups are dropped whatever their crop counts. The choicematters only if dropped groups contain a distinct, observed behaviour (lead D).
- Auxiliary loss vs coefficient replacement vs baseline: this depends on whether the The recorded 64 states say it is not.
- Explicit crop cost: relevant if same-correctness trajectories differ in crop count (candidate 2).
- Local increment vs return-minus-potential: relevant if localise-then-read sequenceleaves Q_S flat. I found no measurement of this.

2. Candidate questions

Candidate 1: a correctly stated visual fact is followed by a different option

Behaviour: on some sampled trajectories the policy writes the gold fact from a view ects another option letter.

- Best trace: u39, mme_7235, sample 1, RLOO λ0.01 step 160. I opened the receipt imas $`100.00. Turn 2 writes "`$100.00 … This matches option (A)". The options (A <span>$</span>700.00, C <span>$</span>100.00) and gold C come from utilization_mining/questions.json.
- Matched successes: samples 0, 2 and 3 of the same question state <span>$</span>100.00 and answeO rerun and RLOO λ0 files answer C.
- Second trace: u17, mme_6105, SFT-A direct branch, no crop. It writes "EUR 50%" and answers A (10%); gold is B. The other three samples answer B.
- Denominator (r1 step 160): 2,208 trajectories, 720 wrong, 399 checkable by the textes.
- Review sample: 40 cases (20 SFT-A, 20 r1), model-assisted and not human gold. 11 were rule false positives; 13 were retained as segment cases (9 clear, 4 mixed).
- My recount: of the 100 candidates, 73 have at least one correct sibling sample and
- Alternative readings:
  - cross-view binding rather than letter mapping (u28);
  - a second target chosen after the right relation was stated (u37);
  - ambiguous question wording (s23, counted as uncertain);
  - a per-sample event at temperature 0.7.
- Inconclusive measurement: the segment continuation gave .53 and .41 before the errvals include 0.
- Scope: pre-formal presentation (589,824 px loader), Qwen3-VL-4B, E1 already used for development.
- Drop or narrow if: the text-rule count on formal-v1 E1 trajectories is near zero, near the 11/40 false-positive level.

Candidate 2: same question, all correct, different numbers of crops

Behaviour: trajectories that all end correct on one question use different numbers othe same region, and get the same terminal label.

- My recount, GRPO rerun step 160 (λ = 0):
  - 231 of 552 questions are 4/4 correct. In 113 the four samples differ in crop count; in 51 they differ by 2 or more.
  - 115 of 1,091 multi-crop trajectories contain a crop pair with IoU ≥ 0.7; accurac.648 overall.
- Two-branch files at SFT-A (2,000 questions × 4 × 2 arms, my recount; ≥3/4 counts as solved, ≤1/4 as failed):

┌────────────┬──────────┬───────────┐
│ Direct arm │ Crop arm │ Questions │
├────────────┼──────────┼───────────┤
│ solved     │ solved   │ 637       │
├────────────┼──────────┼───────────┤
│ failed     │ solved   │ 258       │
├────────────┼──────────┼───────────┤
│ solved     │ failed   │ 116       │
├────────────┼──────────┼───────────┤
│ failed     │ failed   │ 490       │
└────────────┴──────────┴───────────┘

- Trace: u27, worldbench_1282. Five of its seven crops return to a region about 56–86 px wide.
- Alternative readings:
  - The two arms were forced from the start with independent captions, so this is not a matched prefix; 607 of 8,000 crop-arm trajectories have zero crops.
  - A count difference does not show that any one crop was unnecessary; a crop can veady holds.
  - Low accuracy among repeat-crop trajectories is an association.
  - The frozen-reader 46.6% "right → right" is a reader, not the policy.
- Two comparisons to keep separate: STOP vs natural continuation from a prefix, and STOP vs forced crop-then-continue. Existing data has only the second, at question level.
- Scope: pre-formal. The formal-v1 throughput run recorded 0.23–0.51 crops per traje. The "almost never answers directly" observation does not carry over withoutformal-v1 trajectories.
- Drop or narrow if: formal-v1 rollouts show little within-question spread in crop ces.

Lead (not a candidate): a commit turn cites a view for something the view does not s

- Trace: u27, step 8, writes "four bent fingers are visible, and the thumb is closes7]". I opened observation_7: it is a blurred red patch with no distinguishablefingers. Turns 3, 6 and 7 of the same trajectory had said the crops showed only tips.
- Count: 1 of 40 reviewed cases carries this label, so there is no denominator.
- Unresolved: whether the commit is tied to the crop budget.
- Source: this matches the mentor's Sep 13 description, which is a general statementt.

3. Leads A–D and the merge

┌──────┬──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│ Lead │                                                                                        Disposition                                                                                        │
├──────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│ A    │ Retain, narrowed to candidate 2. The structural property is documented. The frequency of unnecessary or harmful calls is not established: the existing four-cell numbers come from a      │
│      │ frozen reader or fork means. New from the archive: the within-question cropbranch recounts.                                                                  │
├──────┼───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│      │ Retain, narrowed to candidate 1: stated fact followed by an incompatible op: 60 of 118 GRPO pairs on E1 V*, 36 mixed questions) stays a lead, because D0 did │
│ B    │  not check readability or reading. Documented cases are answer-mapping, binding or unresolved; none is shown to be perceptual. New from the archive: the matched successes and the        │
│      │ sibling tally.                                                                                                                                               │
├──────┼───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│ C    │ Lead only. The forced-answer probe is a temperature-0 next-token readout af. Its argmax matches the recorded final answer .686 of the time (GRPO, variant    │
│      │ a). It measures the prefill, not visual reliance. The one temporal contradiction I found is u27.                                                                                          │
├──────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│ D    │ Set aside as a research question; keep as a training-configuration fact. In r1 step 160, 248 of 552 E1 questions are 4/4 correct; formal-v1 kept 569 of 1,024 generated groups as mixed.  │
│      │ I found no distinct visual behaviour specific to dropped groups beyond cand                                                                                  │
└──────┴───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘

A+B merge: do not merge into one question.
- The units differ: A is a crop decision at a prefix; B is a commit turn where a fac
- The comparisons differ: A is stop vs continue; B is stated fact vs chosen option.
- u17 shows B with zero crops, so no observation-value comparison would detect it.
- Report §4 already records that they are not the same problem.
- They can share one narrative (the terminal label does not separate these trajectorions.

Where each came from.
- A, D and the fabricated-claim lead appear in the Lark and meeting records.
- B appears only in the project's own Oct 22 report and case files. The user sent th the mentor's reply (L170) did not address it.
- Forgetting and similar candidates appear in the Sep 27 transcript. I found no audited project trace for either.
- The user-reported tool dependence (L252: no-crop 0/4, zoom 4/4) I did not check ag
- I used no external results.

4. One smallest next check

From existing files, no sampling:
1. Open utilization/u39.md and its receipt image.
2. Print samples 0–3 of mme_7235 from traj_r1_160.jsonl and compare the commit sentences.
3. Repeat with u17.md and sft_twobranch_300/traj_A_sft_direct.jsonl (mme_6105).

This shows whether candidate 1 reads to you as a real behaviour or as sampling noise

Proposed, not run (only if you keep candidate 1):
- Unit: one formal-v1 E1 trajectory.
- Material: traj_fv1_q3vl4b_sft.jsonl, on the server and not local.
- Procedure: rerun the existing zero-GPU text rule, then image-check a fixed sample of 20.
- Outcome: number of gold-stated-answered-wrong candidates among wrong trajectories,
- Decision: near zero means drop; a rate similar to 100/720 with confirmed cases means keep.

No benchmark or learning signal follows from the current evidence.

5. Source coverage and remaining decisions

Inspected:
- lark/Conversation.md in full (L1–389), and the raw copy for links only.
- Oct 24 稿 §3–4, 7–8, 14–16, 22, 24, 27; Sep 13 §3, 5, 11–13; Sep 27 §7, 11; the timeline entry.
- Whiteboard text for pages 1, 3, 5 and 6 (not the images).
- Meeting.md and the Nov 7 note.
- Report 30 in full; the review README; cases u39, u17, u27, u28, u37, s23, s10.
- Four images: the u39 receipt, the u17 view, u27 observations 1 and 7, the u37 receipt.
- The mining summary, candidates and questions; the E1 step-160 and two-branch traje
- The D0 report and d0.json; the CD admission report; RL_HANDOFF; the formal-v1 README and E1 summary.
- All five code files; the v53 factsheet and run folder.
- Afterwards: LARK_ALIGNMENT, MAINLINE, the matched-prefix summary, the prior Fable report §6–8, and the heads of both Oct 24 list READMEs.

Unavailable or not opened:
- ~/vlm-caption-corpus/research/question_mining/20261024/round2/REVIEW.md: the wholery is absent, and I found no relocated copy. Unresolved: the CLAUDE.md statement that the listed phenomena were observed on Astra trajectories.
- Formal-v1 trajectories and images are not local. No historical claim here extends
- docs/22, 24, 27, 28 were not opened. "原本直答对的题反而掉了很多" stands as user-reported only.
- I did not listen to the audio; transcript speakers are unverified.

Still yours to decide:
- Whether candidate 1, candidate 2, both or neither becomes a research question.
- Whether the fabricated-claim lead deserves a wider case search.
- The four choices in item 6.
- Whether to correct the two statements in LARK_ALIGNMENT_20261110.zh.md: §2.1 on th3.

Next: open u39.md and tell me whether candidate 1 holds for you.