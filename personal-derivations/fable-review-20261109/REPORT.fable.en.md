# Independent reassessment: potential constructions, candidate ranking, and what is left to contribute

2026-11-09. Written in response to `PROMPT.en.md` in this folder. This is a review opinion with judgments, not a project record. No project training results were used, including archived pre-formal ones. No experiment, training or delegation of experiments was run. One 40-line arithmetic script was run to check two numbers quoted below.

## 0. What was actually read

| Source | Depth |
|---|---|
| Local: `SOURCE_MAP.zh.md`, `groundedness-20261109/CORE.zh.md`, `ERRATA.zh.md`, `raw/03-metareasoning.md` L200–323, `raw/06-doob-step-credit.md` L310–409 | Read. The other raw derivations were not re-read; sections A–H below are checked against the prompt text. No discrepancy found between the two raw excerpts and the prompt summary. |
| Team-GRPO 2611.02404v1; TIPS 2603.22293v1; VLM-PBRS 2606.27180v1; GiGPO 2505.10978v3; RTMC 2604.11037v1; OTB 2602.07078v2; VinePPO 2410.01679v2; ReBel 2605.20061v1; LQET 2610.13008v2; OPO 2611.04943v1; BPO 2607.14171v1; Tree-GRPO 2509.21240v3; BranPO 2602.03719v2; IGRPO 2607.06223v2; MED 2602.01334v2; ToolGate 2606.03054v1; AdaptVision 2512.03794v2 | Full text through a fetch sub-agent (method and appendix); I read the agent's extraction, not the pages myself. |
| C3 2603.06859v4; Self-Locking/AReW 2603.12109v2; ANTE 2610.15368v1; Forecast-Dojo 2609.28876v2; FC-SWE 2610.07898v1; RLEF 2410.02089v2; search-agent study 2605.27881v2; Tucker et al. ICML 2018 (arXiv v3) | Main text in full; some appendices only via machine summary. |
| PGPO 2609.02236v1 | PDF text extracted locally; I read §3.4, §4.2–4.3 and Limitations, not the experiments in detail. |
| ARPO (ICLR 2026) | Secondary notes page only. |
| Value-Aware State Matching (NeurIPS 2026 poster); "The Illusion of Visual Tool-Use" (Findings of EMNLP 2026) | Abstract only. |
| VACoT (CVPR 2026 Findings) | Not retrieved (HTTP 403). Overlap with its "conditional API-call reward" is **unverified**. |
| Ng–Harada–Russell, ICML 1999 | PDF text: Theorem 1 statement, Corollary 2, Remark 1. Necessity proof (Appendix A) not read. |
| Monderer–Shapley, Games and Economic Behavior 14 (1996), a journal | PDF text: definitions 2.1–2.2, exact potential, Theorem 2.8, Corollary 2.9. Proofs not read. |
| Sutton–McAllester–Singh–Mansour, NIPS 1999 | PDF text: Theorem 1 and the baseline remark after Theorem 2. |
| Tesauro–Galperin, NIPS 1996 | PDF text: rollout procedure and statistical pruning paragraph. |
| Kakade–Langford ICML 2002; Russell–Wefald 1991; Williams 1992; de Kleer 1986 | **Not retrieved** (garbled or scanned PDFs). Anything said about them is from memory and is marked so. |

Venues: most arXiv items state none. Confirmed from the pages: Tucker (ICML 2018), LQET (BiAlign workshop), Illusion (Findings of EMNLP 2026), SSA (NeurIPS 2026 poster), Tree-GRPO and ARPO (ICLR 2026, via third-party listings). I did not check any venue against the formal CCF list.

## 1. What remains worth doing with potential-based methods

**Short answer: nothing as a method; keep it as a constraint.** Five overlap claims, separately:

| Claim | Status |
|---|---|
| Classical PBRS exists | Yes. Ng et al. Theorem 1 and Corollary 2: `Q'_M = Q_M − Φ`; Remark 1 says the identity holds for arbitrary policies. |
| Modern methods use temporal potential differences | Covered. TIPS uses `Φ(S) = log Σ_m p_teach(A^(m)|S)` per turn; its own Lemma F.5 gives `G_t^(R+I) = G_t^(R) − αΦ(S_{k−1})`, so the shaping is a state-dependent constant and acts through the PPO critic. The paper says it is "currently tied to PPO". |
| Group-estimated state potentials exist | Covered, and crowded: GiGPO, PGPO, RTMC, ReBel, ANTE (forecast groups), SSA. PGPO Eq. 6 is the anchor-group mean return; Eq. 7 uses `δ = γΦ(s̃') − Φ(s̃)` as an advantage and the paper states it is used "as a training signal rather than as a reward transformation with PBRS-style policy invariance". Its limitations section says same-batch statistics, exact text matching, no bias–variance guarantee. |
| Shared-policy group games exist | Covered. Team-GRPO Theorem 1: `E ĝ_grpo = (K−1) g_{−1/(K−1)}` with `g_α = E[(own + α·ext) s_θ]`. For per-trajectory rewards `ext` is constant, so GRPO is already unbiased and, in the sub-agent's reading, the paper adds nothing in that case. |
| Our composition (Ψ on the group + Φ on histories + interface) | No single paper does all three, but each part reduces to something known (below), so the composition has no object of its own. |

Three reasons the potential route does not yield a new object in this setting:

1. **In critic-free GRPO, a temporal potential is exactly a history baseline.** With γ = 1, a shared `h_0` and `Φ(h_T) = 0`, the shaped return-to-go is `G_t − Φ(h_t)`. The whole question becomes "where does a good estimate of `V(h_t)` come from", and every answer already has a name: critic (PPO, TIPS), anchors (GiGPO, PGPO, SSA), engineered signatures (RTMC), Monte Carlo re-rollouts (VinePPO), siblings (BPO, C3).
2. **The Group→Game model is a dummy game.** `u_i = ((G−1)/G)·R_i(τ_i) − (1/G)Σ_{j≠i}R_j`: the second term does not depend on player i's choice. Every player has a dominant strategy, so equilibrium existence and the finite-improvement property carry no content here. Under a shared θ, `E[Σ_i u_i s_i] = (G−1)∇J = ∇_θ E[Ψ]`; this is the (G−1)/G LOO identity again. The construction is correct and is a restatement.
3. **In free-form crop tasks, exact anchors exist only at the root.** After the first generated token, two rollouts of the same question almost never share a full history. At the root the anchor group is the whole group, which is GRPO. Away from the root, anchor methods need a state signature, which makes the estimate an aliased one (RTMC: "the majority of states are visited only once"; SSA reports singletons at 30–36% of steps in text games with templated observations).

The increment I consider most plausible lies elsewhere: **a matched-prefix estimate of the stop/look value difference, used as the exact policy-gradient coefficient of that one decision** (§6.1).

## 2. Check of derivations A–H

All eight are correct as stated. Additions and the points where concepts are merged:

- **A.** Correct; see "dummy game" above. A further check: for binary returns the std-normalised utilities `(R_i − R̄)/σ` still satisfy the Monderer–Shapley 4-cycle condition, because the game is exchangeable with two strategies (enumerated for G = 3, 4: max cycle sum 0). I did not check non-binary returns.
- **B.** Correct. One usage is missing from the list of three potentials: PGPO-style `ΔΦ` **as the advantage**. That is a one-step TD estimate of `Q − V` with empirical values. It has no PBRS preservation, and the anchor mean includes the target trajectory's own return.
- **C.** Correct; I recomputed the three-path table (both components 1/8). On the open question: a pure observation innovation `D^o_t = V(h_{t+1}) − Q(h_t, a_t)` has `E[s_t D^o_t | h_t, a_t] = 0`. Multiplying it by the current action's score adds variance and no mean. Dropping it is the Rao-Blackwell step.
- **D.** Correct; I recomputed 4/27, 0, 1/27, 16/27 and 2/27. For one Bernoulli decision with logit score, the compensated estimator equals `s(A)(R − b)` with `b = (1−p)q_1 + p q_0` sample by sample. So for a two-action node a proxy `q` adds no information, however good it is. New information has to come from a new sample.
- **E.** Correct. Add the root-only anchor point above. Also: if the decision is a single token at a shared prefix, replacing `R_i` by the class mean `R̄_{c(i)}` changes nothing: `Σ_i s_{c(i)}(R̄_{c(i)} − R̄) = Σ_i s_{c(i)}(R_i − R̄)` exactly, because `s_c` is constant within a class. Stratifying existing rollouts by first action therefore adds nothing for the class-choice score.
- **F.** Correct, including the bound (it needs `p̂` to be z-measurable, which holds). A merge worth making: with the menu {STOP, continue under π} and the VLM's own decision token as the router, the router gradient **is** the policy gradient of that token. F and D then describe one object.
- **G.** Correct; the nogoods and labels check out.
- **H.** Correct.

## 3. Diagnosis: competing explanations, in priority order

"Cross-domain" means supported by papers read here; "project" means it needs this project's trajectories.

| # | Hypothesis | Support | What would lower it |
|---|---|---|---|
| 1 | Most RL gain is intrinsic answering/reading ability; tool credit can only move a minority share | Cross-domain, and it is the nearest setting (same tool, Qwen2.5-VL-7B and Qwen3-VL-8B, GRPO, binary reward): MED reports tool share 0.30 / 0.22 and "tool-use RL mainly reduces tool-induced harm"; no-tool RL reaches about the same tool-free accuracy | Project: the same checkpoint evaluated with tools on and off shows the gap `Acc_w − Acc_wo` growing by much more than tool-free accuracy |
| 2 | The call/no-call decision is miscalibrated: harm from calling is about as large as gain | Cross-domain: ToolGate measures 11.8% wrong→right against 9.9% right→wrong over 15,782 calls; AdaptVision reports vanilla GRPO collapsing to ~0% and then 100% call rate; MED's persistent failures include 82/100 "should have called" | Project: the decision probability is interior and the matched-prefix difference Δ (§6.1) is near zero in most states |
| 3 | Crop placement and reading of a correct crop fail | Cross-domain: MED manual taxonomy, 52 "crop wrong" and 37 "crop right, answer wrong" out of 99 | Project: oracle-crop evaluation closes most of the gap |
| 4 | Observations are not used ("calling without looking"; self-locking) | Cross-domain, partly abstract-only: Illusion paper abstract; AReW's feedback-ablation result; FC-SWE feedback retry worse than plain resampling for base and GRPO policies | Project: replacing a crop with a blank from the same prefix changes outcomes materially |
| 5 | Credit noise at later steps | Theory: at the root GRPO already is the LOO sibling comparison (BPO Theorem 4.3 gives zero reduction at t = 0). Evidence for process signals is mixed: the search-agent study finds outcome-only Search-R1 best in 3 of 5 settings | Project: between-prefix variance of `V(h_t)` within a question is small at later crops |
| 6 | Verifier or data mismatch | Cross-domain: the search-agent study finds 3,321 of 9,000 training questions unanswerable, an effect (2–6 EM) larger than the differences between algorithms | Project: label audit clean |
| 7 | Harness limits | Cross-domain: MED's schema-only gap is −5.8 / −13.0 points, from merely exposing the tool | Project: tool-schema ablation flat |

My ordering by expected explained share is 1 ≥ 2 > 3 > 4 > 5. Items 6 and 7 are cheap gates that can invalidate everything else and should be looked at first. Item 5, the motivation for most of the 31 candidates, is the one I rank below its usual position.

## 4. Overlap matrix for the nearest neighbours

| Paper | Object | Signal source | Entry point | Claimed preservation | What it leaves open |
|---|---|---|---|---|---|
| Team-GRPO | Exchangeable group reward, own/ext split | Group reward recomputed without k | Advantage | Unbiased for the group objective, unnormalised only | Nothing for per-trajectory reward |
| TIPS | Turn potential from reference-answer likelihood | Lagged teacher copy | Reward, PPO + critic | Optimal-policy invariance, idealised MC | GRPO; several variants degrade (history-max, cross-model teacher) |
| PGPO | Anchor-mean potential, ΔΦ advantage | Same-batch returns | Extra advantage term | None; disclaimed | States that do not repeat |
| GiGPO / SSA / RTMC | Anchor groups; kernel matching; signatures | Same-batch returns | Step advantage | None (RTMC asserts first-visit unbiasedness, no proof) | Same |
| VinePPO | `V̂_MC` from K = 9 re-rollouts | Extra rollouts | TD advantage | Unbiased before normalisation and clipping | Tools, cost (up to 5× per iteration) |
| C3 | n alternatives × c continuations, count-weighted LOO | Fixed-prefix continuations | Advantage | Unbiased for `Q − V` (Prop. 2) under "trace is state" | Tools; reliability falls to 0.01 with 10 agents |
| **BPO** | Fork at top-M entropy steps, LOO sibling baseline | Environment snapshot | Advantage; λ-propagated to the prefix | Theorem 4.1 (unbiased, i.i.d. siblings); Theorem 4.3 variance, **zero at t = 0** | No stop sibling; no VLM; lowest-entropy branching scores below GRPO (60.8 vs 62.1) |
| OPO | Branch at first observation event; judge label −1/0/+1 | Frozen judge that sees the ground-truth answer | Local advantage replaces global on observation tokens | None | No "answer now" branch; no stop; objective changed |
| ToolGate | External logistic gate on text features | Forced one-token answer probes before/after a call | Inference-time gate, VLM frozen | n/a | No policy gradient; skip branch never rolled out; AUROC 0.61–0.67 |
| AdaptVision | Balance and crop-area reward terms | GPT-4o judge | Reward | None; objective changed | — |
| ReBel / ANTE / AReW | Belief or forecast groups; critique reweighting | Predicates, execution verifier, ground-truth-based critiques | Reward and advantage | None | All add terms beyond the task reward |

Verdicts. **Already equivalent:** Group→Game (to LOO; Team-GRPO generalises it); temporal PBRS in GRPO (to a history baseline); group-estimated potentials (PGPO, GiGPO); identical-prefix sibling credit at generic steps (BPO, C3, VinePPO); an external call gate with a frozen VLM (ToolGate). **Related but not covered in what was read:** a forced complement action at the stop/look decision, with both branches really continued, used as the gradient coefficient of that decision with the task reward unchanged. **Unverified:** VACoT; the body of the Illusion paper; ARPO's exact shared-token credit; SSA's estimator.

## 5. Ranking of mechanism families, and roles for G01–G31

Levels are High / Medium / Low; the last column is my uncertainty.

| Family (members) | Fit | Information realism | Increment over neighbours | Lightness | Falsifiable | Reward kept | Level | Uncertainty |
|---|---|---|---|---|---|---|---|---|
| **F1. Matched-prefix decision twin** (G03, G05, G07, G10, G16, G29, G30) | High for "when to look / when to stop" | Real continuations, no judge | Medium: forced complement and the stop sibling are absent from BPO, OPO, ToolGate | One short answer continuation per decision node | Yes, by inference-only measurement | Yes | **Primary** | High on one point: where the decision lives in the token stream |
| **F2. Sibling credit for crop arguments** (G03, G05, G08, G04) | High for "where to look" at later steps | Real continuations | Low: it is BPO Eq. 3 / C3 Eq. 4 at a chosen node | n × c tool continuations per node | Yes | Yes | **Backup**, and the judge-free control for OPO | Medium |
| **F3. Observation-replacement twin** (G23, G28, G24, G15) | High for "is the observation used" | Real continuations, deterministic crop geometry | As an evaluation it exists (Illusion, abstract only); as credit it has no valid score to multiply | Same as F1 | Yes | n/a (diagnostic) | Third: measurement, not training signal | Medium |
| F4. Anchor / group-estimated potentials (G02, G17, G19) | Low here: states do not repeat | Same batch | None | Free | — | Not in general | Do not pursue | Low |
| F5. Support ledger (G13, G14, G12) | Medium | Geometry is free; semantic edges need a judge | Low as RL credit; every RL neighbour adds reward terms | Context cost | Weak | No, if used as reward | Harness / reserve | Medium |
| F6. Group→Game (G01) | — | — | None | — | — | — | Analysis only | Low |

Literature reading changed my initial order in two ways. BPO's existence moved generic identical-prefix continuation from "primary" to "known estimator", and its zero-gain-at-root theorem plus its lowest-entropy result pointed at the forced complement as the uncovered piece. MED lowered the expected ceiling of every tool-credit method.

**The unknown most likely to change the ranking:** whether the look/stop decision is carried by a token with interior probability given its prefix, or is already settled inside the free-form reasoning before the tag. In the second case F1 touches almost no gradient mass under the current protocol and F2 becomes primary.

| ID | Role |
|---|---|
| G01 | Analytical tool; restatement of LOO |
| G02 | Design constraint; in GRPO equals a history baseline |
| G03 | Main direction (matched-condition counterfactual) |
| G04 | Analytical tool; shows existing rollouts carry no extra information at the root |
| G05 | Main-direction foundation (conditional values, Rao-Blackwell) |
| G06 | Rejected restricted version (pathwise redistribution without true conditional values) |
| G07 | Component; at a binary node it equals a baseline, so it is superseded by the twin |
| G08 | Component; fixes the decision node and turn granularity |
| G09 | Reserve; needs branch values nobody has |
| G10 | Main direction (value of computation as the gradient coefficient) |
| G11 | Reserve |
| G12 | Analytical tool |
| G13 | Reserve; harness-side deduplication |
| G14 | Reserve; harness or diagnostic, not credit |
| G15 | Component; crop geometry is the one provenance that is free and exact |
| G16 | Folded into G10; reserve as a threshold rule |
| G17 | Analytical tool; SSA occupies learned state matching |
| G18 | Analytical tool; as an actor reward it is a rejected restricted version |
| G19 | Reserve |
| G20 | Rejected restricted version |
| G21 | Reserve, in one narrow form: the Bernoulli Fisher `p(1−p)` of the decision logit is known exactly |
| G22 | Analytical tool; bookkeeping of whether a signal changes the objective |
| G23 | Analytical tool; defines the F3 test (fixed suffix vs natural response) |
| G24 | Component; tag placement decides whether F1 is implementable |
| G25 | Negative control only |
| G26 | Teaching only |
| G27 | Analytical tool |
| G28 | Analytical tool |
| G29 | Component; equals F1 when the router is the VLM's own token; the external version is covered by ToolGate |
| G30 | Component; it is the algebra of the twin estimator |
| G31 | Reserve; a head that amortises the twin difference later |

Groundedness, for F1:

1. **Premises consistent with the actual system?** Unverified without code: it needs a prefix to be re-enterable with a forced tag, and the decision to be localised.
2. **Missing path genuinely absent?** Absent in the 17 neighbours read in full; unverified for VACoT, the Illusion body, ARPO and SSA.
3. **Comparable literature supports the mechanism?** Partly: BPO, C3 and VinePPO show sibling estimates beat critics and anchors in text domains; ToolGate shows the before/after contrast carries signal but weakly (AUROC ≤ 0.67 from text features).
4. **Alternative explanations distinguishable?** Yes, by the inference-only measurement in §6.1.
5. **Structural coverage?** Only the "when to call" factor of MED's Mass × Policy × Quality split. Crop quality and reading are untouched.

## 6. Re-derivation of the best two

### 6.1 Primary: decision twin (value of computation as the exact coefficient of the stop/look token)

**Classical problem and sources.** Sutton et al. 1999, Theorem 1 (read): `∂ρ/∂θ = Σ_s d^π(s) Σ_a ∂π(s,a)/∂θ · Q^π(s,a)`. The theorem sums over **all** actions; the sampled score form is a derived estimator. Russell–Wefald's value of computation, "utility after computing minus utility of acting now" (from memory, not retrieved), is the same difference when the two actions are "look" and "answer now". Tesauro–Galperin 1996 (read): estimate each candidate's value by real rollouts from the same position under the base policy, and prune candidates whose values are statistically equivalent.

**Why the naive approach fails.** With the sampled form, a decision the policy almost always takes one way contributes no contrast in most groups, and no proxy can repair that (§2, item D).

**World.** One history h. The decision token is A ∈ {LOOK, STOP} with `p = π(LOOK|h) = 0.9`. STOP then answers: success 0.5. LOOK then localises and reads under π: success 0.9. Reward R ∈ {0,1}.

**Derivation.**

1. Objective at h: `J(h) = p·Q_L + (1−p)·Q_S`, with `Q_a = E[R | h, a, then π]`. This uses on-policy continuation and no parameter dependence in the tool.
2. With logit ℓ, `∂p/∂ℓ = p(1−p)`, so `∂J/∂ℓ = p(1−p)(Q_L − Q_S) = p(1−p)·Δ(h)`. An **identity**. In the world: 0.9 × 0.1 × 0.4 = 0.036.
3. Sampled form: `g = (A−p)(R−b)`. If all G samples take the same action, `Σ_i (A_i−p)(R_i−R̄) = (1−p)Σ_i(R_i−R̄) = 0` exactly. With G = 8 this happens with probability 0.9⁸ = 0.43.
4. Twin form: at the prefix, continue both branches for real, `Δ̂ = R^L − R^S`, and use `ĝ = p(1−p)·Δ̂`. `E[ĝ | h] = p(1−p)Δ`: **mean preservation** for this token's gradient, given that both continuations are sampled from π and are independent given h.
5. Variance, with the sampling form given its optimal baseline `b = (1−p)Q_L + pQ_S`: `p(1−p)²σ_L² + p²(1−p)σ_S²` per sample. Twin: `p²(1−p)²(σ_L² + σ_S²)` per pair. With equal variances and an equal number of rollouts the ratio is `4p(1−p) ≤ 1`. In the world, by simulation (200,000 draws): standard deviation 0.063 for group-mean sampling with G = 8, 0.026 for four pairs. The STOP branch is also the cheaper rollout.
6. Every other token keeps its usual coefficient. The decision token's sampled term is **replaced**, not added to.

**Strength of each statement.** Step 2: identity. Step 4: mean preservation for the unnormalised gradient of one token. Step 5: a variance statement for that token only; nothing follows for the whole gradient, for std normalisation or for clipping. "Training improves": empirical hypothesis. Tucker et al. found the action-dependent term small next to trajectory noise in continuous control, and speculated it may be large where "single actions have a strong influence"; that is a hypothesis here too.

**Where proxy error enters.**

- *Different continuation policy in the twin.* If the STOP twin is decoded greedily while training samples: sampled success 0.5, greedy 0.7; with `Q_L = 0.6` the true Δ is +0.1 and the estimate is −0.1. The sign flips and the update pushes toward stopping.
- *Decision not localised.* If the reasoning text already commits ("I need to zoom in…"), then p ≈ 1 at the tag and the exact gradient there is ≈ 0. The estimator is still unbiased; it simply covers nothing. This is a coverage failure, not a bias.
- *Scale.* The twin term is unnormalised while GRPO terms are divided by the group std. Their relative weight is then a free choice, and the mean-preservation statement does not extend across it.
- *Ties.* Under pure correctness, a redundant look has Δ ≈ 0 and receives no push either way. Removing redundant looks needs a cost, and that is a change of objective, not a preserving transformation.

**Pseudocode.**

```
input : group of G rollouts per question (as now), policy π_θ, m twin nodes per question
for each chosen decision node (prefix h, sampled tag A, p = π_θ(LOOK | h)):   # chosen by a rule that only reads h
    force the complement tag at h; continue under π_θ to the final answer -> R_twin
    Δ̂ = R_LOOK-branch − R_STOP-branch            # one branch is the logged rollout
    L_dec += sg[Δ̂] · p_θ(LOOK | h)                 # d/dℓ gives p(1−p)·Δ̂
    mask this tag token out of the GRPO term of its own rollout
update: GRPO loss on all other tokens + L_dec
output: θ.  Trained: the same VLM. New data: one forced continuation per node. No judge, no head.
```

**Against the strongest simple method and the nearest neighbour.**

- vs GRPO: identical on every token except the decision tag; one extra continuation per node.
- vs BPO: BPO draws siblings i.i.d. from π at high-entropy steps, has no stop sibling, and its variance gain is zero at t = 0. The twin forces the unsampled action and weights by the known p, so it works where entropy is low, which is where BPO's own ablation fell below GRPO.
- vs ToolGate: same contrast, but ToolGate uses a one-token forced probe as a supervised label for an external gate with the VLM frozen.
- vs OPO: OPO has no answer-now branch and replaces the reward on observation tokens with a judge label.
- Relation to the project's own notes: the route comparison "answer now vs observe and continue" is already written in the project `CLAUDE.md` as the mentor's framing, with first-action supervision listed as an auxiliary loss. What this section adds is that the same difference is the policy-gradient coefficient itself, so it can enter as credit assignment with the reward unchanged.
- **Where it reduces to something known:** with a proxy instead of a real twin, it is an ordinary baseline. With i.i.d. siblings instead of a forced complement, it is BPO at one node.

**Minimal discriminating test (not run).**

1. From existing logs, if token log-probabilities were saved: the distribution of p at the decision tag, and the fraction of groups in which all rollouts took the same decision. No GPU.
2. Inference only: about 300 logged decision prefixes, forced complement, two continuations per branch (about 1,200 short continuations). Report the shares of Δ̂ > 0, < 0 and ≈ 0, and Δ̂ against p.

F1 loses its case if Δ̂ ≈ 0 nearly everywhere, or if p is interior and groups are already mixed (then `4p(1−p) ≈ 1` and GRPO has the support).

### 6.2 Backup: sibling credit for crop arguments at later steps

**Classical problem and sources.** Rollouts from a common position (Tesauro–Galperin 1996, read). The restart-distribution setting of Kakade–Langford 2002 (not retrieved; from memory) is the formal licence for sampling from a chosen intermediate state. Modern statements: C3 Proposition 2 and BPO Theorem 4.1.

**World.** Step 1 produces a prefix `h_1` that is good or bad with probability 1/2: `V(h_1)` = 0.8 or 0.2. Step 2 picks crop `b_1` or `b_2` with probability 1/2 each: `Q(h_1, b_1) = V + 0.1`, `Q(h_1, b_2) = V − 0.1`.

**Derivation.**

1. Target for the step-2 score: `E[s_2 R] = E[s_2 (Q(h_1, b) − V(h_1))]`. Identity, since `E[s_2 | h_1] = 0`.
2. GRPO gives the step-2 tokens `R − R̄` with `R̄ ≈ 0.5`. That contains `V(h_1) − 0.5 = ±0.3`, which is independent of the step-2 action: mean zero against `s_2`, variance 0.09. The signal is ±0.1.
3. Sibling form: from the same `h_1`, n alternatives with c continuations each; `Â_j = Q̂_j − b_{−j}`, with `b_{−j}` the count-weighted mean of the others. `E[Â_j | h_1, b_j] = Q − V` under i.i.d. alternatives, independent continuations and non-adaptive counts (C3 Prop. 2). The ±0.3 term cancels exactly. BPO Theorem 4.3 states the reduction as `(K/(K−1))·Var(V(s_t))`, and zero at the root.
4. C3's variance formula `σ²n²/(B(n−1))` puts the optimum at n = 2 for a fixed budget B.

**Strength.** Step 1: identity. Step 3: mean preservation, unnormalised. Variance: a statement about one node's coefficient.

**Where error enters.** Keeping only siblings whose outcomes differ (BranPO's contrastive filter) biases the coefficient: in a state with `Q = 0.9` vs `0.3`, conditioning on "outcomes differ" gives an expected contrast of 0.91 instead of 0.6, and the inflation depends on the state. BranPO says so itself. Choosing branch points from the realised token rather than from the pre-action distribution also breaks step 3. Propagating sibling advantages back to prefix tokens (BPO Eq. 4) is outside every theorem read.

**Pseudocode.**

```
for each chosen later-crop node h_t (rule reads only h_t):
    draw n = 2 crop calls from π_θ(· | h_t); run each for c continuations to the answer
    Â_j = mean_c R(j, ·) − count-weighted mean of the other alternative
    use Â_j as the coefficient of alternative j's crop-argument tokens only
all other tokens: unchanged GRPO
```

**Against neighbours.** This **is** BPO Eq. 3 / C3 Eq. 4 applied at crop events; I claim no new estimator. Two uses remain: it is the judge-free, reward-preserving control that OPO's comparison lacks, and nobody in the set read has run it on a VLM.

**Minimal test (not run).** Inference only: about 200 logged second-crop prefixes × (2 × 2) continuations = 800. Compare, within question, the variance of `V̂(h_t)` across prefixes with the spread of sibling `Q̂` differences. If the first is small, the method has nothing to remove.

### 6.3 Third: observation-replacement twin (short card)

From one prefix, continue once with the real crop and once with the crop replaced (blank, or a different region), same tool call. This measures whether the observation is used, which is the third difficulty. It is not primary because the difference is an observation innovation: no action score exists whose coefficient it is (§2, item C), so as a training signal it would have to become a new reward term. The step-level form already exists as an evaluation in the Illusion paper (abstract only). It belongs in the diagnosis of §3, row 4, where crop coordinates (G15) make the intervention exact.

## 7. One next step

**Derive by hand the decision node of one turn.** Write `log π(turn | h) = Σ log π(reasoning tokens) + log π(tag | h, reasoning) + Σ log π(arguments or answer)`, and settle three things on paper:

1. which token carries the look/stop probability mass, i.e. where p is interior;
2. the exact estimator when the mass sits in the reasoning tokens (the class score `∇ log π(class | h)` is then a marginal over texts and is not available in closed form);
3. what the forced complement means there: a forced tag after the reasoning, or a forced class at turn start, which the current protocol may not allow.

This settles whether F1 is implementable with the protocol unchanged, needs a harness change (G24), or yields to F2-style turn-level siblings. It also fixes which token the measurement in §6.1 should read.

## 8. Final answer

Keep the potential construction as a design constraint and build around another object. In group-relative, critic-free training a temporal potential is a history baseline and the group potential is the leave-one-out identity, so both are bookkeeping about what a signal may not change; neither says where information about a decision's value comes from, and the group-estimated variants that try to supply it (GiGPO, PGPO, RTMC, SSA) depend on states repeating, which free-form crop trajectories do not do beyond the root. The object that does supply the information is the conditional expectation from an identical prefix, realised by real continuations: the classical rollout comparison of Tesauro–Galperin and the all-action form of the policy-gradient theorem. Its generic use is already published (VinePPO, C3, BPO). The piece I did not find covered is the forced answer-now twin at the look/stop decision, where the matched difference is at once the value of computation and the exact gradient coefficient, with the task reward untouched. Whether that piece is worth building depends on one fact not yet established: where that decision sits in the token stream.

## Sources

Fetched this session:

- Team-GRPO https://arxiv.org/html/2611.02404v1 · TIPS https://arxiv.org/html/2603.22293v1 · PGPO https://arxiv.org/abs/2609.02236 · VLM-PBRS https://arxiv.org/abs/2606.27180
- GiGPO https://arxiv.org/html/2505.10978v3 · RTMC https://arxiv.org/html/2604.11037v1 · C3 https://arxiv.org/html/2603.06859v4 · OTB https://arxiv.org/html/2602.07078v2 · VinePPO https://arxiv.org/html/2410.01679
- ReBel https://arxiv.org/html/2605.20061v1 · Self-Locking/AReW https://arxiv.org/html/2603.12109v2 · LQET https://arxiv.org/html/2610.13008v2 · Forecast-Dojo https://arxiv.org/html/2609.28876v2 · ANTE https://arxiv.org/html/2610.15368v1
- OPO https://arxiv.org/html/2611.04943v1 · FC-SWE https://arxiv.org/html/2610.07898v1 · RLEF https://arxiv.org/html/2410.02089v2 · search-agent study https://arxiv.org/html/2605.27881v2 · Tucker et al. https://proceedings.mlr.press/v80/tucker18a.html
- BPO https://arxiv.org/html/2607.14171 · Tree-GRPO https://arxiv.org/html/2509.21240 · BranPO https://arxiv.org/html/2602.03719 · IGRPO https://arxiv.org/html/2607.06223 · ARPO notes https://en.papernotes.org/ICLR2026/llm_evaluation/agentic_reinforced_policy_optimization/ · SSA https://neurips.cc/virtual/2026/poster/152187
- MED https://arxiv.org/html/2602.01334v2 · ToolGate https://arxiv.org/html/2606.03054 · AdaptVision https://arxiv.org/html/2512.03794v2 · Illusion https://aclanthology.org/2026.findings-emnlp.728/
- Ng et al. https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf · Monderer–Shapley https://people.csail.mit.edu/jrennie/trg/papers/monderer-potential-96.pdf · Sutton et al. https://proceedings.neurips.cc/paper/1999/file/464d828b85b0bed98e80ade0a5c43b0f-Paper.pdf · Tesauro–Galperin https://proceedings.neurips.cc/paper/1996/hash/996009f2374006606f4c0b0fda878af1-Abstract.html
