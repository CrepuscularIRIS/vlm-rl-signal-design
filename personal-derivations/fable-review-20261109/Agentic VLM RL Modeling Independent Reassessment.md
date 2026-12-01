# Agentic/VLM RL Modeling: Independent Reassessment

Nov 9, 2026 · @ling

## Bottom line

Stop modifying the potential construction. Keep it as a design constraint and build the method around a different object: the look-or-stop decision, treated as an enumerable gate with real paired continuations.

- **Primary: the enumerated, stratified gate.** At each turn boundary the agent either answers or looks again. Force both arms, read the gate probability from the model, and use the all-action form of the policy gradient at that one node. This targets exploration, keeps the task reward, and adds no parameters, critic or judge.
- **Backup: nested replicate continuations at observation boundaries.** Sample several answers from one crop, credit the crop with their mean, and size the replication with the two-stage sampling law. This targets credit noise. It is mechanically close to Tree-GRPO, VinePPO and C3, so its increment is the allocation law and a go/no-go diagnostic.
- **Third: a provenance ledger as harness and instrument.** For crops, provenance is exact and free. It has no low-cost verifiable training target yet, so it is not a credit component.
- **Potential-based methods:** every telescoping potential is a pre-action baseline. Turn-level potentials (TIPS) and group-estimated potentials (PGPO) already exist. A state potential cannot compare actions, which is the missing piece.

Three limits on this report. I had no access to your code, configuration or trajectories, so every claim about your system is conditional. One lead, OPO (arXiv 2611.04943, Learning Where to Look), could not be read. By its title it is the closest neighbor to the primary direction, so read it before investing there. Classical sources were mostly recalled, not re-read; Appendix C records the depth for each.

## 1. What remains worth doing with potential-based methods

Very little as a standalone method. A potential can enter a policy-gradient update in only two ways, and both are already occupied.

**Shaping regime.** You add the potential difference and keep the trajectory's own return. With zero terminal potential and no discount, the return-to-go becomes the original minus the potential at the pre-action history.

```latex
G'_t = G_t - \Phi(h_t)
```

The expected gradient is preserved, which is stronger than Ng, Harada and Russell's optimal-set result. The information about the action is unchanged: it is still the trajectory's own return. Only variance moves. TIPS states this itself in its Eq. 2.

**Bootstrapping regime.** You replace the trajectory's own return with the potential at the successor history. Now the signal does depend on where the action led. The expected gradient is preserved only if the potential equals the true value at successors. The residual is

```latex
\mathbb{E}\big[s_t\, e(h_{t+1})\big], \qquad e = \widehat\Phi - V^\pi
```

This is a critic, not a shaping term. PGPO sits here and says so: its method section states that it uses empirical potentials as a training signal, not as a reward transformation with PBRS-style invariance.

### The five-way classification

| Class | What falls in it | Basis |
| --- | --- | --- |
| Restatement of classical theory | G01 on separable rewards. The relative utility is a team term plus a dummy term, and the dummy term is the leave-one-out baseline. G02 applied to complete returns, which cancels after centering. | Appendix A, items A and B |
| Useful design constraint, not a method | The telescoping test: if a proposed credit reduces to the return minus a function of the pre-action history, it is a baseline and adds no action information. Leave-one-out validity. | Section 4, both directions use it |
| Substantially covered | Turn-level potential differences ([TIPS](https://arxiv.org/abs/2603.22293)). Group-estimated state potentials and their differences ([PGPO](https://arxiv.org/abs/2609.02236)). Anchor-state step groups ([GiGPO](https://arxiv.org/abs/2505.10978)). Engineered signatures on rollout trees ([RTMC](https://arxiv.org/abs/2604.11037)). Belief grouping ([ReBel](https://arxiv.org/abs/2605.20061)). Shared-policy groups with group-dependent rewards ([Team-GRPO](https://arxiv.org/abs/2611.02404)). | Appendix B |
| Unresolved, computable, but small | A leave-one-out kernel baseline keyed on crop geometry. Any leave-one-out weighting preserves the mean, so the kernel is purely a variance choice. Also the bias of self-inclusive group potentials, which shrink each state by a factor that depends on its visit count. | Appendix A, items B and E |
| Needs a different object | Comparing actions at a decision. A state potential is action-independent by construction. That is why it preserves the gradient, and why it cannot say whether to look again. | Section 4.1 |

### The most plausible increment

The one potential with decision meaning is the stop value: the probability of a correct answer if the agent answers now. TIPS uses its log-likelihood proxy. Section 4.1 shows that a stop-value baseline is exactly half of a paired look-versus-stop comparison. The missing half is a forced look when the policy would have stopped. That half is what a potential cannot supply, and it is where I would put the work.

## 2. Diagnosis

My leading hypothesis is that credit noise is not the binding constraint. The more likely one is a support problem at the look-or-stop decision, coupled to weak use of what the look returns. This ordering comes from theory and cross-domain papers. None of it is confirmed for your project, and each row names the measurement that would demote it.

| Rank | Hypothesis | Why it ranks here | What would lower its priority |
| --- | --- | --- | --- |
| 1 | Exploration support at the gate, coupled to evidence use. Looking pays only through the reader, and the reader learns only when looks happen. | The product structure in your own three-path world gates each gradient by the other factor. [Pixel Reasoner](https://arxiv.org/abs/2505.15966) reports this as a learning trap in visual zoom agents. [Self-Locking](https://arxiv.org/abs/2603.12109) reports the same coupling for active-reasoning agents. | Gate probability stays between roughly 0.2 and 0.8 across training, and the paired difference between forced-look and forced-stop returns is already clearly positive. |
| 2 | Visual reading failure. The right crop arrives and the model still misreads it. | No estimator fixes this. It also produces hypothesis 1 as a symptom, because looking then has no value to learn. | Accuracy with an oracle crop is far above accuracy with no crop. |
| 3 | Verifier or objective mismatch. | It sets the noise floor for everything else and is the cheapest to check. | A manual audit of about 50 scored samples finds label errors under a few percent. |
| 4 | Failed state updates across turns. A later observation is ignored or an early misreading persists. | Only matters with two or more looks. [RLEF](https://arxiv.org/abs/2410.02089) shows feedback use is trainable but not automatic. | Swapping the second observation for a mismatched one changes the answer distribution as much as it should. |
| 5 | Credit noise from trajectory-level advantages. | A [controlled search-agent comparison](https://arxiv.org/abs/2605.27881) finds outcome-only reward competitive or better in most settings, and that process-level credit can over-correct. The reported gains for step-level credit come from 15- to 50-step environments (GiGPO, PGPO). | It should be raised, not lowered, if the between-crop share of return variance is small on tasks with three or more turns (Section 4.2). |
| 6 | Harness limits: crop resolution, upscaling, context truncation. | Structural. If a crop does not deliver more pixels per object to the model, no policy can benefit from it. | A direct check that the model's input after a crop has higher effective resolution on the target region. |

### What is supported and what is not

- **Supported by theory.** A mean-preserving credit method cannot fix a plateau where the expected gradient is itself small. It can only reduce noise around that small gradient. In the gate world of Section 4.1, the on-policy signal-to-noise ratio for the gate falls with the square root of the look probability.
- **Supported by cross-domain papers.** The trap exists in visual zoom agents and search agents. Process credit is not reliably better than outcome reward at short horizons.
- **Needs your trajectories.** The gate probabilities, the paired look-versus-stop difference, the oracle-crop gap, and the variance shares. Without them the ranking above is a prior.

## 3. Ranking

The 31 entries collapse into seven mechanism families. The top three are the gate, nested replicate continuations, and the provenance harness, in that order.

### Families

| Family | Members | Verdict |
| --- | --- | --- |
| A. Enumerated decision gate with real continuations | G10, G29, G30, with G07 and G08 as supporting pieces | **Primary** |
| B. Real-continuation credit | G03, G04, G05 | **Backup** |
| C. Observation consistency as harness and instrument | G13, G14, G15, G23, G24, G28, G12 | **Third** |
| D. Potentials and baselines | G01, G02, G25 | Analytical tool |
| E. Learned proxies | G06, G17, G18, G19, G31, and G07 outside the gate | Reserve |
| F. Decision-value theory | G11, G16, G27, G09 | Analytical tool |
| G. Geometry and surrogates | G20, G21, G22 | Reserve or rejected |

### Comparison of the leading four

| Criterion | A. Gate | B. Nested replicates | C. Ledger harness | D. Potentials |
| --- | --- | --- | --- | --- |
| Difficulty addressed | Exploration: when looking is worth it, when to stop | Credit noise from continuation randomness | Observation consistency | Variance only |
| Information source | Real returns from both arms of one decision | Real returns from sibling continuations | Tool metadata, exact for crops | Own return, or a group or teacher estimate |
| Oracle dependence | None | None | Semantic edges need a judge | Teacher model or state matching |
| Mathematical increment | Medium. Allocation law that is independent of the gate probability, plus a restart-weighted objective | Low to medium. Allocation law and a variance-share diagnostic | Low as mathematics | Low |
| Distance from nearest neighbors | Medium. Bonuses change the reward; C3 and Tree-GRPO do not stratify a decision | Small. Tree-GRPO, VinePPO, C3 are the same mechanism | Medium. LQET is supervised and assumes provenance is supplied | Small. TIPS and PGPO cover it |
| Added cost | No parameters. Group reallocated, not enlarged. Cost bounded by half a group of forced looks | No parameters. Extra short answers that share a cached prefix | No training cost. Context overhead | None to about 12% extra compute (TIPS figure) |
| Strongest simple control | GRPO with a tool-use bonus | Flat GRPO with a larger group at equal tokens | Same agent without the ledger | A learned critic |
| What changes under the original reward | Level I: estimator only. Level II: state weighting, declared as an objective change | Estimator only | Nothing in the objective | Estimator only |
| Confidence | Medium | Medium on correctness, low on size of gain | Low | High that the increment is small |

### Top 3, primary and backup

1. **Primary: A.** It is the only family that acts on the leading hypothesis, and it meets every stated preference.
2. **Backup: B.** It is correct and cheap, and its diagnostic tells you whether any credit method can help. Its novelty is thin.
3. **Third: C.** Useful now as an instrument. Not a training signal until a verifiable target exists.

The unknown most likely to reorder this is where the look-or-stop decision sits in your token stream. If the model reasons first and the decision is spread across that reasoning, the gate probability is not a single readable number and family A needs a format change. In that case B moves to first.

### How verification changed my ranking

Before reading the leads, I would have put identical-prefix continuations first. Three things moved it. [Tree-GRPO](https://arxiv.org/abs/2509.21240) (ICLR 2026), [C3](https://arxiv.org/abs/2603.06859), RTMC and PGPO already occupy that mechanism for tool agents and agent teams. The controlled search-agent study weakens the case that credit is the bottleneck at short horizons. Pixel Reasoner, Self-Locking and [AdaTooler-V](https://arxiv.org/abs/2512.16918) show that the look decision is the recognized failure point, and that the fixes I verified change the reward or reweight advantages instead of changing what is sampled.

### Role of each candidate

| ID | Role | One-line reason |
| --- | --- | --- |
| G01 | Analytical tool | Team term plus dummy term. The dummy is the leave-one-out baseline. No new constraint on separable rewards |
| G02 | Analytical tool | The telescoping test for whether a credit is only a baseline |
| G03 | Component | Matched-condition comparison is the principle behind both A and B |
| G04 | Component | Leave-one-out is what makes group baselines exactly valid |
| G05 | Component | The conditional value is the estimation target of B |
| G06 | Rejected restricted version | Pathwise sums to the return do not make a valid local credit; needs a learned predictor |
| G07 | Component at the gate only | At a two-way gate it equals a baseline. Rejected as a general method for free-form actions |
| G08 | Analytical tool | Fixes segmentation: a turn is an option, the gate is its termination |
| G09 | Reserve | Needs cumulative branch values that only gate data can supply |
| G10 | Main direction | The paired gate difference is the value of computation |
| G11 | Analytical tool | Defines discriminating observations; likelihoods unknown |
| G12 | Analytical tool | Names the information state; no computable filter here |
| G13 | Component of C | Crop provenance is exact from geometry |
| G14 | Component of C | Support and retraction bookkeeping; not a truth signal |
| G15 | Component of C | Containment and overlap give cross-view constraints and a state key |
| G16 | Analytical tool | Stop rule folds into G10. Abstention would change the objective |
| G17 | Reserve | Correct warning against merging states on a scalar value |
| G18 | Rejected as actor signal | Rewarding forecast improvement can pay for being wrong first. Instrument only |
| G19 | Reserve | Predictive quality is not causal action value |
| G20 | Rejected restricted version | Tools stay non-differentiable; surrogate bias unresolved |
| G21 | Reserve | One possible use: a Fisher-normalized step for the gate |
| G22 | Analytical tool | The checklist question: does this auxiliary signal change the objective |
| G23 | Component of C | Intervention probes separate selection from effect |
| G24 | Component of C | Access, decodability and use are separate checks |
| G25 | Negative control only | Refuted. Centering an arbitrary proxy changes the objective |
| G26 | Teaching only | No mechanism follows from the analogies |
| G27 | Analytical tool | A zoomed crop dominates the downsampled view of the same region. Not an algorithm |
| G28 | Analytical tool | Edge types for the ledger |
| G29 | Main direction | The router over a two-plan menu, hosted in the model's own gate token |
| G30 | Main direction | The paired actual-return gradient is the estimator |
| G31 | Reserve | Changes the optimization path; no matched-condition data yet |

### Groundedness of the primary

| Question | Answer |
| --- | --- |
| Are the premises consistent with the actual system? | Unverified. Requires the turn format and whether forced continuations are well-formed |
| Is the missing path genuinely absent? | Partly verified. I found reward bonuses and offline tool-benefit scores, not an online gate-stratified estimator. My search was narrow, so absence is not established |
| Does comparable literature support the mechanism? | Yes for the problem (learning trap, self-locking). Yes for real continuations being unbiased (C3). Not yet for this estimator |
| Can alternative explanations be distinguished? | Yes. The paired difference separates no-need, reader failure and a true trap (Section 4.1, test) |
| How much behavior can it structurally affect? | The look-or-stop decision at every turn, and under Level II how much the reader trains on looked states. It does not improve where to look |

## 4. The best two directions, re-derived

The two directions address different difficulties and should stay separate. The first is about exploration at one decision. The second is about credit noise after that decision. All numbers below are teaching constructions that I computed for this report. They are not results from your project.

### 4.1 Primary: the enumerated, stratified gate

**1. Classical problem and sources.** Three anchors, each used for one step.

- [Sutton, McAllester, Singh and Mansour](https://papers.nips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html), NIPS 12 (1999). Their Theorem 1 states the policy gradient as a sum over all actions of the probability gradient times the action value. Sampling the action is a later Monte Carlo step, not part of the theorem. Reading scope: recalled, not re-read.
- [Kearns, Mansour and Ng](https://papers.nips.cc/paper/1999/hash/4f398cb9d6bc79ae567298335b51ba8a-Abstract.html), NIPS 12 (1999). Their trajectory trees branch on every action at a node so one set of rollouts evaluates many strategies. Reading scope: abstract and opening pages this session; construction recalled.
- [Kakade and Langford](https://mlanthology.org/icml/2002/kakade2002icml-approximately/), ICML 2002. They show on-policy gradients can fail to improve efficiently because rarely visited states carry no weight, and they introduce a restart distribution to fix it. Reading scope: abstract, introduction and the restart definition this session; the performance-difference lemma and bound recalled.

**2. A two-step world.** At history h the agent either stops and answers (success probability 0.5) or looks and then reads (success probability q, the reader's skill). Let the look probability be pi\_1.

```latex
J = (1-\pi_1)\cdot 0.5 + \pi_1\, q
```

The naive failure: start at a look probability of 0.5 with a weak reader, q = 0.1. Looking is worse than stopping, so the gradient pushes pi\_1 down. The reader only learns at rate pi\_1, so it learns ever more slowly. Under exact expected gradients with step size 1, reaching J of 0.85 takes 210 steps and pi\_1 bottoms out at 0.066. Sampling noise makes this worse: at pi\_1 = 0.02 and a group of 8, 85% of groups contain no look at all.

**3. Derivation.** Let g be the gate (0 stop, 1 look), Q\_g(h) the expected return given the arm, and S the sum of scores of every later policy choice in that arm (crop coordinates, reasoning, answer). Information order: h, then g, then the rest. The value at h is a two-term sum, and the product rule gives three pieces.

```latex
\nabla V(h) = \underbrace{\nabla\pi_1\,\big(Q_1 - Q_0\big)}_{\text{gate term}}
 \;+\; \pi_1\,\mathbb{E}\big[R\,S \mid h, g{=}1\big]
 \;+\; \pi_0\,\mathbb{E}\big[R\,S \mid h, g{=}0\big]
```

Assumptions used here: the reward and tools do not depend on the parameters, and the gate is a distinct policy choice whose probability can be read.

Now force n\_1 looks and n\_0 stops instead of sampling the gate. Use leave-one-out baselines inside each arm.

```latex
\widehat g = \nabla\pi_1\,\big(\bar R_1 - \bar R_0\big)
 + \frac{\pi_1}{n_1}\sum_{i \in \text{look}} \big(R_i - b_{-i}\big) S_i
 + \frac{\pi_0}{n_0}\sum_{j \in \text{stop}} \big(R_j - b_{-j}\big) S_j
```

This is unbiased for the gradient at h. It needs one more assumption: a forced arm continues exactly as the policy would have, given that arm. The gate term contains no score-function noise. In the gate's logit coordinate its variance is

```latex
\mathrm{Var}_{\text{strat}} = \pi_1^2\pi_0^2\left(\frac{\sigma_1^2}{n_1} + \frac{\sigma_0^2}{n_0}\right),
\qquad
\mathrm{Var}_{\text{on-policy}} = \frac{\pi_1\pi_0\,\big(\pi_0\sigma_1^2 + \pi_1\sigma_0^2\big)}{n}
```

where the on-policy figure already uses the best possible baseline. Dividing the true gate gradient by the standard deviations gives the signal-to-noise ratios.

```latex
\mathrm{SNR}_{\text{on-policy}} = \frac{\sqrt{n\,\pi_1\pi_0}\,\lvert Q_1 - Q_0\rvert}{\sqrt{\pi_0\sigma_1^2 + \pi_1\sigma_0^2}},
\qquad
\mathrm{SNR}_{\text{strat}} = \frac{\lvert Q_1 - Q_0\rvert}{\sqrt{\sigma_1^2/n_1 + \sigma_0^2/n_0}}
```

The on-policy ratio falls to zero with the square root of pi\_1. The stratified ratio does not contain pi\_1. With arm costs c\_1 and c\_0 and a fixed budget, the allocation that minimizes the gate variance is

```latex
\frac{n_1}{n_0} = \frac{\sigma_1}{\sigma_0}\sqrt{\frac{c_0}{c_1}}
```

This is Neyman's allocation with costs. It does not depend on the gate probability. On-policy sampling sets the ratio to pi\_1 over pi\_0, so it is cost-optimal only where those two happen to agree. That is the self-locking trap restated as a misallocation of comparisons.

A worked check with look success 0.7, stop success 0.5 and a group of 8. The first two rows are simulated; the last two are from the formulas.

| Look probability | 0.5 | 0.2 | 0.1 | 0.02 |
| --- | --- | --- | --- | --- |
| Gate SNR, on-policy with leave-one-out | 0.55 | 0.44 | 0.32 | 0.15 |
| Gate SNR, 4 forced looks and 4 forced stops | 0.59 | 0.59 | 0.59 | 0.59 |
| Groups with no look at all | 0.4% | 17% | 43% | 85% |
| Cost-efficiency gain when a look costs 3 stops | 1.1x | 1.1x | 1.7x | 6.7x |

The gain is symmetric: at a look probability of 0.9 it is 4.6x, because the cheap arm is then the rare one.

**Two honest limits on this derivation.** First, at a two-way gate the enumerated estimator is samplewise equal to ordinary REINFORCE with one particular baseline (Appendix A, item D). The gain comes from the sampling design, not from a control variate. Second, the allocation above minimizes the gate term alone. If you minimize the summed variance of all three terms, the optimum drifts back toward on-policy sampling as pi\_1 shrinks, because the true gate gradient is then tiny. Level I therefore measures a small gradient accurately. It does not by itself make the policy leave the trap faster.

**Level II: restart weighting.** To change the dynamics you must change the update, and that is an objective change. Replace the weights pi\_1 and pi\_0 on the two downstream terms with fixed restart weights, for example one half each. The reader then trains on looked states at a rate that does not depend on how often the policy looks. In the two-step world, steps to reach J of 0.85:

| Initial reader skill q | 0.4 | 0.3 | 0.2 | 0.1 |
| --- | --- | --- | --- | --- |
| On-policy weighting | 31 | 38 | 53 | 210 |
| Restart weighting | 34 | 39 | 48 | 70 |

Restart weighting helps only when the trap is deep, and costs slightly when it is not. The classical guarantee is the performance-difference lemma for finite horizons.

```latex
J(\pi') - J(\pi) = \sum_t \mathbb{E}_{h_t \sim \pi'}\Big[\sum_a \big(\pi'(a \mid h_t) - \pi(a \mid h_t)\big)\, Q^{\pi}(h_t, a)\Big]
```

Improvement measured under the restart distribution transfers to the true objective up to a mismatch factor. For a uniform restart over one two-way gate that factor is at most 2. For k nested gates it is 2 to the k, so keep the stratification shallow.

**4. Strength of each conclusion.**

| Claim | Strength |
| --- | --- |
| Three-term decomposition of the gradient at the gate | Identity |
| Level I estimator equals the original gradient in expectation | Mean preservation, given valid forced continuations and a readable gate probability |
| Allocation ratio independent of the gate probability | Optimum of a stated criterion (gate-term variance at fixed cost) |
| Level II keeps the same optimal policies | Optimal-set preservation only if one policy can be optimal at every history at once. Not gradient preservation |
| Level II transfer to the true objective | Error bound with mismatch factor 2 per gate |
| Either level improves the trained VLM | Empirical hypothesis |

**5. Where proxies introduce error.**

- **Forcing after the decision is already made.** If the model reasons first and concludes it can answer, forcing a look token gives a confused continuation. The look return is then biased low, the paired difference turns negative, and the estimator reinforces the trap it was meant to measure.
- **Misread gate probability.** If the decision is spread across reasoning tokens, the probability of the first tool token is not the gate probability. The weights are then wrong and Level I is biased.
- **Level II without realizability.** The reader and the direct answerer share parameters. Training hard on forced looks for questions where a crop destroys needed context can lower direct-answer accuracy. The restart optimum then differs from the true optimum.
- **Normalization across arms.** Dividing by a standard deviation pooled over both arms rescales the gate term by a random factor that depends on the outcomes.

**6. Minimal algorithm.**

```text
Inputs:  task x with image; policy pi_theta; group size G; restart weights (mu_1, mu_0) or None
Data:    existing rollout machinery only; terminal task reward R
Trained: the policy itself. No new parameters.

1. At the first turn boundary h_0, read p = pi_theta(look | h_0) from the gate token.
2. Force G/2 trajectories to look and G/2 to stop. Continue each to the end. Record R.
3. gate_signal = mean(R | look) - mean(R | stop)           # detached scalar
4. For each trajectory i, A_i = R_i - leave-one-out mean of its own arm.
5. w_look, w_stop = (p, 1-p) for Level I, or (mu_1, mu_0) for Level II. Both detached.
6. Loss to ascend:
      gate_signal * pi_theta(look | h_0)
    + w_look * mean_i[ A_i * log-prob of trajectory i after the gate ]
    + w_stop * mean_j[ A_j * log-prob of trajectory j after the gate ]
7. Log p, gate_signal, per-arm variance and per-arm token cost for every task.
Output: updated policy; a per-task record of the paired difference.
```

The signal enters at one place: the gate token's probability. Everything after the gate is ordinary group-relative training inside an arm.

**7. Differences from the strongest simple method and nearest neighbors.**

- **GRPO with a tool-use bonus** (Pixel Reasoner's curiosity term) is the strongest simple control. It changes the reward. This estimator leaves the reward alone and changes which trajectories are sampled.
- **AdaTooler-V** scales reward by a tool-benefit score computed offline with a larger reference model, eight runs with and eight without tools. This uses the same paired quantity, measured online with the policy itself, and puts it in the estimator instead of the reward.
- **C3** substitutes one message at a decision point and continues. At a two-way gate with both alternatives forced, Level I reduces to C3's credit for that node. C3 samples alternatives for agent teams and adds continuations; this enumerates a two-way decision and reallocates the existing group.
- **Tree-GRPO** shares prefixes among agent steps. Its abstract describes no stratification over a decision and no restart weighting.
- **TIPS** supplies the stop-value half as a potential. It never forces the other arm.
- **Acknowledged reduction.** Level I is stratified sampling plus the all-action gradient at one node. The contribution would be the interface for tool agents, the allocation law, and the restart weighting. I did not find this combination, but my search was narrow.

**8. Minimal discriminating test, no training.** Take one checkpoint and 200 tasks. For each, run 4 forced looks and 4 forced stops and record the gate probability, the paired difference, the per-arm variances and the per-arm token costs. That is 1,600 rollouts, half of them short.

- Gate probability mostly between 0.3 and 0.7: on-policy sampling is already near the efficient allocation. Drop the primary.
- Gate lopsided and paired difference clearly positive: a trap that Level I measures and Level II can address.
- Gate lopsided and paired difference near zero even with an oracle crop: the reader is the problem. No estimator helps; go to hypothesis 2 in Section 2.

### 4.2 Backup: nested replicate continuations at observation boundaries

**1. Classical problem and sources.** The problem is estimating a group mean when each unit is expensive to reach and cheap to re-measure. The object is two-stage sampling with its optimal subsample size, from Neyman (Journal of the Royal Statistical Society, 1934) and Cochran's survey-sampling treatment. The conditional-averaging step is Rao-Blackwell. In reinforcement learning the same construction appears as the trajectory trees of Kearns, Mansour and Ng (NIPS 1999). The baseline analysis follows Greensmith, Bartlett and Baxter (JMLR 2004). Reading scope: all recalled, none re-read this session, apart from the Kearns opening pages.

**2. A two-step world.** The agent picks a crop c, then answers. Crop c leads to a correct answer with probability q(c). Split the return variance into a between-crop part and a within-crop part.

```latex
\sigma_b^2 = \mathrm{Var}_c\big[q(c)\big], \qquad \sigma_w^2 = \mathbb{E}_c\big[q(c)\,(1-q(c))\big]
```

Take a between-crop variance of 0.09 and a within-crop variance of 0.16. The naive failure: with one answer per crop, the crop tokens are credited with a signal in which 64% of the variance is answer luck. A good crop followed by one unlucky answer is penalized, which is your first stated difficulty.

**3. Derivation.** Sample K answers from each crop, sharing the cached prefix. Information order: h\_0, crop, observation, K independent answers. Because the crop tool is deterministic, the observation adds no randomness, so the value after the crop equals the action value of the crop. The replicate mean estimates that Doob value directly.

```latex
\widehat Q(c_i) = \frac{1}{K}\sum_{k=1}^{K} R_{ik}
```

Crop tokens are credited against the other crops. Answer tokens are credited against their own siblings.

```latex
\widehat g = \frac{1}{G}\sum_i s(c_i)\Big(\widehat Q(c_i) - \tfrac{1}{G-1}\sum_{j \ne i}\widehat Q(c_j)\Big)
 + \frac{1}{GK}\sum_{i,k} s(\text{ans}_{ik})\Big(R_{ik} - \tfrac{1}{K-1}\sum_{l \ne k} R_{il}\Big)
```

Both baselines are independent of the action they are paired with, given its history. Crops are independent given h\_0, and sibling answers are independent given the crop. So the estimator is unbiased at both levels. The variance of one crop's credit and the cost of obtaining it are

```latex
\mathrm{Var}\big[\widehat Q(c_i)\big] = \sigma_b^2 + \frac{\sigma_w^2}{K}, \qquad \text{cost} = c_1 + K c_2
```

where c\_1 is the cost of a new prefix (crop plus its image tokens) and c\_2 the cost of one more answer. Minimizing variance times cost gives the classical subsample size.

```latex
K^{*} = \sqrt{\frac{c_1\,\sigma_w^2}{c_2\,\sigma_b^2}}
```

For the example variances:

| Prefix cost over answer cost | 1 | 4 | 20 |
| --- | --- | --- | --- |
| Best K | 1.3 | 2.7 | 6.0 |
| Efficiency gain over one answer per crop | 1.02x | 1.25x | 1.73x |

The gain is modest unless prefixes are much more expensive than answers. That may hold for crops, where the prefix carries the image tokens, but I have not seen your token counts.

**The go/no-go number.** The between-crop share of variance decides whether any credit method can help crop tokens.

```latex
\rho = \frac{\sigma_b^2}{\sigma_b^2 + \sigma_w^2}
```

In the example it is 0.36. Near 1, returns are already determined by the crop, flat GRPO credits crops correctly, and no credit method adds anything. Near 0, replication removes a lot of noise, but the crop choice then barely matters to the outcome. The useful range is the middle.

**4. Strength of each conclusion.**

| Claim | Strength |
| --- | --- |
| Deterministic tool implies no observation innovation | Identity |
| Two-level estimator equals the original gradient in expectation | Mean preservation, exact with leave-one-out and true shared prefixes |
| Subsample size formula | Optimum of variance times cost, assuming a common within-crop variance |
| Variance share predicts whether credit methods help | Empirical hypothesis with a clear null |
| Replication improves training | Empirical hypothesis |

**5. Where proxies introduce error.**

- **Matching instead of sharing.** If siblings are found by matching observations instead of branching from one prefix, different histories are pooled. Your own example applies: two histories with action values (1, 0) and (0, 1) share a scalar value of 0.5, and pooling them yields a comparison with no meaning. PGPO's key is the current observation only and excludes history, so it is exposed to this.
- **Self-inclusive means.** Including a sample in its own baseline shrinks its credit by a factor that depends on group size (Appendix A, item E).
- **Discounting.** GiGPO and PGPO discount step returns by 0.95. That adds a preference for shorter successful paths, which is an objective change.
- **Small-K normalization.** Dividing by a sibling standard deviation at K of 3 or 4 rescales each crop's answer credit by an outcome-dependent factor.

**6. Minimal algorithm.**

```text
Inputs:  task x with image; policy pi_theta; G crops per task; K answers per crop
Data:    existing rollouts; terminal reward R; prefix cache
Trained: the policy itself. No new parameters.

1. From h_0, sample G first turns (reasoning plus crop). Execute each crop once.
2. From each post-crop history, sample K answers using the cached prefix. Score each.
3. Qhat_i = mean_k R_ik.
4. Crop-turn tokens of trajectory i get  Qhat_i - mean_{j != i} Qhat_j.
5. Answer tokens of (i, k) get           R_ik - mean_{l != k} R_il.
6. Log the between-crop and within-crop variance and the two token costs.
7. Set K for the next phase from the subsample-size formula.
Output: updated policy; variance shares per task type.
```

**7. Differences from the strongest simple method and nearest neighbors.**

- **Flat GRPO with a larger group at equal tokens** is the strongest simple control. Replication wins only if the efficiency gain in the table above exceeds 1 for your measured costs.
- **VinePPO** estimates values by re-sampling continuations from intermediate states of reasoning chains. **Tree-GRPO** shares prefixes among agent steps and uses within-tree relative advantages. **C3** continues from substituted messages. This direction is the same mechanism. It reduces to them.
- **What is added:** the branch point is fixed at the observation boundary where the cached prefix is longest, K is set by a formula from two measured variances and two measured costs, and the variance share is reported as a decision number. That is a refinement, not a new mechanism, and I rank it accordingly.

**8. Minimal discriminating test, no training.** Take 100 tasks, 4 crops each, 4 answers per crop: 1,600 short answer generations on 400 cached prefixes. Compute the variance share and the cost ratio.

- Variance share above 0.8: stop. Credit refinement cannot help crop tokens.
- Best K below 1.5: stop. Flat groups are already efficient.
- Otherwise the formula gives the K to use and the expected gain.

### 4.3 Third: provenance ledger as harness and instrument

**What it is.** A small typed record per observation: source image, bounding box, scale, and which earlier observation it was cut from. For crops this is exact and free. It supports three probes with no semantic judge.

- **Idempotence.** Re-supplying identical pixels at identical resolution should not move the answer distribution.
- **Containment.** A reading taken from a crop inside an earlier crop refers to a region of the earlier one.
- **Swap.** Replacing an observation with a mismatched crop should change the answer if the observation was used.

**Why it is not primary.** The ledger tracks where evidence came from. It cannot tell which reading is true: a conflict does not identify the false premise, and a retraction is not a negation. Used as a reward it would change the objective, and the only positive training evidence I verified ([LQET](https://arxiv.org/abs/2610.13008)) is supervised, binary, and assumes the lineage is supplied. Its value today is diagnostic: the swap probe measures hypothesis 4 in Section 2, and the ledger gives family B a sound state key. Promote it only if those probes show that state updates, not the gate, are failing.

## 5. One next step

Derive by hand the gate estimator for your actual turn format, at the first turn boundary.

- **Node.** The history h\_0 after the task and image, before the model's first turn.
- **Object.** The probability that this turn ends in a tool call instead of an answer. Decide whether it is one readable token probability or a marginal over the reasoning that precedes the tool token.
- **Error.** If it is a marginal, write the bias of treating the first tool token's probability as the gate probability, and the bias of forcing a look after reasoning that concluded otherwise.
- **Compensation.** If it is a marginal, the gate term needs a score term for the reasoning tokens. Write that term and see whether it brings back the noise that enumeration removed.

Once this is resolved, three decisions follow. If the gate is one token, or can be made one by a decision-first turn format, Level I is exact and the 1,600-rollout test in Section 4.1 can run. If it cannot, the primary needs a harness change and the backup moves first. Either way, the derivation tells you whether forced arms are valid samples, which the backup's replication also depends on at later turns.

### Should you keep modifying a potential-based construction?

No. Retain it as a design constraint and develop the method around the gate. A potential over histories is action-independent by construction. In the shaping regime that is exactly why it preserves the gradient, and exactly why it adds no information about which action was better. In the bootstrapping regime it does add information, but then it is a critic that is unbiased only when it equals the true value, and PGPO, GiGPO, RTMC and TIPS already occupy that ground for agents. The group-game potential adds nothing on separable rewards, and Team-GRPO has settled the group-dependent case. What none of these can express is a comparison between two real conditional values at one decision. For a visual tool agent the decision that matters most, and that current work patches by altering the reward, is whether to look again or answer. The classical objects that fit it are the all-action policy gradient, trajectory trees and the restart distribution. They ask for nothing your setup lacks: tools that can be replayed for free, a decision with two outcomes, and the terminal reward you already have. The potential still earns its place as the test every proposed credit must pass: if it telescopes to the return minus a function of the past, it is a baseline, and you should ask what its real content is before building on it.

## Appendix A. Derivation audit of items A to H

None of the eight derivations is wrong. Five need a missing condition or a sharper statement. I re-ran every numerical example; all figures in your brief reproduce.

### A. Group to game: correct, and a restatement

- **The potential is exact.** The 2/3 example reproduces.
- **It decomposes into a team term and a dummy term.** Subtracting the potential from the utility leaves a term the player cannot affect.

```latex
u_i - \Psi = -\sum_{j \ne i} R_j
```

That dummy term is the leave-one-out baseline up to scale. So in game language, a baseline is a dummy game. This answers your question 1: on separable rewards the game view supplies no new constraint, local information or algorithm.

- **Shared parameters (your question 2).** With independent trajectories from one policy, the score-weighted utilities sum to the gradient of the expected potential.

```latex
\sum_i \mathbb{E}\big[u_i\, s_i\big] = (G-1)\,\nabla J = \nabla\,\mathbb{E}[\Psi]
```

This is the same fact as the (G-1)/G factor in item E. The unilateral-deviation picture adds nothing beyond it.

- **Missing condition.** With standard-deviation normalization the game is only an ordinal potential game. The derivative of a z-score in its own return is non-negative but not constant.

```latex
\frac{\partial z_i}{\partial R_i} = \frac{(G-1) - z_i^2}{G\,\sigma} \;\ge\; 0
```

- **Group-dependent rewards (your question 3).** Your gradient expression is correct. Team-GRPO's abstract gives the precise coefficients: a group-relative baseline puts weight -1/(K-1) on a sample's effect on its groupmates, and the unbiased estimator of the group objective needs +1. That corrects a chosen group objective. It is not needed, and should not be imported, while your reward depends only on each trajectory.

### B. PBRS: correct, with four additions

1. **The property is stronger than stated.** For a pre-action, detached potential, the expected gradient is preserved, not only the optimal set.
2. **Terminal potential.** It must be zero at the actual termination step. Otherwise the objective becomes the return plus the terminal potential. TIPS sets it to zero explicitly.
3. **Self-inclusive group estimates are not a constant rescale.** A state visited once gets coefficient exactly 0. A state visited four times gets 3/4. The visit count depends on the policy, since loops create large groups. The summed update is therefore the gradient with states reweighted, not the gradient times a constant.
4. **Bootstrapped differences are not PBRS.** See Section 1. PGPO states this about its own method.

One observation from PGPO's appendix supports caution. When failures are scored -10 instead of 0, GiGPO's ALFWorld seen-task success falls from 90.2% to 50.5%. A baseline-centered, undiscounted estimator would be indifferent to that affine change. This is consistent with the discount and normalization in these step estimators changing the objective, though the paper does not isolate the cause.

### C. Doob: correct, with two sharpenings

- **The three-path table reproduces.** Both gradient components are 1/8, and setting every M\_1 to zero gives a first-step gradient of exactly 0.
- **Sharper error term.** For a frozen predictor that reads only the pre-action history, the earlier error is a valid baseline and drops out. The error that survives is only the post-action one.

```latex
\mathbb{E}\big[s_t\,(e_t - e_{t-1})\big] = \mathbb{E}\big[s_t\, e_t\big]
```

- **Observation innovation (your explicit question).** Split the increment into the action advantage and the observation innovation.

```latex
\Delta M_t = \big[Q(h_t,a_t) - V(h_t)\big] + \big[V(h_{t+1}) - Q(h_t,a_t)\big]
```

The second bracket has zero conditional mean given the history and action. Multiplied by the current score, an earlier score or a later score, its expectation is zero. Including it preserves the mean and adds variance; dropping it is a Rao-Blackwell step. For a deterministic tool such as a crop, it is identically zero.

- **Your closing question.** Three structures remain without true conditional values. Real continuations from a truly shared prefix are unbiased and cost extra generation at the branched nodes only. Repeated-state statistics are free, cover only recurring states, and are biased by merging. Finite-plan comparison is exact at an enumerable decision and covers only that decision.

### D. Action-dependent control variates: correct, not worth developing in general

- **All five variances reproduce:** 4/27, 0, 1/27, 16/27, and 2/27 for the best scalar baseline.
- **The Bernoulli equivalence, made explicit.** At a two-way decision the compensated estimator equals REINFORCE with this baseline, sample by sample.

```latex
b = \pi_0\, q_1 + \pi_1\, q_0
```

Note the crossed weights. This is why Section 4.1 claims its gain from sampling design and not from the control variate.

- **Assessment.** [Tucker et al.](https://proceedings.mlr.press/v80/tucker18a.html) (ICML 2018) found that learned action-dependent baselines did not reduce variance over state baselines on the tested benchmarks, and traced earlier gains to implementation deviations. For free-form tool calls the action support cannot be enumerated. Token-level enumeration is possible but needs a value head over the vocabulary, which is a critic. Keep D only at the gate.

### E. Group statistics: correct for fixed groups

The (G-1)/G relation holds for trajectory-level groups of fixed size. At anchor-state level the factor is random and state-dependent (item B.3).

| Option | Distribution it conditions on | Comparison support | Bias | Cost |
| --- | --- | --- | --- | --- |
| Real continuations from a fixed prefix | The true history | Exact, at branched nodes | None | Extra generations |
| Engineered signatures | The signature, not the history | The recurrence rate. PGPO reports 3.2% singleton actions in ALFWorld. Low for free-form crops unless keyed on geometry | Merging bias | None |
| Belief grouping | A belief the model wrote | Depends on granularity | The key is itself a policy output | Extra tokens |
| Prior smoothing | Unchanged | Nominal at singletons, supplied by the prior | Toward the prior | None |
| Symmetric pairwise statistics | Unchanged | Same as the group | None | None, and no new information |

### F. Exploration: correct, with one condition

The bound holds if the error bound is uniform and measured against the conditional mean given the compressed input, not against the value at the full history. The best achievable value must also be defined under the same budget. The 0.9 minus two calls at 0.05 example gives 0.8 as stated. Of your five candidate objects, the most promising is the two-plan router hosted in the model's own gate, with the paired difference as its value signal.

### G. Observation consistency: correct

The labels and nogoods in the example are right. For crops, the provenance and transformation layers are exact and free; the semantic and adoption layers are not. My answer to your role question is harness and instrument (Section 4.3).

### H. Reserve components: correct

The (1, 0) versus (0, 1) example is right and is the main argument against state merging on a scalar value. No corrections.

## Appendix B. Literature verification and overlap

Seventeen of the eighteen leads resolve to real papers and one could not be read. Three of the seventeen differ from the brief in version, content or setting. Three were read in full or near full, the rest at abstract level, so most overlap judgments are bounded by what an abstract can support. Dates and versions are from the arXiv abstract pages as fetched on 9 November 2026.

### Verification log

| Lead | Exact title and version | Depth read | Finding against the brief |
| --- | --- | --- | --- |
| 2611.02404 | [When Rewards Depend on the Group, GRPO Plays a Tournament](https://arxiv.org/abs/2611.02404), v1, 2 Nov 2026 | Abstract | Matches. Coefficients -1/(K-1) and +1. Evaluated on opinion and novelty benchmarks, not tool agents |
| 2603.22293 | [TIPS: Turn-level Information-Potential Reward Shaping for Search-Augmented LLMs](https://arxiv.org/abs/2603.22293), v1, 11 Mar 2026 | Main text and ablations. Proof appendix not read | Matches. Tied to PPO by the authors' own account. History-max variant scores 35.2 average EM against 40.9 for the plain variant and 37.3 for PPO. A different-backbone teacher drops the 7B model to about 29 to 30. Overhead about 12% FLOPs |
| 2609.02236 | [PGPO: Potential-Guided Policy Optimization for Multi-Turn Agentic Tasks](https://arxiv.org/abs/2609.02236), v1, 2 Sep 2026 | Full text and appendices | The paper itself disclaims PBRS invariance. Potentials are self-inclusive means of returns discounted at 0.95, keyed on the current observation only. A leave-one-out variant performs about the same. No bias or variance guarantee |
| 2505.10978 | [Group-in-Group Policy Optimization for LLM Agent Training](https://arxiv.org/abs/2505.10978), v3, 28 Oct 2025 | Main text and appendices C to E | Matches. Appendix E.3 has Sokoban and EZPoints with a 3B vision-language model. The unbiasedness appendix covers only the episode-level term with normalization off |
| 2604.11037 | [RTMC: Step-Level Credit Assignment via Rollout Trees](https://arxiv.org/abs/2604.11037), v1, 13 Apr 2026 | Abstract | Matches at abstract level. Prior smoothing and control-reward details not verified |
| 2605.20061 | [Rewarding Beliefs, Not Actions: Consistency-Guided Credit Assignment for Long-Horizon Agents](https://arxiv.org/abs/2605.20061), v1, 19 May 2026 | Abstract | Matches. Adds a belief-consistency signal, which is an auxiliary objective |
| 2603.12109 | [On Information Self-Locking in Reinforcement Learning for Active Reasoning of LLM agents](https://arxiv.org/abs/2603.12109), v2, 31 May 2026 | Abstract | Coupling claim matches. The fix uses directional critiques, an extra signal. The claim about reduced feedback use is not checkable from the abstract |
| 2610.13008 | [Provenance-Aware Belief Updating in Human-AI Feedback Loops](https://arxiv.org/abs/2610.13008), 9 Oct 2026 | Abstract | Matches. **Discrepancy:** the page lists only v1; your link names v2 |
| 2610.07898 | [FC-SWE: Failure-Conditioned RL for Long-Horizon Software Engineering Agents](https://arxiv.org/abs/2610.07898), v1, 6 Oct 2026 | Abstract | Matches |
| 2410.02089 | [RLEF: Grounding Code LLMs in Execution Feedback with Reinforcement Learning](https://arxiv.org/abs/2410.02089), v2, 18 Feb 2025 | Abstract | Topic matches. Replacement probes and the early-stopping confound not checkable from the abstract |
| 2610.15368 | [ANTE: Anticipate, Then Execute](https://arxiv.org/abs/2610.15368), v1, 11 Oct 2026 | Abstract | Matches |
| 2602.07078 | [The Optimal Token Baseline: Variance Reduction for Long-Horizon LLM-RL](https://arxiv.org/abs/2602.07078), v2, 21 Jun 2026 | Abstract | Matches |
| 2603.06859 | [The Trace Is the State: Exact Credit Assignment for LLM Agent Teams](https://arxiv.org/abs/2603.06859), v4, 7 Oct 2026 | Abstract | Matches. Trained result is for a 2-agent team |
| 2605.27881 | [Retrieval, Reward, and Training Protocols: What Matters in Training Search Agents?](https://arxiv.org/abs/2605.27881), v2, 29 May 2026 | Abstract | Matches, and is stronger than the brief: outcome reward competitive or better in most settings |
| 2609.28876 | [Forecast-Dojo](https://arxiv.org/abs/2609.28876), 24 Sep 2026 | Abstract | **Discrepancies:** only v1 is listed. The abstract describes a belief notebook carried between dates that lowers research cost without consistently improving forecasts. It does not mention a support ledger |
| tucker18a | [The Mirage of Action-Dependent Baselines in Reinforcement Learning](https://proceedings.mlr.press/v80/tucker18a.html), ICML 2018, PMLR 80:5015-5024 | Abstract | Matches |
| 2606.27180 | [Automating Potential-based Reward Shaping with Vision Language Model Guidance](https://arxiv.org/abs/2606.27180), v1, 25 Jun 2026 | Abstract | A robotics paper (Meta-World, Franka Kitchen). The potential is learned from a VLM's preferences over image pairs. Not a method for VLM agents and not a duplicate of your setting. No venue on the page |
| 2611.04943 | [Learning Where to Look: Observation Policy Optimization for Thinking with Images](https://arxiv.org/abs/2611.04943) | **Title only** | The page was rate-limited on six attempts. By title it is the closest neighbor to the primary direction. Read it before investing in Section 4.1 |

### Neighbors I added

| Work | Status | Why it matters |
| --- | --- | --- |
| [Tree Search for LLM Agent Reinforcement Learning](https://arxiv.org/abs/2509.21240) (Tree-GRPO), v2, 11 Oct 2025, [ICLR 2026](https://mlanthology.org/iclr/2026/ji2026iclr-tree/) | Abstract | Prefix-sharing trees over agent steps with outcome reward only. The nearest neighbor of the backup |
| [Pixel Reasoner](https://arxiv.org/abs/2505.15966), May 2025 | Excerpts of the paper text | Names the learning trap for visual zoom agents and fixes it with a curiosity bonus, which changes the reward |
| [AdaTooler-V](https://arxiv.org/abs/2512.16918), v2, Dec 2025, [Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.898.pdf) | Method section 3.3 excerpt | Uses a with-versus-without-tools accuracy gap from a 72B reference model to scale reward |
| HGPO, Hierarchy-of-Groups Policy Optimization, ICLR 2026 | Known only from PGPO's reference list and tables | A stronger anchor-grouping baseline than GiGPO in PGPO's comparison |
| VinePPO, arXiv 2410.01679 | Title from GiGPO's reference list; method recalled | Monte Carlo values from intermediate states of reasoning chains |

### Overlap matrix

| Work | Problem | Mathematical object | Signal source | Training entry | Property preserved | Extra budget | Relation to this report |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TIPS | Turn credit in search agents | Potential difference of a teacher's answer likelihood | Lagged copy of the policy scoring the gold answer | Shaped reward into PPO with a critic | Expected gradient, in the shaping regime | About 12% FLOPs | **Already equivalent** to the stop-value potential, in log space |
| PGPO | Credit inside failed trajectories | Difference of group-mean returns at matched observations | The rollout group itself | Extra advantage term | None claimed | Negligible | **Already equivalent** to group-estimated potentials |
| GiGPO | Step credit | Mean-centered return within anchor-state groups | The rollout group | Extra advantage term | Episode term only, without normalization | Negligible | **Already equivalent** to repeated-state statistics |
| RTMC | Step credit in coding | Per-node values on a signature-matched rollout tree | The rollout group | Advantage | Unverified | Unverified | **Unverified** beyond the abstract |
| C3 | Message credit in agent teams | Real continuation from a substituted message | Extra continuations | Advantage | Unbiased up to Monte Carlo error | Extra tokens, fewer than MAPPO by their count | **Related, not covered.** Same principle as both directions; no stratified decision, no single-agent tool setting |
| Tree-GRPO | Sparse supervision in agents | Prefix-sharing tree, within-tree relative advantage | The tree | Advantage | Not claimed in the abstract | Lower per rollout | **Related, mostly covers the backup.** No allocation law or variance-share diagnostic in the abstract |
| Team-GRPO | Group-dependent rewards | Difference-reward coefficient under a shared policy | The group | Baseline coefficient | Unbiased for the group objective | None | **Already equivalent** to the group game with externalities. Not applicable to separable task reward |
| AdaTooler-V | Blind tool use | Offline tool-benefit score | 72B reference model, 16 runs per query | Reward scale | None; reward changed | Offline annotation | **Related, not covered.** Same paired quantity, used offline and in the reward |
| Pixel Reasoner | Tool-use collapse | Conditional curiosity bonus | Usage-rate statistic | Reward | None; reward changed | None | **Related, not covered.** Same problem, objective-changing fix |
| OPO | Where to look | Unverified | Unverified | Unverified | Unverified | Unverified | **Unverified.** Highest overlap risk for the primary |

### The five overlap claims you asked to separate

1. **Classical PBRS exists.** Yes: Ng, Harada and Russell, ICML 1999.
2. **Modern methods use temporal potential differences.** Yes: TIPS, for search agents, with PPO.
3. **Group-estimated state potentials exist.** Yes: PGPO, on top of GiGPO's anchor groups.
4. **Shared-policy group games exist.** Yes for group-dependent rewards: Team-GRPO.
5. **Your particular composition is covered.** In pieces, yes. I found no single paper combining all of them for visual tool agents, but each piece is occupied, and assembling occupied pieces is not a contribution.

## Appendix C. Classical anchors and reading depth

By your standard, only two classical sources were partly read this session; the rest are recall and should be treated as unverified until someone re-reads them. I did not check any venue against a CCF list and apply no such label.

| Object | Original source | Venue | Depth this session |
| --- | --- | --- | --- |
| Restart distribution, conservative policy iteration | [Kakade and Langford, Approximately Optimal Approximate Reinforcement Learning](https://mlanthology.org/icml/2002/kakade2002icml-approximately/) | ICML 2002, pp. 267-274 | Abstract, introduction and restart definition read in source text. Lemma and bound recalled |
| Trajectory trees | [Kearns, Mansour and Ng, Approximate Planning in Large POMDPs via Reusable Trajectories](https://papers.nips.cc/paper/1999/hash/4f398cb9d6bc79ae567298335b51ba8a-Abstract.html) | NIPS 12 (1999), pp. 1001-1007 | Abstract and opening pages read. Construction recalled |
| All-action policy gradient | [Sutton, McAllester, Singh and Mansour, Policy Gradient Methods for Reinforcement Learning with Function Approximation](https://mlanthology.org/neurips/1999/sutton1999neurips-policy) | NIPS 12 (1999) | Existence and venue confirmed. Theorem recalled |
| Policy invariance under shaping | Ng, Harada and Russell, Policy Invariance Under Reward Transformations | ICML 1999, pp. 278-287 | Recalled |
| Shaping as value initialization | Wiewiora, Potential-Based Shaping and Q-Value Initialization are Equivalent | Journal of Artificial Intelligence Research 19 (2003) | Recalled |
| Potential games | Monderer and Shapley, Potential Games | Games and Economic Behavior 14 (1996). A journal | Recalled |
| Stratified allocation | Neyman, On the Two Different Aspects of the Representative Method | Journal of the Royal Statistical Society 97 (1934) | Recalled |
| Two-stage subsample size | Cochran, Sampling Techniques | Textbook | Recalled |
| Baseline variance | Greensmith, Bartlett and Baxter, Variance Reduction Techniques for Gradient Estimates in Reinforcement Learning | Journal of Machine Learning Research 5 (2004) | Recalled |
| Score-function gradient | Williams, Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning | Machine Learning 8 (1992) | Recalled |
| Doob martingale | Doob, Stochastic Processes | Monograph, 1953 | Recalled |
| Value of computation | Russell and Wefald, Principles of Metareasoning | Artificial Intelligence 49 (1991) | Recalled |
| Value of information | Howard, Information Value Theory | IEEE Transactions on Systems Science and Cybernetics (1966) | Recalled |
| Assumption-based truth maintenance | de Kleer, An Assumption-Based TMS | Artificial Intelligence 28 (1986) | Recalled |
| Belief revision postulates | Alchourron, Gardenfors and Makinson, On the Logic of Theory Change | Journal of Symbolic Logic 50 (1985) | Recalled |
| Comparison of experiments | Blackwell, Equivalent Comparisons of Experiments | Annals of Mathematical Statistics (1953) | Recalled |
| Options | Sutton, Precup and Singh, Between MDPs and Semi-MDPs | Artificial Intelligence 112 (1999) | Recalled |
| Hierarchies of machines | Parr and Russell, Reinforcement Learning with Hierarchies of Machines | NIPS 10 (1997) | Recalled |
| Predictive state representations | Littman, Sutton and Singh, Predictive Representations of State | NIPS 14 (2001) | Recalled |

### Object-by-object mapping for the primary

| Classical object | In the original | In your task | Mismatch |
| --- | --- | --- | --- |
| State | A Markov state | The full pre-action history | None. Histories form a tree, so every history is Markov |
| Generative model | A simulator that can sample from any state | Replay of a prefix plus a deterministic crop | Holds for stateless image tools. Does not hold for stateful web or code tools |
| Trajectory-tree node | Every action tried at each node | Both gate arms forced | Only a two-way decision can be enumerated. Free-form crops cannot |
| Restart distribution | A distribution over states you can reset to | A fixed split over the two gate arms at one history | Resets only the gate, and only if the gate is a distinct token |
| Greedy policy chooser | Returns a policy with near-maximal advantage under the restart distribution | A gradient step on the paired difference | Not a greedy chooser, so the original convergence guarantee does not transfer as stated |
| Mixture update | An explicit stochastic mixture of old and new policies | A parameter update | No mixture. Conservativeness has to come from clipping or a KL term |

The last two rows are why Section 4.1 claims only the performance-difference lemma and a mismatch factor for Level II, and labels everything about training speed an empirical hypothesis.
