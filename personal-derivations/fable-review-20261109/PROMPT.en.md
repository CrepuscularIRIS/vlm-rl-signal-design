# Independently Reassess Our Agentic/VLM RL Modeling: Classical Theory Recall, Candidate Ranking, and Substantive Algorithmic Contributions

Act as an independent research collaborator and rethink the accumulated brainstorming below. Treat it as research material to examine. Do not inherit the previous assistant's preferences, and do not assume that the equations below are correct simply because they are provided.

We want you to do three things:

1. Assess whether these models capture the underlying problems, and correct derivations or conflated concepts.
2. Use original classical theory and modern positive and negative training evidence to rank the directions explicitly and select those worth pursuing.
3. In particular, determine what we could still contribute given existing work on potential functions, PBRS, group/game formulations, and local credit. Should we modify an existing construction, use a better-fitting classical object, or abandon an entry point that adds nothing substantive?

Do not assume that we must develop "another similar potential equation." We previously favored the Group→Game/PBRS construction approach, but you are explicitly free to reorder, split, or replace these directions. A classical model being valid and its being worth turning into a new algorithm are separate judgments. You may recommend retaining it only as an analytical tool, but explain what would be a better research object.

This is a self-contained research input. Every numerical example is a teaching construction, not an experiment from our project. No project training scores are supplied; do not infer or invent results. The papers below are leads collected in previous work, not papers you have already read and not a completed novelty assessment. You may and should search primary sources online. If browsing is unavailable, state which overlap judgments you cannot complete.

Use a literature cutoff of November 9, 2026, and verify actual publication dates, versions, and formal venues. If you cannot access local files, work from this prompt without pretending to have read code or other originals. If local access is genuinely available, use the accompanying SOURCE_MAP to inspect the complete original derivations. If an original conflicts with this summary, identify the discrepancy rather than trusting either automatically.

## I. Research Setting and Preferences

We study multi-turn visual/tool agents. A model reads images, chooses crops/zooms or other tools, receives new observations, updates its interpretation, and eventually produces a verifiable task outcome. Multiple trajectories are sampled for the same task and trained with GRPO-like group-relative signals.

Define three difficulties separately:

- **Credit assignment:** An early decision may create opportunities for later success yet be penalized because one sampled continuation fails. A single trajectory coefficient may also reinforce both useful and useless steps.
- **Exploration:** Under what conditions is further observation worthwhile, which complete plan should be selected, and when should the agent stop? "Where to look" is only part of this problem.
- **Consistency of observation updates:** How can evidence with a common origin avoid being counted repeatedly as independent measurements? How should new evidence be bound to the correct object, correct or retract previous judgments, and actually change subsequent actions?

These are difficulties and competing explanations to investigate, not mechanisms already established as dominant in our project. An apparently useful early observation followed by failure could instead reflect a reading error, irrelevant evidence, failure to use evidence, poor downstream reasoning, or an unreliable verification objective.

Research preferences:

- Favor simple, lightweight methods. Reuse existing rollouts, terminal feedback, known provenance, and tool metadata where possible, with limited reliance on additional LLM semantic judges.
- Prefer preserving the original task reward while studying estimators, advantages, baselines, auxiliary representations, or state interfaces. If changing the objective is necessary, say so rather than presenting it as an objective-preserving transformation.
- Small tables, small heads, and finite-plan routers are acceptable, but identify what is trained and which decisions it covers. A better router does not automatically imply improved capabilities in the underlying VLM.
- One framework need not solve all three problems. If one entry point is substantially more promising, select it explicitly.
- Do not dismiss exploration merely because experiments or direct precedents are missing, and do not automatically KILL an idea because related work exists. However, renaming an existing identity or rewriting a method without adding information is not an algorithmic contribution.
- The current task is modeling, derivation, literature analysis, and ranking. You may design a minimal discriminating test, but do not execute experiments, train models, or automatically delegate work.

Decompose "who decides the credit?" into three choices: **segmentation** of the action unit, the **reference** against which it is compared, and the **currency** used to settle its contribution. Whether the model should choose any of these is itself a research question. A model's self-reported citation does not establish causal contribution.

## II. Fix a Minimal Formalization Before Interchanging Related Objects

Let x denote the task, h_t the complete pre-action history, and z_t=f(h_t) the actual input or compressed representation. A trajectory is

```math
\tau=(h_0,a_0,o_1,h_1,\ldots,a_{T-1},o_T,\text{answer}),
\qquad h_{t+1}=(h_t,a_t,o_{t+1}).
```

The policy is $`\pi_\theta`$, the original terminal task reward is R, and the basic objective is

```math
J(\theta)=\mathbb E_{\tau\sim\pi_\theta}[R(\tau)].
```

Assuming no additional parameter dependence in the environment or reward, inclusion of all policy-randomized choices, and valid interchange of differentiation and integration,

```math
\nabla J
=\mathbb E\!\left[R\sum_t s_t\right],
\qquad s_t=\nabla_\theta\log\pi_\theta(a_t\mid h_t).
```

Answer sampling and stopping decisions must also be included in the score if they are learned. If the actual policy only sees z_t, do not assume that z_t is sufficient or Markov.

For G trajectories of the same task, let their raw returns be R_i. A common trajectory-group signal has the form

```math
A_i=\frac{R_i-\bar R}{\sigma_R+\varepsilon},
\qquad \bar R=\frac1G\sum_jR_j.
```

The actual update also depends on group admission, token masks, length reduction, importance ratios, clipping, and KL terms. The simple score-function identities discussed here do not automatically characterize the entire trainer.

Distinguish explicitly:

- The value of an action under a fixed downstream policy, $`Q^\pi(h,a)`$.
- The outcome value of an evidence set, $`v(S)`$.
- Input necessity or an intervention effect after removing an observation.
- The teacher-forced likelihood of a reference answer.
- Semantic factual correctness.
- The variance of the original gradient estimator.

These quantities may be related, but none can automatically serve as a ground-truth label for another.

## III. Key Derivations Retained So Far, and Their Open Questions

Check the following derivations individually. Where something is wrong, provide a minimal counterexample or supply the missing conditions. Do not merely conclude with a generic warning that "there are many assumptions."

### A. Group→Game: A Valid Minimal Potential-Game Interpretation

Consider a simplified analytical game with G>1, each raw return depending only on its own trajectory, and the other trajectories held fixed. Define

```math
u_i=R_i-\frac1G\sum_jR_j,
\qquad
\Psi=\frac{G-1}{G}\sum_jR_j.
```

For a unilateral change to trajectory i,

```math
\Delta_i u_i
=\frac{G-1}{G}\Delta_iR_i
=\Delta_i\Psi.
```

For example, with G=3, changing returns from (0,1,0) to (1,1,0) changes the first trajectory's relative utility from -1/3 to 1/3. Its increment is 2/3, as is the increment in the group potential. The fact that all u_i sum to zero does not rule out a nonconstant potential: the potential compares unilateral deviations.

Key questions:

1. Is this mainly a rewriting of a separable-reward model? Beyond interpretation, what new constraint, local information, or algorithm does it provide?
2. Rollouts sharing the same $`\theta`$ are not independently updated players. How does a unilateral potential difference connect to the joint score under shared parameters?
3. If rewards depend on the whole group—for example, through coverage, diversity, a shared budget, or interdependent evidence—the externalities must be recomputed.

If $`r_j=r_j(\tau_{1:G})`$, and the selected group objective is

```math
J_G(\theta)=\mathbb E\!\left[\frac1G\sum_jr_j(\tau_{1:G})\right],
```

its gradient contains

```math
\nabla J_G
=\mathbb E\!\left[
\left(\frac1G\sum_jr_j\right)
\left(\sum_i\nabla_\theta\log p_\theta(\tau_i)\right)
\right].
```

Other samples' rewards may now depend on $`\tau_i`$, invalidating the argument that subtracting the other samples' mean is an action-independent baseline. Independently examine nearby work such as Team-GRPO, and distinguish **correcting the gradient of a selected group objective** from **preserving the original terminal-reward objective**. Do not quietly replace the task objective with group diversity merely to obtain a cooperative structure.

### B. PBRS: What We Value Is the Construction Method

The classical temporal potential difference is

```math
F_t=\gamma\Phi(h_{t+1})-\Phi(h_t).
```

With matching time and discount conventions,

```math
\sum_{t=0}^{T-1}\gamma^tF_t
=-\Phi(h_0)+\gamma^T\Phi(h_T).
```

With a common initial history and zero terminal potential, the complete return receives only a common shift. If this is added only to each trajectory's complete return before group centering, the added signal disappears.

Under the same conditions, the local return-to-go can instead be written as

```math
G'_t=G_t-\Phi(h_t),
```

which initially acts as a pre-action baseline. It may change estimation and learning, but it does not automatically supply new semantic information or a new definition of credit. If $`\Phi`$ is estimated using the target sample's future return, random group statistics, or online fitting, its validity needs separate examination.

Define three potentials separately:

- $`\Psi`$ on joint trajectories or game configurations.
- A temporal potential $`\Phi`$ on a single history.
- A state potential $`\widehat\Phi(h;\mathcal G)`$ estimated from group data.

Their shared name does not unify them. Variable termination, nonzero terminal potentials, truncation, inconsistent potential values across steps, random standard-deviation normalization, finite-window propagation, and clipping do not acquire a complete preservation guarantee merely from a telescoping expression.

The central question is now: **If potential differences, state potentials, group-estimated potentials, and local process signals already have precedents, which new modeling object, missing interface, provable property, or inexpensive computation remains worth studying?** You may conclude that a particular entry point adds nothing, but do not generalize cancellation after complete-return centering into a rejection of every PBRS entry point.

### C. Conditional Averaging and Doob: Defining Local Credit

For pre-action history h and action a, define

```math
Q^\pi(h,a)=\mathbb E[R\mid h,a],
\qquad
V^\pi(h)=\mathbb E[R\mid h].
```

True conditional averaging can remove continuation randomness from an individual score term once h,a are fixed. It does not require human step labels. However, changes in cross-step covariance mean that improvement of individual terms alone does not establish lower variance of the entire gradient sum.

Treat an action and its response as one information step, with filtration $`\mathcal F_t`$, and define

```math
M_t=\mathbb E[R\mid\mathcal F_t],
\qquad \Delta M_t=M_t-M_{t-1}.
```

Under appropriate measurability, integrability, and sampling conditions, the conditional zero mean of the score eliminates past terms, while the conditional zero mean of true innovations eliminates future terms, yielding

```math
\mathbb E[s_tR]=\mathbb E[s_t\Delta M_t].
```

Here the sampling policy is fixed for estimator analysis. M and Q are treated as numerical coefficients without additional backpropagation through their parameter dependence. Backpropagating a predictor's auxiliary loss into the actor introduces a different optimization path.

Information available after action selection must also be distinguished from information available after the observation returns: the action-value increment and the environment-response innovation are not the same term. Check whether a pure observation innovation can directly be multiplied by the current action's score.

A complete three-path teaching world:

The first step localizes with probability p. Only after localization does reading occur with probability q. Success requires reading, so R=AB and J=pq. At p=q=1/2:

| Path | Probability | M0 | M1 | M2=R | First-step increment | Second-step increment |
|---|---:|---:|---:|---:|---:|---:|
| No localization; terminate | 1/2 | 1/4 | 0 | 0 | -1/4 | 0 |
| Localize, but do not read | 1/4 | 1/4 | 1/2 | 0 | 1/4 | -1/2 |
| Localize and read | 1/4 | 1/4 | 1/2 | 1 | 1/4 | 1/2 |

Using logit parameters, the first score is A-p and the second is A(B-q). Both true gradient components equal 1/8. Pairing true innovations with their corresponding scores recovers them.

Counterexample: incorrectly set every M1 to zero while retaining M0=1/4 and M2=R. The increments still sum pathwise to R-1/4, but the first increment becomes the constant -1/4. Its score-weighted expectation is zero, losing the true gradient.

If $`\widehat M_t=M_t+e_t`$, the error from using only local differences includes

```math
\mathbb E[s_t(e_t-e_{t-1})],
```

which does not automatically vanish when the predictor is frozen. Adding the residual back in front of the same score gives

```math
(\widehat M_t-\widehat M_{t-1})+(R-\widehat M_t)
=R-\widehat M_{t-1},
```

returning to a pre-action baseline.

Question: When true conditional values are unknown and computation is limited, what reliable structure remains beyond an ordinary baseline or a learned critic? Are real continuations from identical prefixes, repeated-state statistics, or finite-plan comparisons more useful? What coverage and cost does each require?

### D. Action-Dependent Control Variates with Exact Compensation

Fix history h, let $`s(a)=\nabla_\theta\log\pi_\theta(a\mid h)`$, and let q(h,a) be a valid proxy satisfying the necessary independence conditions for the target sampling procedure. Construct

```math
\widehat g_q=s(A)[R-q(h,A)]
+\sum_a\pi_\theta(a\mid h)s(a)q(h,a).
```

Then

```math
\mathbb E[\widehat g_q\mid h]=\mathbb E[s(A)R\mid h].
```

The compensation is the vector $`\mathbb E[sq]`$, not the scalar $`\mathbb E[q]`$.

A complete three-action example: actions are equally probable, returns are (1,0,0), and the policy uses three softmax logits. Their scores are

```math
s_1=(2,-1,-1)/3,\quad
s_2=(-1,2,-1)/3,\quad
s_3=(-1,-1,2)/3.
```

The original mean is $`\mu=(2,-1,-1)/9`$. If q=R, the sampled residual is zero and the same $`\mu`$ is added each time. If q=R/2, the mean is still preserved. If q=-R, the mean is preserved but variance increases. Measured by $`\mathbb E\|g-\mathbb Eg\|^2`$, the teaching values are: 4/27 for the original update, 0 for q=R, 1/27 for q=R/2, and 16/27 for q=-R. The optimal scalar baseline in this particular example has variance 2/27.

For a single Bernoulli decision, an action-dependent proxy with exact compensation can be samplewise equivalent to an ordinary baseline. A two-action picture therefore cannot establish additional structure.

Combining it with a valid reference b gives the local expression

```math
g_{it}=s_{it}[R_i-b_{-i}(h_{it})-q(h_{it},a_{it})]
+\sum_a\pi(a\mid h_{it})s(a)q(h_{it},a).
```

A gradient-ascent surrogate is

```math
L=\mathrm{sg}[R-b-q(A)]\log\pi_\theta(A\mid h)
+\sum_a\pi_\theta(a\mid h)\,\mathrm{sg}[q(h,a)].
```

Retain the derivative of the second term through $`\pi`$. The proxy may be inaccurate, but the compensation must be correct. Fitting the proxy to the current trajectory's own future R and then detaching it does not establish statistical independence.

The lowest-cost proposal uses an existing, genuinely small action menu or exhaustive, mutually exclusive token categories. A few handwritten commands cannot stand in for the support of free-form tool calls. Renormalizing top-k probabilities drops the tail. A category-level proxy is not the Q-value of an entire macro-action.

Assess whether this mechanism is worth developing or whether it adds little under the actual action space and a strong history baseline. Do the real costs of compensation, estimation dependence, length reduction, standard-deviation normalization, and clipping make it unattractive? Classical mean preservation does not establish lower total variance or better finite-budget training.

### E. Group Statistics, Matched-Condition Continuations, and Effective Comparison Coverage

For independent trajectories of the same task and policy, with each raw return depending only on its own trajectory, the score sums obtained using the self-inclusive mean and LOO differ by a factor of (G-1)/G. They do not constitute two new sources of information. Random standard deviations, adaptive grouping, outcome-dependent active sets, state compression, or same-batch fitting can break the simple relationship.

A repeated observation anchor need not identify the same complete history. A group may also contain only successes, only failures, identical actions, or equal action values. Nonzero credit at a singly visited node may come mainly from a prior rather than an actual comparison between multiple actions.

Evaluate the following separately: holding the complete prefix fixed and executing real continuations for alternative actions; merging states through engineered signatures; grouping by knowledge or belief; prior smoothing; and purely symmetric pairwise statistics. Specify which conditional distribution each changes, how much effective credit-comparison support it provides, and where bias or computational gains arise.

### F. Exploration: Complete Feasible Plans, Complementarity, and STOP

First define a plan family $`\mathcal P(h)`$ executable under the same budget and answerer. Include STOP, localization→reading, conditional second observations, and failure fallbacks. Reading that requires a variable returned by localization may be undefined in isolation. Do not assign zero to such missing branches.

With a fixed executor,

```math
Q_p(h)=\mathbb E[R\mid h,\text{execute complete plan }p].
```

Example: STOP succeeds with probability 0.5. Localization alone does not improve the immediate answer, but localization→reading reaches 0.9. Under a hard budget of two calls, compare complete plans. If a separate soft objective charges 0.05 per call, the plan's net value is 0.8. This soft cost is an objective-design choice, not a penalty automatically present in the original task.

A direct router gives

```math
J(\psi\mid h)=\sum_{p\in\mathcal P(h)}\rho_\psi(p\mid h)Q_p(h),
```

```math
\nabla_\psi J
=\mathbb E[(R-b(h))\nabla_\psi\log\rho_\psi(p\mid h)].
```

A value head need not be trained first. However, the learned component is the router, and the menu and executor still constrain achievable performance.

If estimated values select the plan and the uniform within-family error is $`\epsilon`$, greedy selection incurs at most $`2\epsilon`$ within-family loss. With compressed input z, menu and feature gaps must also be accounted for:

```math
\delta_{\mathrm{cover}}
=\mathbb E_h[V^*(h)-\max_pQ_p(h)],
```

```math
\delta_{\mathrm{feature}}
=\mathbb E_h\max_pQ_p(h)
-\mathbb E_z\max_p\mathbb E[Q_p(h)\mid z].
```

Under compatible comparison budgets, feasible menus, and feasibility information,

```math
\mathbb E[V^*(h)-Q_{\widehat p(z)}(h)]
\le\delta_{\mathrm{cover}}+\delta_{\mathrm{feature}}+2\epsilon.
```

Small MSE does not establish a uniform bound. When the value outside the menu is unknown, "all tried plans failed" does not establish that stopping is optimal.

Möbius/cooperative-game interactions can be analyzed on a partial order of feasible programs:

```math
V(x)=\sum_{y\preceq x}m(y).
```

Without the necessary cumulative branch values, inversion cannot recover actual contributions. Repartitioning steps alone may not create new supervision.

Which is the most promising concrete object: a direct router, value-based STOP, training the complete tool policy, identical-prefix continuations, or plan complementarity? What minimal construction could still go beyond existing methods?

### G. Observation Consistency: Provenance, Support, Retraction, and Actual Use

Separate four layers: trustworthy evidence payloads; correct semantic parsing; correct object and temporal binding; and the actor's adoption or retraction of judgments. Execution logs, geometric transformations, and valid citation IDs cover only parts of this chain.

If E2 summarizes E1 and E3 quotes it, the three reports are not automatically three independent measurements. Conversely, a crop from the same source may reveal new high-resolution detail and should not always be deduplicated. Recomputing on the same pixels can correct a perception error, so repetition should not simply be penalized.

A minimal ATMS-style formalization:

Let A be the assumption universe, J the rules, and $`\mathrm{Cl}_J(E)`$ the forward closure:

```math
NG=\min_{\subseteq}\{E\subseteq A:\bot\in\mathrm{Cl}_J(E)\},
```

```math
L(x)=\min_{\subseteq}
\{E\subseteq A:x\in\mathrm{Cl}_J(E),\ \bot\notin\mathrm{Cl}_J(E)\}.
```

For the currently adopted assumptions X, only supports with $`E\subseteq X`$ are available. If X contains a nogood, the current context is inconsistent.

Example: a and b imply q; c also implies q; q implies r; d implies not-q; and q together with not-q implies contradiction. Then

```math
L(q)=L(r)=\{\{a,b\},\{c\}\},
\quad L(\neg q)=\{\{d\}\},
\quad NG=\{\{a,b,d\},\{c,d\}\}.
```

Retracting a from X={a,b,c} leaves q and r supported by c. Activating d then produces a conflict, but the system does not know whether c or d is true. Retracting c and d removes support for q without establishing that q is false.

$`L(q)=\varnothing`$ also differs from $`L(q)=\{\varnothing\}`$: the latter means that support requires no assumptions.

The minimal candidate is a tiny typed ledger: record definite provenance, known transformations, and a few support rules, while leaving unknown semantic edges unknown. Complete support maintenance may grow exponentially; truncation loses completeness. A retracted ledger entry does not automatically remove the old error's influence from actor context or KV cache.

Should this be a harness, an auxiliary-data generator, a trainable state-update mechanism, or a component of RL credit? If it supplies a training signal, what low-cost verifiable target does it use? Do not turn a positive training result with supplied provenance into evidence that provenance discovery is solved.

### H. State Interfaces and Other Reserve Components

1. **PSR/value equivalence:** A vector of outcomes for finite continuation plans can define task-relative comparable states. Matching a scalar V alone does not justify merging them. States with action values (1,0) and (0,1) both have V=0.5 under a uniform policy, yet their optimal actions differ. Sufficiency outside the test family remains unknown.
2. **Finite-outcome surrogates/information bottleneck:** Under a fixed distribution and downstream policy, with $`Q(h)=\mathbb E[R\mid h]`$ and z=f(h), Brier risk can be examined through conditional randomness, compression, and fitting error. Predictive quality is not an action's causal value. Coverage, drift, and actual actor use require separate accounting.
3. **Outcome-difference representation supervision:** Real outcome contrasts might define a representation objective without a semantic judge. But matched conditions, gradient access to trainable visual parameters, and changes to the overall optimization caused by auxiliary backpropagation still need specification.
4. **Fisher/noise metrics:** A common fixed PSD matrix differs from a matrix adapted to the current sample. Positive definiteness does not show that noise rather than signal is suppressed. Retain this only with a basis in task-gradient noise or KL/Fisher structure and affordable derivative costs.
5. **Blackwell comparison of experiments, active experimentation, sequential tests, and selective prediction:** These can help define information and decision value. Unknown conditional likelihoods, calibration, correlated observations, and whether abstention is allowed must be addressed.
6. **Structural causality and closed-loop identification:** Temporal order, provenance, triggering, and necessity are different edges. Removing an observation can change the downstream policy. Holding the suffix fixed and allowing a natural response are different interventions.

## IV. Complete Candidate Register: Cover It Without Treating 31 Entries as 31 Independent Algorithms

Here is a neutral index of all 31 entries, without previous review scores. Merge equivalent items where appropriate, but explain the eventual role of each: main direction, component, analytical tool, reserve, or a rejected restricted claim.

| ID | Object |
|---|---|
| G01 | Group→Game/potential game of relative utilities |
| G02 | PBRS/temporal potential differences and preservation |
| G03 | COMA/difference rewards/counterfactuals under matched decision conditions |
| G04 | U-statistics/LOO symmetric group estimation |
| G05 | Doob/conditional values/valid baselines; GAE is a related later implementation, not the original Doob object |
| G06 | RUDDER-style return redistribution |
| G07 | Action-dependent control variates with exact compensation |
| G08 | Options/SMDPs/temporal granularity of tool decisions |
| G09 | Möbius inversion and cooperative interactions on feasible-program partial orders |
| G10 | VOC/budgeted Bellman formulations/STOP and conditional short plans |
| G11 | Chernoff/active experimentation/discriminating observations |
| G12 | POMDPs/Bayesian filtering/revisable information states |
| G13 | Provenance dependence/probabilistic graphs/avoiding duplicate evidence counting |
| G14 | ATMS/AGM/support and retraction |
| G15 | SLAM/geometric correspondence/cross-view constraints |
| G16 | SPRT/selective prediction/further observation or abstention |
| G17 | PSRs/value equivalence/finite continuation tests |
| G18 | Proper scoring/Brier/predictive-update evaluation |
| G19 | Information bottleneck/finite-outcome surrogates |
| G20 | Differentiable surrogates/BPTT instead of tool-RL gradients: tool nondifferentiability and surrogate mismatch remain unresolved |
| G21 | Fisher/noise metrics/update geometry |
| G22 | Multitask contracts/incentives/whether auxiliary signals change the objective |
| G23 | Closed-loop identification/selection versus the actual effect of observations |
| G24 | Harness/accessibility, decodability, and actual use as distinct capability layers |
| G25 | "Re-centering an arbitrary peer proxy preserves the original gradient": a strong claim already refuted in the original discussion; negative control only |
| G26 | Circuit, breeding, and ranking teaching analogies: no independent mechanism follows from these pictures |
| G27 | Blackwell comparison of experiments/achievable decision risk |
| G28 | Structural causality/temporal order, provenance, triggering, and necessity |
| G29 | Direct policy gradients for a router over complete feasible short plans |
| G30 | Derivatives from probability reallocation/paired actual-return gradients |
| G31 | Auxiliary representation heads supervised by actual outcome differences |

Do not count G25 and G26 as two algorithms awaiting innovation. G20 can be reconsidered, but it cannot bypass nondifferentiable tools or surrogate bias. "Retained" means worth discussing, not validated for novelty or effectiveness.

## V. Previously Encountered Counterexamples and Corrections

- Coefficients summing to zero across a group does not imply a zero score-weighted gradient. Centering an arbitrary proxy can still introduce a new objective.
- Credits summing pathwise to R does not establish valid local return-to-go or preservation of the original gradient. Check especially when an early coefficient depends on future actions.
- Arbitrary prediction differences are not true Doob innovations. Adding residuals back may recover only an ordinary baseline.
- Increasing a prediction score, or rewarding positive Brier improvement, can encourage becoming wrong before correcting. Prediction evaluation does not directly preserve the actor objective.
- No immediate answer improvement after one step does not imply that a complete two-step plan is worthless. Entropy reduction is not a universal progress label.
- A common origin does not imply complete redundancy. Repeated pixels are not repeated independent measurements, but recomputation can be useful.
- A structurally consistent ledger need not be semantically true. A conflict does not identify the false premise; retraction is not negation.
- Small heads, no critic, and zero added parameters do not establish low total cost.
- Failure of an original score identity to carry through one clipped implementation does not invalidate the entire theoretical family.
- Missing direct training precedent is not failure; related work does not make an idea ungrounded. Novelty must be assessed through specific objects, assumptions, guarantees, signals, and implementation entry points.

## VI. Existing-Work Leads: Independently Verify Substantive Coverage

We are concerned that "the potential equation seems to have been done already." First separate five possibilities: classical PBRS already exists; modern methods already use temporal potential differences; group-estimated state potentials exist; shared-policy group games exist; and our particular composition or interface has already been covered. These are different overlap claims.

Do not simply say "PBRS has already been done," and do not declare novelty merely because the application is now a visual agent. Give exact titles, versions, primary sources, and method/appendix locations. If only an abstract is available, restrict the conclusion accordingly. In particular, investigate these leads:

| Primary-source entry point | Connection identified in previous materials; independently verify it |
|---|---|
| https://arxiv.org/html/2611.02404v1 | When Rewards Depend on the Group, GRPO Plays a Tournament/Team-GRPO: shared policies, group-dependent rewards, and difference baselines; primarily non-tool LLM tasks |
| https://arxiv.org/html/2603.22293v1 | TIPS: turn-level information-potential differences and terminal compensation for search agents; some variants degrade; reference-answer scoring is not the actual conditional success probability |
| https://arxiv.org/abs/2609.02236 | PGPO: state potentials from cross-trajectory anchor returns and local advantages; preservation for the complete normalized update needs separate examination |
| https://arxiv.org/html/2505.10978v3 | GiGPO: within-group step statistics at state anchors; the appendix includes structured VLM games, so do not assume that VLM precedents are absent |
| https://arxiv.org/html/2604.11037v1 | RTMC: coding rollout trees, engineered state signatures, and prior smoothing; verify control rewards and evaluation-metric definitions |
| https://arxiv.org/html/2605.20061v1 | ReBel: belief grouping, observable consistency, and pending verification; structured labels and reward sources matter |
| https://arxiv.org/html/2603.12109v2 | Self-Locking/AReW: coupling between information acquisition and belief updates; better terminal scores may coexist with reduced feedback use |
| https://arxiv.org/html/2610.13008v2 | LQET: controlled binary-update training with correct provenance supplied; not open-world provenance discovery or agent RL |
| https://arxiv.org/html/2610.07898v1 | FC-SWE: failure-conditioned recovery training; active-attempt sets, cost, and unbiasedness boundaries |
| https://arxiv.org/html/2410.02089v2 | RLEF: execution-feedback training and feedback-replacement probes; the no-feedback training ablation also changes early stopping |
| https://arxiv.org/html/2610.15368v1 | ANTE: pre-action forecasts verified through execution; additional supervision and training-protocol differences |
| https://arxiv.org/html/2602.07078v2 | OTB: token baselines built from forward-pass statistics; finite-group bias and cost require separate examination |
| https://arxiv.org/html/2603.06859v4 | C3: real continuations for alternative messages from fixed prefixes; transfer from short mathematical agent teams to long tool tasks |
| https://arxiv.org/html/2605.27881v2 | Unified search-agent training comparison: process signals, query counts, and final scores need not improve together |
| https://arxiv.org/html/2609.28876v2 | Forecast-Dojo: separate training trajectories from inference comparisons of a support ledger; do not attribute SFT gains to a ledger absent from training |
| https://proceedings.mlr.press/v80/tucker18a.html | The Mirage of Action-Dependent Baselines: implementation, normalization, and comparisons against strong state baselines |
| https://arxiv.org/abs/2606.27180 | A name-matched VLM-PBRS candidate; its identity relative to the paper we recall and its ICML affiliation were previously unconfirmed, so do not treat it as established duplication |
| https://arxiv.org/abs/2611.04943 | OPO, Learning Where to Look: a modern reference for observation-policy training, not evidence that all three difficulties above have been jointly solved |

This is not an exhaustive list. Add the most important nearest neighbors and negative results, but do not produce a large survey merely to increase the paper count. Modern transfer evidence is not restricted to pre-2011 work; it is a different layer from the classical anchors in the next section.

The overlap matrix should compare at least: problem, mathematical object, signal source, training entry point, preserved property, budget, and proposed addition. Separate "already equivalent," "related but not covered," and "unverified." An existing classical formula does not itself rule out research. The question is whether we can contribute new necessary conditions, computational structure, interfaces, error/coverage results, or a lightweight mechanism.

## VII. Quality Requirements for Classical Theory Recall

Prioritize original, high-quality main-track papers at leading conferences from before 2011, meaning 2010 or earlier. The 1990s are particularly worth revisiting. Retain important foundational journal papers and label their venues accurately. Examples include:

- Monderer and Shapley, Potential Games, 1996, Games and Economic Behavior: a journal paper, not an A-tier conference paper.
- Ng, Harada, and Russell, Policy invariance under reward transformations, ICML 1999.
- Parr and Russell, Reinforcement Learning with Hierarchies of Machines, NIPS 1997, with the proceedings published in 1998.
- Earlier Doob, ATMS, AGM, and sequential-decision foundations can be traced to their original sources. Do not pad the list to satisfy a year or venue preference.

For each main object, provide at least one original anchor. Read the relevant definitions, construction, key theorem assumptions, and decisive proof steps, and record actual reading depth. An abstract-only lead remains unverified; it is not a completed classical modeling analysis. If using a CCF-A classification, verify the formal list rather than projecting a present-day conference label onto a historical publication.

We want recall at this depth:

**Original classical problem → why the naive approach fails → mathematical objects → why this particular construction is introduced → which conditions produce which property → object-by-object mapping to our task → mismatch → minimal worked world → lightweight algorithmic entry point and counterexample.**

You may recall a broad range of new objects, but examine one at a time in depth. Do not combine every candidate into a "game + information bottleneck + causal graph + world model" architecture. If one better-fitting object suffices, use it.

## VIII. Required Report and Ranking

Produce a detailed report with explicit judgments, in the following order. Develop your own comparison rather than citing earlier review scores; those scores have not been supplied.

### 1. First Answer What Remains Worth Doing With Potential-Based Methods

Distinguish:

- A restatement of classical theory or an existing algorithm.
- A useful analytical or design-constraint tool that is insufficient as a standalone method.
- A direction already substantially covered by nearest neighbors.
- A concrete, computable interface that remains unresolved.
- A direction requiring a different classical object or problem formulation.

Do not merely suggest "something similar, but for VLMs." Identify the research increment you consider most plausible. It is acceptable to conclude that an entry point adds too little and should be replaced.

### 2. Diagnose the Problem Again

Treat credit noise, insufficient exploration support, visual-reading failure, failed state updates, verifier-objective mismatch, and harness limitations as competing explanations. Give explicit priority hypotheses and the evidence that would lower their priority, rather than listing everything as "possible." Separate judgments supported by theory or cross-domain papers from those requiring project-specific trajectories.

### 3. Cover Every Candidate, but Rank Comparable Mechanism Families

Merge equivalent and supporting objects first. Then give an overall Top 3, one primary recommendation, and one backup. Do not mechanically assign a common total score to 31 unrelated names.

Compare at least:

- Fit to the original problem.
- Realism of the information source and dependence on oracles.
- Mechanistic or mathematical increment.
- Substantive differences from the nearest neighbors.
- Lightweightness across parameters, forward/backward computation, continuations/tools, and structure/context.
- Falsifiability and the strongest simple control.
- What actually changes under the original reward constraint.

If scoring, use a few explained levels with uncertainty rather than artificial decimal precision. Identify the unknown most likely to change the ranking. If literature verification changes your initial ranking, explain why.

Assign each of G01–G31 a role: main direction, component, analytical tool, reserve, rejected restricted version, or teaching/negative control only. Do not omit later-retained branches, and do not turn G25/G26 into positive proposals.

Use five groundedness questions: Are the premises consistent with the actual system? Is the supposedly missing path genuinely absent? Does comparable literature support the mechanism? Can alternative explanations be distinguished? How much of the relevant behavior can the mechanism structurally affect? Without code/configuration access, mark the relevant items unverified rather than inventing static evidence or a formal PASS. Lack of implementation is not a structural counterexample. Provide a conditional research ranking instead of withholding judgment until every unknown disappears.

### 4. Fully Re-Derive the Best Two Directions

For each direction, provide:

1. The original classical problem, exact original source, and actual reading scope.
2. One consistent two- or three-step world showing the naive failure, original construction, and mapping to our task.
3. Random variables, information order, objective, and comparison baseline. Derive the key equations step by step and identify where assumptions are used.
4. Separate conclusion strengths: identity, mean preservation, optimal-set preservation, error bound, or empirical hypothesis.
5. Where error enters after replacing a true quantity with a proxy, with at least one failure example.
6. Minimal algorithm pseudocode: inputs, outputs, trained component, signal entry point, and data source.
7. Itemized differences from the strongest simple method and nearest neighbor. If it reduces to a known baseline, acknowledge that explicitly.
8. A minimal discriminating-test proposal and cost, without requiring training now.

Give the third-ranked direction a short card explaining why it is not currently primary. If the best two address different difficulties, do not force them into one algorithm.

### 5. End With One Explicit Next Step

Select one interface most worth illustrating or deriving by hand next: identify the node, object, error, or compensation involved. Do not simply recommend "more experiments" or "more literature." Explain which research decision would become clearer once that interface is resolved.

Finally, answer in one paragraph: **Should we keep modifying a potential-based construction, or retain it as a design constraint and develop a method around another classical object? Why?**

Think deeply, reorder independently, and allow reasonable new associations while remaining faithful to computable quantities and classical theory. We want a better-fitting model and an actionable research entry point, not a courteous summary of the previous material.
