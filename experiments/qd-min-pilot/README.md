# QD-Learning v0.1 – fixed-parameter pilot

Research question: does a separately propagated negative table improve exploration before receiving the first goal reward **and** reduce true environment interactions to a stable near-shortest policy?

## Reproduce this batch

```sh
python qd.py --unit
time python qd.py --seeds 30 --jobs 5 --cap 7500 --interval 250 --out pilot
MPLCONFIGDIR=/tmp/qd-mpl python report.py pilot
```

Tested on Python 3.12.16. Runner requires only the standard library; plots and bootstrap require NumPy, Matplotlib and Pillow. Numba was not installed, so this round used parallel standard-library workers. Matplotlib needs a writable config directory; use the variable above. External `/usr/bin/time` was absent; the Bash builtin worked. Reuse the same command/output directory to resume from completed seed/case/arm checkpoints (not mid-run). Checkpoint keys include the source hash and experiment config, so changed formulas never silently reuse old results. To change cap, use a multiple of the checkpoint interval and a new output folder.

## Frozen protocol

Seed 2026121201–2026121230. 6 cases × 15 arms × 30 runs, 7,500 training commands each. Same obstacle layout/initial start and goal for each seed within a case. Seed values are paired; action-dependent random calls can diverge. Frozen evaluation uses a separate RNG and the same 20 tie-break seed streams at each 250-interaction checkpoint. The environment has deterministic physical transitions. Random policy retains uniform actions for evaluation because it has no learned policy.

- Empty grid and random-obstacle 5×5, 20%-obstacle 10×10 (reward A/B); deterministic 4×12 cliff under A and classic rewards. Obstacle layouts are sampled uniformly at the given count until reachable; coordinates are never passed to the agent. Agent receives only opaque integer indexes and observed transitions, no valid-action mask.
- Rewards (goal/move/wall/cliff): A (100/0/−100/−100); B (100/−1/−10/−100); classic (−1/−1/−1/−100). Cliff falls reset to start without ending the episode. Walls keep the state. Goal is the only terminal transition; timeout at 4×grid area is an external reset, and the last physical transition still bootstraps, including a sampled hypothetical continuation for SARSA. No training cutoff depends on optimal route; continue to the cap for final performance.
- Offline BFS oracle only checks reachability during map generation and sets eval length criteria. Every 250 real commands, measure 20 frozen greedy rollouts. Stable = first checkpoint completing five consecutive checks with ≥95% success, mean length among successes ≤105% of shortest, and ≤5% runs with any cliff fall. First qualifying block can be confirmed no earlier than 1,250 steps. This is operational stability, not an asymptotic convergence theorem.
- First and stable times absent in raw CSV are right-censored; summary substitutes 7,500 for those observations and reports event counts. Paired bootstrap resamples the 30 seeds 5,000 times for QD-minus-QL capped mean time differences. Negative differences favor the method. Intervals are exploratory, without adjustment for multiple comparisons. Do not read equality of capped values as algorithmic equivalence.
- Data: runs.csv (one row per run including CPU time, entry counts, training/evaluation steps), episodes.csv (complete rounds only), eval.csv (checkpoints), discovery.csv (per-100-step windows before first goal, or last short window), summary.csv, sample.json (fixed seed snapshots including directional values). Wall-collision rates count per action; fall-risk metric counts episodes with any cliff fall. Plot episode steps over first 100 episodes; step-reward curves pool episodes ending in the same 250-step bin. Sample path image is a specific frozen rollout, not a claim that this is the optimal route.

## Algorithms and versions

Let \(m=1\) for nonterminal transitions, else 0. All Q/D values start at 0; alpha=.1 both tables; gamma_q=.95, gamma_d=.5; epsilon=.1; uniform exploration and uniform greedy tie breaks, unless arm changes exploration. Every transition updates Q and D, including when either immediate component is zero. No replay.

- QL: TD target r + m γ_q max Q'. SARSA: r + m γ_q Q'(A'), A' sampled from current ε-greedy; ExpectedSARSA: sum over those probabilities. DoubleQL: random table i, action from argmax Q_i next state, evaluate using Q_j, act on Q_i+Q_j. Random: uniform, no TD.
- **QD-Min (original locked)**: q target max(r,0)+m γ_q max Q'; d target min(r,0)+m γ_d min D'; score q+λd with λ=1.
- QD-Immediate: γ_d=0; QD-Mean: mean D' (uniform continuation); QD-Expected: expectation of D' under current fusion ε-greedy; all else identical to original.
- Positive: q-only target as in original; QD-Decay: λ=1/(1+t/2000) with real step counter. QL+D: left table uses unsplit r with original QL target, right original, score Q+D. Not a guaranteed risk measure or equivalent objective.
- QD-Stop: zero D bootstrap on observed r<−1; QD-Collision: zero immediate D reward if r≥−1 (only in these reward protocols, where collision can be inferred from r); QD-Explore: D reranks 75% of ε exploration (other 25% remains uniform), frozen exploit only uses Q.
- The six environments, all requested dimensions/densities, dynamic γ_d, bounded D variant, config sweep, independent 100-seed comparisons, stochastic cliff and explicit wall-clock/memory profiling remain later phases. Entry count is table size, not process RAM. C rewards defined, not in default batch.

## Theory and prior art

For C=−D, C updates toward −min(r,0) + γ_d max C' (nonterminal). Thus the sign change is exact, not a theoretical novelty by itself. Min considers a future policy minimizing negative return, not the actual continuation or a fall probability. A safe current action can receive a large penalty because one later action could be bad. When bumping is a self-loop with persistent r=−100 and is worst, D*=−100/(1−γ_d); at .5 this is −200, and at .9 it is −1000. The left and right bootstraps can refer to different next actions. For the classic reward, r+ is zero on every action so Q stays identically zero. In that case the original is doing pure D-driven action choice including time penalty, not learning a positive terminal objective. In physical tasks a fall-reset bootstraps, unless an ablation explicitly truncates D.

- [Watkins & Dayan (1992)](https://www.gatsby.ucl.ac.uk/~dayan/papers/wd92.html): tabular optimality backup baseline; its convergence theorem does not imply operational convergence here or apply automatically to our fusion.
- [Geibel & Wysotzki (2005)](https://arxiv.org/abs/1109.2147): separate expected return and risk under a policy; risk there means hitting an error state, not a discounted worst-action sum. Useful reference for the expected-policy D ablation, not evidence of novelty.
- [Hybrid Reward Architecture (2017)](https://proceedings.neurips.cc/paper_files/paper/2017/hash/1264a061d82a2edae1574b07249800d6-Abstract.html): reward decomposition/aggregation predates QD; meaningful contribution would require measurable sample efficiency or a distinct justified rule, not merely two tables.
- [Double Q-learning (2010)](https://proceedings.neurips.cc/paper_files/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html): two estimates of the same objective to mitigate maximization bias, unlike QD's two event components.
- [Sutton & Barto (2018), Ex. 6.6](https://mitpress.mit.edu/9780262039246/reinforcement-learning/): classic Cliff Walking; our fixed discount and frozen evaluation protocol are not a reproduction of the book's learning curves.

## Observed results, not a final superiority claim

2,700 runs, 20.25 million real interactions, 61.1 seconds wall-clock for the complete training+eval+logging batch. For 10×10 A: QL and immediate-only took 721 mean first-goal steps; original Min took 461 (−36%; paired Min−QL 95% bootstrap CI about [−515,+86] steps). First goal found in 30/30 for each arm. First-goal bumps averaged 63.77→46.57. Stable times (capped) were 6,908 vs 7,500; stable runs 15/30 vs 0/30, paired difference CI [+317,+883]. Final frozen success 99% vs 0%; Max-only and Min have equal data access and real-interaction budget, but allocating a second table doubles value cells (400→800) and timed CPU per run including evaluation was about .10→.27 s. CPU time is not a clean update-only benchmark: bad policies consume more eval steps.

- 5×5 obstacle A: 145→60 first steps, but 1,575→1,933 stable capped steps, with final success 100%→13.3%. Empty 5×5 Min first crossed the five-check mark faster (1,308 vs 1,533), but final success collapsed (10% vs 100%); do not call this a win. The five-check event should be supplemented by final quality and post-confirmation relapse reporting.
- 4×12 cliff A: 1,360→606 first steps, CI ≈[−1,118,−434]; 6/30→0/30 stable and final frozen success 100%→56.7%. Classic rewards with no positive goal: neither QL nor original Min reached stable in 7,500 steps. This is not equivalence or evidence about which wins with more budget.
- 10×10 B: QL 0/30 vs Min 4/30 stable, final success both 23.3%; not a strong result. B changes time and wall penalties together. Within unchanged B, removing ordinary time cost from D only worsened stable qualification (4/30→0/30), so the time/danger mix matters and did not simply hurt in this setting.
- `python diagnose.py`: replays exactly the same training for original Min 10×10 A, then only changes evaluation λ on the existing tables; 1, .5 and .1 each 0% final success, λ=0 reaches 62%, with 6/30 meeting the single-check near-shortest condition. This is a mechanism probe, not a new training algorithm or improvement claim. It indicates both interference from the fusion score and incomplete task learning.
- Next preregistered direction: preserve Min unchanged; add an arm with exactly the same Min exploration/decision before first observed goal, then remove D from greedy actions and use it only to re-rank the ε branch while preserving uniform exploration. Compare to constant Min, immediate-only, ordinary QL and a same-switch arm using the full task reward on the left, on unseen 10×10 A and 4×12 A with a larger matched interaction budget. Check verified parity with Min before the switch; report final-five qualification, relapse and path quality so transient passes are not mistaken for durable gains. Decide from held-out results whether to scale or adjust; do not tune on today's seeds.
