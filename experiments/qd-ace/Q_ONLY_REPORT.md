# QD-ACE confidence mask: what remains when the mask is removed?

Two deterministic, 20%-obstacle conditions (10×10, 20×20; 16 commands), with 30 independent paired seeds 1212600–1212629 per width. No unobserved map data enters training/repair; BFS is evaluation-only. Direct Mask training is unchanged; terminal reward 0, other reward −1, gamma .98 and alpha .22. All repairs use only collision self-loops actually observed, no new environment interactions, and operate on a frozen copy. Copies do not feed back into training. Final policy contains Q only. Replay-1 does one ordinary TD backup per observed wall key (same count of touched entries as exact); Replay-8 does 8. Evaluate frozen greedy with deterministic tie-break (first action), classify routes at most 105% of BFS optimal; for stability, require five consecutive 5,000-step checkpoints. Caps 90k and 600k. No stochastic claims and no 50×50 or Top-K experiment here.

Derivation: for a deterministic wall at state s, define A as the maximum frozen Q over every other action not in the observed-wall group; wall actions have the same observed reward r. The shared group fixed point w satisfies w=r+gamma max(w,A). Solving separately for the two branches gives w=max(r/(1−gamma), r+gamma A). This holds only for certified deterministic self-loops, not for slips, partial/erroneous observations, cliff resets or arbitrary transitions. The solve does not fix legal actions whose outcomes the agent never collected.

At first masked-near checkpoint, all 60 routes pass with D and 0 without it. All 60 first greedy divergences select a previously observed wall. Unmasked routes passing after Replay-1 / Replay-8 / exact = 0 / 1 / 60. At final snapshots these are 0 / 0 / 60. Direct no-op never reached the five-check stable gate in either width; repair did in all 60.

| Width | QL unmodified | QL plus same repair | Direct masked | Direct no mask/no repair | Direct repaired/no mask |
|---|---:|---:|---:|---:|---:|
| 10 | 62,000 | 61,000 | 53,333 | 0/30 by 90k | 53,333 |
| 20 | 388,667 | 385,500 | 320,833 | 0/30 by 600k | 320,833 |

Both repaired methods 30/30 stable in both widths. Pair-wise bootstrap 4,000 draws for Direct repaired minus QL with same repair: 10×10 −7,667 steps (95% interval −9,833 to −5,333); 20×20 −64,667 steps (−71,333 to −58,667). All are capped means (irrelevant to methods with full events). Matched repair uses same rule, not strictly matched number of observed-state-action entries; preserve per-key comparison with Replay-1. This is a positive controlled diagnostic, not a safety or general large-map claim.

Recovery cost for eventual model: at a fixed-path policy with L independent Bernoulli success transitions, each step failure producing a self-loop gives E[T]=L/p but a failure resetting all progress gives E[T]=(1−p^L)/((1−p)p^L). Thus identical rho/P/L can have different relationship with execution speed. This does not by itself imply the same scaling for learning steps; log failure transition/recovery type, separate label noise from transition noise.

Reproduce:
  g++ -O3 -std=c++17 -fopenmp q_only_diagnosis.cpp -o q_only_diagnosis
  OMP_NUM_THREADS=6 ./q_only_diagnosis > q_only_diagnosis.csv
  g++ -O3 -std=c++17 -fopenmp q_only_stability.cpp -o q_only_stability
  OMP_NUM_THREADS=6 ./q_only_stability > q_only_stability.csv
Elapsed 1.05 s and 2.57 s. Renaming the included original main emits a return warning for that unused function; both tested diagnostic entry points ran successfully.
