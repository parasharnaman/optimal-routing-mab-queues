# Optimal Routing to Parallel Servers with Unknown Utilities

Implementation and simulation of routing policies from:
Fu, X., & Modiano, E. (2023). "Optimal Routing to Parallel Servers With Unknown Utilities—Multi-Armed Bandit With Queues." IEEE/ACM Transactions on Networking, 31(5), 1997-2012.

## Overview
The paper formulates job routing across M parallel servers as a multi-armed bandit problem with queues. Each server has an unknown utility, and the dispatcher must learn which servers are best while avoiding overloading them. This repo implements the two main policies — Priority-K and Upper-Confidence Priority-K — and reproduces the regret/queue-length plots from Section V.

## Policies
- **Priority-K**: routes jobs to the highest-utility server with queue length ≤ K. Achieves O(log T) regret when the utility ordering is known.
- **Upper-Confidence Priority-K (UCPK)**: uses UCB-based ordering when utilities are unknown. Achieves O(log³ T) regret.
- **Static baseline**: routes jobs in fixed proportions based on the LP solution. Has Ω(√T) regret.

| Policy | Final Regret (mean ± std, 30 seeds) | Behavior |
|---|---|---|
| Priority-K (oracle ordering) | 422 ± 67 | O(log T), Theorem 1 |
| UCPK (learned ordering) | 517 ± 77 | O(log³ T), Theorem 2 |
| Static (LP solution to P) | 3406 ± 1055 | Θ(√T), Proposition 5 |

The Static policy's regret tracks the 34√T reference closely, empirically confirming the Θ(√T) lower bound. UCPK pays ~22% regret overhead over the oracle Priority-K for learning utilities online, and achieves 6.6x lower regret than the static LP baseline.

## Methodology Notes

- Three independent RNG streams (arrivals, service, observation noise) per simulation run, so that policies with different noise-draw patterns (UCPK uses noise; PK and Static don't) still see identical arrival and service sequences for a given base seed.
- Results averaged over 30 independent seeds; reported as mean ± 1 std.
- Warmup phase ensures all N_m ≥ 1 before UCPK enters the main UCB ordering loop, avoiding spurious ordering changes from inf → finite UCB score transitions.
- Regret upper bound computed per Proposition 1 of the paper (not a greedy per-slot oracle, which would underestimate the true upper bound and produce artificially low regret values).