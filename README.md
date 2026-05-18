# Optimal Routing to Parallel Servers with Unknown Utilities

Implementation and simulation of routing policies from:
Fu, X., & Modiano, E. (2023). "Optimal Routing to Parallel Servers With Unknown Utilities—Multi-Armed Bandit With Queues." IEEE/ACM Transactions on Networking, 31(5), 1997-2012.

## Overview
The paper formulates job routing across M parallel servers as a multi-armed bandit problem with queues. Each server has an unknown utility, and the dispatcher must learn which servers are best while avoiding overloading them. This repo implements the two main policies — Priority-K and Upper-Confidence Priority-K — and reproduces the regret/queue-length plots from Section V.

## Policies
- **Priority-K**: routes jobs to the highest-utility server with queue length ≤ K. Achieves O(log T) regret when the utility ordering is known.
- **Upper-Confidence Priority-K (UCPK)**: uses UCB-based ordering when utilities are unknown. Achieves O(log³ T) regret.
- **Static baseline**: routes jobs in fixed proportions based on the LP solution. Has Ω(√T) regret.

## Status
Work in progress.

## Setup
TBD.