import numpy as np
import matplotlib.pyplot as plt
import os


# ─────────────────────────────────────────────
# Routing policies
# ─────────────────────────────────────────────

def priority_k(queue_lengths, arrivals, K, order):
    M = len(queue_lengths)
    routing = np.zeros(M, dtype=int)
    for m in order:
        if queue_lengths[m] <= K:
            routing[m] = arrivals
            return routing
    routing[order[-1]] = arrivals
    return routing


def solve_static_allocation(service_rates, utilities, arrival_rate):
    cumulative_mu = np.cumsum(service_rates)
    L = int(np.sum(cumulative_mu < arrival_rate)) - 1
    L = max(L, 0)
    x_star = np.zeros(len(service_rates))
    x_star[:L+1] = service_rates[:L+1]
    x_star[L+1]  = arrival_rate - cumulative_mu[L]
    fracs = x_star / arrival_rate
    return x_star, fracs, L


def static_route(arrivals, fracs, rng_arrival):
    if arrivals == 0:
        return np.zeros(len(fracs), dtype=int)
    return rng_arrival.multinomial(arrivals, fracs)


# ─────────────────────────────────────────────
# UCB tracker
# ─────────────────────────────────────────────

class UCBTracker:
    """
    v̂_m(t) = v̄_m(t) + sqrt(4 ln T / N_m(t))
    """
    def __init__(self, M, T):
        self.M      = M
        self.T      = T
        self.counts = np.zeros(M, dtype=int)
        self.means  = np.zeros(M, dtype=float)

    def update(self, server_idx, noisy_obs):
        self.counts[server_idx] += 1
        n = self.counts[server_idx]
        self.means[server_idx] += (noisy_obs - self.means[server_idx]) / n

    def ucb_scores(self):
        scores = np.full(self.M, np.inf)
        obs = self.counts > 0
        scores[obs] = (
            self.means[obs]
            + np.sqrt(4 * np.log(self.T) / self.counts[obs])
        )
        return scores

    def ucb_order(self):
        return np.argsort(-self.ucb_scores())


# ─────────────────────────────────────────────
# Three-stream RNG bundle
# ─────────────────────────────────────────────

class ThreeStreamRNG:
    """
    Three independent RNG streams so that arrival, service, and noise
    draws don't interfere with each other across policies.

    Using seed offsets of +0, +1000, +2000 keeps streams independent
    regardless of how many draws each policy makes per slot.

    This means PK, UCPK, and Static all see IDENTICAL arrival and
    service sequences for the same base seed — only noise differs
    (and Static/PK don't use noise at all).
    """
    def __init__(self, base_seed):
        self.arrival = np.random.default_rng(base_seed)
        self.service = np.random.default_rng(base_seed + 1000)
        self.noise   = np.random.default_rng(base_seed + 2000)

    def draw_arrivals(self, arrival_rate):
        return self.arrival.poisson(arrival_rate)

    def draw_service(self, service_rates):
        return self.service.poisson(service_rates)

    def draw_noise(self, std):
        return self.noise.normal(0, std)


# ─────────────────────────────────────────────
# Generic simulation (PK and Static)
# ─────────────────────────────────────────────

def simulate(policy_fn, M, T, arrival_rate, service_rates,
             utilities, L, rng: ThreeStreamRNG):
    """
    policy_fn(queues, arrivals, rng) -> routing array
    Uses rng.arrival and rng.service streams only (no noise stream).
    """
    queues = np.zeros(M, dtype=int)
    total_utility       = 0.0
    cumulative_arrivals = 0
    cumulative_offered  = np.zeros(M)
    regret_history      = np.zeros(T)
    queue_history       = np.zeros((T, M), dtype=int)

    for t in range(T):
        arrivals        = rng.draw_arrivals(arrival_rate)
        offered_service = rng.draw_service(service_rates)
        cumulative_arrivals    += arrivals
        cumulative_offered[:]  += offered_service

        routing          = policy_fn(queues, arrivals, rng)
        realized_service = np.minimum(queues + routing, offered_service)
        queues           = np.maximum(queues + routing - offered_service, 0)
        total_utility   += np.sum(realized_service * utilities)

        top_L_service = cumulative_offered[:L+1].sum()
        upper_bound = (
            np.sum(cumulative_offered[:L+1] * utilities[:L+1])
            + max(0, cumulative_arrivals - top_L_service) * utilities[L+1]
        )
        regret_history[t] = upper_bound - total_utility
        queue_history[t]  = queues

    return regret_history, queue_history


# ─────────────────────────────────────────────
# UCPK simulation
# ─────────────────────────────────────────────

def simulate_ucpk(M, T, K, arrival_rate, service_rates, utilities,
                  noise_std, L, rng: ThreeStreamRNG):
    """
    Algorithm 2 from the paper.
    Uses all three rng streams:
        rng.arrival — job arrivals
        rng.service — offered service
        rng.noise   — utility observation noise
    """
    queues = np.zeros(M, dtype=int)
    total_utility       = 0.0
    cumulative_arrivals = 0
    cumulative_offered  = np.zeros(M)
    regret_history      = np.zeros(T)
    queue_history       = np.zeros((T, M), dtype=int)

    ucb = UCBTracker(M, T)

    # ── Shared slot helpers ───────────────────────────────────────────────

    def record(t):
        top_L_service = cumulative_offered[:L+1].sum()
        upper_bound = (
            np.sum(cumulative_offered[:L+1] * utilities[:L+1])
            + max(0, cumulative_arrivals - top_L_service) * utilities[L+1]
        )
        regret_history[t] = upper_bound - total_utility
        queue_history[t]  = queues.copy()

    def step(routing):
        """Apply routing, update queues, collect utility and UCB obs."""
        nonlocal total_utility, cumulative_arrivals
        arrivals        = rng.draw_arrivals(arrival_rate)
        offered_service = rng.draw_service(service_rates)
        cumulative_arrivals    += arrivals
        cumulative_offered[:]  += offered_service

        # re-use passed routing (already computed outside)
        # but we need arrivals baked in — so recompute routing here
        return arrivals, offered_service

    def run_slot(t, target_server):
        """Send all arrivals to target_server (warmup / exploration)."""
        nonlocal total_utility, cumulative_arrivals
        arrivals        = rng.draw_arrivals(arrival_rate)
        offered_service = rng.draw_service(service_rates)
        cumulative_arrivals    += arrivals
        cumulative_offered[:]  += offered_service

        routing = np.zeros(M, dtype=int)
        routing[target_server] = arrivals

        realized = np.minimum(queues + routing, offered_service)
        queues[:] = np.maximum(queues + routing - offered_service, 0)
        total_utility += np.sum(realized * utilities)

        for m in range(M):
            for _ in range(realized[m]):
                ucb.update(m, utilities[m] + rng.draw_noise(noise_std))
        record(t)

    def run_pk_slot(t, order):
        """Route via Priority-K with given ordering (exploitation)."""
        nonlocal total_utility, cumulative_arrivals
        arrivals        = rng.draw_arrivals(arrival_rate)
        offered_service = rng.draw_service(service_rates)
        cumulative_arrivals    += arrivals
        cumulative_offered[:]  += offered_service

        routing  = priority_k(queues, arrivals, K, order)
        realized = np.minimum(queues + routing, offered_service)
        queues[:] = np.maximum(queues + routing - offered_service, 0)
        total_utility += np.sum(realized * utilities)

        for m in range(M):
            for _ in range(realized[m]):
                ucb.update(m, utilities[m] + rng.draw_noise(noise_std))
        record(t)

    # ══════════════════════════════════════════════════════════════════════
    # WARMUP — one slot per server, ensures all N_m >= 1 before UCB starts
    # Prevents inf → finite UCB score transition causing spurious
    # ordering changes on slot 2.
    # ══════════════════════════════════════════════════════════════════════
    t = 0
    for m in range(M):
        if t >= T:
            break
        run_slot(t, m)
        t += 1

    current_order = ucb.ucb_order()   # stable: no +inf scores remain

    # ══════════════════════════════════════════════════════════════════════
    # MAIN LOOP — Algorithm 2
    # ══════════════════════════════════════════════════════════════════════
    in_exploration   = False
    exploration_step = 0

    while t < T:
        if in_exploration:
            # Lines 6-8: round-robin, one server per slot
            run_slot(t, current_order[exploration_step])
            t += 1
            exploration_step += 1

            if exploration_step >= M:
                in_exploration   = False
                exploration_step = 0
                current_order    = ucb.ucb_order()
        else:
            # Lines 3-5: exploit with current ordering
            run_pk_slot(t, current_order)
            t += 1

            new_order = ucb.ucb_order()
            if not np.array_equal(new_order, current_order):
                current_order    = new_order
                in_exploration   = True
                exploration_step = 0

    return regret_history, queue_history, ucb


# ─────────────────────────────────────────────
# Multi-seed runner
# ─────────────────────────────────────────────

def run_multiple_seeds(n_seeds, M, T, K, arrival_rate,
                       service_rates, utilities, noise_std,
                       L, fracs, true_order):
    """
    Run all three policies over n_seeds independent seeds.

    Each seed produces THREE independent ThreeStreamRNG instances
    (one per policy) with the SAME base_seed — so all three policies
    see identical arrival and service draws per slot. Only UCPK's
    noise stream differs (Static and PK don't use it).
    """
    pk_runs = np.zeros((n_seeds, T))
    uc_runs = np.zeros((n_seeds, T))
    st_runs = np.zeros((n_seeds, T))

    for i in range(n_seeds):
        print(f"  Seed {i+1}/{n_seeds}", end="\r")

        # Same base_seed → identical arrival + service draws per policy
        # Different policy objects → independent execution paths
        rng_pk = ThreeStreamRNG(base_seed=i)
        rng_st = ThreeStreamRNG(base_seed=i)
        rng_uc = ThreeStreamRNG(base_seed=i)

        # Priority-K (true ordering known — oracle)
        pk_policy = lambda q, a, rng: priority_k(q, a, K, true_order)
        pk_runs[i], _ = simulate(
            pk_policy, M, T, arrival_rate, service_rates, utilities, L, rng_pk
        )

        # Static (fixed fractions from problem P)
        st_policy = lambda q, a, rng: static_route(a, fracs, rng.arrival)
        st_runs[i], _ = simulate(
            st_policy, M, T, arrival_rate, service_rates, utilities, L, rng_st
        )

        # UCPK (learns utility ordering online)
        uc_runs[i], _, _ = simulate_ucpk(
            M, T, K, arrival_rate, service_rates,
            utilities, noise_std, L, rng_uc
        )

    print(f"  Done ({n_seeds} seeds)      ")
    return (
        pk_runs.mean(0), pk_runs.std(0),
        uc_runs.mean(0), uc_runs.std(0),
        st_runs.mean(0), st_runs.std(0),
    )


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

if __name__ == "__main__":

    M             = 4
    T             = 10_000
    arrival_rate  = 6.0
    service_rates = np.array([3.0, 2.0, 2.0, 1.5])
    utilities     = np.array([10.0, 7.0, 4.0, 1.0])
    noise_std     = 1.0
    N_SEEDS       = 30

    K = int(4 * np.log(T))
    x_star, fracs, L = solve_static_allocation(service_rates, utilities, arrival_rate)
    true_order = np.argsort(-utilities)

    print("=" * 55)
    print(f"Critical L (0-indexed)  : {L}")
    print(f"Fully loaded servers    : {list(range(L+1))}")
    print(f"Critical server (L+1)   : {L+1}")
    print(f"Idle servers            : {list(range(L+2, M))}")
    print(f"Optimal x*              : {x_star}")
    print(f"Routing fractions       : {np.round(fracs, 4)}")
    print(f"K threshold             : {K}")
    print(f"True utility order      : {true_order}")
    print(f"Averaging over          : {N_SEEDS} seeds")
    print("=" * 55)

    print("\nRunning simulations...")
    (pk_mean, pk_std,
     uc_mean, uc_std,
     st_mean, st_std) = run_multiple_seeds(
        N_SEEDS, M, T, K, arrival_rate,
        service_rates, utilities, noise_std,
        L, fracs, true_order
    )

    t_axis = np.arange(1, T + 1)

    print(f"\nFinal Regret (mean ± std over {N_SEEDS} seeds):")
    print(f"  Priority-K : {pk_mean[-1]:.1f} ± {pk_std[-1]:.1f}")
    print(f"  UCPK       : {uc_mean[-1]:.1f} ± {uc_std[-1]:.1f}")
    print(f"  Static     : {st_mean[-1]:.1f} ± {st_std[-1]:.1f}")
    print(f"\nOrdering correct (PK < UCPK < Static): "
          f"{pk_mean[-1] < uc_mean[-1] < st_mean[-1]}")

    # ── Plot ─────────────────────────────────────────────────────────────
    os.makedirs("results", exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))

    # Mean lines
    ax.plot(t_axis, pk_mean, color="steelblue",
            linewidth=2, label=f"Priority-K  (final={pk_mean[-1]:.0f})")
    ax.plot(t_axis, uc_mean, color="forestgreen",
            linewidth=2, label=f"UCPK        (final={uc_mean[-1]:.0f})")
    ax.plot(t_axis, st_mean, color="tomato",
            linewidth=2, label=f"Static      (final={st_mean[-1]:.0f})")

    # ±1 std shaded bands
    ax.fill_between(t_axis,
                    pk_mean - pk_std, pk_mean + pk_std,
                    color="steelblue",   alpha=0.15)
    ax.fill_between(t_axis,
                    uc_mean - uc_std, uc_mean + uc_std,
                    color="forestgreen", alpha=0.15)
    ax.fill_between(t_axis,
                    st_mean - st_std, st_mean + st_std,
                    color="tomato",      alpha=0.15)

    # √T reference scaled to Static's final value
    scale = st_mean[-1] / np.sqrt(T)
    ax.plot(t_axis, scale * np.sqrt(t_axis), "k--",
            alpha=0.4, label=rf"${scale:.0f}\sqrt{{T}}$ reference")

    ax.set_xlabel("Time slot t", fontsize=12)
    ax.set_ylabel("Cumulative Regret", fontsize=12)
    ax.set_title(
        f"Cumulative Regret — mean ± 1 std ({N_SEEDS} seeds)\n"
        f"PK < UCPK < Static: "
        f"{pk_mean[-1] < uc_mean[-1] < st_mean[-1]}",
        fontsize=11
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/pk_ucpk_static_averaged.png",
                dpi=300, bbox_inches="tight")
    plt.show()
    print("\nPlot saved to results/pk_ucpk_static_averaged.png")