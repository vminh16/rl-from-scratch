[Tiếng Việt](README.md) | **English**

# Week 03 · Dynamic Programming

## Overview

Dynamic Programming (DP) solves Reinforcement Learning in the idealized setting where the full environment model $(P, R)$ is known (Sutton & Barto Chapters 3–4). Sample-based algorithms introduced in later weeks (Monte Carlo, TD, Q-learning, DQN, and world-model planning) are all approximations of these Bellman backups.

Objectives for Week 03:
1. Build a tabular MDP representation `TabularMDP` (`minirl/mdp.py`) with vectorized `bellman_expectation` and `bellman_optimality` via `np.einsum`.
2. Implement the four core DP algorithms in `minirl/agents/dp.py`: `iterative_policy_evaluation`, `exact_policy_evaluation` (solving $(I - \gamma P_\pi)v = r_\pi$), `policy_iteration`, and `value_iteration`.
3. Verify on three classic benchmarks:
   - **Gridworld 4×4** (Example 4.1)
   - **Jack's Car Rental** (Example 4.2 & Exercise 4.7)
   - **Gambler's Problem** (Example 4.3 & Exercise 4.9)

## How to Run

```bash
# 1. Gridworld 4x4 (Example 4.1 -> results/)
python weeks/w03-dp/gridworld.py --gamma 1.0

# 2. Jack's Car Rental (Example 4.2 & Exercise 4.7 -> figures/)
python weeks/w03-dp/jacks_car.py

# 3. Gambler's Problem (Example 4.3 & Exercise 4.9 -> figures/)
python weeks/w03-dp/gambler.py

# 4. Run the full Week 03 test suite
pytest tests/test_dp.py
```

## Setup

| Problem | State & Action Space | Dynamics & Rewards | Algorithms |
|---|---|---|---|
| **Gridworld 4×4** | 16 states (`0, 15` terminal), 4 actions (`up, down, left, right`) | Deterministic, `-1` per step, wall bumps stay in place, $\gamma = 1.0$ | Iterative & Exact Policy Evaluation, Policy Iteration, Value Iteration |
| **Jack's Car Rental** | $21 \times 21 = 441$ states $(c_1, c_2)$, 11 actions $a \in [-5, 5]$ | Poisson requests/returns ($\lambda_{\text{req}}=(3,4)$, $\lambda_{\text{ret}}=(3,2)$) truncated at `20` with tail folding; `+$10` per rental, `-$2` per car moved, $\gamma = 0.9$ | Policy Iteration (baseline & Exercise 4.7) |
| **Gambler's Problem** | Capital $s \in \{0..100\}$ (`0, 100` terminal), stake $a \in [1, \min(s, 100-s)]$ | Coin flip with $p_h \in \{0.4, 0.25, 0.55\}$; `+1` reward upon reaching `100`, $\gamma = 1.0$ | Value Iteration (rounding $Q$ to 5 decimals before `argmax`) |

## Results

### 1. Gridworld 4×4 (Example 4.1)

Evaluating the uniform random policy ($\pi(a \mid s) = 0.25$) with $\gamma = 1.0$:
- `iterative_policy_evaluation` ($\theta = 10^{-12}$) and `exact_policy_evaluation` (excluding terminal states to avoid a singular matrix) agree to within $< 10^{-10}$ (passing the $< 10^{-8}$ target).
- Values match Sutton & Barto Figure 4.1; both `policy_iteration` and `value_iteration` converge to the same optimal $v_*$:

| $v_{\pi_{\text{random}}}$ (Figure 4.1) | $v_*$ (Optimal) |
|---|---|
| `0, -14, -20, -22` | `0, -1, -2, -3` |
| `-14, -18, -20, -20` | `-1, -2, -3, -2` |
| `-20, -20, -18, -14` | `-2, -3, -2, -1` |
| `-22, -20, -14, 0` | `-3, -2, -1, 0` |

### 2. Jack's Car Rental (Example 4.2 & Exercise 4.7)

Exploiting conditional independence between the two lots after overnight transfers produces two `21 × 21` single-lot transition matrices, combined via outer product into a `(441, 11, 441)` `TabularMDP`:

- **Example 4.2 (Baseline):** Build time `0.064s`, total runtime `1.724s`, converged in `4` Policy Iteration steps ($\pi_0 = 0$); $V^*(0, 0) = 421.41$, $V^*(20, 20) = 636.99$.
- **Exercise 4.7 (1 free shuttle 1 → 2 + \$4 overnight parking fee when $> 10$ cars):** Build time `0.031s`, total runtime `1.141s`, converged in `4` iterations; $V^*(0, 0) = 429.95$, $V^*(20, 20) = 603.54$.

| Example 4.2 (Baseline) | Exercise 4.7 (Modified) |
|---|---|
| ![Example 4.2](figures/jacks_car_example_4_2.png) | ![Exercise 4.7](figures/jacks_car_exercise_4_7.png) |

*Observation:* In Exercise 4.7, a clear `+1` band appears along row $c_1 = 11$ (moving 1 car for free from lot 1 to lot 2 to avoid the \$4 parking penalty at lot 1), while the `-1` region for $c_2 > 10$ expands since paying \$2 to move a car beats paying the \$4 parking fee.

### 3. Gambler's Problem (Example 4.3 & Exercise 4.9)

![Gambler's Problem](figures/gambler.png)

- **$p_h = 0.4$ & $p_h = 0.25$:** Rounding $Q(s, a)$ to 5 decimal places before `argmax` recovers the classic sawtooth policy with peaks at $s \in \{25, 50, 75\}$ (`pi[25]=25, pi[50]=50, pi[75]=25`), with $V^*(50) = 0.4000$ ($p_h=0.4$) and $0.2500$ ($p_h=0.25$).
- **$p_h = 0.55$ (Exercise 4.9):** With a favorable coin ($p_h > 0.5$), the optimal policy is *timid play* — betting `1` at every state to leverage the Law of Large Numbers, driving $V^*(50) = 1.0000$.

## Checklist

- [x] `TabularMDP` stores $P, R, \gamma$, validates probability row sums equal `1`, and vectorizes backups with `np.einsum`.
- [x] All 4 DP solvers implemented: iterative & exact policy evaluation, policy iteration, value iteration.
- [x] Iterative and exact policy evaluation match to $< 10^{-8}$.
- [x] Gridworld 4×4 matches Sutton & Barto Figure 4.1 and $v_*$.
- [x] Jack's Car Rental (Example 4.2 & Exercise 4.7) completes in under 1 minute (~1.1–1.7s) with per-iteration policy heatmaps.
- [x] Gambler's Problem ($p_h \in \{0.4, 0.25, 0.55\}$) matches Figure 4.3 and Exercise 4.9.
- [x] All 20/20 tests in `tests/test_dp.py` pass.
- [ ] Mathematical proofs document `proofs/w03.pdf`.

## Proofs

Detailed mathematical derivations (target location [`proofs/w03.pdf`](../../proofs/w03.pdf)):
1. **Policy Improvement Theorem:** If $q_\pi(s, \pi'(s)) \ge v_\pi(s)$ for all $s$, then $v_{\pi'}(s) \ge v_\pi(s)$ for all $s$.
2. **Finite Convergence of Policy Iteration:** With tie-breaking favoring the existing action over the finite deterministic policy space $|A|^{|S|}$, Policy Iteration terminates in finitely many steps at the optimal fixed point.
3. **Invertibility of $I - \gamma P_\pi$ ($\gamma < 1$):** Neumann series expansion $v_\pi = (I - \gamma P_\pi)^{-1} r_\pi = \sum_{k \ge 0} \gamma^k P_\pi^k r_\pi$.

## Directory Structure

```
weeks/w03-dp/
├── README.md                              # Week 03 report (Vietnamese)
├── README.en.md                           # Week 03 report (English)
├── gridworld.py                           # Example 4.1 -> results/*.csv
├── jacks_car.py                           # Example 4.2 & Exercise 4.7 -> figures/
├── gambler.py                             # Example 4.3 & Exercise 4.9 -> figures/
├── results/
│   ├── gridworld_v_random_gamma_1.0.csv
│   └── gridworld_v_optimal_gamma_1.0.csv
└── figures/
    ├── jacks_car_example_4_2.png
    ├── jacks_car_exercise_4_7.png
    └── gambler.png
```

Shared library modules: [`minirl/mdp.py`](../../minirl/mdp.py), [`minirl/agents/dp.py`](../../minirl/agents/dp.py), [`minirl/envs/gridworld.py`](../../minirl/envs/gridworld.py), [`tests/test_dp.py`](../../tests/test_dp.py).

## Key Takeaways

1. **Unified `TabularMDP` handling:** Continuing tasks (`terminated=[]`), discounted MDPs ($\gamma < 1$), and state-dependent illegal actions can all share one `TabularMDP` interface by applying a large finite penalty (`-1e4`, avoiding `-np.inf` which causes `NaN`) and self-looping illegal transitions so every row of $P$ still sums to `1`.
2. **Poisson tail folding & independence unlock speed:** Truncating Poisson at `max_cars = 20` with tail folding is exact (not an approximation), and factoring the two independent lots builds the 441-state MDP in ~0.05s instead of minutes.
3. **Tie-breaking shapes the optimal policy:** When multiple actions share the same optimal value (as in Gambler's Problem or symmetric Gridworld cells), $V^*$ is unique while $\pi^*$ is not — rounding floating-point noise before `argmax` is essential to reproduce the textbook sawtooth policy.
