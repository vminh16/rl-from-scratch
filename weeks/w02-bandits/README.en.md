[Tiếng Việt](README.md) | **English**

# Week 02 · Multi-Armed Bandits

## Overview

Multi-armed bandits are Reinforcement Learning stripped to its core: removing state transitions ($S$) to isolate the fundamental **exploration vs. exploitation** trade-off (Sutton & Barto Chapter 2). Modern RL exploration mechanisms ($\epsilon$-greedy in DQN, entropy bonuses in SAC, UCB in MCTS) all trace back to these ideas.

Objectives for Week 02:
1. Build a fully vectorized 10-armed testbed (`Vectorize10ArmsBandit`) in NumPy where a single `step` call processes 2,000 bandit tasks in parallel ($2000 \times 10$ arrays) with zero Python loops over environments.
2. Implement and compare 4 core exploration mechanisms:
   - $\epsilon$-Greedy (sample-average $1/n$ and constant step-size $\alpha$).
   - Optimistic Initial Values.
   - Upper Confidence Bound (UCB).
   - Gradient Bandit with Softmax preferences (with and without baseline).
3. Study the non-stationary bandit setting with random-walk drifts ($\sigma = 0.01$).
4. Reproduce the classic Sutton & Barto Chapter 2 figures: Figures 2.2, 2.3, 2.4, 2.5, and the parameter-sweep Figure 2.6.

## How to Run

```bash
# 1. Run main experiments (5 seeds x 2,000 envs x 1,000 steps)
python weeks/w02-bandits/run.py --exp eps_greedy --seeds 1 2 3 4 5
python weeks/w02-bandits/run.py --exp ucb --seeds 1 2 3 4 5
python weeks/w02-bandits/run.py --exp gradient --seeds 1 2 3 4 5
python weeks/w02-bandits/run.py --exp gradient_without_baseline --seeds 1 2 3 4 5
python weeks/w02-bandits/run.py --exp optimistic --seeds 1 2 3 4 5
python weeks/w02-bandits/run.py --exp nonstationary --seeds 1 2 3 4 5

# 2. Full parameter sweep (reproduces Figure 2.6 -> results/sweep.csv)
python weeks/w02-bandits/sweep.py

# 3. Plot all 6 comparison figures -> figures/
python weeks/w02-bandits/plot.py

# 4. Run all unit and deliverable tests
pytest weeks/w02-bandits
```

## Setup

| Algorithm | Exploration Mechanism | Primary Update Rule | Default Hyperparameters |
|---|---|---|---|
| **$\epsilon$-Greedy** | Uniform random action with probability $\epsilon$ | $Q(A) \leftarrow Q(A) + \frac{1}{N(A)} [R - Q(A)]$ | $\epsilon = 0.1$, $Q_0 = 0$ |
| **Optimistic Greedy** | High initial value estimate $Q_0$ | $Q(A) \leftarrow Q(A) + \alpha [R - Q(A)]$ | $Q_0 = 5.0, \epsilon = 0.0, \alpha = 0.1$ |
| **UCB** | Uncertainty bonus from Hoeffding's inequality | $A_t = \arg\max_a \left[ Q(a) + c \sqrt{\frac{\ln t}{N(a)}} \right]$ | $c = 2.0$ |
| **Gradient Bandit** | Preference ascent on softmax policy $\pi(a)$ | $H(a) \leftarrow H(a) + \alpha (R - \bar{R})(\mathbf{1}_{A=a} - \pi(a))$ | $\alpha = 0.1$, with baseline $\bar{R}$ |
| **Non-stationary** | Exponential recency-weighted constant step-size | $Q(A) \leftarrow Q(A) + \alpha [R - Q(A)]$ | $\epsilon = 0.1, \alpha = 0.1, \sigma = 0.01$ |

## Results

### 1. Overall Algorithm Comparison (5 seeds, 2,000 tasks, 1,000 steps)

![Algorithm Comparison](figures/bandit_algorithms_comparison.png)

Averages over the last 100 steps ($t = 901 \dots 1000$):
* **UCB ($c=2$)**: Mean reward $\approx 1.40$, optimal action $\approx 85\%$. Explores efficiently without wasting late steps on random actions.
* **Optimistic ($Q_0=5, \epsilon=0$)**: Optimal action $\approx 85\%$, mean reward $\approx 1.45$.
* **$\epsilon$-Greedy ($\epsilon=0.1$)**: Optimal action $\approx 80\%$ (upper-bounded by $1 - \epsilon + \frac{\epsilon}{10} = 91\%$).
* **Gradient Bandit ($\alpha=0.1$)**: Optimal action $\approx 84\%$.

### 2. Optimistic Initial Values vs. $\epsilon$-Greedy (Figure 2.3)

![Optimistic vs Epsilon-Greedy](figures/bandit_optimistic_initial_values.png)

* **Early phase ($t < 150$)**: Optimistic pays an initial exploration penalty because every arm starts with $Q_0 = 5.0$, forcing the agent to try all arms.
* **Late phase ($t > 300$)**: Optimistic overtakes $\epsilon$-greedy and maintains a higher optimal-action rate since it avoids the 10% random exploration tax.

### 3. UCB vs. $\epsilon$-Greedy (Figure 2.4)

![UCB vs Epsilon-Greedy](figures/bandit_ucb_vs_epsilon_greedy.png)

UCB learns faster early on and sustains superior asymptotic performance because suboptimal arms are sampled only logarithmically: $\mathcal{O}(\ln t)$.

### 4. Parameter Sweep (Figure 2.6)

![Parameter Sweep](figures/bandit_parameter_sweep.png)

Reproduces Sutton & Barto Figure 2.6 on a $\log_2$ parameter scale:
* All 4 algorithms exhibit clean **inverted-U** profiles:
  - Too small: insufficient exploration $\rightarrow$ stuck on suboptimal arms.
  - Optimal region: balanced exploration and exploitation.
  - Too large: over-exploration or instability $\rightarrow$ degraded performance.
* Observed optima:
  - $\epsilon$-greedy: $\epsilon \approx 1/16$
  - Gradient Bandit: $\alpha \approx 1/4$
  - UCB: $c \approx 1/2 - 1$
  - Optimistic Greedy: $Q_0 \approx 1 - 2$

### 5. Gradient Bandit: Impact of Baseline (Figure 2.5)

![Gradient Bandit](figures/bandit_gradient_bandit.png)

* With zero-mean $q_*(a) \sim \mathcal{N}(0, 1)$, rewards are naturally centered near 0 so removing the baseline still performs reasonably well.
* When rewards are shifted by $+4.0$, removing the baseline collapses optimal-action rate ($<40\%$) because all rewards are positive and reinforce every selected arm; keeping the baseline preserves $>83\%$ optimal action by centering updates around expected reward.

### 6. Tracking a Non-stationary Problem

![Non-stationary](figures/bandit_nonstationary.png)

When $q_*(a)$ drifts via a random walk ($\sigma = 0.01$ per step), constant step-size $\alpha = 0.1$ adapts continuously to the shifting reward distribution.

## Checklist

- [x] Vectorized all 2,000 tasks in 2D NumPy arrays with no Python loops over environments.
- [x] Implemented all 4 algorithms: $\epsilon$-Greedy, UCB, Optimistic Initial Values, Gradient Bandit.
- [x] Reproduced Sutton & Barto Figures 2.2, 2.3, 2.4, 2.5, and 2.6.
- [x] Generated $\ge 5$ high-resolution plots in `figures/` (6 figures produced).
- [x] Saved full parameter sweep data in `results/sweep.csv`.
- [x] All automated tests (`pytest weeks/w02-bandits`) pass 100% (91 tests).
- [x] Mathematical derivations documented in `proofs/w02.pdf`.

## Proofs

Detailed derivations in [`proofs/w02.pdf`](../../proofs/w02.pdf):
1. **Bandit Policy Gradient Theorem (Sutton & Barto Section 2.8)**:
   Proves that the gradient of expected reward $\nabla \mathbb{E}[R_t]$ with respect to preferences $H_t(a)$ equals:
   $$\frac{\partial \mathbb{E}[R_t]}{\partial H_t(a)} = \sum_x \pi_t(x)(q_*(x) - B_t)\left(\mathbf{1}_{x=a} - \pi_t(a)\right) = \mathbb{E}\left[ (R_t - b_t)\left(\mathbf{1}_{A_t=a} - \pi_t(a)\right) \right]$$
   for any baseline $b_t$ independent of action $A_t$.
2. **Hoeffding's Bound and UCB Derivation**:
   Derives from Hoeffding's inequality for bounded random variables that the probability of the true mean exceeding $Q_t(a) + U_t(a)$ is bounded by $t^{-4}$, yielding the exploration bonus $c \sqrt{\frac{\ln t}{N_t(a)}}$.

## Directory Structure

```
weeks/w02-bandits/
├── README.md               # Week 02 report (Vietnamese)
├── README.en.md            # Week 02 report (English)
├── run.py                  # single experiments: --exp, --seeds, --runs, --steps
├── sweep.py                # parameter sweep for Figure 2.6 -> results/sweep.csv
├── plot.py                 # generates all 6 figures in figures/
├── week02_test/            # deliverable and unit tests
├── results/                # sweep.csv and per-experiment .npy outputs
│   ├── eps_greedy/
│   ├── ucb/
│   ├── gradient/
│   ├── gradient_without_baseline/
│   ├── optimistic/
│   └── nonstationary/
└── figures/                # 6 reference PNG figures
    ├── bandit_algorithms_comparison.png
    ├── bandit_optimistic_initial_values.png
    ├── bandit_ucb_vs_epsilon_greedy.png
    ├── bandit_parameter_sweep.png
    ├── bandit_gradient_bandit.png
    └── bandit_nonstationary.png
```

## Key Takeaways

1. **Exploration is more than random noise:** $\epsilon$-Greedy wastes late steps on arms already known to be poor. UCB and Optimistic Greedy show that **directed exploration** (driven by uncertainty or optimistic priors) consistently outperforms purely random exploration.
2. **Baselines are critical in Policy Gradient:** When rewards have a large positive offset, omitting the baseline causes every sampled action to receive a positive update, biasing the policy toward early frequencies. Subtracting $\bar{R}_t$ isolates actions that perform better or worse than expected.
3. **Vectorization with NumPy scales experimentation:** Running 2,000 environments in parallel on 2D arrays takes under 1 second for 1,000 steps — an essential foundation for vectorized Deep RL environments in later weeks.
