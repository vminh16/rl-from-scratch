[Tiếng Việt](README.md) | **English**

# Week 01 · MiniRL Framework and Tic-Tac-Toe

## Overview

Build a shared experimental framework for the entire roadmap (`Env`/`Agent` interfaces, a unified `run_episode` loop, fixed seeding, CSV logging, and mean ± SE curve plotting), then validate it on a small problem with a known solution: a tabular TD agent playing Tic-Tac-Toe (Sutton & Barto Section 1.5). Subsequent weeks simply plug new algorithms and environments into this framework so results remain directly comparable.

## How to Run

```bash
pip install -e ".[dev]"

# Train: 5 seeds x 20,000 games -> results/
python weeks/w01-tictactoe/run.py --seeds 0 1 2 3 4 --episodes 20000

# (Optional) variant skipping updates after exploratory moves -> results_no_explore/
python weeks/w01-tictactoe/run.py --no_explore_update

# Plot figures -> figures/
python weeks/w01-tictactoe/plot.py

# Run tests
pytest weeks/w01-tictactoe tests/test_core.py

# Play interactively against the trained agent
python weeks/w01-tictactoe/play.py
```

## Setup

| Component | Details |
|---|---|
| Environment | 3×3 board, agent plays X first, stochastic random opponent built into the environment. Rewards: `+1` win, `0` draw, `-1` loss |
| Agent | `AfterstateTD`: value table $V$ over afterstates (board state immediately after the agent's move), $\epsilon$-greedy action selection over $V$ |
| Update Rule | $V(S'_{t-1}) \leftarrow V(S'_{t-1}) + \alpha\,[\,V(S'_t) - V(S'_{t-1})\,]$; terminal targets: `1` (win), `0.5` (draw), `0` (loss) |
| Hyperparameters | $\alpha = 0.1$, $\epsilon = 0.1$, initial $V = 0.5$ |
| Experiments | 5 seeds (0–4) × 20,000 games, all trained online with $\epsilon$-exploration |

## Results

![Win, Draw, Loss Rates](figures/outcomes.png)

Mean ± SE (5 seeds), evaluated over the **last 2,000 games** per seed:

| Metric | Update on Exploratory Moves | Skip Exploratory Moves (Book) |
|---|---|---|
| Win | 0.946 ± 0.002 | 0.908 ± 0.009 |
| Draw | 0.034 ± 0.003 | 0.058 ± 0.006 |
| Loss | 0.020 ± 0.001 | 0.034 ± 0.006 |
| **Non-loss** | **0.980 ± 0.001** | 0.966 ± 0.006 |

Note: rates are measured during training, so they still include random moves from $\epsilon = 0.1$. Part of the remaining loss rate comes from exploration rather than suboptimal value estimates.

### Comparison: Updating With vs. Without Exploratory Moves

![Comparison](figures/compare_explore.png)

In this setup, skipping exploratory updates (as in the textbook) results in a slightly higher loss rate and larger variance across seeds. The difference in loss rate is ~0.014 (~2× SE), which is suggestive rather than definitive with 5 seeds.

Average return curve: [`figures/learning_curve.png`](figures/learning_curve.png).

## Checklist

- [x] Non-loss rate $\ge 90\%$ against a random opponent after 20,000 games (5 seeds): achieved `0.980 ± 0.001`
- [x] All tests passing (30 tests: env, agent, core, logger, plotting)
- [x] Reproducibility with identical seeds (`test_same_seed_gives_same_results`)
- [x] DFS from empty board counts exactly 5,478 valid states (verified by test)
- [x] Correctly detects all 8 winning lines and rejects occupied cells (verified by test)
- [x] Win/draw/loss rate curves over games, mean ± SE
- [x] Implemented and compared both update variants (with and without exploratory updates)
- [ ] Self-play experiment checking whether draw rate increases: in progress

## Proofs

[`proofs/w01.pdf`](../../proofs/w01.pdf):
- Theorem 1: With constant $\alpha$, $V_n=(1-\alpha)^nV_0+\sum_{i=1}^{n}\alpha(1-\alpha)^{n-i}G_i$ and the weights sum to 1.
- Theorem 2: With $\alpha_n = 1/n$, $V_n$ equals the exact sample average $\frac{1}{n}\sum_{i=1}^n G_i$.

## Directory Structure

```
weeks/w01-tictactoe/
├── README.md              # Week 01 report (Vietnamese)
├── README.en.md           # Week 01 report (English)
├── run.py                 # training: --seeds, --episodes, --no_explore_update
├── plot.py                # generates all plots in figures/
├── play.py                # play against the trained agent
├── week01_test/           # week 01 tests
├── results/               # seed_0..4.csv, config.json, agent_v_table.pkl
├── results_no_explore/    # variant skipping exploratory updates
└── figures/               # outcomes.png, learning_curve.png, compare_explore.png
```

Shared modules: `minirl/core.py`, `minirl/utils/{seeding,logger,plotting}.py`, `minirl/envs/tictactoe.py`, `minirl/agents/td_value.py`.

## Key Takeaways

1. Loss rate drops from ~17% (game 500) to ~4% after ~3,000 games, then tapers slowly to ~2% by game 20,000: most learning happens early.
2. Skipping exploratory updates is not automatically better. Against a random opponent, learning from exploratory moves yielded higher and more consistent performance across seeds.
3. A shared framework keeps experimentation clean: toggling a single flag in `run.py` produces a new variant, and the same `plot.py` compares both.
