import math
import os
import matplotlib.pyplot as plt
import numpy as np
from minirl.mdp import TabularMDP
from minirl.agents.dp import value_iteration


class GamblerProblem:
    def __init__(self, goal: int = 100, p_h: float = 0.4):
        self.goal = goal
        self.p_h = p_h
        self.max_stake = goal // 2
        self.actions = np.arange(1, self.max_stake + 1, dtype = int)

    def to_mdp(self, gamma: float = 0.9) -> TabularMDP:
        S = self.goal + 1
        A = len(self.actions)
        P = np.zeros((S, A, S), dtype = np.float64)
        R = np.full((S, A), -1e4, dtype = np.float64)

        # terminate states
        for s in (0, self.goal):
            P[s, :, s] = 1.0
            R[s, :] = 0.0
        for s in range(1, self.goal):
            max_a = min(s, self.goal - s)
            for ai, a in enumerate(self.actions):
                a_int = int(a)
                if a_int > max_a:
                    P[s, ai, s] = 1.0
                    continue
                P[s, ai, s + a_int] += self.p_h
                P[s, ai, s - a_int] += 1 - self.p_h
                # reward = 1 when win
                R[s, ai] = self.p_h if (s + a_int == self.goal) else 0.0

        return TabularMDP(P = P, R = R, terminated = [0, self.goal], gamma = gamma)
def solve_gambler(p_h: float, theta: float = 1e-9) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    env = GamblerProblem(p_h = p_h)
    mdp = env.to_mdp(gamma = 1.0)

    # store some sweep
    v_sweeps: dict[int, np.ndarray] = {}
    v = np.zeros(mdp.num_states, dtype = np.float64)
    for sweep in range(1, 33):
        v = mdp.bellman_optimality(v)
        if sweep in (1, 2, 3, 32):
            v_sweeps[sweep] = v.copy()
    
    v_star, _ = value_iteration(mdp = mdp, theta = theta, max_eval_iter = 100_000)

    # round Q before agrmax because v_star coverange approximately v_optimal with noise theta
    Q = mdp.compute_q(v_star)
    Q_r = np.round(Q, 5)
    pi_star = np.argmax(Q_r, axis = 1) + 1 # action start 1
    pi_star[0] = pi_star[env.goal] = 0

    return v_star, pi_star, v_sweeps

def plot_gambler(results: dict[float, tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]], save_path: str) -> None:
    states = np.arange(1, 100)
    n_cases = len(results)
    fig, axes = plt.subplots(2, n_cases, figsize=(5.5 * n_cases, 8), sharex=True)

    for col, (p_h, (v_star, pi_star, v_sweeps)) in enumerate(results.items()):
        ax_v = axes[0, col]
        for sweep, v_s in v_sweeps.items():
            ax_v.plot(states, v_s[1:100], alpha=0.6, label=f"sweep {sweep}")
        ax_v.plot(states, v_star[1:100], color="black", linewidth=2, label="final $V^*$")
        ax_v.set_title(f"Value Estimates ($p_h = {p_h}$)")
        ax_v.set_ylabel("Value estimate")
        ax_v.legend(fontsize=8)
        ax_v.grid(alpha=0.3)

        ax_p = axes[1, col]
        ax_p.step(states, pi_star[1:100], where="mid")
        ax_p.set_title(f"Final Policy ($p_h = {p_h}$)")
        ax_p.set_xlabel("Capital")
        ax_p.set_ylabel("Final policy (stake)")
        ax_p.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)

def main():
    os.makedirs("weeks/w03-dp/figures", exist_ok = True)
    results = {}
    for p_h in (0.4, 0.25, 0.55):
        v_star, pi_star, pi_sweep = solve_gambler(p_h)
        results[p_h] = (v_star, pi_star, pi_sweep)
        print(
            f"[p_h={p_h}] pi[25]={pi_star[25]}, pi[50]={pi_star[50]}, pi[75]={pi_star[75]}, "
            f"V*[50]={v_star[50]:.4f}"
        )
    plot_gambler(results, "weeks/w03-dp/figures/gambler.png")


if __name__ == "__main__":
    main()
    
        