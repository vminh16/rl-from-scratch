import os
import argparse
import numpy as np 
from minirl.envs.gridworld import GridWorld4x4
from minirl.agents.dp import(
    policy_iteration,
    value_iteration,
    iterative_policy_evaluation, 
    exact_policy_evaluation
)

def print_grid(v: np.ndarray, title: str) -> None:
    print(f"\n --- {title} ---")
    grid = v.reshape(4, 4)
    for row in grid:
        print(" ".join(f'{val:6.1f}' for val in row))

def main():
    os.makedirs('weeks/w03-dp/results', exist_ok=True)
    env = GridWorld4x4()
    parser = argparse.ArgumentParser()
    parser.add_argument("--gamma", type=float, default=1.0)
    args = parser.parse_args()
    mdp = env.to_mdp(gamma=args.gamma)

    # stochastic policy evaluation
    pi_random = np.full((mdp.num_states, mdp.num_actions), 0.25)
    v_iter = iterative_policy_evaluation(mdp, pi_random, theta=1e-12) 
    v_exact = exact_policy_evaluation(mdp, pi_random)

    print_grid(v_iter, "Iterative Policy Evaluation")
    print_grid(v_exact, "Exact Policy Evaluation")
    print(f'Diff: {np.abs(v_iter - v_exact)}')
    
    # find optimal policy with value iteration
    v_star, pi_star = value_iteration(mdp, theta=1e-12) 
    print('\nOptimal policy with value iteration') 
    print_grid(v_star, "Optimal Policy")
    
    # policy iteration
    print('\nOptimal policy with policy iteration')
    v_star_pi, pi_star_pi = policy_iteration(mdp)
    print_grid(v_star_pi, "Optimal Policy")

    #save result
    np.savetxt(f"weeks/w03-dp/results/gridworld_v_random_gamma_{args.gamma}.csv", v_exact.reshape(4, 4), delimiter=",", fmt="%.4f")
    np.savetxt(f"weeks/w03-dp/results/gridworld_v_optimal_gamma_{args.gamma}.csv", v_star_pi.reshape(4, 4), delimiter=",", fmt="%.4f")
    print("save result")



if __name__ == "__main__":
    main()