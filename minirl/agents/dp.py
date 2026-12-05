import numpy as np 
from typing import Sequence
from minirl.mdp import TabularMDP

__all__ = [
	"iterative_policy_evaluation",
	"exact_policy_evaluation",
	"policy_iteration",
	"value_iteration",
]

def iterative_policy_evaluation(mdp: TabularMDP, pi: np.ndarray, theta: float = 1e-6, max_iter: int = 100_000, initial_v: np.ndarray | None = None):
	v = np.zeros(mdp.num_states, dtype = np.float64) if initial_v is None else np.copy(initial_v)

	for _ in range(max_iter):
		next_v = mdp.bellman_expectation(pi, v)
		for t in mdp.terminated:
			next_v[t] = 0
		if np.max(np.abs(v - next_v)) <= theta:
			return next_v
		v = next_v
	return v

def exact_policy_evaluation(mdp: TabularMDP, pi: np.ndarray, terminal_states: Sequence[int] | None = None) -> np.ndarray:
	s = mdp.num_states
	term = terminal_states if terminal_states is not None else mdp.terminated

	# p_pi = P(s, s'), shape = (s, s)
	# r_pi = R(s), shape = (s,)
	if pi.ndim == 2:
		p_pi = np.einsum('sa, san -> sn', pi, mdp.P)
		r_pi = np.einsum('sa,sa->s', pi, mdp.R)
	elif pi.ndim == 1: #(s,)
		p_pi = mdp.P[np.arange(s), pi]
		r_pi = mdp.R[np.arange(s), pi]

	if np.isclose(mdp.gamma, 1, atol=1e-6) and len(term) > 0:
		non_term = [s for s in range(s) if s not in term]
		p_nt = p_pi[np.ix_(non_term, non_term)]
		r_nt = r_pi[non_term]
		I_nt = np.eye(len(non_term))
		v_nt = np.linalg.solve(I_nt-mdp.gamma * p_nt, r_nt)
		v = np.zeros(s, dtype = np.float64)
		v[non_term] = v_nt
		return v 
	I = np.eye(s)
	return np.linalg.solve(I - mdp.gamma * p_pi, r_pi)

def policy_iteration(mdp: TabularMDP, theta: float = 1e-8, max_eval_iter: int = 100_000, store_history: bool = False, initial_policy: np.ndarray = None)-> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
	S = mdp.num_states
	if initial_policy is not None:
		pi = initial_policy
	else: pi = np.zeros(S, dtype = int)
	v = np.zeros(S, dtype = np.float64)
	policy_history = [np.copy(pi)] if store_history else []

	while True:
		# policy evaluation
		v = iterative_policy_evaluation(mdp, pi, theta, max_eval_iter, initial_v = v)
		q_pi = mdp.compute_q(v)
		policy_stable = True
		new_pi = np.copy(pi) 

		#policy improvement
		for s in range(S):
			if s in mdp.terminated:
				continue
			
			old_action = pi[s]
			best_q = np.max(q_pi[s])
			# tie-breaker
			if np.isclose(best_q, q_pi[s, old_action], rtol = 1e-10):
				new_pi[s] = old_action
			else:
				new_pi[s] = int(np.argmax(q_pi[s]))
				policy_stable = False
		pi = new_pi
		if policy_stable:
			break 
		if store_history:
			policy_history.append(new_pi)
	if store_history:
		return v, pi, policy_history
	return v, pi 


def value_iteration(mdp: TabularMDP, theta: float = 1e-8, max_eval_iter: int = 100_000) -> tuple[np.ndarray, np.ndarray] :
	S = mdp.num_states
	v = np.zeros(S, dtype = np.float64)
	for _ in range(max_eval_iter):

		v_next = mdp.bellman_optimality(v)
		delta = np.max(np.abs(v - v_next))
		v = v_next
		if delta <= theta:
			break
	q = mdp.compute_q(v)
	pi = np.argmax(q, axis = -1)
	return v, pi 