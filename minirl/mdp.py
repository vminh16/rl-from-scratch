import numpy as np 
from typing import Sequence


class TabularMDP:
	def __init__(self, P: np.ndarray, R: np.ndarray, terminated: Sequence[int] | None = None, gamma: float = 0.99) -> None:
		self.P = np.asarray(P, dtype = np.float64) #shape = (s, a, s')
		self.R = np.asarray(R, dtype = np.float64) #shape = (s, a)
		self.gamma = float(gamma)
		self.terminated = list(terminated) if terminated is not None else []
		self.num_states, self.num_actions = self.R.shape

		#check shape:
		if self.P.shape != (self.num_states, self.num_actions, self.num_states):
			raise ValueError("Shape of P(s, a, s') must be (s, a, s')")

		# every row P[s, a, :] must sum to 1
		row_sum = self.P.sum(axis = -1) # (s, a)
		if not np.allclose(row_sum, 1, atol = 1e-5):
			raise ValueError("Each row P[s, a, :] must sum to 1")

	def compute_q(self, v: np.ndarray) -> np.ndarray:
		expected_future = np.einsum('san,n->sa', self.P, v) # sum_{s'}(P(s, a, s') * v(s'))
		return self.R + self.gamma * expected_future #(s, a)

	def bellman_expectation(self, pi: np.ndarray, v: np.ndarray) -> np.ndarray:
		q_pi = self.compute_q(v)

		# policy is probability distribution: pi.shape = (s, a)
		if pi.ndim == 2:
			return np.einsum('sa,sa->s', pi, q_pi)
		# policy deterministics: pi.shape = (s,)
		elif pi.ndim == 1:
			return q_pi[np.arange(self.num_states), pi]
		else:
			raise ValueError('policy must be shape (S, A) or (S,)')

	def bellman_optimality(self, v: np.ndarray) -> np.ndarray:
		q_pi = self.compute_q(v) #(s, a)
		v_next = np.max(q_pi, axis = 1)
		for t in self.terminated:
			v_next[t] = 0 
		return v_next
