import numpy as np
from typing import Any
from minirl.mdp import TabularMDP


class GridWorld4x4:
	# (d_row, d_col); row 0 is the top row
	ACTION = [(-1, 0), (1, 0), (0, -1), (0, 1)]
	ACTION_NAME = ['up', 'down', 'left', 'right']

	def __init__(self):
		self.rows = 4
		self.cols = 4
		self.num_states = 16
		self.num_actions = 4
		self.current_state = 0
		self.terminal_state = [0, 15]

	def reset(self, rng: np.random.Generator | None = None) -> int:
		non_terminal = [s for s in range(self.num_states) if s not in self.terminal_state]
		if rng is not None:
			self.current_state = int(rng.choice(non_terminal))
		else:
			self.current_state = int(np.random.choice(non_terminal))
		return self.current_state

	def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
		# output: next_state, reward, terminated, truncated, info (same interface as core.py)
		if self.current_state in self.terminal_state:
			return self.current_state, 0.0, True, False, {}
		r, c = self.current_state // self.cols, self.current_state % self.cols
		dr, dc = self.ACTION[action]
		nr, nc = r + dr, c + dc

		if 0 <= nr < self.rows and 0 <= nc < self.cols:
			next_state = nr * self.cols + nc
		else:
			next_state = self.current_state

		self.current_state = next_state
		terminated = next_state in self.terminal_state
		return next_state, -1.0, terminated, False, {}

	def to_mdp(self, gamma: float = 0.9) -> TabularMDP:
		P = np.zeros((self.num_states, self.num_actions, self.num_states), dtype=np.float64)
		R = np.full((self.num_states, self.num_actions), -1, dtype=np.float64)

		for s in range(self.num_states):
			# terminal states are absorbing with zero reward
			if s in self.terminal_state:
				P[s, :, s] = 1
				R[s, :] = 0
				continue

			r, c = s // self.cols, s % self.cols
			for a, (dr, dc) in enumerate(self.ACTION):
				nr, nc = r + dr, c + dc

				if 0 <= nr < self.rows and 0 <= nc < self.cols:
					next_state = nr * self.cols + nc
				else:
					next_state = s

				P[s, a, next_state] = 1.0
		return TabularMDP(P=P, R=R, terminated=self.terminal_state, gamma=gamma)
