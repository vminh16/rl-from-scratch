import numpy as np 
import math 
import os
import time
import matplotlib.pyplot as plt 
from minirl.mdp import TabularMDP
from minirl.agents.dp import policy_iteration
# environment for Jack's car

class CarRental:
	def __init__(self, max_cars: int = 20, max_move: int = 5, 
				rental_reward: float = 10.0, move_cost: float = 2.0,
				modified: bool = False):
		self.max_cars = max_cars
		self.max_move = max_move
		self.rental_reward = rental_reward
		self.move_cost = move_cost
		self.modified = modified  # exercise 4.7
		self.actions = np.arange(-self.max_move, self.max_move + 1, dtype = int)

	def _pmf_poisson(self, lamb: float) -> np.ndarray:
		# poisson distribution from 0 to max cars 
		k = np.arange(0, self.max_cars + 1, dtype = int)
		factorials = np.array([math.factorial(i) for i in k])
		pmf = (np.exp(-lamb) * lamb ** k) / factorials
		# cutting the tail
		pmf[-1] = 1.0 - sum(pmf[:-1])
		return pmf # (self.max_cars + 1, )
	
	def _build_location_dynamics(self, lambda_requests: float, lambda_returns: float) -> tuple[np.ndarray, np.ndarray]:
		"""
		Dynamics for a single location, 
		input:
			lambda_requests: average demand for vehicle rentals
			lambda_returns: average vehicle returns
		output:
			P_loc[n, n_next]: probability when start at n and end the day at n_next
			r_loc[n]: expected return when n location start with n cars 
		"""
		n_state_1d = self.max_cars + 1
		p_req = self._pmf_poisson(lambda_requests)
		p_ret = self._pmf_poisson(lambda_returns)

		n = np.arange(0, self.max_cars + 1)[:, None, None] #(21, 1, 1)
		req = np.arange(self.max_cars + 1)[None, :, None] #(1, 21, 1)
		ret = np.arange(self.max_cars + 1)[None, None, :] #(1, 1, 21)

		rental = np.minimum(n, req) # (21, 21, 1) số lượng xe có tại axis = 0, số  xe thuê tại axis = 1, giá trị biểu diễn số lượng xe có thể  mượn
		next_n = np.minimum(n - rental + ret, self.max_cars) # (21, 21, 21) biểu diễn mỗi cặp n, req, ret có thể xảy ra

		probs = p_req[None, :, None] * p_ret[None, None, :] # (1, 21, 21)
		r_loc = np.sum(self.rental_reward * rental[:, :, 0] * p_req[None, :,], axis = 1) # 21
		P_loc = np.zeros((n_state_1d, n_state_1d))

		for c in range(n_state_1d):
			np.add.at(P_loc[c], next_n[c].ravel(), probs[0].ravel())
		
		return P_loc, r_loc

	def _action_cost(self, a: int, n1: int, n2: int) -> float:
		"""
		Ex 4.7: cost of moving cars and parking fee
		return cost
		"""
		if not self.modified:
			return self.move_cost * abs(a)
		# free the first move from A to B
		if a >0:
			cost = max(0, a - 1) * self.move_cost
		else:
			cost = self.move_cost * abs(a)
		
		# > 10 in night, 4$ per location
		if n1 > 10:
			cost += 4.0
		if n2 > 10:
			cost += 4.0
		return cost

		return

	def to_mdp(self, gamma = 0.9) -> TabularMDP:
		P1, r1 = self._build_location_dynamics(3, 3)
		P2, r2 = self._build_location_dynamics(4, 2)

		n1d = self.max_cars + 1
		S = n1d ** 2 # location A n1 state, location B n2 state
		A = len(self.actions)

		P = np.zeros((S, A, S), dtype = np.float64 )
		R = np.full((S, A), -1e4, dtype = np.float64)

		for c1 in range(n1d):
			for c2 in range(n1d):
				s = c1 * n1d + c2
				for a_i, a in enumerate(self.actions):
					# illegal action: stay in place (row of P must still sum to 1)
					a_int = int(a)
					if a > c1 or -a > c2:
						P[s, a_i, s] = 1.0
						continue

					n1 = min(self.max_cars, c1 - a)
					n2 = min(self.max_cars, c2 + a)

					P[s, a_i] = np.outer(P1[n1], P2[n2]).ravel()

					R[s, a_i] = r1[n1] + r2[n2] - self._action_cost(a, n1, n2)

		return TabularMDP(P = P, R = R, terminated = [], gamma = gamma)


def plot_policy_history(policy_history: list[np.ndarray], 
						v_star: np.ndarray,
						actions: np.ndarray, 
						max_cars: int, 
						save_path: str, 
						title_prefix: str
						) -> None:
	"""
	Policy heat map for each Policy Iteration + V* 
	"""
	n1d = max_cars + 1
	n_plots = len(policy_history) + 1
	cols = min(3, n_plots)
	rows = math.ceil(n_plots / cols)

	fig, axes = plt.subplots(rows, cols, figsize = (5 * cols, 4.5 * rows))
	axes = np.atleast_1d(axes).ravel()

	for idx, pi in enumerate(policy_history):
		ax = axes[idx]
		grid = actions[pi].reshape(n1d, n1d)
		im = ax.imshow(grid, origin = "lower", cmap = "coolwarm", vmin=-5, vmax=5)
		ax.set_xlabel("# Cars at Location 2")
		ax.set_ylabel("# Cars at Location 1")
		fig.colorbar(im, ax = ax, fraction = 0.046, pad = 0.04)

	ax_v = axes[len(policy_history)]
	v_grid = v_star.reshape(n1d, n1d)
	im_v = ax_v.imshow(v_grid, origin = "lower", cmap = "viridis")
	ax_v.set_title(f'{title_prefix} - $V^*$' )
	ax_v.set_xlabel("# Cars at Location 2")
	ax_v.set_ylabel("# Cars at Location 1")
	fig.colorbar(im_v, ax=ax_v, fraction=0.046, pad=0.04)

	for j in range(n_plots, len(axes)):
		axes[j].axis("off")

	plt.tight_layout()
	plt.savefig(save_path, dpi=150)
	plt.close(fig)

def run_experiment(modified: bool, fig_name: str, label: str):
	t0 = time.perf_counter()
	env = CarRental(modified = modified)
	mdp = env.to_mdp(gamma = 0.9)
	t_build = time.perf_counter() - t0

	initial_pi = np.full(mdp.num_states, env.max_move, dtype=int) # action 0
	v_star, pi_star, history = policy_iteration(mdp, theta = 1e-6, store_history = True, initial_policy = initial_pi)
	t_total = time.perf_counter() - t0

	print(
		f"[{label}] build={t_build: .3f}s | total = {t_total: .3f}s | "
		f"iter = {len(history) - 1} | V*(0, 0) = {v_star[0]:.2f}, V*(20, 20) = {v_star[-1]:.2f}"
	)

	out_path = os.path.join("weeks/w03-dp/figures", fig_name)
	plot_policy_history(
		policy_history = history,
		v_star = v_star,
		actions = env.actions,
		max_cars = env.max_cars,
		save_path = out_path,
		title_prefix = label
	)

def main():
	os.makedirs("weeks/w03-dp/figures", exist_ok=True)
	run_experiment(modified=False, fig_name="jacks_car_example_4_2.png", label="Example 4.2")
	run_experiment(modified=True, fig_name="jacks_car_exercise_4_7.png", label="Exercise 4.7")

if __name__ == "__main__":
	main()

		



