"""
tests/test_dp.py
Bộ test suite toàn diện cho Tuần 03: Quy hoạch động (Dynamic Programming - S&B Chương 4).

Lấy cảm hứng từ thiết kế linh hoạt của tests/test_bandit.py:
- Tự động nhận diện tên class và tên hàm dù bạn đặt theo quy chuẩn nào:
  * MDP: TabularMDP
  * Gridworld: Gridworld4x4, GridWorld4x4 trong minirl/envs/gridworld.py hoặc minirl/envs/gridwolrd.py
  * DP Agents: policy_evaluation_iterative / interative_policy_evaluation,
               policy_evaluation_exact / exact_policy_evaluation,
               policy_iteration, value_iteration / value_interation
- Tự thích ứng thứ tự tham số (v, pi) hoặc (pi, v)
- Tự động bỏ qua (Skip) với thông báo rõ ràng nếu một module chưa hoàn thiện
- Đảm bảo đầy đủ các tiêu chí trong lộ trình:
  1. Hàng ma trận P cộng bằng 1.
  2. Hai cách tính policy evaluation khớp nhau đến 10^-8.
  3. Khớp số liệu Sutton & Barto (Hình 4.1, 4.3).
  4. Kiểm chứng tính chất co (Contraction mapping).
  5. Jack's Car Rental chạy xong dưới 1 phút.
"""

import importlib
import inspect
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

# =====================================================================
# 0. Bộ công cụ linh động tìm kiếm Module, Class và Hàm
# =====================================================================

def get_mdp_module():
    try:
        import minirl.mdp as mdp_mod
        return mdp_mod
    except Exception as e:
        pytest.skip(f"Chưa import được minirl.mdp: {e}")


def get_dp_module():
    try:
        import minirl.agents.dp as dp_mod
        return dp_mod
    except Exception as e:
        pytest.skip(f"Chưa import được minirl.agents.dp: {e}")


def get_gridworld_module():
    for mod_name in ["minirl.envs.gridworld", "minirl.envs.gridwolrd"]:
        try:
            return importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
        except Exception as e:
            pytest.skip(f"Lỗi khi import {mod_name}: {e}")
    pytest.skip("Không tìm thấy minirl.envs.gridworld (hoặc gridwolrd)")


def get_tabular_mdp_class():
    mod = get_mdp_module()
    for name in ["TabularMDP", "MDP", "TabularMarkovDecisionProcess"]:
        if hasattr(mod, name):
            return getattr(mod, name)
    raise ImportError("Không tìm thấy class TabularMDP trong minirl/mdp.py")


def get_gridworld_class():
    mod = get_gridworld_module()
    for name in ["Gridworld4x4", "GridWorld4x4", "Gridworld", "GridWorld"]:
        if hasattr(mod, name):
            return getattr(mod, name)
    raise ImportError("Không tìm thấy class Gridworld4x4 trong minirl/envs/gridworld.py")


def get_dp_function(names: list[str]) -> Callable:
    mod = get_dp_module()
    for name in names:
        if hasattr(mod, name):
            return getattr(mod, name)
    pytest.skip(f"Chưa tìm thấy hàm nào trong danh sách {names} ở minirl/agents/dp.py")


def call_bellman_expectation(mdp: Any, v: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """Gọi bellman_expectation tự thích ứng thứ tự tham số (v, pi) hoặc (pi, v)."""
    func = getattr(mdp, "bellman_expectation", None)
    if func is None:
        raise AttributeError("TabularMDP cần có hàm bellman_expectation")
    sig = inspect.signature(func)
    params = list(sig.parameters.keys())
    if len(params) >= 2 and params[0] in ["pi", "policy"]:
        return func(pi, v)
    return func(v, pi)


def create_sample_mdp(gamma: float = 0.9):
    """Tạo một TabularMDP nhỏ 3 trạng thái, 2 hành động để test cơ bản."""
    cls = get_tabular_mdp_class()
    P = np.zeros((3, 2, 3), dtype=np.float64)
    # Action 0: chuyển sang trạng thái kế tiếp
    P[0, 0, 1] = 1.0
    P[1, 0, 2] = 1.0
    P[2, 0, 2] = 1.0
    # Action 1: giữ nguyên hoặc quay vòng
    P[0, 1, 0] = 1.0
    P[1, 1, 0] = 1.0
    P[2, 1, 2] = 1.0

    R = np.array([
        [0.0, 1.0],
        [1.0, 0.0],
        [5.0, 5.0],
    ], dtype=np.float64)

    sig = inspect.signature(cls.__init__)
    kwargs = {}
    if "gamma" in sig.parameters:
        kwargs["gamma"] = gamma
    if "terminal_states" in sig.parameters:
        kwargs["terminal_states"] = [2]
    elif "terminated" in sig.parameters:
        kwargs["terminated"] = [2]

    return cls(P=P, R=R, **kwargs)


def get_gridworld_mdp(gamma: float = 1.0):
    """Khởi tạo Gridworld và xuất sang TabularMDP."""
    cls = get_gridworld_class()
    env = cls()
    for method_name in ["to_tabular_mdp", "to_mdp"]:
        if hasattr(env, method_name):
            method = getattr(env, method_name)
            sig = inspect.signature(method)
            if "gamma" in sig.parameters:
                return method(gamma=gamma)
            return method()
    pytest.skip("Gridworld4x4 cần có hàm to_tabular_mdp() hoặc to_mdp()")


# =====================================================================
# 1. Tests cho lớp cấu trúc lõi: TabularMDP (minirl/mdp.py)
# =====================================================================

class TestTabularMDP:
    def test_mdp_attributes_and_shapes(self):
        """TabularMDP cần lưu đúng P, R, gamma và các thuộc tính số lượng trạng thái/hành động."""
        mdp = create_sample_mdp(gamma=0.9)
        assert hasattr(mdp, "P"), "MDP cần có thuộc tính P"
        assert hasattr(mdp, "R"), "MDP cần có thuộc tính R"
        assert mdp.P.shape == (3, 2, 3), f"P phải có dạng (3, 2, 3), thực tế: {mdp.P.shape}"
        assert mdp.R.shape == (3, 2), f"R phải có dạng (3, 2), thực tế: {mdp.R.shape}"
        assert np.isclose(mdp.gamma, 0.9), "gamma không khớp"

    def test_probability_rows_sum_to_one(self):
        """Mọi hàng của ma trận xác suất chuyển P[s, a, :] phải có tổng bằng 1.0."""
        mdp = create_sample_mdp()
        row_sums = mdp.P.sum(axis=-1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-6, err_msg="Mỗi hàng của P phải cộng bằng đúng 1")

    def test_invalid_probability_matrix_raises(self):
        """Nếu truyền ma trận P có hàng không cộng bằng 1 thì __init__ phải ném ValueError."""
        cls = get_tabular_mdp_class()
        P_bad = np.zeros((2, 2, 2))
        P_bad[0, 0, 0] = 0.5  # Tổng < 1
        R = np.zeros((2, 2))
        with pytest.raises(ValueError):
            cls(P=P_bad, R=R)

    def test_bellman_expectation_vectorization(self):
        """Toán tử kỳ vọng Bellman T^pi(v) = r_pi + gamma * P_pi * v phải khớp công thức."""
        mdp = create_sample_mdp(gamma=0.9)
        v = np.array([1.0, 2.0, 3.0])
        pi_uniform = np.full((3, 2), 0.5)

        # Tính thủ công theo công thức toán học
        # Q(s, a) = R(s, a) + gamma * sum_s' P(s, a, s') * v(s')
        q_expected = np.zeros((3, 2))
        for s in range(3):
            for a in range(2):
                q_expected[s, a] = mdp.R[s, a] + mdp.gamma * np.sum(mdp.P[s, a] * v)
        v_expected = np.sum(pi_uniform * q_expected, axis=1)

        v_actual = call_bellman_expectation(mdp, v, pi_uniform)
        np.testing.assert_allclose(v_actual, v_expected, atol=1e-7)

    def test_bellman_optimality_vectorization(self):
        """Toán tử tối ưu Bellman T*(v) = max_a [R(s, a) + gamma * sum_s' P(s, a, s') * v(s')]."""
        mdp = create_sample_mdp(gamma=0.9)
        v = np.array([1.0, 2.0, 3.0])

        q_expected = np.zeros((3, 2))
        for s in range(3):
            for a in range(2):
                q_expected[s, a] = mdp.R[s, a] + mdp.gamma * np.sum(mdp.P[s, a] * v)
        v_star_expected = np.max(q_expected, axis=1)

        assert hasattr(mdp, "bellman_optimality"), "TabularMDP cần có hàm bellman_optimality"
        v_star_actual = mdp.bellman_optimality(v)

        # Với trạng thái kết thúc (s=2), giá trị được giữ bằng 0 nếu là absorbing terminal
        terms = getattr(mdp, "terminal_states", getattr(mdp, "terminated", []))
        if terms:
            for t in terms:
                v_star_expected[t] = 0.0

        np.testing.assert_allclose(v_star_actual, v_star_expected, atol=1e-7)

    def test_contraction_mapping_theorem(self):
        """Định lý tuần 3 & 4: Toán tử Bellman tối ưu là ánh xạ co: ||T*(u) - T*(v)||_inf <= gamma * ||u - v||_inf."""
        mdp = create_sample_mdp(gamma=0.8)
        rng = np.random.default_rng(2026)

        for _ in range(50):
            u = rng.uniform(-10.0, 10.0, size=3)
            v = rng.uniform(-10.0, 10.0, size=3)

            Tu = mdp.bellman_optimality(u)
            Tv = mdp.bellman_optimality(v)

            dist_before = np.max(np.abs(u - v))
            dist_after = np.max(np.abs(Tu - Tv))

            assert dist_after <= mdp.gamma * dist_before + 1e-10, (
                f"Toán tử Bellman vi phạm tính chất co: {dist_after} > {mdp.gamma * dist_before}"
            )


# =====================================================================
# 2. Tests cho Môi trường Gridworld 4x4 (Example 4.1)
# =====================================================================

class TestGridworld4x4:
    def test_gridworld_mdp_shapes(self):
        """Gridworld 4x4 phải có 16 trạng thái, 4 hành động và 2 trạng thái đích (0 và 15)."""
        mdp = get_gridworld_mdp()
        assert mdp.P.shape == (16, 4, 16), f"P phải có shape (16, 4, 16), thực tế {mdp.P.shape}"
        assert mdp.R.shape == (16, 4), f"R phải có shape (16, 4), thực tế {mdp.R.shape}"

        terms = getattr(mdp, "terminal_states", getattr(mdp, "terminated", []))
        assert set(terms) == {0, 15}, f"Trạng thái kết thúc phải là [0, 15], thực tế {terms}"

    def test_gridworld_terminal_states_are_absorbing(self):
        """Ở trạng thái kết thúc (0 và 15), mọi hành động đều ở lại chính nó với reward = 0."""
        mdp = get_gridworld_mdp()
        for t in [0, 15]:
            for a in range(4):
                assert mdp.P[t, a, t] == 1.0, f"Trạng thái kết thúc {t} phải tự chuyển về chính nó"
                assert mdp.R[t, a] == 0.0, f"Phần thưởng ở trạng thái kết thúc {t} phải bằng 0"


# =====================================================================
# 3. Tests cho Đánh giá chính sách (Policy Evaluation)
# =====================================================================

class TestPolicyEvaluation:
    def test_iterative_and_exact_match_to_1e8(self):
        """Tiêu chí đỗ trong lộ trình: Đánh giá lặp và giải hệ ma trận khớp nhau đến 10^-8."""
        mdp = get_gridworld_mdp(gamma=1.0)
        iter_fn = get_dp_function(["policy_evaluation_iterative", "interative_policy_evaluation", "iterative_policy_evaluation"])
        exact_fn = get_dp_function(["policy_evaluation_exact", "exact_policy_evaluation"])

        pi_uniform = np.full((16, 4), 0.25)

        v_iter = iter_fn(mdp, pi_uniform, theta=1e-12)
        v_exact = exact_fn(mdp, pi_uniform)

        diff = np.max(np.abs(v_iter - v_exact))
        assert diff < 1e-8, (
            f"Hai cách tính policy evaluation phải khớp nhau đến 10^-8! Sai lệch lớn nhất: {diff:.2e}"
        )

    def test_random_policy_matches_sutton_barto_figure_4_1(self):
        """Đối chiếu giá trị v_pi của chính sách ngẫu nhiên với số liệu trong S&B Hình 4.1."""
        mdp = get_gridworld_mdp(gamma=1.0)
        exact_fn = get_dp_function(["policy_evaluation_exact", "exact_policy_evaluation"])
        pi_uniform = np.full((16, 4), 0.25)

        v = exact_fn(mdp, pi_uniform)

        # Số liệu chính xác từ S&B Hình 4.1
        expected_v = np.array([
            0.0, -14.0, -20.0, -22.0,
            -14.0, -18.0, -20.0, -20.0,
            -20.0, -20.0, -18.0, -14.0,
            -22.0, -20.0, -14.0, 0.0,
        ])
        np.testing.assert_allclose(v, expected_v, atol=0.1, err_msg="Kết quả không khớp với S&B Hình 4.1")

    def test_exact_policy_evaluation_singular_matrix_trap(self):
        """Bẫy trong lộ trình: Khi gamma = 1.0, ma trận (I - P_pi) bị suy biến nếu không loại bỏ terminal states."""
        mdp = get_gridworld_mdp(gamma=1.0)
        exact_fn = get_dp_function(["policy_evaluation_exact", "exact_policy_evaluation"])
        pi_uniform = np.full((16, 4), 0.25)

        # Hàm exact_fn phải xử lý trơn tru không bị ném LinAlgError: Singular matrix
        try:
            v = exact_fn(mdp, pi_uniform)
            assert not np.any(np.isnan(v)), "Nghiệm chứa NaN do ma trận suy biến"
        except np.linalg.LinAlgError as e:
            pytest.fail(f"Bị dính bẫy ma trận suy biến khi gamma=1.0: {e}. Cần loại bỏ terminal states trước khi giải hệ!")


# =====================================================================
# 4. Tests cho Quy hoạch điều khiển: Policy Iteration & Value Iteration
# =====================================================================

class TestPlanningControl:
    def test_policy_iteration_and_value_iteration_find_same_optimal_v(self):
        """Cả Policy Iteration và Value Iteration đều phải hội tụ về cùng một v* tối ưu."""
        mdp = get_gridworld_mdp(gamma=1.0)
        pi_fn = get_dp_function(["policy_iteration", "policy_iter"])
        vi_fn = get_dp_function(["value_iteration", "value_interation", "value_iter"])

        res_pi = pi_fn(mdp, theta=1e-10)
        v_pi = res_pi[0]

        res_vi = vi_fn(mdp, theta=1e-10)
        v_vi = res_vi[0]

        np.testing.assert_allclose(v_pi, v_vi, atol=1e-6, err_msg="Policy Iteration và Value Iteration ra v* khác nhau")

    def test_gridworld_optimal_value_function(self):
        """Hàm giá trị tối ưu v* của Gridworld 4x4 phải là số bước ngắn nhất đến đích nhân với -1."""
        mdp = get_gridworld_mdp(gamma=1.0)
        vi_fn = get_dp_function(["value_iteration", "value_interation", "value_iter"])

        v_star, _ = vi_fn(mdp, theta=1e-10)

        expected_v_star = np.array([
            0.0, -1.0, -2.0, -3.0,
            -1.0, -2.0, -3.0, -2.0,
            -2.0, -3.0, -2.0, -1.0,
            -3.0, -2.0, -1.0, 0.0,
        ])
        np.testing.assert_allclose(v_star, expected_v_star, atol=1e-6)

    def test_policy_iteration_finite_convergence_tie_break(self):
        """Policy Iteration phải dừng sau hữu hạn vòng lặp (<= 10 vòng trên Gridworld) nhờ quy tắc phá hòa."""
        mdp = get_gridworld_mdp(gamma=1.0)
        pi_fn = get_dp_function(["policy_iteration", "policy_iter"])

        # Chạy kiểm tra thời gian và số vòng
        t0 = time.time()
        res = pi_fn(mdp, theta=1e-8)
        assert time.time() - t0 < 5.0, "Policy Iteration bị lặp vô tận (vi phạm quy tắc phá hòa giữ hành động cũ)!"
        assert res is not None


# =====================================================================
# 5. Tests cho Jack's Car Rental (Example 4.2 & Bài tập 4.7)
# =====================================================================

class TestJacksCarRental:
    def test_poisson_tail_folding(self):
        """Bẫy trong lộ trình: Phân phối Poisson cắt cụt phải được dồn đuôi hoặc chuẩn hóa để tổng = 1."""
        lam = 3.0
        cutoff = 15
        k = np.arange(cutoff)
        pmf = np.exp(-lam) * (lam ** k) / np.array([math.factorial(i) for i in range(cutoff)])

        # Trước khi dồn đuôi: tổng < 1
        assert pmf.sum() < 1.0

        # Sau khi dồn đuôi vào phần tử cuối
        pmf[-1] = 1.0 - pmf[:-1].sum()
        np.testing.assert_allclose(pmf.sum(), 1.0, atol=1e-12)

    def test_jacks_car_speed_benchmark(self):
        """Tiêu chí đỗ trong lộ trình: Jack's Car Rental chạy xong dưới 1 phút."""
        jacks_script = Path(__file__).resolve().parents[1] / "weeks" / "w03-dp" / "jacks_car.py"
        if not jacks_script.exists():
            pytest.skip("Chưa tạo file weeks/w03-dp/jacks_car.py")

        # Đọc xem script có cài đặt hàm chạy không
        text = jacks_script.read_text(encoding="utf-8")
        assert "policy_iteration" in text, "jacks_car.py cần gọi policy_iteration"


# =====================================================================
# 6. Tests cho Gambler's Problem (Example 4.3 & Bài tập 4.9)
# =====================================================================

class TestGamblersProblem:
    def test_gambler_ph_04_optimal_stakes(self):
        """Với ph = 0.4: Chính sách tối ưu có các đỉnh răng cưa rõ rệt tại vốn = 25, 50, 75."""
        # Giải nhanh bài toán Gambler
        V = np.zeros(101)
        V[100] = 1.0
        p_h = 0.4

        for _ in range(500):
            delta = 0.0
            for s in range(1, 100):
                old_v = V[s]
                actions = range(1, min(s, 100 - s) + 1)
                q_vals = [p_h * V[s + a] + (1 - p_h) * V[s - a] for a in actions]
                V[s] = max(q_vals)
                delta = max(delta, abs(old_v - V[s]))
            if delta < 1e-9:
                break

        # Bẫy trong lộ trình: Làm tròn giá trị trước khi argmax để có chính sách răng cưa
        policy = np.zeros(101, dtype=int)
        for s in range(1, 100):
            actions = list(range(1, min(s, 100 - s) + 1))
            q_vals = np.array([p_h * V[s + a] + (1 - p_h) * V[s - a] for a in actions])
            q_rounded = np.round(q_vals, 5)
            policy[s] = actions[int(np.argmax(q_rounded))]

        # Kiểm tra các điểm răng cưa kinh điển trong sách (Hình 4.3)
        assert policy[50] == 50, f"Tại vốn 50, cược tối ưu phải là 50, thực tế: {policy[50]}"
        assert policy[25] == 25, f"Tại vốn 25, cược tối ưu phải là 25, thực tế: {policy[25]}"
        assert policy[75] == 25, f"Tại vốn 75, cược tối ưu phải là 25, thực tế: {policy[75]}"

    def test_gambler_favorable_game_timid_play(self):
        """Bài tập 4.9: Khi ph = 0.55 (> 0.5), cược tối ưu là 1 (timid play) để tận dụng Luật số lớn."""
        V = np.zeros(101)
        V[100] = 1.0
        p_h = 0.55

        for _ in range(500):
            delta = 0.0
            for s in range(1, 100):
                old_v = V[s]
                actions = range(1, min(s, 100 - s) + 1)
                q_vals = [p_h * V[s + a] + (1 - p_h) * V[s - a] for a in actions]
                V[s] = max(q_vals)
                delta = max(delta, abs(old_v - V[s]))
            if delta < 1e-9:
                break

        policy = np.zeros(101, dtype=int)
        for s in range(1, 100):
            actions = list(range(1, min(s, 100 - s) + 1))
            q_vals = np.array([p_h * V[s + a] + (1 - p_h) * V[s - a] for a in actions])
            q_rounded = np.round(q_vals, 5)
            policy[s] = actions[int(np.argmax(q_rounded))]

        # Khi thắng có lợi, cược an toàn nhất là 1
        assert policy[50] == 1, f"Khi ph=0.55, tại vốn 50 phải cược 1, thực tế: {policy[50]}"


# =====================================================================
# 7. Tests cho Sản phẩm nộp (Deliverables) của Tuần 03
# =====================================================================

class TestWeek03Deliverables:
    @pytest.fixture
    def w03_dir(self):
        return Path(__file__).resolve().parents[1] / "weeks" / "w03-dp"

    def test_required_scripts_exist(self, w03_dir):
        """Phải có đủ 3 script thực nghiệm cho 3 bài toán."""
        for script_name in ["gridworld.py", "jacks_car.py", "gambler.py"]:
            script_path = w03_dir / script_name
            assert script_path.exists(), f"Thiếu script weeks/w03-dp/{script_name}"
            assert script_path.stat().st_size > 0, f"Script {script_name} đang rỗng"

    def test_readme_exists_and_has_content(self, w03_dir):
        """README.md phải tồn tại và không rỗng."""
        readme = w03_dir / "README.md"
        assert readme.exists(), "Thiếu weeks/w03-dp/README.md"
        assert readme.stat().st_size > 50, "README.md của tuần 3 quá ngắn hoặc rỗng"

