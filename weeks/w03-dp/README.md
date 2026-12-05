**Tiếng Việt** | [English](README.en.md)

# Tuần 03 · Quy hoạch động (Dynamic Programming)

## Mục đích

Quy hoạch động (Dynamic Programming — DP) là trường hợp lý tưởng của Học tăng cường khi **đã biết trước toàn bộ mô hình môi trường** $(P, R)$ (Sutton & Barto Chương 3–4). Mọi thuật toán học từ mẫu về sau (Monte Carlo, TD, Q-learning, DQN, hay lập kế hoạch trên World Model) đều là phiên bản xấp xỉ của các phép lặp Bellman này.

Mục tiêu của tuần 03:
1. Xây dựng biểu diễn MDP dạng bảng `TabularMDP` (`minirl/mdp.py`) với `bellman_expectation` và `bellman_optimality` vector hóa bằng `np.einsum`.
2. Cài đặt 4 thuật toán cốt lõi trong `minirl/agents/dp.py`: `iterative_policy_evaluation`, `exact_policy_evaluation` (giải hệ tuyến tính $(I - \gamma P_\pi)v = r_\pi$), `policy_iteration`, và `value_iteration`.
3. Kiểm chứng trên ba bài toán kinh điển:
   - **Gridworld 4×4** (Example 4.1)
   - **Jack's Car Rental** (Example 4.2 & Bài tập 4.7)
   - **Gambler's Problem** (Example 4.3 & Bài tập 4.9)

## Cách chạy

```bash
# 1. Gridworld 4x4 (Example 4.1 -> results/)
python weeks/w03-dp/gridworld.py --gamma 1.0

# 2. Jack's Car Rental (Example 4.2 & Exercise 4.7 -> figures/)
python weeks/w03-dp/jacks_car.py

# 3. Gambler's Problem (Example 4.3 & Exercise 4.9 -> figures/)
python weeks/w03-dp/gambler.py

# 4. Chạy toàn bộ test Tuần 03
pytest tests/test_dp.py
```

## Thiết lập

| Bài toán | Không gian trạng thái & hành động | Động lực học & Phần thưởng | Thuật toán áp dụng |
|---|---|---|---|
| **Gridworld 4×4** | 16 trạng thái (`0, 15` là đích), 4 hướng (`up, down, left, right`) | Tất định, mỗi bước `-1`, chạm tường đứng yên, $\gamma = 1.0$ | Iterative & Exact Policy Evaluation, Policy Iteration, Value Iteration |
| **Jack's Car Rental** | $21 \times 21 = 441$ trạng thái $(c_1, c_2)$, 11 hành động $a \in [-5, 5]$ | Thuê/trả xe theo Poisson ($\lambda_{\text{req}}=(3,4)$, $\lambda_{\text{ret}}=(3,2)$) cắt tại `20` có dồn đuôi; $+\$10$/xe thuê, $-\$2$/xe chuyển, $\gamma = 0.9$ | Policy Iteration (cơ bản & biến thể Bài tập 4.7) |
| **Gambler's Problem** | Vốn $s \in \{0..100\}$ (`0, 100` là đích), cược $a \in [1, \min(s, 100-s)]$ | Tung đồng xu $p_h \in \{0.4, 0.25, 0.55\}$; thưởng `+1` khi chạm `100`, $\gamma = 1.0$ | Value Iteration (làm tròn $Q$ đến 5 chữ số trước `argmax`) |

## Kết quả

### 1. Gridworld 4×4 (Example 4.1)

Đánh giá chính sách ngẫu nhiên đều ($\pi(a \mid s) = 0.25$) với $\gamma = 1.0$:
- `iterative_policy_evaluation` ($\theta = 10^{-12}$) và `exact_policy_evaluation` (loại bỏ 2 trạng thái kết thúc để tránh ma trận suy biến) khớp nhau với sai lệch lớn nhất $< 10^{-10}$ (đạt ngưỡng $< 10^{-8}$).
- Giá trị $v_\pi$ khớp chuẩn Hình 4.1 trong Sutton & Barto; `policy_iteration` và `value_iteration` hội tụ về cùng $v_*$:

| $v_{\pi_{\text{random}}}$ (Hình 4.1) | $v_*$ (Tối ưu) |
|---|---|
| `0, -14, -20, -22` | `0, -1, -2, -3` |
| `-14, -18, -20, -20` | `-1, -2, -3, -2` |
| `-20, -20, -18, -14` | `-2, -3, -2, -1` |
| `-22, -20, -14, 0` | `-3, -2, -1, 0` |

### 2. Jack's Car Rental (Example 4.2 & Bài tập 4.7)

Tách hai bãi xe độc lập để dựng ma trận chuyển 1-bãi `21 × 21` và nhân ngoài thành `TabularMDP` kích thước `(441, 11, 441)`:

- **Example 4.2 (Baseline):** Dựng MDP `0.064s`, tổng thời gian chạy `1.724s`, hội tụ sau `4` vòng Policy Iteration ($\pi_0 = 0$); $V^*(0, 0) = 421.41$, $V^*(20, 20) = 636.99$.
- **Bài tập 4.7 (1 xe chuyển miễn phí 1 → 2 + phí đỗ xe \$4 khi giữ $> 10$ xe):** Dựng MDP `0.031s`, tổng thời gian chạy `1.141s`, hội tụ sau `4` vòng; $V^*(0, 0) = 429.95$, $V^*(20, 20) = 603.54$.

| Example 4.2 (Baseline) | Bài tập 4.7 (Modified) |
|---|---|
| ![Example 4.2](figures/jacks_car_example_4_2.png) | ![Exercise 4.7](figures/jacks_car_exercise_4_7.png) |

*Nhận xét:* Ở Bài tập 4.7, ngay hàng $c_1 = 11$ xuất hiện dải hành động `+1` rõ rệt (chuyển miễn phí 1 xe sang bãi 2 để tránh phạt \$4 đỗ xe ở bãi 1), đồng thời vùng `-1` ở $c_2 > 10$ mở rộng do trả \$2 phí chuyển vẫn lợi hơn chịu \$4 phí đỗ xe.

### 3. Gambler's Problem (Example 4.3 & Bài tập 4.9)

![Gambler's Problem](figures/gambler.png)

- **$p_h = 0.4$ & $p_h = 0.25$:** Sau khi làm tròn $Q(s, a)$ đến 5 chữ số thập phân trước `argmax`, chính sách tối ưu hiện đúng cấu trúc răng cưa với các đỉnh tại $s \in \{25, 50, 75\}$ (`pi[25]=25, pi[50]=50, pi[75]=25`), $V^*(50) = 0.4000$ ($p_h=0.4$) và $0.2500$ ($p_h=0.25$).
- **$p_h = 0.55$ (Bài tập 4.9):** Vì trò chơi có lợi thế dương ($p_h > 0.5$), chính sách tối ưu là *timid play* — luôn cược `1` ở mọi trạng thái để tận dụng Luật số lớn, đẩy $V^*(50) = 1.0000$.

## Đối chiếu tiêu chí

- [x] `TabularMDP` lưu $P, R, \gamma$, kiểm tra tổng hàng của $P$ bằng `1`, vector hóa bằng `np.einsum`.
- [x] Đủ 4 hàm DP: iterative & exact policy evaluation, policy iteration, value iteration.
- [x] Iterative và exact policy evaluation khớp nhau đến $< 10^{-8}$.
- [x] Gridworld 4×4 khớp Hình 4.1 và $v_*$ trong Sutton & Barto.
- [x] Jack's Car Rental (Example 4.2 & Bài tập 4.7) chạy xong dưới 1 phút (~1.1–1.7s), sinh heatmap từng vòng.
- [x] Gambler's Problem ($p_h \in \{0.4, 0.25, 0.55\}$) khớp Hình 4.3 và Bài tập 4.9.
- [x] Toàn bộ 20/20 test trong `tests/test_dp.py` đều PASS.
- [ ] File chứng minh toán học `proofs/w03.pdf`.

## Chứng minh

File chứng minh chi tiết (dự kiến tại [`proofs/w03.pdf`](../../proofs/w03.pdf)):
1. **Định lý cải thiện chính sách (Policy Improvement Theorem):** Nếu $q_\pi(s, \pi'(s)) \ge v_\pi(s)$ với mọi $s$ thì $v_{\pi'}(s) \ge v_\pi(s)$ với mọi $s$.
2. **Tính hội tụ hữu hạn của Policy Iteration:** Nhờ quy tắc phá hòa giữ hành động cũ trên tập hữu hạn $|A|^{|S|}$ chính sách tất định, thuật toán dừng sau hữu hạn vòng tại điểm bất động tối ưu.
3. **Khả nghịch của $I - \gamma P_\pi$ ($\gamma < 1$):** Chuỗi Neumann $v_\pi = (I - \gamma P_\pi)^{-1} r_\pi = \sum_{k \ge 0} \gamma^k P_\pi^k r_\pi$.

## Cấu trúc thư mục

```
weeks/w03-dp/
├── README.md                              # Báo cáo Tuần 03 (Tiếng Việt)
├── README.en.md                           # Báo cáo Tuần 03 (English)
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

Mã nguồn dùng chung: [`minirl/mdp.py`](../../minirl/mdp.py), [`minirl/agents/dp.py`](../../minirl/agents/dp.py), [`minirl/envs/gridworld.py`](../../minirl/envs/gridworld.py), [`tests/test_dp.py`](../../tests/test_dp.py).

## Ba điều rút ra

1. **Xử lý biên cho `TabularMDP` tổng quát:** Các bài toán liên tục (`terminated=[]`), chiết khấu $\gamma < 1$, và hành động bất hợp pháp theo trạng thái đều có thể đưa về cùng một chuẩn `TabularMDP` bằng cách phạt hữu hạn (`-1e4`, tránh `-np.inf` gây `NaN`) và tự chuyển về chính nó để giữ tổng hàng của $P$ bằng `1`.
2. **Dồn đuôi Poisson & tách độc lập là chìa khóa tốc độ:** Cắt phân phối Poisson tại `max_cars = 20` kèm dồn đuôi giúp bảo toàn xác suất chính xác 100%, còn tách hai bãi xe độc lập giúp dựng MDP 441 trạng thái chỉ trong ~0.05s thay vì vài phút.
3. **Quy tắc phá hòa quyết định hình dạng chính sách tối ưu:** Khi nhiều hành động có cùng giá trị tối ưu (như trong Gambler's Problem hoặc các ô giữa trong Gridworld), giá trị $V^*$ là duy nhất nhưng $\pi^*$ thì không — làm tròn sai số dấu phẩy động trước `argmax` là bước bắt buộc để tái hiện đúng chính sách răng cưa.
