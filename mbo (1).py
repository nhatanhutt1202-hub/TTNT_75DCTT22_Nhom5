"""
Monarch Butterfly Optimization (MBO) - Wang, Deb & Cui (2015)
Chạy trực tiếp trong VS Code:   python mbo.py

Yêu cầu:  pip install numpy matplotlib   (matplotlib là tùy chọn, chỉ để vẽ đồ thị)
"""

import math
import numpy as np


# ----------------------------------------------------------------------
# 1. Các hàm benchmark
# ----------------------------------------------------------------------
def sphere(x):
    return float(np.sum(x ** 2))


def rastrigin(x):
    return float(10 * x.size + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


def make_rotated(func, dim, seed=0):
    """Xoay không gian tìm kiếm để kiểm tra thiên lệch theo trục của MBO."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))  # ma trận trực giao
    return lambda x: func(q @ x)


# ----------------------------------------------------------------------
# 2. Bước nhảy Lévy (thuật toán Mantegna)
# ----------------------------------------------------------------------
def levy_step(dim, rng, beta=1.5):
    sigma_u = (
        math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
        / (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))
    ) ** (1 / beta)
    u = rng.normal(0, sigma_u, dim)
    v = rng.normal(0, 1, dim)
    return u / np.abs(v) ** (1 / beta)


# ----------------------------------------------------------------------
# 3. Thuật toán MBO
# ----------------------------------------------------------------------
def mbo(
    func,
    dim=30,
    lb=-5.12,
    ub=5.12,
    pop_size=50,
    max_iter=500,
    p=5 / 12,        # tỷ lệ chia quần thể (5 tháng ở Mỹ / 12 tháng)
    peri=1.2,        # chu kỳ di cư
    bar=5 / 12,      # butterfly adjusting rate
    s_max=1.0,       # bước đi tối đa
    keep=2,          # số cá thể ưu tú được giữ lại (elitism)
    greedy=False,    # True: con chỉ thay cha mẹ nếu tốt hơn (kiểu GMBO)
    alpha_mode="t2", # "t2": S_max/t^2 (bản gốc) | "sqrt": S_max/sqrt(t) (giảm chậm hơn)
    seed=None,
):
    rng = np.random.default_rng(seed)

    pop = rng.uniform(lb, ub, (pop_size, dim))
    fit = np.array([func(x) for x in pop])

    n1 = math.ceil(p * pop_size)           # kích thước Land 1
    history = []

    for t in range(1, max_iter + 1):
        # Sắp xếp theo độ thích nghi (nhỏ hơn = tốt hơn)
        order = np.argsort(fit)
        pop, fit = pop[order], fit[order]
        best = pop[0].copy()

        # Lưu cá thể ưu tú
        elite_x, elite_f = pop[:keep].copy(), fit[:keep].copy()

        land1, land2 = pop[:n1], pop[n1:]
        n2 = pop_size - n1

        # ---- Toán tử Migration (Land 1) ----
        new1 = np.empty_like(land1)
        for i in range(n1):
            r = rng.random(dim) * peri
            from1 = land1[rng.integers(0, n1, dim), np.arange(dim)]
            from2 = land2[rng.integers(0, n2, dim), np.arange(dim)]
            new1[i] = np.where(r <= p, from1, from2)

        # ---- Toán tử Butterfly Adjusting (Land 2) ----
        alpha = s_max / t ** 2 if alpha_mode == "t2" else s_max / math.sqrt(t)
        new2 = np.empty_like(land2)
        for j in range(n2):
            r = rng.random(dim)
            from_best = best
            from_l2 = land2[rng.integers(0, n2, dim), np.arange(dim)]
            child = np.where(r <= p, from_best, from_l2)
            # Nhiễu Lévy chỉ kích hoạt khi (rand > p) VÀ (rand > BAR), cùng số rand r
            # (đúng như mô tả toán tử Butterfly Adjusting trong báo cáo)
            mask = (r > p) & (r > bar)
            dx = levy_step(dim, rng)
            child = child + mask * alpha * (dx - 0.5)
            new2[j] = child

        # Gộp, ép về miền cho phép, đánh giá
        parents, parents_fit = pop.copy(), fit.copy()
        pop = np.clip(np.vstack([new1, new2]), lb, ub)
        fit = np.array([func(x) for x in pop])

        if greedy:  # chọn lọc tham lam: giữ cha mẹ nếu con tệ hơn
            worse = fit > parents_fit
            pop[worse], fit[worse] = parents[worse], parents_fit[worse]

        # Elitism: thay các cá thể tệ nhất bằng cá thể ưu tú cũ
        worst = np.argsort(fit)[-keep:]
        pop[worst], fit[worst] = elite_x, elite_f

        history.append(fit.min())

    i_best = int(np.argmin(fit))
    return pop[i_best], float(fit[i_best]), history


# ----------------------------------------------------------------------
# 4. Chạy thực nghiệm: so sánh 2 cấu hình trên 3 hàm benchmark
# ----------------------------------------------------------------------
if __name__ == "__main__":
    DIMS = [30, 20, 60, 100]   # các số chiều cần chạy
    RUNS = 30
    MAX_ITER = 500
    POP = 50

    configs = {
        "A: MBO theo báo cáo (greedy, α = Smax/t²)": dict(greedy=True, alpha_mode="t2"),
        "B: MBO cải tiến (greedy, α = Smax/√t)":      dict(greedy=True, alpha_mode="sqrt"),
    }

    all_curves = {}   # (D, cấu hình, hàm) -> đường hội tụ trung bình

    for DIM in DIMS:
        # Phải tạo lại bộ test cho mỗi D, vì ma trận xoay phụ thuộc vào số chiều
        tests = {
            "Sphere": sphere,
            "Rastrigin": rastrigin,
            "Rastrigin (xoay)": make_rotated(rastrigin, DIM),
        }

        print("=" * 70)
        print(f"D={DIM}, NP={POP}, T={MAX_ITER}, {RUNS} lần chạy độc lập")
        print("=" * 70)

        for cname, kw in configs.items():
            print(cname)
            for fname, f in tests.items():
                finals, hists = [], []
                for run in range(RUNS):
                    _, best_f, hist = mbo(f, dim=DIM, lb=-5.12, ub=5.12, pop_size=POP,
                                          max_iter=MAX_ITER, seed=run, **kw)
                    finals.append(best_f)
                    hists.append(hist)
                all_curves[(DIM, cname, fname)] = np.mean(hists, axis=0)
                print(f"  {fname:18s} | tốt nhất: {np.min(finals):.4e} | "
                      f"trung bình: {np.mean(finals):.4e} | độ lệch chuẩn: {np.std(finals):.4e}")
            print()

        # Vẽ và lưu một đồ thị riêng cho mỗi D
        try:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
            for ax, fname in zip(axes, tests):
                for cname in configs:
                    ax.semilogy(np.maximum(all_curves[(DIM, cname, fname)], 1e-300),
                                label=cname[:2].strip(": "))
                ax.set_title(fname)
                ax.set_xlabel("Thế hệ")
                ax.grid(True, alpha=0.3)
            axes[0].set_ylabel("Giá trị tốt nhất trung bình (log)")
            axes[0].legend(["A (theo báo cáo)", "B (cải tiến)"])
            fig.suptitle(f"Đường hội tụ trung bình của MBO ({RUNS} lần chạy, D={DIM})")
            fig.tight_layout()
            fig.savefig(f"mbo_convergence_D{DIM}.png", dpi=150)
            print(f"Đã lưu đồ thị: mbo_convergence_D{DIM}.png\n")
            plt.close(fig)   # đóng để không bị chặn bởi cửa sổ đồ thị
        except ImportError:
            print("Cài matplotlib (pip install matplotlib) để xem đồ thị hội tụ.")