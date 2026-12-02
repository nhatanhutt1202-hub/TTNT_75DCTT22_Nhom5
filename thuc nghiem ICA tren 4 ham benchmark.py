import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import j0  # Hàm Bessel bậc 0 cho G4


# ==========================================
# 1. ĐỊNH NGHĨA 4 HÀM BENCHMARK (G1 - G4)
# ==========================================
def func_g1(x: np.ndarray) -> float:
    # f(x, y) = x * sin(4x) + 1.1 * y * sin(2y)
    return float(x[0] * np.sin(4.0 * x[0]) + 1.1 * x[1] * np.sin(2.0 * x[1]))


def func_g2(x: np.ndarray) -> float:
    # f(x, y) = 0.5 + (sin^2(sqrt(x^2 + y^2)) - 0.5) / (1 + 0.1 * (x^2 + y^2))
    r2 = x[0] ** 2 + x[1] ** 2
    return float(0.5 + (np.sin(np.sqrt(r2)) ** 2 - 0.5) / (1.0 + 0.1 * r2))


def func_g3(x: np.ndarray) -> float:
    # f(x, y) = (x^2 + y^2)^0.25 * sin(30 * ((x + 0.5)^2 + y^2)^0.1) + |x| + |y|
    r2 = x[0] ** 2 + x[1] ** 2
    inner = ((x[0] + 0.5) ** 2 + x[1] ** 2) ** 0.1
    return float((r2 ** 0.25) * np.sin(30.0 * inner) + np.abs(x[0]) + np.abs(x[1]))


def func_g4(x: np.ndarray) -> float:
    # f(x, y) = J0(x^2 + y^2) + 0.1 * |1 - x| + 0.1 * |1 - y|
    r2 = x[0] ** 2 + x[1] ** 2
    return float(j0(r2) + 0.1 * np.abs(1.0 - x[0]) + 0.1 * np.abs(1.0 - x[1]))


BENCHMARKS = [
    {
        "name": "G1",
        "func": func_g1,
        "bounds": (0.0, 10.0),
        "n_pop": 100,
        "n_imp": 8,
        "ref_cost": -18.5547,
        "ref_pos": (9.039, 8.668),
    },
    {
        "name": "G2",
        "func": func_g2,
        "bounds": (-10.0, 10.0),
        "n_pop": 150,
        "n_imp": 15,
        "ref_cost": -0.5231,
        "ref_pos": (1.897, 1.006),
    },
    {
        "name": "G3",
        "func": func_g3,
        "bounds": (-10.0, 10.0),
        "n_pop": 50,
        "n_imp": 5,
        "ref_cost": 0.0,
        "ref_pos": (0.0, 0.0),
    },
    {
        "name": "G4",
        "func": func_g4,
        "bounds": (-10.0, 10.0),
        "n_pop": 80,
        "n_imp": 8,
        "ref_cost": -0.3356,
        "ref_pos": (1.0, 1.6606),
    },
]


# ==========================================
# 2. CÀI ĐẶT THUẬT TOÁN ICA
# ==========================================
class ImperialistCompetitiveAlgorithm:
    def __init__(
        self,
        cost_func,
        bounds: tuple[float, float],
        n_var: int = 2,
        n_pop: int = 100,
        n_imp: int = 8,
        beta: float = 2.0,
        gamma: float = np.pi / 4.0,
        xi: float = 0.1,
        max_iter: int = 200,
        seed: int | None = None,
    ):
        self.cost_func = cost_func
        self.low, self.high = bounds
        self.n_var = n_var
        self.n_pop = n_pop
        self.n_imp = n_imp
        self.n_col = n_pop - n_imp
        self.beta = beta
        self.gamma = gamma
        self.xi = xi
        self.max_iter = max_iter
        self.rng = np.random.default_rng(seed)

    def _clip(self, pos: np.ndarray) -> np.ndarray:
        return np.clip(pos, self.low, self.high)

    def _init_empires(self):
        pop = self.rng.uniform(self.low, self.high, size=(self.n_pop, self.n_var))
        costs = np.array([self.cost_func(p) for p in pop])

        order = np.argsort(costs)
        pop, costs = pop[order], costs[order]

        imp_pos, imp_cost = pop[: self.n_imp], costs[: self.n_imp]
        col_pos, col_cost = pop[self.n_imp :], costs[self.n_imp :]

        # Công suất đế quốc dựa trên chi phí chuẩn hóa
        c_max = np.max(imp_cost)
        norm_c = imp_cost - c_max
        if np.allclose(norm_c, 0.0):
            power = np.ones(self.n_imp) / self.n_imp
        else:
            power = np.abs(norm_c) / np.sum(np.abs(norm_c))

        n_col_each = np.floor(power * self.n_col).astype(int)
        rem = self.n_col - np.sum(n_col_each)
        if rem > 0:
            frac = (power * self.n_col) - n_col_each
            n_col_each[np.argsort(frac)[::-1][:rem]] += 1

        perm = self.rng.permutation(self.n_col)
        col_pos, col_cost = col_pos[perm], col_cost[perm]

        empires = []
        offset = 0
        for i in range(self.n_imp):
            cnt = n_col_each[i]
            empires.append(
                {
                    "imp_pos": imp_pos[i].copy(),
                    "imp_cost": float(imp_cost[i]),
                    "col_pos": col_pos[offset : offset + cnt].copy(),
                    "col_cost": col_cost[offset : offset + cnt].copy(),
                }
            )
            offset += cnt
        return empires

    def _assimilate_and_exchange(self, emp: dict):
        if len(emp["col_pos"]) == 0:
            return

        imp = emp["imp_pos"]
        new_cols, new_costs = [], []

        for c_pos in emp["col_pos"]:
            vec = imp - c_pos
            dist = np.linalg.norm(vec)
            if dist > 1e-12:
                step = self.rng.uniform(0.0, self.beta * dist)
                delta = step * (vec / dist)
                theta = self.rng.uniform(-self.gamma, self.gamma)
                if self.n_var == 2:
                    c, s = np.cos(theta), np.sin(theta)
                    rot = np.array([[c, -s], [s, c]])
                    delta = rot @ delta
                else:
                    delta = delta + self.rng.normal(0.0, np.tan(abs(theta)) * 0.25, size=self.n_var) * dist
                new_pos = self._clip(c_pos + delta)
            else:
                new_pos = c_pos.copy()

            new_cols.append(new_pos)
            new_costs.append(self.cost_func(new_pos))

        emp["col_pos"] = np.array(new_cols)
        emp["col_cost"] = np.array(new_costs)

        # Hoán đổi nếu thuộc địa tốt hơn đế quốc
        best_col_idx = int(np.argmin(emp["col_cost"]))
        if emp["col_cost"][best_col_idx] < emp["imp_cost"]:
            emp["imp_pos"], emp["col_pos"][best_col_idx] = (
                emp["col_pos"][best_col_idx].copy(),
                emp["imp_pos"].copy(),
            )
            emp["imp_cost"], emp["col_cost"][best_col_idx] = (
                float(emp["col_cost"][best_col_idx]),
                emp["imp_cost"],
            )

    def _total_cost(self, emp: dict) -> float:
        if len(emp["col_cost"]) == 0:
            return emp["imp_cost"]
        return float(emp["imp_cost"] + self.xi * np.mean(emp["col_cost"]))

    def _compete_and_eliminate(self, empires: list[dict]) -> list[dict]:
        empires_with_cols = [e for e in empires if len(e["col_cost"]) > 0]
        if len(empires) <= 1 or len(empires_with_cols) == 0:
            return empires

        t_costs = np.array([self._total_cost(e) for e in empires])
        ntc = t_costs - np.max(t_costs)
        probs = np.ones(len(empires)) / len(empires) if np.allclose(ntc, 0.0) else np.abs(ntc) / np.sum(np.abs(ntc))

        weak_emp_idx = int(np.argmax(t_costs))
        weak_emp = empires[weak_emp_idx]
        if len(weak_emp["col_cost"]) > 0:
            weak_col_idx = int(np.argmax(weak_emp["col_cost"]))
            won_pos = weak_emp["col_pos"][weak_col_idx].copy()
            won_cost = float(weak_emp["col_cost"][weak_col_idx])

            weak_emp["col_pos"] = np.delete(weak_emp["col_pos"], weak_col_idx, axis=0)
            weak_emp["col_cost"] = np.delete(weak_emp["col_cost"], weak_col_idx, axis=0)

            d_vec = probs - self.rng.uniform(0.0, 1.0, size=len(empires))
            winner = empires[int(np.argmax(d_vec))]
            winner["col_pos"] = (
                np.vstack([winner["col_pos"], won_pos]) if len(winner["col_pos"]) > 0 else won_pos[None, :]
            )
            winner["col_cost"] = np.append(winner["col_cost"], won_cost)

        surviving = [e for e in empires if len(e["col_cost"]) > 0]
        return surviving if len(surviving) > 0 else [min(empires, key=lambda e: e["imp_cost"])]

    def run(self):
        t0 = time.perf_counter()
        empires = self._init_empires()
        best_cost_hist, mean_imp_hist = [], []
        best_pos, best_cost = None, np.inf

        for _ in range(self.max_iter):
            for emp in empires:
                self._assimilate_and_exchange(emp)
            empires = self._compete_and_eliminate(empires)

            imp_costs = np.array([e["imp_cost"] for e in empires])
            min_idx = int(np.argmin(imp_costs))
            if imp_costs[min_idx] < best_cost:
                best_cost = float(imp_costs[min_idx])
                best_pos = empires[min_idx]["imp_pos"].copy()

            best_cost_hist.append(best_cost)
            mean_imp_hist.append(float(np.mean(imp_costs)))

            if len(empires) == 1:
                break

        return {
            "best_pos": best_pos,
            "best_cost": best_cost,
            "best_hist": best_cost_hist,
            "mean_hist": mean_imp_hist,
            "iters": len(best_hist) if "best_hist" in locals() else len(best_cost_hist),
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }


# ==========================================
# 3. CHẠY THỰC NGHIỆM TRÊN 4 HÀM BENCHMARK
# ==========================================
def run_experiments(n_runs: int = 20, max_iter: int = 200, base_seed: int = 100):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()

    print(f"{'Hàm':<4} | {'N_pop/N_imp':<11} | {'Best Cost':<11} | {'Mean ± Std':<22} | {'Vòng TB':<7} | {'Nghiệm tốt nhất (x, y)'}")
    print("-" * 105)

    for idx, bm in enumerate(BENCHMARKS):
        run_costs = []
        run_iters = []
        run_hists = []
        best_overall_cost = np.inf
        best_overall_pos = None

        for r in range(n_runs):
            solver = ImperialistCompetitiveAlgorithm(
                cost_func=bm["func"],
                bounds=bm["bounds"],
                n_var=2,
                n_pop=bm["n_pop"],
                n_imp=bm["n_imp"],
                beta=2.0,
                gamma=np.pi / 4.0,
                xi=0.1,
                max_iter=max_iter,
                seed=base_seed + r,
            )
            res = solver.run()
            run_costs.append(res["best_cost"])
            run_iters.append(res["iters"])
            run_hists.append(res["best_hist"])

            if res["best_cost"] < best_overall_cost:
                best_overall_cost = res["best_cost"]
                best_overall_pos = res["best_pos"]

        mean_c = float(np.mean(run_costs))
        std_c = float(np.std(run_costs))
        mean_it = float(np.mean(run_iters))

        print(
            f"{bm['name']:<4} | {bm['n_pop']:>4}/{bm['n_imp']:<5} | "
            f"{best_overall_cost:<11.4f} | {mean_c:>9.4f} ± {std_c:<9.4f} | "
            f"{mean_it:<7.1f} | ({best_overall_pos[0]:.4f}, {best_overall_pos[1]:.4f})"
        )

        # Vẽ đường hội tụ trung bình trên các lần chạy
        max_len = max(len(h) for h in run_hists)
        padded = np.array([h + [h[-1]] * (max_len - len(h)) for h in run_hists])
        avg_curve = np.mean(padded, axis=0)

        ax = axes[idx]
        ax.plot(avg_curve, linewidth=2, label="Mean Best Cost")
        ax.axhline(bm["ref_cost"], color="r", linestyle="--", linewidth=1.2, label=f"Paper ref ({bm['ref_cost']})")
        ax.set_title(f"Benchmark {bm['name']} (N_pop={bm['n_pop']}, N_imp={bm['n_imp']})")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Cost")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_experiments(n_runs=20, max_iter=200, base_seed=100)