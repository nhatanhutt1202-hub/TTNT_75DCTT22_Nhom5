"""
Imperialist Competitive Algorithm (ICA)  +  biến thể cải tiến ICA-MG
Atashpaz-Gargari & Lucas, IEEE CEC 2007.

Một file duy nhất, chạy là hiện hình (cần numpy, matplotlib).

Hai biến thể được so sánh:
  A: ICA gốc theo bài báo            (assimilation="classic")
  B: ICA-MG = Mixed + Greedy         (assimilation="mixed", greedy=True)
     - Mixed : một nửa thuộc địa đi theo kiểu gốc, một nửa lấy mẫu Gauss quanh
               trung điểm (đế quốc, thuộc địa) -> vừa khai thác vừa khám phá
     - Greedy: thuộc địa chỉ cập nhật khi vị trí mới tốt hơn -> không bị tệ đi
"""
from dataclasses import dataclass, field
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

# ----------------------------- CẤU HÌNH CHẠY -----------------------------
RUN_COMPARISON = False    # so sánh A (gốc) và B (cải tiến) trên hàm D=30
RUN_2D_DEMO = True        # minh họa 2D giống hình bài báo (hàm G1)
N_RUNS = 30               # số lần chạy độc lập cho phần so sánh
DIM = 30                  # số chiều cho phần so sánh
POP, N_IMP, ITERS = 50, 8, 500



@dataclass
class Empire:
    imp_pos: np.ndarray
    imp_cost: float
    col_pos: np.ndarray
    col_cost: np.ndarray
    total_cost: float = 0.0
    id: int = 0

    def update_total_cost(self, xi):
        self.total_cost = self.imp_cost if len(self.col_cost) == 0 else \
            self.imp_cost + xi * float(np.mean(self.col_cost))

    def swap_with_best_colony(self):
        if len(self.col_cost) == 0:
            return
        j = int(np.argmin(self.col_cost))
        if self.col_cost[j] < self.imp_cost:
            self.imp_pos, self.col_pos[j] = self.col_pos[j].copy(), self.imp_pos.copy()
            self.imp_cost, self.col_cost[j] = float(self.col_cost[j]), self.imp_cost

    def add_colony(self, pos, cost):
        self.col_pos = np.vstack([self.col_pos, pos[None, :]])
        self.col_cost = np.append(self.col_cost, cost)

    def pop_weakest_colony(self):
        j = int(np.argmax(self.col_cost))
        pos, cost = self.col_pos[j].copy(), float(self.col_cost[j])
        self.col_pos = np.delete(self.col_pos, j, axis=0)
        self.col_cost = np.delete(self.col_cost, j)
        return pos, cost


@dataclass
class ICAResult:
    best_x: np.ndarray
    best_cost: float
    n_iter: int
    n_evals: int
    history_best: list = field(default_factory=list)
    history_mean_imp: list = field(default_factory=list)
    history_n_empires: list = field(default_factory=list)
    snapshots: dict = field(default_factory=dict)


class ICA:
    def __init__(self, cost_func, lb, ub, n_pop=100, n_imp=8, beta=2.0, gamma=np.pi/4, xi=0.1,
                 max_iter=200, assimilation="classic", greedy=False, mutation_rate=0.0,
                 revolution_rate=0.0, n_transfer=1, stop_when_single=True,
                 snapshot_iters=(), seed=None, verbose=False):
        """
        assimilation : cách di chuyển thuộc địa về phía đế quốc
            "classic"   : đúng bài báo (đi theo đường thẳng x~U(0,beta*d), lệch góc theta)
            "gaussian"  : kiểu GBB-ICA, lấy mẫu Gauss N((imp+col)/2, |imp-col|) theo từng chiều
            "component" : dịch chuyển độc lập từng chiều (thử nghiệm, kém trên bài thử của tôi)
            "mixed"     : mỗi thuộc địa chọn ngẫu nhiên 50% classic / 50% gaussian  [BIẾN THỂ CẢI TIẾN]
        greedy       : True = thuộc địa chỉ nhận vị trí mới nếu tốt hơn (chống làm tệ đi)
        mutation_rate: xác suất đột biến đế quốc mỗi vòng (Gauss/Cauchy, chỉ nhận nếu tốt hơn)
        stop_when_single: True = dừng khi chỉ còn 1 đế chế (đúng bài báo)
        """
        self.f = cost_func
        self.lb = np.atleast_1d(np.asarray(lb, float)); self.ub = np.atleast_1d(np.asarray(ub, float))
        self.n_var = max(len(self.lb), len(self.ub))
        self.lb = np.broadcast_to(self.lb, (self.n_var,)).copy()
        self.ub = np.broadcast_to(self.ub, (self.n_var,)).copy()
        assert n_pop > n_imp >= 1 and assimilation in ("classic", "gaussian", "component", "mixed")
        self.n_pop, self.n_imp, self.beta, self.gamma, self.xi = n_pop, n_imp, beta, gamma, xi
        self.max_iter, self.assimilation, self.greedy = max_iter, assimilation, greedy
        self.mutation_rate, self.revolution_rate = mutation_rate, revolution_rate
        self.n_transfer = max(1, int(n_transfer)); self.stop_when_single = stop_when_single
        self.snapshot_iters = set(snapshot_iters)
        self.rng = np.random.default_rng(seed); self.verbose = verbose; self.n_evals = 0

    def _cost(self, x):
        self.n_evals += 1
        return float(self.f(x))

    def _clip(self, x):
        return np.clip(x, self.lb, self.ub)

    def _initialize(self):
        pop = self.lb + self.rng.random((self.n_pop, self.n_var)) * (self.ub - self.lb)
        cost = np.array([self._cost(p) for p in pop])
        o = np.argsort(cost); pop, cost = pop[o], cost[o]
        imp_pos, imp_cost = pop[:self.n_imp], cost[:self.n_imp]
        col_pos, col_cost = pop[self.n_imp:], cost[self.n_imp:]
        n_col = len(col_cost)
        C = imp_cost - imp_cost.max(); s = np.abs(C.sum())
        p = np.abs(C) / s if s > 0 else np.full(self.n_imp, 1.0 / self.n_imp)
        counts = np.round(p * n_col).astype(int)
        while counts.sum() > n_col: counts[np.argmax(counts)] -= 1
        while counts.sum() < n_col: counts[np.argmax(p)] += 1
        perm = self.rng.permutation(n_col); empires, start = [], 0
        for n in range(self.n_imp):
            idx = perm[start:start + counts[n]]; start += counts[n]
            e = Empire(imp_pos[n].copy(), float(imp_cost[n]), col_pos[idx].copy(), col_cost[idx].copy())
            e.id = n; e.update_total_cost(self.xi); empires.append(e)
        return empires

    # ---- đồng hóa
    def _new_positions_classic(self, e):
        col = e.col_pos; vec = e.imp_pos[None, :] - col
        d = np.linalg.norm(vec, axis=1, keepdims=True)
        u = vec / np.maximum(d, 1e-15)
        k = len(col)
        theta = self.rng.uniform(-self.gamma, self.gamma, size=(k, 1))
        v = self.rng.standard_normal((k, self.n_var))
        v -= (v * u).sum(axis=1, keepdims=True) * u
        nv = np.linalg.norm(v, axis=1, keepdims=True)
        v = np.where(nv > 1e-15, v / np.maximum(nv, 1e-15), 0.0)
        direction = np.where(nv > 1e-15, np.cos(theta) * u + np.sin(theta) * v, u)
        x = self.rng.uniform(0.0, 1.0, size=(k, 1)) * self.beta * d
        return col + x * direction

    def _new_positions_gaussian(self, e):
        col = e.col_pos; imp = e.imp_pos[None, :]
        g = self.rng.normal((imp + col) / 2.0, np.abs(imp - col))
        s = col + self.rng.uniform(0.0, self.beta, size=col.shape) * (imp - col)
        return np.where(self.rng.random(col.shape) > 0.5, g, s)

    def _new_positions_component(self, e):
        col = e.col_pos; imp = e.imp_pos[None, :]
        return col + self.rng.uniform(0.0, self.beta, size=col.shape) * (imp - col)

    def _new_positions_mixed(self, e):
        a = self._new_positions_classic(e); b = self._new_positions_gaussian(e)
        return np.where(self.rng.random((len(e.col_cost), 1)) < 0.5, a, b)

    def _assimilate(self, e):
        k = len(e.col_cost)
        if k == 0: return
        new = {"classic": self._new_positions_classic, "gaussian": self._new_positions_gaussian,
               "component": self._new_positions_component,
               "mixed": self._new_positions_mixed}[self.assimilation](e)
        new = self._clip(new)
        if self.revolution_rate > 0:
            rev = self.rng.random(k) < self.revolution_rate
            if rev.any():
                new[rev] = self.lb + self.rng.random((rev.sum(), self.n_var)) * (self.ub - self.lb)
        new_cost = np.array([self._cost(x) for x in new])
        if self.greedy:
            better = new_cost < e.col_cost
            e.col_pos[better], e.col_cost[better] = new[better], new_cost[better]
        else:
            e.col_pos, e.col_cost = new, new_cost

    def _mutate_imperialist(self, e, it):
        if self.mutation_rate <= 0 or self.rng.random() >= self.mutation_rate: return
        scale = (self.ub - self.lb) * (0.1 * (1 - it / self.max_iter) + 1e-3)
        noise = self.rng.standard_cauchy(self.n_var) * 0.3 if self.rng.random() < 0.5 \
            else self.rng.standard_normal(self.n_var)
        cand = self._clip(e.imp_pos + scale * noise); c = self._cost(cand)
        if c < e.imp_cost: e.imp_pos, e.imp_cost = cand, c

    def _pick_winner(self, empires):
        T = np.array([e.total_cost for e in empires]); NTC = T - T.max(); s = np.abs(NTC.sum())
        P = np.abs(NTC) / s if s > 0 else np.full(len(empires), 1.0 / len(empires))
        return int(np.argmax(P - self.rng.random(len(empires))))

    def _competition(self, empires):
        if len(empires) <= 1: return empires
        for _ in range(self.n_transfer):
            cand = [i for i, e in enumerate(empires) if len(e.col_cost) > 0]
            if not cand: break
            wk = max(cand, key=lambda i: empires[i].total_cost)
            pos, cost = empires[wk].pop_weakest_colony(); empires[wk].update_total_cost(self.xi)
            w = self._pick_winner(empires); empires[w].add_colony(pos, cost); empires[w].update_total_cost(self.xi)
        surv = [e for e in empires if len(e.col_cost) > 0]; fallen = [e for e in empires if len(e.col_cost) == 0]
        if not surv: return [min(empires, key=lambda e: e.imp_cost)]
        for e in fallen:
            w = self._pick_winner(surv); surv[w].add_colony(e.imp_pos, e.imp_cost); surv[w].update_total_cost(self.xi)
        return surv

    @staticmethod
    def _snap(empires):
        return [(e.id, e.imp_pos.copy(), e.imp_cost, e.col_pos.copy()) for e in empires]

    def run(self):
        empires = self._initialize(); res = ICAResult(None, np.inf, 0, 0)
        res.snapshots[0] = self._snap(empires)
        for it in range(1, self.max_iter + 1):
            for e in empires:
                self._assimilate(e); e.swap_with_best_colony()
                self._mutate_imperialist(e, it); e.update_total_cost(self.xi)
            empires = self._competition(empires)
            for e in empires:
                e.swap_with_best_colony(); e.update_total_cost(self.xi)
            best = min(empires, key=lambda e: e.imp_cost)
            if best.imp_cost < res.best_cost: res.best_cost, res.best_x = best.imp_cost, best.imp_pos.copy()
            res.history_best.append(res.best_cost)
            res.history_mean_imp.append(float(np.mean([e.imp_cost for e in empires])))
            res.history_n_empires.append(len(empires)); res.n_iter = it
            if it in self.snapshot_iters: res.snapshots[it] = self._snap(empires)
            if self.verbose and (it % 10 == 0 or it == 1):
                print(f"iter {it:4d} | empires {len(empires):2d} | best {res.best_cost:.6f}")
            if len(empires) == 1 and self.stop_when_single: break
        res.snapshots[res.n_iter] = self._snap(empires); res.n_evals = self.n_evals
        return res


# ============================================================ vẽ hình (2 biến)
def _grid(f, lb, ub, n=200):
    xs = np.linspace(lb[0], ub[0], n); ys = np.linspace(lb[1], ub[1], n)
    X, Y = np.meshgrid(xs, ys)
    Z = np.array([[f(np.array([x, y])) for x in xs] for y in ys])
    return X, Y, Z


def plot_surface(f, lb, ub, title=""):
    X, Y, Z = _grid(f, lb, ub, n=80)
    fig = plt.figure(figsize=(7, 5)); ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, Z, cmap=cm.viridis, linewidth=0, antialiased=True, alpha=0.95)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("f(x, y)")
    ax.set_title(f"Đồ thị 3D của hàm {title}"); fig.tight_layout()
    return fig


def plot_empires(snapshots, f, lb, ub):
    its = sorted(snapshots); X, Y, Z = _grid(f, lb, ub)
    cols = min(len(its), 2); rows = int(np.ceil(len(its) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 4.3 * rows), squeeze=False)
    palette = plt.get_cmap("tab10")
    for ax, it in zip(axes.ravel(), its):
        ax.contour(X, Y, Z, levels=20, cmap="Greys", alpha=0.45, linewidths=0.7)
        total_col = sum(len(c) for _, _, _, c in snapshots[it]) or 1
        for eid, ipos, icost, cpos in snapshots[it]:
            color = palette(eid % 10)
            if len(cpos):
                ax.scatter(cpos[:, 0], cpos[:, 1], s=14, color=color, edgecolors="k", linewidths=0.3)
            ax.scatter(ipos[0], ipos[1], marker="*", s=120 + 900 * len(cpos) / total_col,
                       color=color, edgecolors="k", linewidths=1.0, zorder=5)
        label = "ban đầu" if it == 0 else f"vòng {it}"
        ax.set_title(f"Các đế chế ({label}) — còn {len(snapshots[it])} đế chế")
        ax.set_xlim(lb[0], ub[0]); ax.set_ylim(lb[1], ub[1]); ax.set_xlabel("x"); ax.set_ylabel("y")
    for ax in axes.ravel()[len(its):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def plot_convergence(res):
    fig, ax = plt.subplots(figsize=(7, 4)); it = np.arange(1, len(res.history_best) + 1)
    ax.plot(it, res.history_mean_imp, "k--", label="Chi phí trung bình (các đế quốc)")
    ax.plot(it, res.history_best, "b-", lw=2, label="Chi phí nhỏ nhất")
    ax.set_xlabel("Vòng lặp"); ax.set_ylabel("Chi phí"); ax.set_title("Chi phí các đế quốc theo vòng lặp")
    ax.grid(alpha=0.3); ax.legend(); fig.tight_layout()
    return fig


# =========================================================== hàm benchmark
def g1(p):  # 2 biến, min f(9.039, 8.668) = -18.5547, miền (0, 10)
    x, y = p
    return x * np.sin(4 * x) + 1.1 * y * np.sin(2 * y)


def sphere(x):
    return float(np.sum(x * x))


def rastrigin(x):
    return float(10 * len(x) + np.sum(x * x - 10 * np.cos(2 * np.pi * x)))


def make_rotation(dim, seed=12345):
    """Ma trận trực giao Q cố định (QR của ma trận Gauss ngẫu nhiên)."""
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((dim, dim)))
    return q * np.sign(np.diag(r))


Q_ROT = make_rotation(DIM)


def rastrigin_rotated(x):
    """Rastrigin xoay: f3(x) = f2(Q·x), mất tính phân tách theo từng tọa độ."""
    return rastrigin(Q_ROT @ x)


TESTS = {                       # tên: (hàm, cận dưới, cận trên) — giống thiết lập của MBO
    "Sphere": (sphere, -5.12, 5.12),
    "Rastrigin": (rastrigin, -5.12, 5.12),
    "Rastrigin (xoay)": (rastrigin_rotated, -5.12, 5.12),
}
VARIANTS = {
    "A (ICA gốc, theo bài báo)": dict(assimilation="classic"),
    "B (ICA-MG: mixed + greedy)": dict(assimilation="mixed", greedy=True),
}


# ======================================================= so sánh A và B
def compare():
    results = {}      # results[hàm][biến thể] = (mảng chi phí cuối, đường hội tụ trung bình, evals)
    print(f"D={DIM}, NP={POP}, Nimp={N_IMP}, T={ITERS}, {N_RUNS} lần chạy độc lập\n")
    for fname, (f, lo, hi) in TESTS.items():
        results[fname] = {}
        for vname, cfg in VARIANTS.items():
            finals, curves, evals = [], [], []
            for s in range(N_RUNS):
                r = ICA(f, [lo] * DIM, [hi] * DIM, n_pop=POP, n_imp=N_IMP, max_iter=ITERS,
                        stop_when_single=False, seed=s, **cfg).run()
                finals.append(r.best_cost); curves.append(r.history_best); evals.append(r.n_evals)
            results[fname][vname] = (np.array(finals), np.mean(curves, axis=0), float(np.mean(evals)))

    for vname in VARIANTS:
        print(vname)
        for fname in TESTS:
            fin, _, ev = results[fname][vname]
            print(f"  {fname:16s} | tốt nhất: {fin.min():.4e} | trung bình: {fin.mean():.4e} "
                  f"| độ lệch chuẩn: {fin.std():.4e} | số lần đánh giá hàm: {ev:.0f}")
        print()
    va, vb = list(VARIANTS)
    for fname in TESTS:
        wins = int(np.sum(results[fname][vb][0] < results[fname][va][0]))
        print(f"{fname:16s}: B tốt hơn A trong {wins}/{N_RUNS} lần chạy (cùng seed)")

        labels = {
        "A (ICA gốc, theo bài báo)": "A (ICA gốc, theo bài báo)",
        "B (ICA-MG: mixed + greedy)": "B (cải tiến: mixed + greedy)",
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, fname in zip(axes, TESTS):
        for vname in VARIANTS:
            curve = np.maximum(results[fname][vname][1], 1e-300)
            ax.semilogy(np.arange(len(curve)), curve, lw=1.8, label=labels[vname])
        ax.set_title(fname)
        ax.set_xlabel("Thế hệ")
        ax.set_xlim(0, ITERS)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel(f"Giá trị tốt nhất (trung bình {N_RUNS} lần chạy)")
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle(f"Đường hội tụ trung bình của ICA ({N_RUNS} lần chạy, D={DIM})")
    fig.tight_layout()
    fig.savefig("hinh_1_1.png", dpi=200, bbox_inches="tight")
    return fig


# ======================================================= minh họa 2D (G1)
def demo_2d():
    ica = ICA(g1, lb=[0, 0], ub=[10, 10], n_pop=100, n_imp=8, max_iter=200, n_transfer=5,
              snapshot_iters=(4, 10, 20), seed=1, **VARIANTS["B (ICA-MG: mixed + greedy)"])
    r = ica.run()
    print(f"\nDemo 2D (G1, biến thể B): nghiệm {r.best_x}, chi phí {r.best_cost:.6f} "
          f"(tối ưu ≈ -18.5547), {r.n_iter} vòng")
    return [plot_surface(g1, [0, 0], [10, 10], "G1"),
            plot_empires(r.snapshots, g1, [0, 0], [10, 10]),
            plot_convergence(r)]


if __name__ == "__main__":
    if RUN_COMPARISON:
        compare()
    if RUN_2D_DEMO:
        demo_2d()
    plt.show()          # hiện tất cả các hình cùng lúc
