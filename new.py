"""Tái hiện mục 3.1: ICA (Atashpaz-Gargari & Lucas, CEC 2007) trên G1-G4, so sánh GA và PSO.

Chạy:  python ica_benchmark.py                 (mặc định 100 lần chạy độc lập)
       python ica_benchmark.py --runs 30 --seed 7
Cần:   numpy, matplotlib  (scipy không bắt buộc)

Các điểm bài báo KHÔNG nêu rõ, code phải tự giả định:
  * G2-G4 có miền vô hạn  -> giới hạn trong [-10, 10].
  * Điểm vượt biên        -> kéo về biên.
  * Đế quốc nào cũng được ít nhất 1 thuộc địa khi khởi tạo.
  * Không dùng "cách mạng/đột biến" cho ICA (bài báo không mô tả).
  * GA, PSO theo kiểu Haupt & Haupt (tài liệu [1] của bài báo).
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from scipy.special import j0
except ImportError:                       # J0(z) = (1/pi) * tích phân cos(z sin t), t từ 0 đến pi
    _T = (np.arange(512) + 0.5) * np.pi / 512

    def j0(z):
        return np.cos(np.asarray(z)[..., None] * np.sin(_T)).mean(axis=-1)


# ---------------------------- Hàm benchmark (Phụ lục) ----------------------------
def g1(p):
    x, y = p[..., 0], p[..., 1]
    return x * np.sin(4 * x) + 1.1 * y * np.sin(2 * y)


def g2(p):                                # chép đúng công thức in trong bài báo
    r2 = p[..., 0] ** 2 + p[..., 1] ** 2
    return 0.5 + (np.sin(np.sqrt(r2)) ** 2 - 0.5) / (1 + 0.1 * r2)


def g3(p):
    x, y = p[..., 0], p[..., 1]
    return ((x**2 + y**2) ** 0.25 * np.sin(30 * ((x + 0.5) ** 2 + y**2) ** 0.1)
            + np.abs(x) + np.abs(y))


def g4(p):
    x, y = p[..., 0], p[..., 1]
    return j0(x**2 + y**2) + 0.1 * np.abs(1 - x) + 0.1 * np.abs(1 - y)


# f: hàm; lo/hi: miền; n/e: số quốc gia, số đế quốc; paper: cực tiểu bài báo ghi
PROBLEMS = {
    "G1": dict(f=g1, lo=0.0,   hi=10.0, n=100, e=8,  paper=-18.5547),
    "G2": dict(f=g2, lo=-10.0, hi=10.0, n=150, e=15, paper=-0.5231),
    "G3": dict(f=g3, lo=-10.0, hi=10.0, n=50,  e=5,  paper=0.0),
    "G4": dict(f=g4, lo=-10.0, hi=10.0, n=80,  e=8,  paper=-0.3356),
}


def grid_minimum(prob, n=2001):
    """Cực tiểu tham chiếu: quét lưới thô rồi thu hẹp dần quanh điểm tốt nhất."""
    lo = np.array([prob["lo"]] * 2)
    hi = np.array([prob["hi"]] * 2)
    for _ in range(4):
        xs, ys = (np.linspace(lo[k], hi[k], n) for k in range(2))
        pts = np.stack(np.meshgrid(xs, ys), axis=-1)
        val = np.array([prob["f"](row) for row in pts])    # tính từng hàng để tiết kiệm RAM
        i = np.unravel_index(np.argmin(val), val.shape)
        best, bval = pts[i], val[i]
        step = (hi - lo) / (n - 1)
        lo = np.maximum(best - 5 * step, prob["lo"])
        hi = np.minimum(best + 5 * step, prob["hi"])
        n = 201
    return best, float(bval)


# ------------------------------------- ICA -------------------------------------
def ica(prob, rng, iters=100, beta=2.0, gamma=np.pi / 4, xi=0.1, snapshots=()):
    f, lo, hi, n, ne = (prob[k] for k in ("f", "lo", "hi", "n", "e"))

    # Bước 1: khởi tạo đế quốc, chia thuộc địa theo sức mạnh chuẩn hóa
    pos = rng.uniform(lo, hi, (n, 2))
    cost = f(pos)
    order = np.argsort(cost)
    imps, cols = list(order[:ne]), order[ne:]
    C = cost[imps] - cost[imps].max()                         # C_n = c_n - max c
    power = np.abs(C / C.sum()) if C.sum() != 0 else np.full(ne, 1 / ne)
    ncol = 1 + np.floor(power * (len(cols) - ne)).astype(int)
    ncol[0] += len(cols) - ncol.sum()                         # phần dư cho đế quốc mạnh nhất
    shuffled = rng.permutation(cols)
    empires = [list(part) for part in np.split(shuffled, np.cumsum(ncol)[:-1])]

    hist = {"min": [], "mean": [], "imp_mean": [], "n_emp": []}
    snaps = {}

    def record(t):
        hist["min"].append(cost.min())
        hist["mean"].append(cost.mean())                      # trung bình CẢ quần thể
        hist["imp_mean"].append(cost[imps].mean())            # trung bình các ĐẾ QUỐC (Hình 13)
        hist["n_emp"].append(len(imps))
        if t in snapshots:
            snaps[t] = (pos.copy(), list(imps), [list(c) for c in empires])

    record(0)
    for t in range(1, iters + 1):
        for k in range(len(imps)):
            c = np.array(empires[k], dtype=int)
            if c.size == 0:
                continue
            # Bước 2: đồng hóa, x ~ U(0, beta*d), lệch góc theta ~ U(-gamma, gamma)
            vec = pos[imps[k]] - pos[c]                       # độ dài = d, hướng về đế quốc
            step = rng.uniform(0, beta, (c.size, 1)) * vec
            th = rng.uniform(-gamma, gamma, c.size)
            rot = np.stack([np.cos(th) * step[:, 0] - np.sin(th) * step[:, 1],
                            np.sin(th) * step[:, 0] + np.cos(th) * step[:, 1]], axis=1)
            pos[c] = np.clip(pos[c] + rot, lo, hi)
            cost[c] = f(pos[c])
            # Bước 3: thuộc địa tốt hơn đế quốc thì đổi vai
            b = int(np.argmin(cost[c]))
            if cost[c[b]] < cost[imps[k]]:
                imps[k], empires[k][b] = int(c[b]), int(imps[k])

        if len(imps) > 1:
            # Bước 4: tổng cost  T.C = cost(đế quốc) + xi * mean(cost thuộc địa)
            tc = np.array([cost[i] + (xi * cost[c].mean() if c else 0.0)
                           for i, c in zip(imps, empires)])
            ntc = tc - tc.max()
            p = np.abs(ntc / ntc.sum()) if ntc.sum() != 0 else np.full(len(imps), 1 / len(imps))
            # Bước 5: cạnh tranh, D = P - R, đế quốc có D lớn nhất nhận thuộc địa yếu nhất
            weak = int(np.argmax(tc))
            d = p - rng.uniform(0, 1, len(imps))
            d[weak] = -np.inf                                 # không tự trao cho chính mình
            win = int(np.argmax(d))
            if empires[weak]:
                j = int(np.argmax(cost[empires[weak]]))
                empires[win].append(empires[weak].pop(j))
            # Bước 6: đế quốc hết thuộc địa bị loại, "ngai vàng" thành thuộc địa của bên thắng
            if not empires[weak]:
                empires[win].append(imps[weak])
                del imps[weak], empires[weak]
        record(t)
    return {k: np.array(v) for k, v in hist.items()}, snaps


# ------------------------------ GA liên tục (Haupt) ------------------------------
def ga(prob, rng, iters=100, n=100, mut=0.3, sel=0.5):
    f, lo, hi = prob["f"], prob["lo"], prob["hi"]
    pos = rng.uniform(lo, hi, (n, 2))
    cost = f(pos)
    keep = int(n * sel)
    w = np.arange(keep, 0, -1) / np.arange(keep, 0, -1).sum()  # chọn cha mẹ theo thứ hạng
    hist = {"min": [cost.min()], "mean": [cost.mean()]}
    for _ in range(iters):
        parents = pos[np.argsort(cost)[:keep]]
        kids = []
        while len(kids) < n - keep:
            i, j = rng.choice(keep, 2, replace=False, p=w)
            a, b = parents[i].copy(), parents[j].copy()
            g, r = rng.integers(2), rng.random()               # lai ghép trộn tại 1 gen
            va, vb = a[g], b[g]
            a[g], b[g] = va - r * (va - vb), vb + r * (va - vb)
            if g == 0:                                         # hoán đổi phần còn lại
                a[1], b[1] = b[1], a[1]
            kids += [a, b]
        pos = np.vstack([parents, kids[: n - keep]])
        genes = pos[1:]                                        # giữ cá thể tốt nhất
        mask = rng.random(genes.shape) < mut
        genes[mask] = rng.uniform(lo, hi, mask.sum())
        cost = f(pos)
        hist["min"].append(cost.min())
        hist["mean"].append(cost.mean())
    return {k: np.array(v) for k, v in hist.items()}


# -------------------------------------- PSO --------------------------------------
def pso(prob, rng, iters=250, n=100, c1=1.0, c2=3.0):
    f, lo, hi = prob["f"], prob["lo"], prob["hi"]
    vmax = 0.5 * (hi - lo)                                     # giả định: chặn vận tốc
    pos = rng.uniform(lo, hi, (n, 2))
    vel = rng.uniform(-vmax, vmax, (n, 2)) * 0.1
    cost = f(pos)
    pbest, pcost = pos.copy(), cost.copy()
    hist = {"min": [pcost.min()], "mean": [cost.mean()]}
    for t in range(1, iters + 1):
        g = pbest[np.argmin(pcost)]
        w = (iters - t) / iters                                # quán tính giảm tuyến tính
        r1, r2 = rng.random((n, 2)), rng.random((n, 2))
        vel = np.clip(w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (g - pos), -vmax, vmax)
        pos = np.clip(pos + vel, lo, hi)
        cost = f(pos)
        better = cost < pcost
        pbest[better], pcost[better] = pos[better], cost[better]
        hist["min"].append(pcost.min())
        hist["mean"].append(cost.mean())
    return {k: np.array(v) for k, v in hist.items()}


# ------------------------------------ Đo đạc ------------------------------------
def first_iter(mask):
    """Vòng lặp đầu tiên thỏa điều kiện; NaN nếu không bao giờ đạt."""
    idx = np.flatnonzero(mask)
    return float(idx[0]) if idx.size else np.nan


def summarize(values):
    v = np.array(values, dtype=float)
    ok = v[~np.isnan(v)]
    rate = 100 * ok.size / v.size
    return rate, (float(np.median(ok)) if ok.size else np.nan)


def metrics(h, target, tol):
    m = {"Tìm thấy cực tiểu": first_iter(h["min"] <= target + tol),
         "Mean quần thể hội tụ": first_iter(np.abs(h["mean"] - target) <= tol)}
    if "imp_mean" in h:
        m["Mean đế quốc hội tụ"] = first_iter(np.abs(h["imp_mean"] - target) <= tol)
        m["Còn 1 đế quốc"] = first_iter(h["n_emp"] == 1)
    return m


# ------------------------------------- Vẽ hình -------------------------------------
COLORS = ["#2a78d6", "#1baf7a", "#eda100", "#008300",
          "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"]


def plot_snapshots(prob, snaps, path):
    xs = np.linspace(prob["lo"], prob["hi"], 300)
    X, Y = np.meshgrid(xs, xs)
    Z = prob["f"](np.stack([X, Y], axis=-1))
    # màu của mỗi đế quốc được nhận diện qua tập thành viên ban đầu
    first = snaps[min(snaps)]
    color_of = {m: COLORS[k % 8] for k, (i, c) in enumerate(zip(first[1], first[2]))
                for m in [i, *c]}
    fig, axes = plt.subplots(2, 2, figsize=(11, 10), constrained_layout=True)
    identity = {}
    for ax, t in zip(axes.flat, sorted(snaps)):
        pos, imps, empires = snaps[t]
        ax.contour(X, Y, Z, 10, cmap="Greys", linewidths=0.6, alpha=0.6)
        new_identity = {}
        for i, c in zip(imps, empires):
            members = {i, *c}
            # đế quốc giữ màu cũ dù người đứng đầu thay đổi
            prev = next((col for m, col in identity.items() if m in members), color_of[i])
            new_identity[i] = prev
            ax.scatter(*pos[c].T, s=22, color=prev, edgecolors="white", linewidths=0.5)
            ax.scatter(*pos[i], marker="*", s=90 + 6 * len(c), color=prev,
                       edgecolors="black", linewidths=0.7, zorder=3)
        identity = new_identity
        ax.set(title=f"Vòng lặp {t}: còn {len(imps)} đế quốc", xlabel="x", ylabel="y",
               xlim=(prob["lo"], prob["hi"]), ylim=(prob["lo"], prob["hi"]))
    fig.suptitle("ICA trên G1 (★ đế quốc, ● thuộc địa)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_compare(results, target, path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True, constrained_layout=True)
    for ax, (name, h) in zip(axes, results.items()):
        ax.plot(h["min"], color="#2a78d6", lw=2, label="Min cost")
        ax.plot(h["mean"], color="#eb6834", lw=1.5, label="Mean cả quần thể")
        if "imp_mean" in h:
            ax.plot(h["imp_mean"], color="#1baf7a", lw=1.5, ls="--", label="Mean các đế quốc")
        ax.axhline(target, color="#777777", lw=0.8, ls=":")
        ax.set(title=name, xlabel="Vòng lặp / thế hệ")
        ax.grid(alpha=0.25)
        ax.legend()
    axes[0].set_ylabel("Cost")
    fig.suptitle("G1: so sánh ICA, GA, PSO (một lần chạy; chú ý trục hoành khác nhau)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_all_problems(curves, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for ax, (name, (h, target)) in zip(axes.flat, curves.items()):
        ax.plot(h["min"], color="#2a78d6", lw=2, label="Min cost")
        ax.plot(h["imp_mean"], color="#1baf7a", lw=1.5, ls="--", label="Mean các đế quốc")
        ax.axhline(target, color="#777777", lw=0.8, ls=":", label=f"Tham chiếu {target:.4f}")
        ax.set(title=name, xlabel="Vòng lặp", ylabel="Cost")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("ICA trên 4 hàm benchmark (một lần chạy)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


# -------------------------------------- Main --------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1, help="seed cho hình minh họa và thống kê")
    ap.add_argument("--tol", type=float, default=0.01, help="sai số tuyệt đối coi là đạt")
    ap.add_argument("--out", default="ket_qua")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    rows = []

    print("== Kiểm tra cực tiểu các hàm (quét lưới) ==")
    for name, prob in PROBLEMS.items():
        x, v = grid_minimum(prob)
        prob["target"] = v
        print(f"{name}: lưới = {v:.4f} tại ({x[0]:.4f}, {x[1]:.4f}) | bài báo = {prob['paper']}")

    print(f"\n== Thống kê {args.runs} lần chạy, sai số {args.tol} ==")
    print("Ô: tỉ lệ đạt (%) / trung vị vòng lặp của các lần đạt")
    for name, prob in PROBLEMS.items():
        algos = {"ICA": lambda r: ica(prob, r)[0]}
        if name == "G1":
            algos["GA"] = lambda r: ga(prob, r)
            algos["PSO"] = lambda r: pso(prob, r)
        for algo, run in algos.items():
            ms, finals = [], []
            for k in range(args.runs):
                h = run(np.random.default_rng([args.seed, k]))
                ms.append(metrics(h, prob["target"], args.tol))
                finals.append(h["min"][-1])
            print(f"\n{name} - {algo}  (min cuối, trung vị: {np.median(finals):.4f})")
            for key in ms[0]:
                rate, med = summarize([m[key] for m in ms])
                print(f"  {key:<24}{rate:5.0f}%   {med:6.1f}")
                rows.append([name, algo, key, rate, med])

    with open(out / "thong_ke.csv", "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["Hàm", "Thuật toán", "Chỉ số", "Tỉ lệ đạt (%)", "Trung vị vòng lặp"])
        w.writerows(rows)

    # Hình minh họa: dùng đúng một seed, không chọn lọc lần chạy đẹp
    p1 = PROBLEMS["G1"]
    h_ica, snaps = ica(p1, np.random.default_rng(args.seed), snapshots=(0, 4, 10, 15))
    plot_snapshots(p1, snaps, out / "hinh1_G1_de_quoc.png")
    plot_compare({"ICA": h_ica,
                  "GA": ga(p1, np.random.default_rng(args.seed)),
                  "PSO": pso(p1, np.random.default_rng(args.seed))},
                 p1["target"], out / "hinh2_G1_so_sanh.png")
    plot_all_problems({n: (ica(p, np.random.default_rng(args.seed))[0], p["target"])
                       for n, p in PROBLEMS.items()}, out / "hinh3_G1_G4.png")
    print(f"\nĐã lưu hình và thong_ke.csv vào: {out.resolve()}")


if __name__ == "__main__":
    main()