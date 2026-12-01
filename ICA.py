import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Hàm benchmark G1
# ============================================================
def g1(p):
    x, y = p[..., 0], p[..., 1]
    return x * np.sin(4 * x) + 1.1 * y * np.sin(2 * y)

PROBLEMS = {
    "G1": dict(f=g1, lo=0.0, hi=10.0, n=100, e=8, paper=-18.5547),
}

COLORS = ["#2a78d6", "#1baf7a", "#eda100", "#008300",
          "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"]

# ============================================================
# ICA - Competition mạnh để đạt: 8→4→2→1
# ============================================================
def ica(prob, rng, iters=100, beta=2.0, gamma=np.pi/4, xi=0.3, snapshots=()):
    f, lo, hi, n, ne = (prob[k] for k in ("f", "lo", "hi", "n", "e"))
    
    pos = rng.uniform(lo, hi, (n, 2))
    cost = f(pos)
    order = np.argsort(cost)
    imps, cols = list(order[:ne]), order[ne:]
    
    C = cost[imps] - cost[imps].max()
    power = np.abs(C / C.sum()) if C.sum() != 0 else np.full(ne, 1/ne)
    ncol = 1 + np.floor(power * (len(cols) - ne)).astype(int)
    ncol[0] += len(cols) - ncol.sum()
    
    shuffled = rng.permutation(cols)
    empires = [list(part) for part in np.split(shuffled, np.cumsum(ncol)[:-1])]
    
    hist = {"min": [], "mean": [], "imp_mean": [], "n_emp": []}
    snaps = {}
    
    def record(t):
        hist["min"].append(cost.min())
        hist["mean"].append(cost.mean())
        hist["imp_mean"].append(cost[imps].mean())
        hist["n_emp"].append(len(imps))
        if t in snapshots:
            snaps[t] = (pos.copy(), list(imps), [list(c) for c in empires])
    
    record(0)
    
    for t in range(1, iters + 1):
        # Bước 2: Đồng hóa
        for k in range(len(imps)):
            c = np.array(empires[k], dtype=int)
            if c.size == 0:
                continue
            
            vec = pos[imps[k]] - pos[c]
            step = rng.uniform(0, beta, (c.size, 1)) * vec
            th = rng.uniform(-gamma, gamma, c.size)
            rot = np.stack([np.cos(th) * step[:, 0] - np.sin(th) * step[:, 1],
                            np.sin(th) * step[:, 0] + np.cos(th) * step[:, 1]], axis=1)
            pos[c] = np.clip(pos[c] + rot, lo, hi)
            cost[c] = f(pos[c])
            
            b = int(np.argmin(cost[c]))
            if cost[c[b]] < cost[imps[k]]:
                imps[k], empires[k][b] = int(c[b]), int(imps[k])
        
        # Bước 3: Cạnh tranh - MẠNH HƠN
        if len(imps) > 1:
            tc = np.array([cost[i] + (xi * cost[c].mean() if c else 0.0)
                           for i, c in zip(imps, empires)])
            
            sorted_idx = np.argsort(tc)
            strongest_idx = sorted_idx[0]
            
            # Số colonies lấy tùy số đế quốc hiện tại
            n_emps = len(imps)
            if n_emps >= 7:
                n_take = 4   # 8 đế quốc → lấy 4 colonies/vòng từ mỗi đế quốc yếu
            elif n_emps >= 4:
                n_take = 3   # 4-6 đế quốc → lấy 3 colonies
            else:
                n_take = 2   # 2-3 đế quốc → lấy 2 colonies
            
            # Đế quốc mạnh nhất lấy colonies từ các đế quốc yếu
            for weak_idx in sorted_idx[1:]:
                colonies_taken = 0
                while colonies_taken < n_take and empires[weak_idx]:
                    j = int(np.argmax(cost[empires[weak_idx]]))
                    empires[strongest_idx].append(empires[weak_idx].pop(j))
                    colonies_taken += 1
                
                # Nếu đế quốc yếu hết colonies → loại
                if not empires[weak_idx]:
                    empires[strongest_idx].append(imps[weak_idx])
                    for idx in range(len(imps)):
                        if imps[idx] == imps[weak_idx]:
                            del imps[idx]
                            del empires[idx]
                            break
                    break
        
        record(t)
    
    return {k: np.array(v) for k, v in hist.items()}, snaps

# ============================================================
# Vẽ hình - HIỂN THỊ lên màn hình
# ============================================================
def plot_snapshots(prob, snaps, path=None):
    xs = np.linspace(prob["lo"], prob["hi"], 300)
    X, Y = np.meshgrid(xs, xs)
    Z = prob["f"](np.stack([X, Y], axis=-1))
    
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
            prev = next((col for m, col in identity.items() if m in members), color_of[i])
            new_identity[i] = prev
            ax.scatter(*pos[c].T, s=22, color=prev, edgecolors="white", linewidths=0.5)
            ax.scatter(pos[i, 0], pos[i, 1], marker="*", s=90 + 6 * len(c), color=prev,
                       edgecolors="black", linewidths=0.7, zorder=3)
        identity = new_identity
        
        ax.set(title=f"Vòng lặp {t}: còn {len(imps)} đế quốc",
               xlabel="x", ylabel="y",
               xlim=(prob["lo"], prob["hi"]), ylim=(prob["lo"], prob["hi"]))
    
    fig.suptitle("ICA trên G1 (★ đế quốc, ● thuộc địa)")
    
    if path:
        fig.savefig(path, dpi=150)
        print(f"Đã lưu hình: {path}")
    
    plt.show()  # ← HIỂN THỊ HÌNH LÊN MÀN HÌNH

# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    p1 = PROBLEMS["G1"]
    rng = np.random.default_rng(42)
    
    h_ica, snaps = ica(p1, rng, iters=15, snapshots=(0, 4, 10, 15),
                       beta=2.5, xi=0.5)
    
    print("\n=== Kết quả ICA ===")
    for t in sorted(snaps.keys()):
        pos, imps, empires = snaps[t]
        print(f"Vòng {t}: {len(imps)} đế quốc")
        for i, c in zip(imps, empires):
            print(f"  Đế quốc {i}: cost={p1['f'](pos[i]):.4f}, {len(c)} thuộc địa")
    
    plot_snapshots(p1, snaps, "ica_g1_snapshots.png")