#!/usr/bin/env python3
"""
Phòng thí nghiệm ICA & MBO – ứng dụng desktop, giao diện theo bản HTML.

Cần để cùng thư mục với ica_mbo.py (chứa thuật toán).
    pip install numpy matplotlib
    python ica_mbo_app.py
"""
import math
import tkinter as tk
from tkinter import ttk
from types import SimpleNamespace

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path
from matplotlib.ticker import FormatStrFormatter

from ica_mbo import FUNCS, build, landscape

# ----------------------------------------------------------------- màu (như CSS)
BG, CARD, TX, MUT, BD, AC = "#f5f8fd", "#ffffff", "#0a0a0a", "#525b6b", "#d6deea", "#0b5fff"
BEST = "#2f8bff"
PAL2 = ["#e6194b", "#f58231", "#2e9e44", "#911eb4", "#f032e6", "#12a4a4",
        "#d4a800", "#9a6324", "#ff6b9d", "#1d3fa8", "#7cb305", "#a4161a"]
MBO_COL = ["#0a0a0a", "#e6194b"]
# nền bản đồ: trắng -> xanh nhạt (R 255→105, G 255→155, B 255), như buildBg()
CMAP = LinearSegmentedColormap.from_list("bg", [(1, 1, 1), (105 / 255, 155 / 255, 1)])

FONT = "Segoe UI"
ALGS = {"ICA – Cạnh tranh đế quốc": "ica", "MBO – Bướm vua": "mbo"}
DELAYS = [800, 400, 200, 120, 70, 40, 20, 0]


# ------------------------------------------------------------ vẽ bản đồ / đồ thị
def _butterfly_marker():
    """Hình bướm (2 cánh trên, 2 cánh dưới, thân) như hàm bfly() trong bản JS."""
    t = np.linspace(0, 2 * math.pi, 28, endpoint=False)

    def ell(cx, cy, rx, ry, rot):
        c, s = math.cos(rot), math.sin(rot)
        x, y = rx * np.cos(t), ry * np.sin(t)
        return np.c_[cx + x * c - y * s, cy + x * s + y * c]

    polys = []
    for s in (-1, 1):
        polys.append(ell(s * .55, .45, .55, .8, -s * .5))   # cánh trên
        polys.append(ell(s * .40, -.55, .38, .55, s * .4))  # cánh dưới
    polys.append(np.array([[-.08, -.8], [.08, -.8], [.08, .8], [-.08, .8]]))  # thân
    verts, codes = [], []
    for p in polys:
        verts += list(p) + [p[0]]
        codes += [Path.MOVETO] + [Path.LINETO] * (len(p) - 1) + [Path.CLOSEPOLY]
    return MarkerStyle(Path(verts, codes))


BFLY = _butterfly_marker()


def draw_map(ax, prob, algo, bg, alg):
    f = prob.func
    ax.clear()
    ax.imshow(bg, extent=[f.lo, f.hi, f.lo, f.hi], origin="upper", cmap=CMAP,
              interpolation="bilinear", aspect="auto")
    ax.set_xlim(f.lo, f.hi)
    ax.set_ylim(f.lo, f.hi)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    mbo = alg == "mbo"
    for k, imp, cols in algo.groups():
        if not cols and imp is None:
            continue
        xs = [c.x[0] for c in cols]
        ys = [c.x[1] for c in cols]
        if mbo:
            ax.scatter(xs, ys, s=95, marker=BFLY, c=MBO_COL[k], edgecolors="#111",
                       linewidths=.5, zorder=3)
        else:
            col = PAL2[k % len(PAL2)]
            ax.scatter(xs, ys, s=16, c=col, zorder=3)
            ax.scatter([imp.x[0]], [imp.x[1]], s=170, marker="*", c=col,
                       edgecolors="#111", linewidths=1.2, zorder=4)
    b = algo.best()
    if mbo:
        ax.scatter([b.x[0]], [b.x[1]], s=560, marker=BFLY, c=BEST, edgecolors="#111",
                   linewidths=.8, zorder=6)
    else:
        ax.scatter([b.x[0]], [b.x[1]], s=210, marker="*", c=BEST, edgecolors="#111",
                   linewidths=1.2, zorder=6)


def draw_chart(ax, hist, iters):
    ax.clear()
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_facecolor(CARD)
    ax.tick_params(colors=MUT, labelsize=8, length=0)
    if len(hist) < 2:
        ax.set_xticks([])
        ax.set_yticks([])
        return
    h = np.array(hist)
    lg = h.min() > 0 and h.max() / h.min() > 100
    ax.grid(axis="y", color=BD, linewidth=1)
    ax.set_axisbelow(True)
    ax.plot(h[:, 0], color=AC, lw=2)
    ax.plot(h[:, 1], color=TX, lw=2)
    if lg:
        ax.set_yscale("log")
    ax.set_xlim(0, max(1, iters - 1))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3g"))
    ax.set_xlabel("vòng lặp" + (" (trục y: log)" if lg else ""), color=MUT, fontsize=8, loc="left")
    ax.set_xticks([])


# ------------------------------------------------------------------------- ứng dụng
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ICA & MBO – Phòng thí nghiệm tối ưu hóa")
        self.geometry("1280x880")
        self.minsize(1050, 760)
        self.configure(bg=BG)

        self.prob = self.algo = self.a = None
        self.hist, self.t, self.timer, self.bg = [], 0, None, None
        self.fn_keys = list(FUNCS)
        self.tile_vis = None

        self._style()
        self._header()
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=20, pady=(8, 16))
        self._panel(body)
        self._view(body)
        self.init()

    # ------------------------------------------------------------- kiểu dáng
    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        common = dict(fieldbackground=BG, background=BG, foreground=TX, bordercolor=BD,
                      lightcolor=BD, darkcolor=BD, arrowcolor=TX, padding=4)
        s.configure("TCombobox", **common)
        s.configure("TSpinbox", arrowsize=11, **common)
        s.map("TCombobox", fieldbackground=[("readonly", BG)], bordercolor=[("focus", AC)])
        s.map("TSpinbox", bordercolor=[("focus", AC)])
        self.option_add("*TCombobox*Listbox.background", CARD)
        self.option_add("*TCombobox*Listbox.foreground", TX)
        self.option_add("*TCombobox*Listbox.selectBackground", AC)

    def _header(self):
        h = tk.Frame(self, bg=BG)
        h.pack(fill="x", padx=20, pady=(18, 0))
        t = tk.Frame(h, bg=BG)
        t.pack(anchor="w")
        tk.Frame(t, bg=AC, width=5).pack(side="left", fill="y")
        tk.Label(t, text="Phòng thí nghiệm ICA & MBO", bg=BG, fg=TX,
                 font=(FONT, 19, "bold")).pack(side="left", padx=(10, 0))
        tk.Label(h, bg=BG, fg=MUT, font=(FONT, 10), justify="left", anchor="w", wraplength=760,
                 text="Chạy thuật toán cạnh tranh đế quốc (ICA, Atashpaz-Gargari & Lucas, 2007) và tối ưu hóa "
                      "bướm vua (MBO, Wang, Deb & Cui, 2015) trên các hàm chuẩn. Chọn tham số rồi bấm Chạy."
                 ).pack(anchor="w", pady=(6, 0))

    @staticmethod
    def _card(parent, **kw):
        return tk.Frame(parent, bg=CARD, highlightbackground=BD, highlightthickness=1, **kw)

    # ------------------------------------------------------------ bảng tham số
    def _panel(self, parent):
        panel = self._card(parent, padx=14, pady=12)
        panel.pack(side="left", fill="y", anchor="n", padx=(0, 16))
        v = self.v = {}

        def lab(p, text):
            return tk.Label(p, text=text, bg=CARD, fg=MUT, font=(FONT, 9), anchor="w")

        def field(p, text, name, kind, val, **kw):
            f = tk.Frame(p, bg=CARD)
            lab(f, text).pack(fill="x", pady=(8, 2))
            v[name] = kind(value=val)
            e = ttk.Spinbox(f, textvariable=v[name], width=9, **kw)
            e.pack(fill="x")
            e.bind("<Return>", lambda _: self.init())
            return f, e

        def check(p, text, name, val):
            v[name] = tk.BooleanVar(value=val)
            return tk.Checkbutton(p, text=text, variable=v[name], bg=CARD, fg=TX, activebackground=CARD,
                                  selectcolor=CARD, font=(FONT, 9), anchor="w")

        def section(p, text):
            tk.Frame(p, bg=BD, height=1).pack(fill="x", pady=(14, 0))
            tk.Label(p, text=text, bg=CARD, fg=TX, font=(FONT, 11, "bold"), anchor="w").pack(fill="x", pady=(8, 0))

        lab(panel, "Thuật toán").pack(fill="x")
        v["alg"] = tk.StringVar(value=list(ALGS)[0])
        c = ttk.Combobox(panel, textvariable=v["alg"], values=list(ALGS), state="readonly", width=30)
        c.pack(fill="x")
        c.bind("<<ComboboxSelected>>", lambda _: self.init())

        lab(panel, "Hàm mục tiêu (cực tiểu hóa)").pack(fill="x", pady=(10, 0))
        v["fn"] = tk.StringVar(value=FUNCS[self.fn_keys[0]].name)
        c2 = ttk.Combobox(panel, textvariable=v["fn"], values=[FUNCS[k].name for k in self.fn_keys],
                          state="readonly", width=30)
        c2.pack(fill="x")
        c2.bind("<<ComboboxSelected>>", lambda _: self.init())

        g = tk.Frame(panel, bg=CARD)
        g.pack(fill="x")
        f1, self.e_dim = field(g, "Số chiều", "dim", tk.IntVar, 2, from_=2, to=100)
        f2, self.e_np = field(g, "Quần thể", "np", tk.IntVar, 100, from_=10, to=500)
        f3, _ = field(g, "Số vòng lặp", "iters", tk.IntVar, 150, from_=1, to=2000)
        f1.grid(row=0, column=0, sticky="we", padx=(0, 4))
        f2.grid(row=0, column=1, sticky="we", padx=(4, 0))
        f3.grid(row=1, column=0, sticky="we", padx=(0, 4))
        sp = tk.Frame(g, bg=CARD)
        lab(sp, "Tốc độ (chậm ↔ nhanh)").pack(fill="x", pady=(8, 0))
        v["speed"] = tk.IntVar(value=4)
        tk.Scale(sp, from_=1, to=10, orient="horizontal", variable=v["speed"], showvalue=False,
                 bg=CARD, troughcolor=BD, highlightthickness=0, bd=0, sliderrelief="flat",
                 activebackground=AC, fg=TX).pack(fill="x")
        sp.grid(row=1, column=1, sticky="we", padx=(4, 0))
        g.columnconfigure((0, 1), weight=1, uniform="a")

        # ---- ICA
        self.pica = tk.Frame(panel, bg=CARD)
        section(self.pica, "Tham số ICA")
        gi = tk.Frame(self.pica, bg=CARD)
        gi.pack(fill="x")
        items = [("Số đế quốc", "nimp", tk.IntVar, 8), ("Số thuộc địa", "ncol", tk.IntVar, 92),
                 ("Thuộc địa bị chiếm/vòng", "nt", tk.IntVar, 6), ("ξ (ảnh hưởng thuộc địa)", "xi", tk.DoubleVar, 0.1),
                 ("β", "beta", tk.DoubleVar, 2.0), ("γ (độ)", "gam", tk.DoubleVar, 45.0)]
        for i, (t, n, k, d) in enumerate(items):
            f, _ = field(gi, t, n, k, d, from_=0, to=1000, increment=0.1 if k is tk.DoubleVar else 1)
            f.grid(row=i // 2, column=i % 2, sticky="we", padx=(0, 4) if i % 2 == 0 else (4, 0))
        gi.columnconfigure((0, 1), weight=1, uniform="b")
        check(self.pica, "Dừng khi chỉ còn 1 đế chế (đúng bài)", "stop", True).pack(fill="x", pady=(8, 0))

        # ---- MBO
        self.pmbo = tk.Frame(panel, bg=CARD)
        section(self.pmbo, "Tham số MBO")
        gm = tk.Frame(self.pmbo, bg=CARD)
        gm.pack(fill="x")
        for i, (t, n, d) in enumerate([("p (tỉ lệ Land 1)", "p", 0.4167), ("BAR", "bar", 0.4167),
                                       ("peri", "peri", 1.2), ("Smax", "smax", 1.0)]):
            f, _ = field(gm, t, n, tk.DoubleVar, d, from_=0, to=100, increment=0.01)
            f.grid(row=i // 2, column=i % 2, sticky="we", padx=(0, 4) if i % 2 == 0 else (4, 0))
        gm.columnconfigure((0, 1), weight=1, uniform="c")
        check(self.pmbo, "Con thay cha nếu tốt hơn (quy tắc 3)", "greedy", True).pack(fill="x", pady=(8, 0))
        tk.Label(self.pmbo, bg=CARD, fg=MUT, font=(FONT, 8), justify="left", anchor="w", wraplength=290,
                 text="α = Smax/t²; bước Lévy dạng Mantegna (β=1,5). Bỏ tích: thay cả quần thể, "
                      "giữ tinh hoa (quy tắc 4).").pack(fill="x", pady=(4, 0))

        # ---- nút
        btns = tk.Frame(panel, bg=CARD)
        btns.pack(fill="x", side="bottom", pady=(16, 0))
        self.btn_run = tk.Button(btns, text="Chạy", command=self.toggle_run, bg=AC, fg="white",
                                 activebackground=AC, activeforeground="white", relief="flat",
                                 font=(FONT, 11, "bold"), pady=8, cursor="hand2", bd=0)
        self.btn_run.pack(fill="x")
        row2 = tk.Frame(btns, bg=CARD)
        row2.pack(fill="x", pady=(8, 0))
        for txt, cmd in (("1 bước", self.one_step), ("Đặt lại", self.init)):
            tk.Button(row2, text=txt, command=cmd, bg=CARD, fg=TX, activebackground=BG, relief="flat",
                      highlightbackground=TX, highlightthickness=1, font=(FONT, 10, "bold"), pady=5,
                      cursor="hand2", bd=0).pack(side="left", expand=True, fill="x",
                                                 padx=(0, 4) if txt == "1 bước" else (4, 0))

    # ------------------------------------------------------------- vùng hiển thị
    def _view(self, parent):
        view = tk.Frame(parent, bg=BG)
        view.pack(side="left", fill="both", expand=True)

        # thẻ bản đồ
        cm = self._card(view, padx=10, pady=8)
        cm.pack(fill="both", expand=True, pady=(0, 12))
        self.lg_map = tk.Frame(cm, bg=CARD)
        self.lg_map.pack(fill="x")
        self.fig_map = Figure(figsize=(6.4, 5.0), dpi=100, facecolor=CARD)
        self.ax_map = self.fig_map.add_axes([0.005, 0.005, 0.99, 0.99])
        self.cv_map = FigureCanvasTkAgg(self.fig_map, master=cm)
        self.cv_map.get_tk_widget().pack(fill="both", expand=True, pady=(6, 0))

        # thẻ đồ thị
        cc = self._card(view, padx=10, pady=8)
        cc.pack(fill="x", pady=(0, 12))
        self.fig_ch = Figure(figsize=(6.4, 2.2), dpi=100, facecolor=CARD)
        self.ax_ch = self.fig_ch.add_axes([0.085, 0.16, 0.9, 0.8])
        self.cv_ch = FigureCanvasTkAgg(self.fig_ch, master=cc)
        w = self.cv_ch.get_tk_widget()
        w.configure(height=210)
        w.pack(fill="x")
        lg = tk.Frame(cc, bg=CARD)
        lg.pack(fill="x")
        for txt, col in (("━ Tốt nhất", AC), ("━ Trung bình", TX)):
            tk.Label(lg, text=txt, bg=CARD, fg=col, font=(FONT, 9)).pack(side="left", padx=(0, 12))

        # thẻ thống kê
        self.cs = self._card(view, padx=10, pady=10)
        self.cs.pack(fill="x")
        self.tiles = {}
        for key in ("it", "best", "mean", "opt", "fe", "info", "pos"):
            tile = tk.Frame(self.cs, bg=CARD, highlightbackground=BD, highlightthickness=1)
            tk.Frame(tile, bg=AC, width=4).pack(side="left", fill="y")
            inner = tk.Frame(tile, bg=CARD)
            inner.pack(side="left", fill="both", expand=True, padx=8, pady=5)
            l1 = tk.Label(inner, bg=CARD, fg=MUT, font=(FONT, 8), anchor="w", justify="left")
            l2 = tk.Label(inner, bg=CARD, fg=TX, font=(FONT, 11, "bold"), anchor="w", justify="left",
                          wraplength=240)
            l1.pack(fill="x")
            l2.pack(fill="x")
            self.tiles[key] = (tile, l1, l2)

    def _legend(self, alg):
        for w in self.lg_map.winfo_children():
            w.destroy()
        if alg == "ica":
            parts = [("★ đế quốc (màu theo đế chế)", MUT), ("● thuộc địa", MUT), ("★ xanh sáng: lời giải tốt nhất", MUT)]
        else:
            parts = [("◆ Land 1 (Subpopulation 1)", MBO_COL[0]), ("◆ Land 2 (Subpopulation 2)", MBO_COL[1]),
                     ("◆ xanh sáng: tốt nhất", MUT)]
        for txt, col in parts:
            tk.Label(self.lg_map, text=txt, bg=CARD, fg=col, font=(FONT, 9)).pack(side="left", padx=(0, 12))

    # --------------------------------------------------------------- logic
    def _fn_key(self):
        name = self.v["fn"].get()
        return next(k for k in self.fn_keys if FUNCS[k].name == name)

    def _g(self, name, default):
        try:
            return self.v[name].get()
        except tk.TclError:
            return default

    def _args(self):
        return SimpleNamespace(
            alg=ALGS[self.v["alg"].get()], fn=self._fn_key(), dim=self._g("dim", 2), np=self._g("np", 100),
            seed=None, nimp=self._g("nimp", 8), ncol=self._g("ncol", 92), nt=self._g("nt", 6),
            xi=self._g("xi", 0.1), beta=self._g("beta", 2.0), gamma=self._g("gam", 45.0),
            no_stop=not self._g("stop", True), p=self._g("p", 0.4167), bar=self._g("bar", 0.4167),
            peri=self._g("peri", 1.2), smax=self._g("smax", 1.0), no_greedy=not self._g("greedy", True))

    def fin(self):
        return self.t >= self._g("iters", 150) or (self.algo is not None and self.algo.done())

    def init(self):
        self.stop()
        a = self._args()
        ica = a.alg == "ica"
        if ica:
            self.pmbo.pack_forget()
            self.pica.pack(fill="x")
        else:
            self.pica.pack_forget()
            self.pmbo.pack(fill="x")
        f = FUNCS[a.fn]
        self.e_dim.config(state="disabled" if f.fixed_dim else "normal")
        if f.fixed_dim:
            self.v["dim"].set(f.fixed_dim)
        self.e_np.config(state="disabled" if ica else "normal")
        if ica:
            self.v["np"].set(max(2, a.nimp) + max(1, a.ncol))

        self.prob, self.algo = build(a)
        self.a = a
        self.t = 0
        self.bg = landscape(self.prob)
        self.hist = [(self.algo.best().c, self.algo.mean())]
        self._legend(a.alg)
        self.redraw()

    def one(self):
        self.t += 1
        self.algo.step(self.t)
        self.hist.append((self.algo.best().c, self.algo.mean()))

    def one_step(self):
        self.stop()
        if self.fin():
            self.init()
        self.one()
        self.redraw()

    def toggle_run(self):
        if self.timer:
            self.stop()
            return
        if self.fin():
            self.init()
        self.btn_run.config(text="Tạm dừng")
        self.timer = self.after(0, self.loop)

    def stop(self):
        if self.timer:
            self.after_cancel(self.timer)
        self.timer = None
        self.btn_run.config(text="Chạy")

    def loop(self):
        s = int(round(self._g("speed", 4)))
        n = 1 if s < 8 else [2, 4, 8][min(s, 10) - 8]
        for _ in range(n):
            if self.fin():
                break
            self.one()
        self.redraw()
        if not self.fin():
            self.timer = self.after(DELAYS[min(s, 8) - 1], self.loop)
        else:
            self.stop()

    def redraw(self):
        draw_map(self.ax_map, self.prob, self.algo, self.bg, self.a.alg)
        draw_chart(self.ax_ch, self.hist, self._g("iters", 150))
        self.cv_map.draw_idle()
        self.cv_ch.draw_idle()
        self._stats()

    def _stats(self):
        b, f = self.algo.best(), self.prob.func
        info = self.algo.info()
        data = {
            "it": ("Vòng lặp:", f"{self.t}/{self._g('iters', 150)}"),
            "best": ("Tốt nhất:", f"{b.c:.7g}"),
            "mean": ("Trung bình:", f"{self.algo.mean():.5g}"),
            "opt": ("Tối ưu lý thuyết:", f"{f.opt}"),
            "fe": ("Số lần tính hàm:", f"{self.prob.fe}"),
            "info": ("Trạng thái:", info),
            "pos": ("Vị trí tốt nhất (2 chiều đầu):", f"({b.x[0]:.4f}, {b.x[1]:.4f})"),
        }
        vis = [k for k in data if k != "opt" or f.opt is not None]
        for k in vis:
            _, l1, l2 = self.tiles[k]
            l1.config(text=data[k][0])
            l2.config(text=data[k][1])
        if vis != self.tile_vis:
            for k in self.tiles:
                self.tiles[k][0].grid_forget()
            for i, k in enumerate(vis):
                self.tiles[k][0].grid(row=i // 4, column=i % 4, sticky="nsew", padx=5, pady=5)
            for c in range(4):
                self.cs.columnconfigure(c, weight=1, uniform="s")
            self.tile_vis = vis


if __name__ == "__main__":
    App().mainloop()
