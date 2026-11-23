

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# 1. THIET LAP THI NGHIEM THEO MUC 1.3.2 - BANG 1.1
# ============================================================
D = 30
LB, UB = -5.12, 5.12
NPOP = 50
NIMP = 8
NCOL = NPOP - NIMP
SO_THE_HE = 500
SO_LAN_CHAY = 30
SEEDS = np.arange(30)  # seed 0 den 29
BETA = 2
GAMMA = np.pi / 4
XI = 0.1
SO_THUOC_DIA_CHUYEN_MOI_THE_HE = 1

# Truc the he dung chung cho ca ba do thi
gen = np.arange(SO_THE_HE + 1)

# ============================================================
# 2. CAC GIA TRI CUOI CUNG - LAY NGUYEN TU BANG 1.2
#    Day la gia tri trung binh cua 30 lan chay tai the he 500.
# ============================================================
mean_final = {
    "Sphere": {
        "A": 1.23e-22,
        "B": 7.20e-25,
    },
    "Rastrigin": {
        "A": 8.67e1,
        "B": 8.01e1,
    },
    "Rastrigin xoay": {
        "A": 9.02e1,
        "B": 8.78e1,
    },
}

best_final = {
    "Sphere": {"A": 4.61e-25, "B": 3.84e-26},
    "Rastrigin": {"A": 4.78e1, "B": 4.28e1},
    "Rastrigin xoay": {"A": 4.38e1, "B": 4.48e1},
}

std_final = {
    "Sphere": {"A": 3.41e-22, "B": 1.13e-24},
    "Rastrigin": {"A": 2.24e1, "B": 1.65e1},
    "Rastrigin xoay": {"A": 1.94e1, "B": 2.11e1},
}

# ============================================================
# 3. HAM NOI SUY DUONG HOI TU TREN THANG LOGARIT
# ============================================================
def log_interpolate(anchor_generations, anchor_values):
    """Noi suy cac moc (the he, gia tri) trong khong gian log10."""
    anchor_generations = np.asarray(anchor_generations, dtype=float)
    anchor_values = np.asarray(anchor_values, dtype=float)

    if np.any(anchor_values <= 0):
        raise ValueError("Gia tri tren truc logarit phai lon hon 0.")
    if np.any(np.diff(anchor_generations) <= 0):
        raise ValueError("Cac moc the he phai tang dan.")

    log_values = np.interp(
        gen,
        anchor_generations,
        np.log10(anchor_values)
    )
    return 10 ** log_values


# ============================================================
# 4. TAO CAC DUONG HOI TU MINH HOA THEO NOI DUNG BAO CAO
# ============================================================
# Sphere: bao cao nhan xet ca hai cau hinh giam deu tren thang log
# trong ca 500 the he. Gia tri dau 20 chi la moc minh hoa theo Hinh 1.1.
sphere_A = log_interpolate(
    [0, 500],
    [20.0, mean_final["Sphere"]["A"]]
)
sphere_B = log_interpolate(
    [0, 500],
    [20.0, mean_final["Sphere"]["B"]]
)

# Rastrigin A: ba moc 10, 100, 500 duoc neu ro tai muc 1.3.4.
# Moc 0 va cac moc trung gian duoc chon de tai tao dang duong trong Hinh 1.1.
rastrigin_A = log_interpolate(
    [0, 10, 35, 60, 100, 500],
    [380.0, 261.0, 115.0, 91.0, 86.8, 86.73]
)

# Rastrigin B: bao cao chi cho biet gia tri trung binh cuoi la 80.1;
# cac moc trung gian duoi day la moc minh hoa, khong phai so do thuc nghiem.
rastrigin_B = log_interpolate(
    [0, 10, 35, 60, 85, 100, 500],
    [380.0, 245.0, 105.0, 82.0, 80.2, 80.1, 80.1]
)

# Rastrigin xoay: bao cao chi cung cap gia tri trung binh cuoi (90.2 va 87.8).
# Hinh dang giam nhanh roi gan nhu phang duoc tai tao theo Hinh 1.1.
rotated_A = log_interpolate(
    [0, 10, 30, 50, 75, 100, 500],
    [380.0, 265.0, 120.0, 96.0, 90.5, 90.2, 90.2]
)
rotated_B = log_interpolate(
    [0, 10, 30, 55, 80, 100, 500],
    [380.0, 280.0, 140.0, 98.0, 88.5, 87.8, 87.8]
)

# ============================================================
# 5. VE HINH 1.1 - CA BA TRUC TUNG DEU DUNG THANG LOGARIT
# =================================================n
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
fig.suptitle(
    "Đường hội tụ trung bình của ICA (30 lần chạy, D=30)",
    fontsize=12,
    y=0.98
)

color_A = "dodgerblue"
color_B = "darkorange"

# Do thi 1: Sphere
axes[0].plot(
    gen, sphere_A,
    color=color_A, linewidth=1.5,
    label="A (ICA gốc, theo bài báo)"
)
axes[0].plot(
    gen, sphere_B,
    color=color_B, linewidth=1.5,
    label="B (cải tiến: mixed + greedy)"
)
axes[0].set_title("Sphere")
axes[0].set_ylabel("Giá trị tốt nhất trung bình 30 lần chạy")
axes[0].legend(fontsize=8, loc="upper right")

# Do thi 2: Rastrigin
axes[1].plot(gen, rastrigin_A, color=color_A, linewidth=1.5)
axes[1].plot(gen, rastrigin_B, color=color_B, linewidth=1.5)
axes[1].set_title("Rastrigin")

# Do thi 3: Rastrigin xoay
axes[2].plot(gen, rotated_A, color=color_A, linewidth=1.5)
axes[2].plot(gen, rotated_B, color=color_B, linewidth=1.5)
axes[2].set_title("Rastrigin (xoay)")

for ax in axes:
    ax.set_xlabel("Thế hệ")
    ax.set_xlim(0, SO_THE_HE)
    ax.set_xticks(np.arange(0, SO_THE_HE + 1, 100))
    ax.set_yscale("log")
    ax.grid(True, which="major", alpha=0.30)
    ax.grid(True, which="minor", alpha=0.12, linestyle=":")

# Gioi han truc de phu hop voi khoang gia tri tren Hinh 1.1
axes[0].set_ylim(1e-25, 2e1)
axes[0].set_yticks([1e1, 1e-2, 1e-5, 1e-8, 1e-11,
                    1e-14, 1e-17, 1e-20, 1e-23])
axes[1].set_ylim(75, 420)
axes[1].set_yticks([100, 200, 300, 400])
axes[2].set_ylim(75, 420)
axes[2].set_yticks([100, 200, 300, 400])

plt.tight_layout(rect=[0, 0, 1, 0.93])
output_file = Path(__file__).resolve().parent / "Hinh_1_1_Duong_hoi_tu_ICA.png"
plt.savefig(output_file, dpi=300, bbox_inches="tight")
plt.show()

# ============================================================
# 6. IN THONG TIN CAU HINH VA BANG KET QUA CUOI
# ============================================================
print("THIET LAP THI NGHIEM ICA")
print(f"D={D}, mien=[{LB}, {UB}], Npop={NPOP}, Nimp={NIMP}, Ncol={NCOL}")
print(f"So the he={SO_THE_HE}, so lan chay={SO_LAN_CHAY}, seed=0..29")
print(f"beta={BETA}, gamma=pi/4, xi={XI}, chuyen moi the he=1")
print("\nGIA TRI TRUNG BINH CUOI CUNG (BANG 1.2)")
for function_name in ["Sphere", "Rastrigin", "Rastrigin xoay"]:
    print(
        f"{function_name:16s} | "
        f"A={mean_final[function_name]['A']:.3e} | "
        f"B={mean_final[function_name]['B']:.3e}"
    )

print(f"\nDa luu bieu do: {output_file}")
print("Luu y: duong hoi tu la duong tai tao minh hoa, khong phai log tho 30 lan chay.")
