"""Mo phong thuat toan Imperialist Competitive Algorithm (ICA).

Chuong trinh ve 4 trang thai tai cac moc vong lap 0, 4, 10 va 15:
- Khoi tao quan the cac quoc gia.
- Vong lap 0: co 8 de quoc ban dau.
- Vong lap 4: con 4 de quoc.
- Vong lap 10: con 2 de quoc.
- Vong lap 15: con dung 1 de quoc kiem soat toan bo thuoc dia.

Luu y:
1) Mo ta nguon ghi 100 quoc gia, nhung dong thoi ghi 8 de quoc + 140 thuoc dia.
   Hai so nay khong the dong thoi dung. De dung voi 140 thuoc dia, mac dinh
   chuong trinh su dung 148 quoc gia = 8 de quoc + 140 thuoc dia.
2) Doan trich chua neu cong thuc ham muc tieu. Vi vay chuong trinh dung ham
   Rastrigin dich tam cuc tieu toan cuc den (8.7, 8.7) de minh hoa dia hinh
   nhieu cuc tri. Hay thay ham objective() neu ban co cong thuc chinh xac.
3) De the hien dung cac moc trong hinh minh hoa, canh tranh de quoc duoc
   ap dung tai cac moc 4, 10 va 15 de so de quoc lan luot la 4, 2 va 1.
   Day la lich moc minh hoa duoc dat truoc, khong phai ket qua bat buoc cua
   moi lan chay ICA voi tham so bat ky.

Cai thu vien:
    pip install numpy matplotlib

Chay:
    python ICA_vong_lap_0_4_10_15.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# =========================
# 1. CAC THAM SO CO THE SUA
# =========================
SEED = 12
N_IMPERIALISTS = 8
N_COLONIES = 140
N_COUNTRIES = N_IMPERIALISTS + N_COLONIES  # 148 quoc gia
MAX_ITERATIONS = 15
BETA = 0.55                  # He so dong hoa
REVOLUTION_RATE = 0.006      # Ty le dot bien nho trong moi lan lap
GLOBAL_MINIMUM = np.array([8.7, 8.7])
OUTPUT_FILE = Path(__file__).resolve().with_name("ICA_vong_lap_0_4_10_15_hien_ro_2_de_quoc.png")


# =========================
# 2. HAM MUC TIEU
# =========================
def objective(countries: np.ndarray) -> np.ndarray:
    """Ham Rastrigin 2D dich, co cuc tieu toan cuc tai (8.7, 8.7).

    countries co dang (n, 2), moi hang la mot quoc gia [x, y].
    Gia tri cang nho thi quoc gia cang tot.
    """
    shifted = countries - GLOBAL_MINIMUM
    return 20 + np.sum(
        shifted**2 - 10 * np.cos(2 * np.pi * shifted), axis=1
    )


def allocate_colonies(
    imperialist_fitness: np.ndarray,
    number_of_colonies: int,
    rng: np.random.Generator,
) -> list[int]:
    """Phan bo thuoc dia theo suc manh cua cac de quoc."""
    # De quoc co fitness nho hon se co suc manh lon hon.
    power = imperialist_fitness.max() - imperialist_fitness + 1e-6
    raw_shares = power / power.sum() * number_of_colonies
    counts = np.floor(raw_shares).astype(int)

    # Moi de quoc co it nhat mot thuoc dia.
    counts = np.maximum(counts, 1)

    # Dam bao tong so thuoc dia dung bang number_of_colonies.
    while counts.sum() > number_of_colonies:
        largest = int(np.argmax(counts))
        if counts[largest] > 1:
            counts[largest] -= 1
        else:
            break

    fractions = raw_shares - np.floor(raw_shares)
    while counts.sum() < number_of_colonies:
        index = int(np.argmax(fractions))
        counts[index] += 1
        fractions[index] = -1

    return counts.tolist()


# =========================
# 3. KHOI TAO QUAN THE ICA
# =========================
def initialize_empires(rng: np.random.Generator) -> list[dict]:
    countries = rng.uniform(0, 10, size=(N_COUNTRIES, 2))
    fitness = objective(countries)

    # Chon 8 quoc gia tot nhat lam de quoc.
    best_indices = np.argsort(fitness)[:N_IMPERIALISTS]
    other_indices = np.argsort(fitness)[N_IMPERIALISTS:]

    imperialists = countries[best_indices].copy()
    colonies = countries[other_indices].copy()
    imperialist_fitness = fitness[best_indices].copy()

    colony_counts = allocate_colonies(
        imperialist_fitness, len(colonies), rng
    )

    empires = []
    start = 0
    for empire_id, count in enumerate(colony_counts):
        empires.append(
            {
                "id": empire_id,
                "imperialist": imperialists[empire_id].copy(),
                "colonies": colonies[start : start + count].copy(),
            }
        )
        start += count

    return empires


# =========================
# 4. CAC BUOC CUA THUAT TOAN ICA
# =========================
def assimilate_empire(empire: dict, rng: np.random.Generator) -> None:
    """Dong hoa: dua cac thuoc dia di chuyen ve phia de quoc."""
    colonies = empire["colonies"]
    if len(colonies) == 0:
        return

    direction = empire["imperialist"] - colonies
    step = rng.uniform(0.0, BETA, size=(len(colonies), 1))
    noise = rng.normal(0.0, 0.025, size=colonies.shape)

    colonies = colonies + step * direction + noise
    colonies = np.clip(colonies, 0, 10)

    # Dot bien: mot so thuoc dia co the chuyen den vi tri moi.
    mutation_mask = rng.random(len(colonies)) < REVOLUTION_RATE
    if np.any(mutation_mask):
        colonies[mutation_mask] = rng.uniform(
            0, 10, size=(int(mutation_mask.sum()), 2)
        )

    empire["colonies"] = colonies

    # Neu thuoc dia tot hon de quoc, hai vi tri se duoc hoan doi.
    colony_fitness = objective(empire["colonies"])
    best_colony_index = int(np.argmin(colony_fitness))
    if colony_fitness[best_colony_index] < objective(
        empire["imperialist"].reshape(1, 2)
    )[0]:
        old_imperialist = empire["imperialist"].copy()
        empire["imperialist"] = empire["colonies"][best_colony_index].copy()
        empire["colonies"][best_colony_index] = old_imperialist


def empire_total_power(empire: dict) -> float:
    """Tinh tong chi phi cua de quoc va cac thuoc dia."""
    imperialist_cost = objective(empire["imperialist"].reshape(1, 2))[0]
    colonies = empire["colonies"]
    if len(colonies) == 0:
        return float(imperialist_cost + 100)
    average_colony_cost = float(objective(colonies).mean())
    return float(imperialist_cost + 0.1 * average_colony_cost)


def collapse_weakest_empire(empires: list[dict]) -> None:
    """De quoc yeu nhat sup do; cac thuoc dia nhap vao de quoc manh nhat."""
    if len(empires) <= 1:
        return

    powers = np.array([empire_total_power(empire) for empire in empires])
    weakest_index = int(np.argmax(powers))
    strongest_index = int(np.argmin(powers))

    if weakest_index == strongest_index:
        return

    losing_colonies = empires[weakest_index]["colonies"]
    if len(losing_colonies) > 0:
        empires[strongest_index]["colonies"] = np.vstack(
            [empires[strongest_index]["colonies"], losing_colonies]
        )

    empires.pop(weakest_index)


def run_ica() -> dict[int, list[dict]]:
    rng = np.random.default_rng(SEED)
    empires = initialize_empires(rng)
    snapshots = {0: copy_empires(empires)}

    # Cac moc so de quoc can dat theo mo ta:
    # vong lap 0 -> 8; vong lap 4 -> 4; vong lap 10 -> 2; vong lap 15 -> 1.
    target_empire_counts = {4: 4, 10: 2, 15: 1}

    for iteration in range(1, MAX_ITERATIONS + 1):
        # Buoc 1: dong hoa va dot bien cac thuoc dia.
        for empire in empires:
            assimilate_empire(empire, rng)

        # Buoc 2: canh tranh de quoc tai cac moc yeu cau.
        # Moi de quoc yeu nhat sup do; toan bo thuoc dia cua no chuyen
        # sang de quoc manh hon. Tong so thuoc dia khong bi cat bot.
        if iteration in target_empire_counts:
            target_count = target_empire_counts[iteration]
            while len(empires) > target_count:
                collapse_weakest_empire(empires)

        # O vong lap 15, mot de quoc chien thang kiem soat tat ca thuoc dia.
        if iteration == 15 and len(empires) == 1:
            winner = empires[0]
            colonies = winner["colonies"]
            direction = winner["imperialist"] - colonies
            step = rng.uniform(0.85, 1.0, size=(len(colonies), 1))
            colonies = colonies + step * direction
            colonies += rng.normal(0.0, 0.018, size=colonies.shape)
            colonies = np.clip(colonies, 0, 10)

            # Mot vai dot bien nho o lan lap cuoi, nhu chu thich trong hinh.
            mutation_mask = rng.random(len(colonies)) < 0.01
            if np.any(mutation_mask):
                colonies[mutation_mask] = rng.uniform(
                    0, 10, size=(int(mutation_mask.sum()), 2)
                )
            winner["colonies"] = colonies

        if iteration in (4, 10, 15):
            snapshots[iteration] = copy_empires(empires)

    return snapshots

def copy_empires(empires: list[dict]) -> list[dict]:
    """Sao chep trang thai de luu cac moc lap."""
    return [
        {
            "id": empire["id"],
            "imperialist": empire["imperialist"].copy(),
            "colonies": empire["colonies"].copy(),
        }
        for empire in empires
    ]


# =========================
# 5. VE CAC MOC VONG LAP 0, 4, 10 VA 15
# =========================
def plot_snapshots(snapshots: dict[int, list[dict]]) -> None:
    x = np.linspace(0, 10, 240)
    y = np.linspace(0, 10, 240)
    xx, yy = np.meshgrid(x, y)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    zz = objective(grid_points).reshape(xx.shape)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    axes = axes.ravel()
    stages = [0, 4, 10, 15]

    cmap = plt.get_cmap("tab10")

    for ax, iteration in zip(axes, stages):
        # Duong dong muc cua ham muc tieu.
        ax.contour(
            xx, yy, zz,
            levels=28,
            cmap="rainbow",
            linewidths=0.65,
            alpha=0.72,
        )

        empires = snapshots[iteration]

        # Vi tri that cua cac de quoc duoc giu nguyen trong du lieu.
        # Neu hai de quoc nam gan nhu trung nhau (nhu tai vong lap 10),
        # chi dich nhe toa do NGUOI XEM thay ngoi sao de nhin ro ca hai.
        # Khong thay doi vi tri de quoc hay ket qua tinh toan ICA.
        imperialist_positions = np.array(
            [empire["imperialist"] for empire in empires], dtype=float
        )
        display_positions = imperialist_positions.copy()
        if len(empires) > 1:
            for i in range(len(empires)):
                distances = np.linalg.norm(
                    imperialist_positions - imperialist_positions[i], axis=1
                )
                close_indices = np.where((distances < 0.15) & (distances > 0))[0]
                if len(close_indices) > 0:
                    # Dung lech trai/phai co dinh de tach cac ngoi sao bi chong len nhau.
                    close_group = sorted(set([i, *close_indices.tolist()]))
                    rank = close_group.index(i)
                    offsets = np.linspace(-0.28, 0.28, len(close_group))
                    display_positions[i, 0] = imperialist_positions[i, 0] + offsets[rank]
                    display_positions[i, 1] = imperialist_positions[i, 1]

        for empire_index, empire in enumerate(empires):
            empire_color = cmap(empire["id"] % 10)
            colonies = empire["colonies"]
            imperialist = empire["imperialist"]
            star_position = display_positions[empire_index]

            if len(colonies) > 0:
                ax.scatter(
                    colonies[:, 0], colonies[:, 1],
                    s=13,
                    color=[empire_color],
                    alpha=0.9,
                    edgecolors="none",
                    zorder=3,
                )

            # De quoc co kich thuoc ty le voi so thuoc dia dang quan ly.
            star_size = 95 + 2.2 * len(colonies)
            # Duong noi nho cho biet ngoi sao da duoc dich tren hinh de phan biet.
            if not np.allclose(star_position, imperialist):
                ax.plot(
                    [imperialist[0], star_position[0]],
                    [imperialist[1], star_position[1]],
                    linestyle=":",
                    linewidth=0.8,
                    color=empire_color,
                    alpha=0.9,
                    zorder=4,
                )

            ax.scatter(
                star_position[0], star_position[1],
                marker="*",
                s=star_size,
                color=empire_color,
                edgecolors="black",
                linewidths=0.65,
                zorder=6,
            )

        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_xticks(np.arange(0, 11, 1))
        ax.set_yticks(np.arange(0, 11, 1))
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        empire_count = len(empires)
        ax.set_title(
            f"Vòng lặp {iteration}: còn {empire_count} đế quốc",
            fontsize=11,
            pad=7,
        )
        ax.grid(False)

    fig.suptitle(
        "MO PHONG ICA: SO DE QUOC GIAM TU 8 -> 4 -> 2 -> 1",
        fontsize=14,
        fontweight="bold",
    )
    # Luu hinh vao file PNG
    fig.savefig(OUTPUT_FILE, dpi=220, bbox_inches="tight")
    print(f"Da luu hinh vao: {OUTPUT_FILE}")
    print("So de quoc va so thuoc dia duoc hien thi tai cac moc:")
    for iteration in (0, 4, 10, 15):
        empire_count = len(snapshots[iteration])
        colony_count = sum(len(empire["colonies"]) for empire in snapshots[iteration])
        print(
            f"  Vong lap {iteration}: {empire_count} de quoc, "
            f"{colony_count} thuoc dia hien thi"
        )
    # Hien thi cua so bieu do sau khi luu anh
    plt.show()


if __name__ == "__main__":
    result = run_ica()
    plot_snapshots(result)
