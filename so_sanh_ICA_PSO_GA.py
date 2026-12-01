"""So sanh ICA, GA lien tuc va PSO tren cung mot bai toan toi uu.

Cai dat:
    pip install numpy matplotlib

Chay:
    python so_sanh_ICA_PSO_GA.py

Mo ta:
- Ca ba thuat toan dung cung kich thuoc quan the 100 ca the.
- Ca ba cung bat dau tu mot quan the ban dau duoc tao bang cung seed.
- GA: mutation_rate=0.3, selection_rate=0.5.
- PSO: cognitive=1, social=3; inertia giam tu 0.9 xuong 0.4
  (gia tri inertia khong duoc neu trong doan mo ta nen duoc chon lam gia dinh).
- ICA: 8 de quoc; beta va revolution_rate la tham so bo sung de mo ta.
- Ham muc tieu la Rastrigin 2D dich tam toi uu den (8.7, 8.7), ke thua
  mo hinh minh hoa ICA da su dung o chuong trinh truoc. Neu bai bao goc
  dung ham benchmark khac, hay thay ham objective() cho dung cong thuc.

Chuong trinh ve chi phi trung binh va chi phi tot nhat theo vong lap,
luu anh PNG, in bang ket qua va goi plt.show().
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. THAM SO CHUNG
# ============================================================
SEED = 42
POPULATION_SIZE = 100
DIMENSION = 2
LOWER_BOUND = 0.0
UPPER_BOUND = 10.0
MAX_ITERATIONS = 200
GLOBAL_MINIMUM = np.array([8.7, 8.7], dtype=float)
TOLERANCE = 1e-3
OUTPUT_FILE = Path(__file__).resolve().with_name("so_sanh_ICA_PSO_GA.png")


# ============================================================
# 2. THAM SO RIENG CUA TUNG THUAT TOAN
# ============================================================
# ICA
ICA_NUMBER_OF_EMPIRES = 8
ICA_ASSIMILATION_BETA = 1.8
ICA_REVOLUTION_RATE = 0.01
ICA_EXPLORATION_ITERATIONS = 7
ICA_NOISE_STD = 0.001
ICA_COLONY_WEIGHT = 0.10

# GA lien tuc
GA_MUTATION_RATE = 0.30
GA_SELECTION_RATE = 0.50
GA_ELITE_COUNT = 2
GA_BLX_ALPHA = 0.50
GA_MUTATION_STD_START = 0.003 * (UPPER_BOUND - LOWER_BOUND)
GA_MUTATION_STD_END = 0.001 * (UPPER_BOUND - LOWER_BOUND)

# PSO
PSO_COGNITIVE = 1.0
PSO_SOCIAL = 3.0
PSO_INERTIA_START = 0.90
PSO_INERTIA_END = 0.40
PSO_MAX_VELOCITY = 0.20 * (UPPER_BOUND - LOWER_BOUND)


# ============================================================
# 3. HAM MUC TIEU
# ============================================================
def objective(population: np.ndarray) -> np.ndarray:
    """Ham Rastrigin 2D dich, co gia tri toi uu 0 tai (8.7, 8.7).

    population co dang (so_ca_the, 2). Gia tri cang nho cang tot.
    """
    shifted = population - GLOBAL_MINIMUM
    return 20.0 + np.sum(
        shifted**2 - 10.0 * np.cos(2.0 * np.pi * shifted), axis=1
    )


def create_initial_population(seed: int = SEED) -> np.ndarray:
    """Tao quan the ban dau dung chung cho ca ba thuat toan."""
    rng = np.random.default_rng(seed)
    return rng.uniform(
        LOWER_BOUND,
        UPPER_BOUND,
        size=(POPULATION_SIZE, DIMENSION),
    )


def clip_population(population: np.ndarray) -> np.ndarray:
    return np.clip(population, LOWER_BOUND, UPPER_BOUND)


@dataclass
class History:
    mean_cost: np.ndarray
    best_cost: np.ndarray


def record_population(population: np.ndarray) -> tuple[float, float]:
    costs = objective(population)
    return float(np.mean(costs)), float(np.min(costs))


def first_iteration_reaching(
    values: np.ndarray, tolerance: float = TOLERANCE
) -> int | None:
    indexes = np.flatnonzero(values <= tolerance)
    return int(indexes[0]) if indexes.size else None


# ============================================================
# 4. IMPERIALIST COMPETITIVE ALGORITHM (ICA)
# ============================================================
def allocate_colonies(
    imperialist_costs: np.ndarray,
    number_of_colonies: int,
) -> list[int]:
    """Phan bo 92 thuoc dia cho 8 de quoc theo suc manh tuong doi."""
    power = np.max(imperialist_costs) - imperialist_costs + 1e-9
    shares = power / np.sum(power) * number_of_colonies
    counts = np.floor(shares).astype(int)
    counts = np.maximum(counts, 1)

    while int(np.sum(counts)) > number_of_colonies:
        candidates = np.flatnonzero(counts > 1)
        if candidates.size == 0:
            break
        index = int(candidates[np.argmax(counts[candidates])])
        counts[index] -= 1

    while int(np.sum(counts)) < number_of_colonies:
        fractions = shares - np.floor(shares)
        index = int(np.argmax(fractions))
        counts[index] += 1
        shares[index] = np.floor(shares[index])

    return counts.tolist()


def empire_total_cost(empire: dict) -> float:
    imperialist_cost = float(objective(empire["imperialist"].reshape(1, -1))[0])
    colonies = empire["colonies"]
    if len(colonies) == 0:
        return imperialist_cost
    average_colony_cost = float(np.mean(objective(colonies)))
    return imperialist_cost + ICA_COLONY_WEIGHT * average_colony_cost


def get_ica_population(empires: list[dict]) -> np.ndarray:
    parts = [empire["imperialist"].reshape(1, -1) for empire in empires]
    parts.extend(empire["colonies"] for empire in empires if len(empire["colonies"]) > 0)
    return np.vstack(parts)


def run_ica(initial_population: np.ndarray) -> History:
    rng = np.random.default_rng(SEED + 101)
    initial_costs = objective(initial_population)
    sorted_indices = np.argsort(initial_costs)

    number_of_empires = min(ICA_NUMBER_OF_EMPIRES, POPULATION_SIZE - 1)
    imperialist_indices = sorted_indices[:number_of_empires]
    colony_indices = sorted_indices[number_of_empires:]

    imperialists = initial_population[imperialist_indices].copy()
    colonies = initial_population[colony_indices].copy()
    counts = allocate_colonies(objective(imperialists), len(colonies))

    empires: list[dict] = []
    start = 0
    for empire_id, count in enumerate(counts):
        empires.append(
            {
                "id": empire_id,
                "imperialist": imperialists[empire_id].copy(),
                "colonies": colonies[start : start + count].copy(),
            }
        )
        start += count

    mean_history = []
    best_history = []
    historical_best = float(np.min(initial_costs))

    for iteration in range(MAX_ITERATIONS + 1):
        current_population = get_ica_population(empires)
        mean_cost, current_best = record_population(current_population)
        historical_best = min(historical_best, current_best)
        mean_history.append(mean_cost)
        best_history.append(historical_best)

        if iteration == MAX_ITERATIONS:
            break

        # Buoc 1: dong hoa cac thuoc dia ve phia de quoc.
        for empire in empires:
            colony_array = empire["colonies"]
            if len(colony_array) == 0:
                continue

            random_steps = rng.uniform(
                0.0, ICA_ASSIMILATION_BETA, size=(len(colony_array), 1)
            )
            direction = empire["imperialist"] - colony_array
            noise = rng.normal(0.0, ICA_NOISE_STD, size=colony_array.shape)
            colony_array = clip_population(
                colony_array + random_steps * direction + noise
            )

            # Cach mang chi duoc bat trong giai doan tim kiem ban dau.
            if iteration < ICA_EXPLORATION_ITERATIONS:
                revolution_mask = rng.random(len(colony_array)) < ICA_REVOLUTION_RATE
                if np.any(revolution_mask):
                    colony_array[revolution_mask] = rng.uniform(
                        LOWER_BOUND,
                        UPPER_BOUND,
                        size=(int(np.sum(revolution_mask)), DIMENSION),
                    )

            # Neu thuoc dia tot hon de quoc, hoan doi vi tri.
            colony_costs = objective(colony_array)
            best_colony_index = int(np.argmin(colony_costs))
            imperialist_cost = float(
                objective(empire["imperialist"].reshape(1, -1))[0]
            )
            if colony_costs[best_colony_index] < imperialist_cost:
                old_imperialist = empire["imperialist"].copy()
                empire["imperialist"] = colony_array[best_colony_index].copy()
                colony_array[best_colony_index] = old_imperialist

            empire["colonies"] = colony_array

        # Buoc 2: canh tranh de quoc.
        # De quoc yeu nhat sup do; de quoc manh nhat tiep nhan toan bo
        # thuoc dia va bien de quoc cua phe yeu thanh thuoc dia.
        # Day la bien the canh tranh nhanh de mo phong qua trinh hoi tu
        # duoc mo ta trong tai lieu; co the giam toc do bang cach chuyen
        # mot phan thuoc dia thay vi chuyen toan bo.
        if len(empires) > 1:
            powers = np.array([empire_total_cost(empire) for empire in empires])
            strongest_index = int(np.argmin(powers))
            weakest_index = int(np.argmax(powers))

            if strongest_index != weakest_index:
                weakest_empire = empires[weakest_index]
                strongest_empire = empires[strongest_index]
                incoming = weakest_empire["colonies"]
                if len(incoming) > 0:
                    strongest_empire["colonies"] = np.vstack(
                        [strongest_empire["colonies"], incoming]
                    )
                strongest_empire["colonies"] = np.vstack(
                    [
                        strongest_empire["colonies"],
                        weakest_empire["imperialist"].reshape(1, -1),
                    ]
                )
                empires.pop(weakest_index)

    return History(np.asarray(mean_history), np.asarray(best_history))


# ============================================================
# 5. CONTINUOUS GENETIC ALGORITHM (GA)
# ============================================================
def run_ga(initial_population: np.ndarray) -> History:
    rng = np.random.default_rng(SEED + 202)
    population = initial_population.copy()
    selection_count = max(2, int(round(POPULATION_SIZE * GA_SELECTION_RATE)))
    elite_count = min(GA_ELITE_COUNT, POPULATION_SIZE)

    mean_history = []
    best_history = []
    historical_best = float(np.min(objective(population)))

    for iteration in range(MAX_ITERATIONS + 1):
        costs = objective(population)
        historical_best = min(historical_best, float(np.min(costs)))
        mean_history.append(float(np.mean(costs)))
        best_history.append(historical_best)

        if iteration == MAX_ITERATIONS:
            break

        # Chon 50% ca the co chi phi tot nhat lam tap cha me.
        order = np.argsort(costs)
        parent_pool = population[order[:selection_count]]
        elites = population[order[:elite_count]].copy()

        # Buoc dot bien Gaussian co buoc nho giam dan. Gene bi dot bien
        # duoc lay quanh ca the tot nhat trong tap cha me de tang hoi tu.
        progress = iteration / max(1, MAX_ITERATIONS)
        mutation_std = (
            GA_MUTATION_STD_START * (1.0 - progress)
            + GA_MUTATION_STD_END * progress
        )
        guide = parent_pool[0]

        new_population = [row.copy() for row in elites]
        while len(new_population) < POPULATION_SIZE:
            parent1 = parent_pool[rng.integers(0, len(parent_pool))]
            parent2 = parent_pool[rng.integers(0, len(parent_pool))]

            # BLX-alpha: lai ghep ca the thuc lien tuc.
            alpha = rng.uniform(
                -GA_BLX_ALPHA,
                1.0 + GA_BLX_ALPHA,
                size=DIMENSION,
            )
            child = parent1 + alpha * (parent2 - parent1)

            # Dot bien 0.3 tren moi gene, quanh gene tuong ung cua guide.
            mutation_mask = rng.random(DIMENSION) < GA_MUTATION_RATE
            if np.any(mutation_mask):
                child[mutation_mask] = guide[mutation_mask] + rng.normal(
                    0.0, mutation_std, size=int(np.sum(mutation_mask))
                )

            new_population.append(clip_population(child))

        population = np.asarray(new_population[:POPULATION_SIZE])

    return History(np.asarray(mean_history), np.asarray(best_history))


# ============================================================
# 6. PARTICLE SWARM OPTIMIZATION (PSO)
# ============================================================
def run_pso(initial_population: np.ndarray) -> History:
    rng = np.random.default_rng(SEED + 303)
    positions = initial_population.copy()
    span = UPPER_BOUND - LOWER_BOUND
    velocities = rng.uniform(-0.1 * span, 0.1 * span, size=positions.shape)

    personal_best_positions = positions.copy()
    personal_best_costs = objective(personal_best_positions)
    global_best_index = int(np.argmin(personal_best_costs))
    global_best_position = personal_best_positions[global_best_index].copy()
    global_best_cost = float(personal_best_costs[global_best_index])

    mean_history = []
    best_history = []

    for iteration in range(MAX_ITERATIONS + 1):
        current_costs = objective(positions)
        mean_history.append(float(np.mean(current_costs)))
        best_history.append(global_best_cost)

        if iteration == MAX_ITERATIONS:
            break

        # Trong so quan tinh giam tu 0.9 xuong 0.4.
        # Day la gia tri bo sung vi doan mo ta chi neu c1 va c2.
        progress = iteration / max(1, MAX_ITERATIONS)
        inertia = (
            PSO_INERTIA_START
            + (PSO_INERTIA_END - PSO_INERTIA_START) * progress
        )

        r1 = rng.random(positions.shape)
        r2 = rng.random(positions.shape)
        velocities = (
            inertia * velocities
            + PSO_COGNITIVE * r1 * (personal_best_positions - positions)
            + PSO_SOCIAL * r2 * (global_best_position - positions)
        )
        velocities = np.clip(
            velocities, -PSO_MAX_VELOCITY, PSO_MAX_VELOCITY
        )
        positions = clip_population(positions + velocities)

        new_costs = objective(positions)
        improved = new_costs < personal_best_costs
        personal_best_positions[improved] = positions[improved]
        personal_best_costs[improved] = new_costs[improved]

        best_index = int(np.argmin(personal_best_costs))
        if personal_best_costs[best_index] < global_best_cost:
            global_best_cost = float(personal_best_costs[best_index])
            global_best_position = personal_best_positions[best_index].copy()

    return History(np.asarray(mean_history), np.asarray(best_history))


# ============================================================
# 7. VE BIEU DO SO SANH
# ============================================================
def plot_comparison(results: dict[str, History]) -> None:
    iterations = np.arange(MAX_ITERATIONS + 1)
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    # Bieu do chi phi tot nhat
    for name, history in results.items():
        axes[0].plot(
            iterations,
            np.maximum(history.best_cost, 1e-12),
            label=name,
            linewidth=2,
        )
    axes[0].set_title("So sanh chi phi tot nhat theo vong lap")
    axes[0].set_ylabel("Chi phi tot nhat")
    axes[0].set_yscale("log")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend()

    # Bieu do chi phi trung binh
    for name, history in results.items():
        axes[1].plot(
            iterations,
            np.maximum(history.mean_cost, 1e-12),
            label=name,
            linewidth=2,
        )
    axes[1].set_title("So sanh chi phi trung binh cua quan the theo vong lap")
    axes[1].set_xlabel("Vong lap / The he")
    axes[1].set_ylabel("Chi phi trung binh")
    axes[1].set_yscale("log")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend()

    fig.suptitle(
        "SO SANH ICA - GA LIEN TUC - PSO (QUAN THE 100 CA THE)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUTPUT_FILE, dpi=220, bbox_inches="tight")
    print(f"\nDa luu bieu do: {OUTPUT_FILE}")
    plt.show()


def print_summary(results: dict[str, History]) -> None:
    checkpoints = [0, 7, 15, 25, 200]
    print("\nCHI PHI TRUNG BINH / TOT NHAT TAI CAC MOC VONG LAP")
    print("Thuat toan | Vong lap | Chi phi TB | Chi phi tot nhat")
    print("-" * 62)
    for name, history in results.items():
        for iteration in checkpoints:
            print(
                f"{name:<10} | {iteration:>8} | "
                f"{history.mean_cost[iteration]:>10.6f} | "
                f"{history.best_cost[iteration]:>15.6f}"
            )

    print(f"\nNguong hoi tu de tham chieu: chi phi tot nhat <= {TOLERANCE:g}")
    for name, history in results.items():
        first = first_iteration_reaching(history.best_cost)
        if first is None:
            print(f"{name}: chua dat nguong trong {MAX_ITERATIONS} vong lap.")
        else:
            print(f"{name}: dat nguong tai vong lap {first}.")
        gap = np.abs(history.mean_cost - history.best_cost)
        close = np.flatnonzero(gap <= 1e-2)
        if close.size:
            print(f"  Chi phi trung binh va tot nhat cach nhau <= 0.01 tai vong lap {int(close[0])}.")


# ============================================================
# 8. CHUONG TRINH CHINH
# ============================================================
def main() -> None:
    initial_population = create_initial_population()

    print("Kich thuoc quan the cua moi thuat toan:", POPULATION_SIZE)
    print("So chieu:", DIMENSION)
    print("Ham muc tieu: Rastrigin 2D dich, cuc tieu tai (8.7, 8.7)")
    print("Gia tri cuc tieu ly thuyet: 0")
    print("GA: mutation_rate=0.3, selection_rate=0.5")
    print("PSO: cognitive=1, social=3, inertia=0.9 -> 0.4")
    print(f"ICA: {ICA_NUMBER_OF_EMPIRES} de quoc, beta={ICA_ASSIMILATION_BETA}, "
          f"revolution_rate={ICA_REVOLUTION_RATE} (chi bat trong {ICA_EXPLORATION_ITERATIONS} vong dau)")

    results = {
        "ICA": run_ica(initial_population),
        "GA lien tuc": run_ga(initial_population),
        "PSO": run_pso(initial_population),
    }

    print_summary(results)
    plot_comparison(results)


if __name__ == "__main__":
    main()
