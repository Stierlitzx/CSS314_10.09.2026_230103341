"""Draw the README charts from the committed openmp_lab_manifest.json. Never re-runs the lab."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
PLOTS = ROOT / "plots"
M = json.loads((ROOT / "openmp_lab_manifest.json").read_text(encoding="utf-8"))
BLUE, ORANGE, GREEN, PURPLE, INK, MUTED, GRID = "#2563eb", "#ea580c", "#059669", "#7c3aed", "#0f172a", "#475569", "#cbd5e1"
plt.rcParams.update({"font.size": 11, "axes.titleweight": "bold", "axes.titlesize": 12.5,
                     "axes.edgecolor": "#94a3b8", "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
THREADS = [1, 2, 4, 8]
SRC = (f"Source: openmp_lab_manifest.json | {M['system']['cpu']}, {M['system']['logical_cores']} logical cores, "
       f"Numba {M['system']['numba']} OpenMP layer, laptop on battery")


def style(ax, grid_axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, alpha=0.6, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)


def frame(fig, title, subtitle):
    h = fig.get_figheight()
    fig.suptitle(title, x=0.06, y=1 - 0.1 / h, ha="left", va="top", fontsize=17, fontweight="bold", color=INK)
    fig.text(0.06, 1 - 0.48 / h, subtitle, ha="left", va="top", fontsize=10.5, color=MUTED)
    fig.text(0.06, 0.08 / h, SRC, ha="left", va="bottom", fontsize=9, color=MUTED)


def task1_chart():
    t1 = M["task1"]
    n = M["params"]["N_T1"]
    runs = t1["buggy_runs_8_threads"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(top=0.78, bottom=0.15, left=0.07, right=0.98, wspace=0.28)

    lost = [r["lost_counts"] / n * 100 for r in runs]
    a.bar(range(1, 11), lost, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=2)
    for i, v in enumerate(lost, start=1):
        a.text(i, v + 0.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, color=INK)
    a.set_xticks(range(1, 11))
    a.set_xlabel("run of buggy_hist_omp (8 threads)")
    a.set_ylabel("histogram updates lost (%)")
    a.set_ylim(0, max(lost) * 1.18)
    a.set_title("Unsynchronized hist[b] += 1: a different loss every run", loc="left")
    style(a)

    pt = t1["per_thread_counts"]
    x = np.arange(len(THREADS))
    safe = [pt[str(k)]["safe_median_s"] * 1e3 for k in THREADS]
    bug = [pt[str(k)]["buggy_median_s"] * 1e3 for k in THREADS]
    b.bar(x - 0.2, safe, 0.38, color=BLUE, label="safe_hist_omp (correct, bit-identical)", zorder=2)
    b.bar(x + 0.2, bug, 0.38, color=ORANGE, label="buggy_hist_omp (wrong answer)", zorder=2)
    for i in range(len(THREADS)):
        b.text(x[i] - 0.2, safe[i] + 1, f"{safe[i]:.1f}", ha="center", fontsize=9, color=INK)
        b.text(x[i] + 0.2, bug[i] + 1, f"{bug[i]:.1f}", ha="center", fontsize=9, color=INK)
    b.set_xticks(x, [f"{k} thr" for k in THREADS])
    b.set_ylabel("median time (ms)")
    b.set_title("Private rows scale; the racing kernel slows down", loc="left")
    b.legend(frameon=False, fontsize=9.5, loc="upper left")
    style(b)
    frame(fig, f"Task 1: the race loses ~{np.mean(lost):.0f}% of counts; thread-private rows fix it",
          f"N = {n:,} samples into {M['params']['BINS_T1']} bins. safe_hist_omp counts == np.bincount and weighted "
          f"sums == math.fsum bit-for-bit at 1, 2, 4 and 8 threads")
    fig.savefig(PLOTS / "task1_race_vs_private.png", dpi=150)
    plt.close(fig)


def task2_chart():
    rows = M["task2"]["rows"]
    fig, ax = plt.subplots(figsize=(12, 5.4))
    fig.subplots_adjust(top=0.8, bottom=0.14, left=0.08, right=0.98)
    series = [("unpadded_state_omp: 8 B apart, store every iteration", "ns_per_update_unpadded", ORANGE, "o"),
              (f"padded_state_omp: {M['params']['PAD_STRIDE'] * 8} B apart, store every iteration",
               "ns_per_update_padded", BLUE, "s")]
    for (label, key, color, mk), dy in zip(series, (10, -17)):
        ys = [rows[str(k)][key] for k in THREADS]
        ax.plot(THREADS, ys, marker=mk, markersize=8, linewidth=2.4, color=color, label=label, zorder=3)
        for k, y in zip(THREADS, ys):
            ax.annotate(f"{y:.2f}", (k, y), textcoords="offset points", xytext=(0, dy), ha="center",
                        fontsize=9.5, color=color)
    lit = [rows[str(k)]["literal_s"] * 1e9 / M["params"]["ITERS_T2"] for k in THREADS]
    ax.plot(THREADS, lit, linestyle="--", color=MUTED, linewidth=1.6, marker="x",
            label="starter kernel as written (LLVM kept state[tid] in a register)", zorder=2)
    ax.set_xticks(THREADS)
    ax.set_xlabel("OpenMP threads (each does the same number of updates)")
    ax.set_ylabel("ns per update (median of 5)")
    ax.set_ylim(0, max(rows["8"]["ns_per_update_unpadded"] * 1.18, 3))
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    style(ax)
    frame(fig, f"Task 2: one shared cache line costs {M['task2']['padded_speedup_8']:.2f}x at 8 threads",
          f"{M['params']['ITERS_T2']:,} LCG updates per worker. Flat line = perfect scaling. "
          f"Final states identical in both layouts at every thread count")
    fig.savefig(PLOTS / "task2_false_sharing.png", dpi=150)
    plt.close(fig)


def task3_chart():
    res = M["task3"]["results"]
    reps = M["task3"]["reps"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=False)
    fig.subplots_adjust(top=0.78, bottom=0.14, left=0.07, right=0.98, wspace=0.22)
    for ax, (key, title) in zip(axes, (("spec", "Spec workload (period-40 sawtooth)"),
                                       ("ramp_supplementary", "Supplementary ramp workload (not graded)"))):
        q = res[key]["8"]
        s = np.array(q["ops_static_total"]) / reps / 1e6
        d = np.array(q["ops_balanced_total"]) / reps / 1e6
        x = np.arange(8)
        ax.bar(x - 0.2, s, 0.38, color=ORANGE, zorder=2,
               label=f"static prange: imbalance {q['imbalance_static']:.2f}x, {q['static_s'] * 1e3:.1f} ms")
        ax.bar(x + 0.2, d, 0.38, color=BLUE, zorder=2,
               label=f"dynamic atomic chunks: imbalance {q['imbalance_balanced']:.3f}x, {q['balanced_s'] * 1e3:.1f} ms")
        ax.set_xticks(x, [f"T{t}" for t in range(8)])
        ax.set_xlabel("OpenMP worker (tid)")
        ax.set_ylabel("work units per call (millions)")
        ax.set_ylim(0, max(s.max(), d.max()) * 1.32)
        ax.set_title(title, loc="left")
        ax.legend(frameon=False, fontsize=9.5, loc="upper left")
        style(ax)
    frame(fig, "Task 3: dynamic chunk claiming keeps every worker equally busy",
          f"8 threads, ops per worker averaged over {reps} calls. Static prange cuts rows into 8 fixed blocks; "
          f"dynamic workers fetch-and-add 16 rows at a time from a shared cursor")
    fig.savefig(PLOTS / "task3_load_balance.png", dpi=150)
    plt.close(fig)


def task4_chart():
    res = M["task4"]["results"]
    hist = np.array(M["task4"]["delta_history_8"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1, 1.2]})
    fig.subplots_adjust(top=0.78, bottom=0.14, left=0.07, right=0.98, wspace=0.25)
    sp = [res[str(k)]["speedup"] for k in THREADS]
    a.plot(THREADS, THREADS, linestyle="--", color=MUTED, linewidth=1.4, label="ideal")
    a.plot(THREADS, sp, marker="o", markersize=8, linewidth=2.4, color=GREEN, label="Red-Black SOR, 600 sweeps")
    for k, v in zip(THREADS, sp):
        a.annotate(f"{v:.2f}x\n{res[str(k)]['median_s'] * 1e3:.0f} ms", (k, v), textcoords="offset points",
                   xytext=(12, -30), ha="left", fontsize=9.5, color=INK)
    a.set_xticks(THREADS)
    a.set_xlabel("OpenMP threads")
    a.set_ylabel("speedup vs 1 thread")
    a.set_ylim(-0.7, 9.5)
    a.set_title("Speedup (grid identical to 1-thread: max diff 0.0)", loc="left")
    a.legend(frameon=False, loc="upper left")
    style(a)

    b.semilogy(np.arange(1, len(hist) + 1), hist, color=PURPLE, linewidth=2)
    b.set_xlabel("Red-Black sweep")
    b.set_ylabel("max |update| in the sweep (log)")
    b.set_title("Residual: same bits at 1, 2, 4 and 8 threads", loc="left")
    style(b, "both")
    p = M["params"]
    frame(fig, "Task 4: two-color SOR parallelizes without changing a single bit",
          f"Grid {p['GRID_H']} x {p['GRID_W']}, omega = {p['OMEGA_SOR']:.3f}. Red cells read only black neighbours "
          f"and vice versa, so each half-sweep is race-free")
    fig.savefig(PLOTS / "task4_sor.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    PLOTS.mkdir(exist_ok=True)
    task1_chart()
    task2_chart()
    task3_chart()
    task4_chart()
    print("wrote", sorted(p.name for p in PLOTS.glob("*.png")))
