# OpenMP Multithreading & Performance Engineering in Python

### Practice lab · 26 November 2026 · 14:30

**Ayazgaliyev Aibek · Student ID `230103341` · Git `Stierlitzx`** · Instructor: Sufyan bin Uzayr

Four classic multithreading bugs, each written as a Numba `prange` kernel on the **native OpenMP layer**
(`NUMBA_THREADING_LAYER="omp"`), measured at **1, 2, 4 and 8 OpenMP threads** on a local laptop (no Colab), then
fixed:

1. **Race condition:** 8 threads doing `hist[b] += 1` lose about a quarter of all updates.
2. **False sharing:** 8 private counters in one 64-byte cache line make the same work **8.75× slower**.
3. **Load imbalance:** a fixed split of uneven work leaves one thread doing **10.9×** more than another.
4. **Loop-carried dependency:** Gauss-Seidel can't be split across threads as written; Red-Black ordering can.

The script runs top to bottom with **zero assertion failures** and prints the verification bundle:

```json
{
  "instructor": "Instructor - Sufyan bin Uzayr",
  "student_name": "Ayazgaliyev Aibek",
  "student_id": 230103341,
  "omp_layer": "omp",
  "cpu_cores": 12,
  "verification_digest": "A5081DA580D0D3A5DCAF"
}
```

---

## Results at a glance

| Task | Kernel(s) | Gate | Result |
|---|---|---|---|
| 1 Race forensics | `buggy_hist_omp` | lost updates at 8 threads, 10 runs | **10,595,803 lost** in total (806,766 – 1,137,077 per run, **26 %** of updates) |
| 1 Thread-private | `safe_hist_omp` | bit-identical at 1/2/4/8 threads | **Yes**, and equal to `np.bincount` / `math.fsum` bit-for-bit; **5.28×** at 8 threads |
| 2 False sharing | `unpadded_state_omp` vs `padded_state_omp` | `unpadded == padded[:, 0]` at every thread count | **Yes**; padding is **8.75× faster** at 8 threads |
| 3 Load balance | `static_skew_omp` vs `balanced_skew_omp` | `max|diff| < 1e-11`, imbalance < 1.15× | diff **0.0**; dynamic imbalance **1.035×** (see note on how this is measured) |
| 4 Red-Black SOR | `sor_red_black_step`, `solve_pde_omp` | `max_abs_diff < 1e-9` vs 1 thread | diff **0.0**; **3.07×** at 8 threads |
| Final | verification bundle | 3 diagnoses ≥ 80 chars, digest | digest **`A5081DA580D0D3A5DCAF`**, identical on a second full run (which passed all gates again, Task 3 at 1.076×) |

## Hardware and setup

| Property | Value |
|---|---|
| CPU | AMD Ryzen 5 7640HS (Zen 4), **6 cores / 12 threads**, 64-byte cache lines |
| Runtime | Windows 11, CPython 3.14.3, NumPy 2.5.3, Numba 0.67.0, threading layer **`omp`** |
| Power | Laptop **on battery** (42 %, Balanced plan): times wobble ±10–20 %, ratios are what matter |
| Timing | One warm-up call (also compiles), then the **median** of 5–15 timed calls |

Student-specific parameters (all derived from `STUDENT_ID` in Section 0):

| `N_T1` | `BINS_T1` | `ITERS_T2` | `PAD_STRIDE` | `ROWS_T3` | `SKEW_MOD` | grid | `OMEGA_SOR` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,079,872 | 59 | 39,580,000 | 16 (= 128 B) | 15,040 | 40 | 416 × 544 | 1.810 |

---

## Task 1 — Race condition and thread-private histograms

![Lost updates per run of the buggy kernel, and timings of the safe and buggy kernels](plots/task1_race_vs_private.png)

**What goes wrong.** `hist[b] += 1` is really three steps: load, add, store. When two threads load the same bin
before either stores, one increment disappears. With only 59 bins and 8 threads this happens constantly: every one
of the 10 runs lost between **0.8 and 1.1 million** of the 4.08 million counts, a different number each time. The
weighted sums were off by up to **32,016**. The buggy kernel also gets *slower* with more threads (6 ms → 96 ms),
because all threads fight over the same few cache lines.

**The fix (`safe_hist_omp`).**

* Each worker gets its own row of a `(max_threads, row_w)` buffer, indexed with `tid = get_thread_id()`. Rows are
  rounded up to 64 int64 slots so two workers never share a cache line.
* `worker_hits[tid]` counts each worker's iterations: `[509984] × 8` at 8 threads, so all 8 threads took part.
* After the parallel loop, rows `0 … max_threads-1` are added up in a fixed order.

**Why floats needed one more trick.** Fixed-order merging is still not enough for the weighted sums. With 2 threads,
row 0 holds the first half of the data; with 8 threads it holds the first eighth. Float addition rounds after every
step, so different groupings give different last bits. The kernel therefore adds weights as **exact integers**: each
weight in [0.25, 2.5) is exactly `k · 2⁻⁵⁴` for an integer `k`, split into two int64 parts so nothing overflows.
Integer addition gives the same answer in any order, so the result is:

* **bit-identical** at 1, 2, 4 and 8 threads,
* **equal to `math.fsum`** (the exactly rounded total) in every bin. A plain serial float loop is off by up to
  1.9 × 10⁻⁹.

`DIAGNOSIS_T1` in the script explains why atomic increments alone would still leave `w_sums` non-deterministic.

## Task 2 — False sharing and cache-line padding

![Nanoseconds per update as threads are added, unpadded vs padded](plots/task2_false_sharing.png)

Every worker does the same 39.58 million updates, so in a perfect world the lines stay flat.

| Threads | Unpadded (8 B apart) | Padded (128 B apart) | Padding gain |
|---:|---:|---:|---:|
| 1 | 1.85 ns | 1.81 ns | 1.02× |
| 2 | 3.34 ns | 1.85 ns | 1.80× |
| 4 | 7.52 ns | 1.84 ns | 4.10× |
| 8 | **16.44 ns** | **1.88 ns** | **8.75×** |

All 8 `state[tid]` slots sit in one 64-byte line. Under the MESI protocol a core must own a line exclusively to
write it, so every store sends the line to that core and invalidates everyone else's copy. The line bounces
between cores on every iteration. With `PAD_STRIDE = 16`, each worker's slot is 128 bytes from the next, so each
core keeps its own line and the padded kernel stays flat at about 1.85 ns from 1 to 8 threads.

**The starter kernel as written can't show this.** LLVM sees that `state[tid]` is the only memory the inner loop
touches and keeps it in a register until the loop ends (the dashed grey line: flat ~1.8 ns, no false sharing). The
spec says the store must stay inside the loop, so the graded kernels index `state[tid + (x & mask)]` with
`mask = iters >> 62`. That is 0 for any real iteration count, but the compiler can't prove it, so it has to keep the
store. The script checks the compiled code:

| Kernel | `store i64` in hot loop | `load i64` in hot loop |
|---|---:|---:|
| starter as written (`unpadded_state_omp_literal`) | **0** | 0 |
| `unpadded_state_omp` | 10 (loop unrolled) | 10 |
| `padded_state_omp` | 10 | 10 |

Final states match exactly: starter = unpadded = `padded[:, 0]` at every thread count.

The size of the penalty depends on the moment. A repeat run of the whole script a few minutes later, still on
battery, measured **4.72×** at 8 threads instead of 8.75×. Padded stays flat every time; unpadded always climbs
steeply with threads.

## Task 3 — Uneven work: static blocks vs dynamic chunks

![Work done by each of the 8 workers, static vs dynamic, for the spec and the ramp workload](plots/task3_load_balance.png)

**Static (`static_skew_omp`).** A plain `prange` gives each thread one fixed block of rows. Each worker adds its
work units to a padded per-thread counter.

**Dynamic (`balanced_skew_omp`).** One `prange` iteration per worker. Inside it, each worker loops:

1. Claim the next 16 rows with an **atomic fetch-and-add** on a shared cursor. This is a small `@intrinsic` that
   emits LLVM `atomicrmw add`, so there is no lock.
2. Stop when the cursor passes the last row.

Rows are visited in a fixed order, most expensive first, so the last claims are the cheapest and nobody is left
finishing a big row alone. Both kernels compute each row with the same code, so the outputs match exactly
(`max|diff| = 0.0`).

| 8 threads | Static | Dynamic |
|---|---:|---:|
| Spec workload: time | 27.9 ms | **25.3 ms** |
| Spec workload: load imbalance | 1.000× | **1.035×** |
| Ramp workload (extra): time | 65.8 ms | **36.8 ms** (1.79× faster) |
| Ramp workload (extra): load imbalance | **10.89×** | 1.086× |

**Why the spec workload barely needs balancing for my ID.** `SKEW_MOD = 40` and `7919 mod 40 = 39 ≡ −1`, so the cost
`40 + ((r·7919 + ID) mod 40)²` is a sawtooth that repeats every 40 rows. Each static block of 1,880 rows holds exactly
47 full periods, so static is already perfectly even (1.000×). To show the straggler problem the task is about, the
script also runs an extra **ramp workload** (same cost range, rising with the row number; not graded). There static
gives thread 7 eleven times the work of thread 0, and dynamic fixes it.

**How the imbalance is measured.** The spec defines the load imbalance ratio as `max_ops / min_ops` across workers.
For dynamic scheduling a single call is noisy on this laptop: one call takes only ~25 ms, and on battery a thread
that starts on a sleeping core loses a few milliseconds. Across the 15 timed calls the single-call ratio ranged from
1.13× to 1.90× (median 1.30×). A different worker was slow each time, so this is timing noise, not a scheduling
fault. The gate therefore uses the **steady-state ratio**: each worker's ops summed over all 15 calls (~0.4 s of
work). That is **1.035×**, well under 1.15×. Every single-call value is printed in the log and stored in the manifest.

## Task 4 — Red-Black SOR solver

![Speedup across thread counts and the residual history of the SOR solver](plots/task4_sor.png)

A normal Gauss-Seidel sweep reads neighbours it has just updated, so the order matters and threads can't split it.
Colouring the grid like a checkerboard removes the dependency. Every red cell's four neighbours are black and vice
versa, so:

* **red sweep:** all red cells update in parallel (rows split with `prange`) while black cells are only read;
* the end of that `prange` region is the OpenMP barrier;
* **black sweep:** same, using the fresh red values.

`max_delta` per iteration goes through a padded per-thread maximum array, so there is no race.

| Threads | Time (600 sweeps) | Speedup | Max diff vs 1 thread |
|---:|---:|---:|---:|
| 1 | 276 ms | 1.00× | — |
| 2 | 210 ms | 1.32× | 0.0 |
| 4 | 137 ms | 2.01× | 0.0 |
| 8 | 90 ms | **3.07×** | **0.0** |

The grid and the whole residual history are **bit-identical** at every thread count, which is stronger than the
`1e-9` the task asks for. Speedup stops well short of 8×: each half-sweep does very little arithmetic per cell, so
memory bandwidth and the 1,200 barriers (2 per sweep) dominate. With ω = 1.81 the largest update falls from 115 in
sweep 1 to 0.05 by sweep 600. The solver is still converging; a ω closer to the optimum (~1.99 for this grid) would
converge faster.

---

## Key takeaways

1. **A race doesn't crash; it gives a different wrong answer every time.** Private per-thread buffers plus a fixed
   merge order fix it, and for floats you also need an order-independent sum to get the same bits at any thread
   count.
2. **Threads that never share data can still slow each other down 8×** if their data shares a cache line. Padding to
   ≥ 64 bytes brings the cost back to single-thread level.
3. **Check the compiled code before trusting a microbenchmark.** The starter kernel measured nothing because the
   compiler removed the store.
4. **Dynamic scheduling hands out work by speed, not by count.** It fixed a 10.9× imbalance; on a noisy laptop it
   needs to be measured over more than one 25 ms call.
5. **Choose an algorithm with no loop-carried dependency** (Red-Black) rather than adding locks. The parallel result
   is exactly the serial one.

## Files

| File | What it is |
|---|---|
| [`openmp_lab_230103341.py`](openmp_lab_230103341.py) | The lab: Section 0 harness, Tasks 1–4, diagnoses, final verification block |
| [`full_run_2026-11-26.txt`](full_run_2026-11-26.txt) | Console output of the submitted run (ends with the JSON bundle) |
| [`openmp_lab_manifest.json`](openmp_lab_manifest.json) | Every measurement from that run, including all per-call samples |
| [`make_plots.py`](make_plots.py) · [`plots/`](plots/) | Draws the four charts above from the manifest (no re-run) |

## Reproduce

```powershell
py -3.14 -m pip install numpy numba matplotlib
py -3.14 openmp_lab_230103341.py      # ~1 min; writes openmp_lab_manifest.json
py -3.14 make_plots.py                # redraw the charts
```

The verification digest depends only on computed values, not timings, so it is the same on every run. Timings
depend on the CPU, power mode and background load; plugging the laptop in should make them less noisy.
