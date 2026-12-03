# Karp-Flatt metric lab (03.12.2026) - run under a hard commit deadline

Pure standard library. `e(p) = (1/S - 1/p) / (1 - 1/p)`, `S = T1/Tp`, T1 = mean of the p=1 trials of the same workload.

| File | Role |
|---|---|
| `task1_gil.py` | SHA-256 chain + 256-bit modexp + prime sieve; threads vs processes (GIL). Workload `N` (p=1 only) and `N/4` sweep (the spec's "N/4 if < 8 physical cores" clause) |
| `task2_ipc.py` | 2D stencil, `Pool.map` scatter/gather every step (pickle + pipe copies) |
| `task3_shm.py` | same stencil on `SharedMemory` double buffer + `Barrier(p)`; same fixed config, so same final SHA-256 |
| `task4_granularity.py` | heavy-tailed Mandelbrot escape-time, chunksize static / medium / 1 at p=4, 8 |
| `kf_common.py`, `kf_stencil.py` | telemetry, pools, JSONL, git-safe commits, shared stencil |
| `run_all.py` | runs the four tasks, commits logs periodically, hard-stops, runs `verify_lab.py` |
| `verify_lab.py` | hash parity, telemetry presence, runtime gate, ASCII table -> `RESULTS.txt` |

Logs: `logs/taskN.jsonl` = pass 1 (small), `logs/pass2/taskN.jsonl` = pass 2 (about 4x larger; `RESULTS.txt` is for pass 2).

## Deviations - read before trusting any number
* **Scaled down.** The instructor's T1 values (720-900 s, 300 s, 240 s) and the 7,000 s gate were NOT met: a hard commit deadline
  (13:20) left ~40 min. Pass 2 used T1(N)=240 s target (N/4 = 60 s), stencil 1024x2048 x 300 steps, Mandelbrot ~72 s target.
  Recorded wall-clock = 4,073 s for pass 2, so the gate prints FAIL. (The spec's own numbers are also inconsistent: 21 runs at T1>=720 s cannot fit in 35 min.)
* **Everything ran concurrently** - the four tasks with each other and with the Gustafson lab - at the user's request.
  The machine was 8-11 of 12 logical CPUs busy during every trial (`other_cpu_cores_avg` in each record). e(p) therefore contains
  contention, not only GIL/pickle/barrier effects. Use as telemetry, not as clean physics.
* Windows: no `resource` module -> ctypes `GetProcessTimes`/`GetProcessMemoryInfo`; context switches logged as `null`; `platform.node()` for `os.uname()`.
  Pool sizes p=8 oversubscribe the 6 physical cores.
* Task 3 uses the same fixed config as Task 2 instead of reading Task 2's log (they ran at the same time).

## What the (contended) data show
* Task 1: processes e(p) 0.03 -> 0.26 (rising overhead / oversubscription); threads e(p) >= 1.2 and S < 1 - the GIL serializes and adds switching cost.
* Task 2 vs 3: shared memory was not clearly better under this contention (e3 > e2 at p=4); the load noise is larger than the pickle cost at this size.
* Task 4: medium chunks best (e ~0.07-0.11); static is imbalanced (heavy rows first); chunksize=1 pays dispatch overhead (e ~0.37-0.38).
* All multi-worker hashes match their p=1 baselines; Task 3 final grid hash == Task 2 bit for bit.
