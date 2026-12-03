# Gustafson's Law & Weak Scaling in Python (lecture lab, 03.12.2026 11:30)

Pure standard library. Weak scaling: work per worker is fixed, p = 1, 2, 4, 8.

| File | What it does |
|---|---|
| `task1_mc.py` | Quasi-Monte Carlo integral, `p*N1` samples (3 trials per p) |
| `task2_membw.py` | 40 random-stride sweeps over `array('Q')`, footprint `p*M1` (2 trials per p) |
| `task3_serial_dom.py` | Parallel hash extraction + serial sort/dedupe in the parent (2 trials per p) |
| `task4_nbody_weak.py` | N-body, `N = sqrt(p)*N1`; `Pool.map` vs `SharedMemory`+`Barrier` (hashes must match) |
| `labcommon.py` | Telemetry, spawn handshake, JSONL logging, derived metrics |
| `run_lab.py` | Runs Tasks 1-4 in order and commits each `logs/taskN.jsonl` as soon as it finishes |
| `verify_gustafson.py` | Audits the logs, 95-minute gate, prints the table (`RESULTS.txt`) |

Run: `python run_lab.py`, then `python verify_gustafson.py | tee RESULTS.txt`.

Windows deviations (the machine is Windows 11): no `resource` module, so peak RSS comes from
`GetProcessMemoryInfo` and CPU time from `os.times()`; context-switch counters are logged as `null`
(Windows has none); `platform.node()` replaces `os.uname().nodename`. Task 2 caps `M1` because only
~2 GB RAM was free. Runs that miss the T1 time band are logged as `calibration_run` and are not counted.
