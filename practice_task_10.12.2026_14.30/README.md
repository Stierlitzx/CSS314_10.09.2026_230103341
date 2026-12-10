# MPI in Python (mpi4py) — practice lab (10.12.2026, 14:30)

14 MPI exercises in four parts, all run on this workstation. Every script prints the machine-bound
seed `S = int(sha256("user@host")[:8], 16)`, the username, hostname and rank PIDs. Each script's
module docstring holds the terminal output it produced, plus an **ANALYSIS** section written
from that output.

| | |
|---|---|
| Machine | Windows 11, 6 cores / 12 threads, host `R1` |
| MPI | Microsoft MPI 10.1.12498, mpi4py 4.1.2, Python 3.12.0, NumPy 2.4.4 |
| Seed | `S = 998666032` (`0x3b866f30`) |

Run everything with `python run_labs.py` (or `python run_labs.py lab05 lab09`). The driver runs
each lab under `mpiexec` with a timeout, writes `logs/labXX*.txt`, and pastes the log into the
script's docstring between the `CAPTURED OUTPUT` markers.

## Results

| Lab | File | Machine-specific result |
|---|---|---|
| 1.1 | [`lab01_topology.py`](lab01_topology.py) | All 6 ranks are children of one `smpd.exe`, which is a child of `mpiexec.exe`. Default launch: every rank may run on CPUs 0-11. `-affinity`: one CPU per rank, on 0,2,4,6,8,10 (one per physical core). |
| 1.2 | [`lab02_eager_probe.py`](lab02_eager_probe.py) | Exact deadlock boundary: **128,000 B safe, 128,008 B deadlocks** (3/3 repeats). With `MSMPI_SHM_EAGER_LIMIT=32768` the boundary moves to 32,768 / 32,776 B. `Sendrecv` SHA-256 checks pass for 128 B, 128,008 B and 8 MiB. |
| 1.3 | [`lab03_buffer_bench.py`](lab03_buffer_bench.py) | 128 MiB matrix, median of 15 runs: `bcast` 222 ms vs `Bcast` 57 ms (**3.9×**). Passing `M[:, ::2]` raises `BufferError: dlpack: buffer is not contiguous`. `M.T` is accepted, and the receiver silently gets the matrix untransposed. |
| 1.4 | [`lab04_ring_overlap.py`](lab04_ring_overlap.py) | All 8 vectors come back exactly. Overlap gave **1.00×** (549 vs 547 ms): the copy between processes is CPU work on this machine, so there is nothing to hide it behind. |
| 2.1 | [`lab05_tag_forensics.py`](lab05_tag_forensics.py) | Faulty code: phase 2 arrived before phase 1 in **20/20 rounds** (15/20 with jitter), with 0/20 correct aggregations. Fixed with `probe(ANY_SOURCE, tag=phase)`: 40/40 correct. |
| 2.2 | [`lab06_scatterv_repair.py`](lab06_scatterv_repair.py) | L = 1094. Showed all three bugs: lost tail elements, `ERR_TRUNCATE`, and int64 read as double. The fixed version passes `np.array_equal` at P = 3, 5 and 7. |
| 2.3 | [`lab07_collective_sync.py`](lab07_collective_sync.py) | Rank 2 exits at **it = 11** and ranks 0, 1 and 3 hang in `allreduce` #11. The fix (`MPI.LOR`) stops all ranks at it = 11 with residual 0.049129. LAND/MAX never converge, because rank 0's residual is the constant \|sin S\| = 0.057968. |
| 3.1 | [`lab08_custom_op.py`](lab08_custom_op.py) | The custom `MPI.Op` top-12 matches the serial top-12 of 300,000 values exactly. Both the op and the datatype are freed. |
| 3.2 | [`lab09_mc_integral.py`](lab09_mc_integral.py) | I ≈ **0.1976854**, 99% CI [0.1975984, 0.1977725]. The Gauss–Legendre reference 0.1976675 lies inside it. Seeding every rank with S gives 8 identical estimates. |
| 3.3 | [`lab10_stencil_2d.py`](lab10_stencil_2d.py) | 3×2 and 3×3 tori, neighbours verified. With `/ 5.0` the global sum holds to an absolute **1.2e-10** (6 ranks) and exactly (9 ranks). The literal `0.2 *` version drifts by 1.39e-14 relative, which is exactly the rounding bias of fl(0.2) (prediction 1.388e-14). |
| 4.1 | [`lab11_derived_vector.py`](lab11_derived_vector.py) | Column 32 is sent with a `Create_vector` datatype straight from M's memory (no 8000-byte copy) and matches bit for bit. |
| 4.2 | [`lab12_comm_split.py`](lab12_comm_split.py) | Rank-mapping table. Exscan error 0.0. Inter-group checksum 1999.642410 equals the global sum. |
| 4.3 | [`lab13_mpi_io.py`](lab13_mpi_io.py) | `output_998666032.bin` is 800,000 B and every value is in the expected place. The file is deleted afterwards. |
| 4.4 | [`lab14_dynamic_pool.py`](lab14_dynamic_pool.py) | 64 tasks with a 4204× cost spread. Tasks per worker: 5/19/20/11/9, busy-time max/mean 1.19. **3.93× speed-up** on 5 workers. |

## How this setup differs from the handout

- **Windows + MS-MPI, not Linux.** `os.sched_getaffinity` does not exist on Windows, so the
  handout's psutil fallback is used. MS-MPI has no `--bind-to core`; its equivalent is
  `-affinity` (spread, one logical core per rank). `--oversubscribe` is not needed: up to 9
  ranks run on 12 logical CPUs.
- **Labs that hang on purpose (1.2, 2.3)** run in driver mode. Each probe is its own `mpiexec`
  job, with a watchdog thread inside the job and a `taskkill /F /T` fallback outside it.
- **Lab 2.2, bug 2:** a truncated `Scatterv` hung the whole job, so the buffer-size bug is shown
  with a point-to-point message of the same size, which fails cleanly with `MPI_ERR_TRUNCATE`.
- **Low free RAM** (0.3–1.7 GB, because other apps were open). Lab 3.2 samples in chunks of
  250k. The Lab 1.3 timings may contain some memory-pressure noise; the docstring says so.
- **Lab 3.3:** the handout's literal `0.2 *` stencil drifts by an absolute 1.4e-8, because 0.2 is not exact
  in binary. The script runs it and also the same stencil written as `/ 5.0`, which passes the absolute
  1e-9 check (explained in the docstring).
