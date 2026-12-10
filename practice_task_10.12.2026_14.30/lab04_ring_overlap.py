r"""Lab 1.4 - Non-blocking ring shift with latency hiding (-np 8).

Ranks form a unidirectional ring: rank r sends a float64 array of 2,000,000 elements
(16 MB, far above the 128000-byte eager limit found in Lab 1.2, so every hop uses the
rendezvous protocol) to (r+1) % size and receives from (r-1) % size with
``comm.Isend`` / ``comm.Irecv``. The initial vector of rank r is filled with
``(S % 97) + r * 0.5``. The data is passed on for exactly ``size`` hops, so every rank
gets its own original vector back; this is checked with ``np.allclose`` and with exact
equality (MPI copies bytes, so there must be zero drift).

Each hop also does an independent local computation: a power-iteration step
(``y = A @ x; x = y / ||y||``, A is 1024x1024 per rank) repeated ``REPS`` times. Three
schedules are timed (3 trials each, 8 hops per trial, time = max over ranks):
  * serialized : post Irecv/Isend -> Waitall -> compute
  * overlapped : post Irecv/Isend -> compute -> Waitall
  * overlap+Testall : as overlapped, but ``MPI.Request.Testall`` is called between compute
    chunks to drive MPI progress (MS-MPI has no asynchronous progress thread for
    shared-memory rendezvous transfers).
Two separate double buffers are used (send from ``cur``, receive into ``nxt``, swap), because
a buffer may not be read by Isend while Irecv writes into it.
BLAS threading is pinned to 1 thread per rank so that 8 ranks do not oversubscribe the 12
logical CPUs.

ANALYSIS
--------
Correctness: after 8 hops every rank holds its own starting vector again (exact equality
and ``np.allclose`` both True; the value at every hop matched the rank it came from).

Timing on this machine: communication alone 149 ms, computation alone 446 ms (8 hops).
Perfect overlap would give ~446 ms and the serialized schedule ~595 ms. All three
schedules measured ~547-549 ms, i.e. **overlap gave no speed-up here (1.00x)**:
  * plain overlapped: Waitall still takes 142 ms, as long as in the serialized version. MS-MPI
    has no background progress engine for shared-memory rendezvous transfers. Posting
    Isend/Irecv only queues the request, and the 16 MB copy starts when the rank re-enters
    the MPI library, which is in Waitall after the compute. So nothing actually overlapped.
  * overlap+Testall: calling Testall between compute chunks *does* drive the transfer;
    Waitall drops to 0.1 ms. But the total time does not drop. On a single host
    "communication" is a memcpy through the shared-memory segment, done by the same CPU
    core that runs the rank, inside Testall. The work moves from Waitall into the compute
    loop but is not hidden behind it: there is no NIC/DMA engine to do the copy in parallel.
  * the serialized time (549 ms) is below the 595 ms estimate because the standalone
    compute measurement ran first and includes warm-up; inside the trials the compute
    part is about 549 - 146 = ~403 ms.
Conclusion: Isend/Irecv overlap can only hide time that is spent *waiting* (network latency,
a peer arriving late, a DMA-capable interconnect). For intra-node transfers on MS-MPI the
copy is CPU work, so on this hardware the overlapped schedule is equal, not faster. The
communication is about 25% of the serialized time, which is the upper bound a cluster with
an offloading NIC could hide.

CAPTURED OUTPUT (pasted by run_labs.py)
---------------------------------------
<<<BEGIN CAPTURED OUTPUT>>>
$ "C:\Program Files\Microsoft MPI\Bin\mpiexec.EXE" -n 8 python lab04_ring_overlap.py
# 2026-12-10 14:51:21  (free RAM before run: 1717 MiB)
==============================================================================
Lab 1.4 ring shift, 2,000,000 float64 per rank, 8 hops, Isend/Irecv overlap
user=aiblb  host=R1  S=998666032  (0x3b866f30)
MPI: Microsoft MPI 10.1.12498.16 | mpi4py 4.1.2 | Python 3.12.0 | ranks=8
rank PIDs: r0=47184, r1=26456, r2=4448, r3=44316, r4=24212, r5=19244, r6=44820, r7=15620
==============================================================================
communication only (8 hops): 149.2 ms; computation only (8 x 40 matvec 1024x1024): 446.1 ms
ideal serialized ~ 595.3 ms, ideal overlapped ~ 446.1 ms

schedule        | trials ms       | median ms | Waitall ms (max rank) | speed-up vs serialized | all ranks recovered vector
----------------+-----------------+-----------+-----------------------+------------------------+---------------------------
serialized      | 560 / 543 / 549 | 549.1     | 145.6                 | 1.00x                  | True                      
overlapped      | 548 / 547 / 534 | 546.6     | 141.6                 | 1.00x                  | True                      
overlap+Testall | 547 / 546 / 573 | 547.5     | 0.1                   | 1.00x                  | True                      

per-rank original value after 8 hops (exact equality and np.allclose):
  r0=10.0:True, r1=10.5:True, r2=11.0:True, r3=11.5:True, r4=12.0:True, r5=12.5:True, r6=13.0:True, r7=13.5:True
# exit code: 0
<<<END CAPTURED OUTPUT>>>
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import statistics  # noqa: E402

import numpy as np  # noqa: E402
from mpi4py import MPI  # noqa: E402

from mpilab_common import S, banner, log, table  # noqa: E402

NELEM = 2_000_000
NMAT = 1024
REPS = 40       # compute chunks per hop
TRIALS = 3


def run(comm, mode, init, A, x0):
    rank, size = comm.Get_rank(), comm.Get_size()
    right, left = (rank + 1) % size, (rank - 1) % size
    cur = init.copy()
    nxt = np.empty_like(cur)
    x = x0.copy()
    hop_ok = True
    comm.Barrier()
    t0 = MPI.Wtime()
    t_wait = 0.0
    for hop in range(1, size + 1):
        reqs = [comm.Irecv(nxt, source=left, tag=hop), comm.Isend(cur, dest=right, tag=hop)]
        if mode == "serialized":
            tw = MPI.Wtime()
            MPI.Request.Waitall(reqs)
            t_wait += MPI.Wtime() - tw
        for _ in range(REPS):
            y = A @ x
            x = y / np.linalg.norm(y)
            if mode == "overlap+Testall":
                MPI.Request.Testall(reqs)
        if mode != "serialized":
            tw = MPI.Wtime()
            MPI.Request.Waitall(reqs)
            t_wait += MPI.Wtime() - tw
        # after hop h, rank r holds the vector that started on rank (r - h) % size
        expect = (S % 97) + ((rank - hop) % size) * 0.5
        hop_ok &= bool(nxt[0] == expect and nxt[-1] == expect)
        cur, nxt = nxt, cur
    dt = MPI.Wtime() - t0
    back = bool(np.allclose(cur, init)) and bool(np.array_equal(cur, init))
    return dt, t_wait, back and hop_ok, float(x[0])


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    banner(comm, f"Lab 1.4 ring shift, {NELEM:,} float64 per rank, {size} hops, Isend/Irecv overlap")
    init = np.full(NELEM, (S % 97) + rank * 0.5, dtype=np.float64)
    rng = np.random.default_rng(S + rank)
    A = rng.random((NMAT, NMAT))
    x0 = rng.random(NMAT)

    # reference costs: communication alone and computation alone (8 hops)
    comm.Barrier()
    t0 = MPI.Wtime()
    cur, nxt = init.copy(), np.empty_like(init)
    for hop in range(size):
        MPI.Request.Waitall([comm.Irecv(nxt, source=(rank - 1) % size, tag=99),
                             comm.Isend(cur, dest=(rank + 1) % size, tag=99)])
        cur, nxt = nxt, cur
    t_comm = comm.allreduce(MPI.Wtime() - t0, op=MPI.MAX)
    comm.Barrier()
    t0 = MPI.Wtime()
    x = x0.copy()
    for _ in range(size * REPS):
        y = A @ x
        x = y / np.linalg.norm(y)
    t_comp = comm.allreduce(MPI.Wtime() - t0, op=MPI.MAX)
    if rank == 0:
        log(f"communication only (8 hops): {1e3 * t_comm:.1f} ms; computation only "
            f"(8 x {REPS} matvec {NMAT}x{NMAT}): {1e3 * t_comp:.1f} ms")
        log(f"ideal serialized ~ {1e3 * (t_comm + t_comp):.1f} ms, ideal overlapped ~ "
            f"{1e3 * max(t_comm, t_comp):.1f} ms")

    results = {}
    for mode in ("serialized", "overlapped", "overlap+Testall"):
        ts, ws, oks = [], [], []
        for _ in range(TRIALS):
            dt, tw, ok, xs = run(comm, mode, init, A, x0)
            ts.append(comm.allreduce(dt, op=MPI.MAX))
            ws.append(comm.allreduce(tw, op=MPI.MAX))
            oks.append(comm.allreduce(ok, op=MPI.LAND))
        results[mode] = (ts, ws, all(oks))

    finals = comm.gather((rank, float(init[0]), results["serialized"][2]), root=0)
    if rank == 0:
        rows = []
        base = statistics.median(results["serialized"][0])
        for mode, (ts, ws, ok) in results.items():
            med = statistics.median(ts)
            rows.append([mode, " / ".join(f"{1e3 * t:.0f}" for t in ts), f"{1e3 * med:.1f}",
                         f"{1e3 * statistics.median(ws):.1f}", f"{base / med:.2f}x", ok])
        log("\n" + table(rows, ["schedule", "trials ms", "median ms", "Waitall ms (max rank)",
                                "speed-up vs serialized", "all ranks recovered vector"]))
        log("\nper-rank original value after 8 hops (exact equality and np.allclose):")
        log("  " + ", ".join(f"r{r}={v:.1f}:{ok}" for r, v, ok in finals))


if __name__ == "__main__":
    main()
