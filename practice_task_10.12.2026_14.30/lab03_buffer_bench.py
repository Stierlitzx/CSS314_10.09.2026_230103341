r"""Lab 1.3 - Pickle serialization overhead vs direct buffer protocol (-np 4).

Rank 0 builds a (4096, 4096) float64 matrix (128 MiB) from ``default_rng(S)`` and it is
broadcast 2 warm-up + 15 timed times with
  (a) ``comm.bcast(M)``  - lowercase: pickle on root, raw bytes over MPI, unpickle on every
      receiver (one extra full copy on each side plus the pickle framing);
  (b) ``comm.Bcast(M)``  - uppercase: the NumPy buffer's address/size/dtype go straight to
      MPI_Bcast; receivers write into a pre-allocated array.
Each iteration is fenced by a Barrier and timed with ``MPI.Wtime()``; the reported time is
the MAX over ranks (a broadcast is finished only when the slowest rank has the data).

Memory-layout part: ``M[:, ::2]`` is a strided view (strides (32768, 16)) and is not
contiguous. Passing it to ``comm.Bcast`` is attempted on every rank and the exact
exception is printed. The fix (``np.ascontiguousarray``) is then verified. As an extra,
``M.T`` (F-contiguous, *accepted* by the buffer protocol) shows the silent variant of the
same layout bug.

ANALYSIS
--------
Timing (median of 15, max over 4 ranks): pickle ``bcast`` 222 ms vs buffer ``Bcast`` 57 ms,
3.9x faster, 0.56 vs 2.20 GiB/s for 128 MiB. The difference is memory traffic: ``bcast``
pickles the whole array into a new 128 MiB bytes object on root, MPI moves it, and every
receiver allocates a new 128 MiB array and unpickles (copies) into it. ``Bcast`` moves the
bytes once, root buffer -> MS-MPI shared-memory segment -> receiver's pre-allocated array,
with no Python-level allocation. Both results were verified on all ranks. Caveat: only
~300 MiB of RAM was free during the run (PyCharm, Notion, etc. open), and the slow upward
creep of the Bcast times (48 -> 75 ms) looks like memory pressure; absolute numbers would be
somewhat better on an idle machine, but the ratio is far larger than that noise.

Layout error: ``M[:, ::2]`` keeps every second column. In C order each row is contiguous,
so the view has strides (32768, 16): 16 bytes between kept elements, i.e. a gap of one
double after every element. It is neither C- nor F-contiguous, so it cannot be described as
(pointer, count, MPI.DOUBLE). mpi4py refuses it before calling MPI, on every rank:
``BufferError: dlpack: buffer is not contiguous`` (mpi4py 4.x asks for the buffer through
DLPack/the buffer protocol with a contiguity requirement). Nothing is sent and no rank hangs,
because every rank fails in the same place. Fix: ``np.ascontiguousarray(M[:, ::2])`` on root
(29 ms extra copy for 64 MiB) plus a contiguous (4096, 2048) receive buffer, verified equal
on all ranks. (Lab 4.1 removes that copy with an MPI vector datatype.)

Silent trap: ``M.T`` is F-contiguous, so the buffer protocol accepts it without error and
MPI sends the bytes in memory order. A receiver that allocates a normal C-order (4096, 4096)
array receives M, not M.T: received[0,1] = M[0,1] = 0.568688, while M.T[0,1] = 0.906321.
The buffer protocol transfers bytes, not shape or order; the receiver has to agree on them.

CAPTURED OUTPUT (pasted by run_labs.py)
---------------------------------------
<<<BEGIN CAPTURED OUTPUT>>>
$ "C:\Program Files\Microsoft MPI\Bin\mpiexec.EXE" -n 4 python lab03_buffer_bench.py
# 2026-12-10 14:50:23  (free RAM before run: 636 MiB)
==============================================================================
Lab 1.3 pickle (bcast) vs buffer protocol (Bcast), 4096x4096 float64
user=aiblb  host=R1  S=998666032  (0x3b866f30)
MPI: Microsoft MPI 10.1.12498.16 | mpi4py 4.1.2 | Python 3.12.0 | ranks=4
rank PIDs: r0=7684, r1=44196, r2=25872, r3=29464
==============================================================================
matrix (4096, 4096) float64 = 128 MiB, sum=8388562.116240; free RAM 305 MiB

per-iteration times (ms, max over ranks):
  bcast : 219 212 212 215 195 221 223 226 215 225 222 237 229 271 240
  Bcast : 49 51 48 49 52 55 57 54 59 64 60 67 75 72 64

method              | min ms | median ms | mean ms | max ms | GiB/s @median
--------------------+--------+-----------+---------+--------+--------------
comm.bcast (pickle) | 195.4  | 222.4     | 224.2   | 270.8  | 0.56         
comm.Bcast (buffer) | 48.3   | 56.9      | 58.5    | 75.4   | 2.20         
speed-up Bcast vs bcast (median): 3.91x
data verified on all ranks: bcast=True  Bcast=True

--- non-contiguous column slice M[:, ::2] passed directly to comm.Bcast ---
view shape=(4096, 2048) strides=(32768, 16) C_CONTIGUOUS=False F_CONTIGUOUS=False OWNDATA=False
  rank 0: builtins.BufferError: dlpack: buffer is not contiguous
  rank 1: builtins.BufferError: dlpack: buffer is not contiguous
  rank 2: builtins.BufferError: dlpack: buffer is not contiguous
  rank 3: builtins.BufferError: dlpack: buffer is not contiguous
fix: np.ascontiguousarray copy 29.2 ms + Bcast 60.4 ms (64 MiB); received == M[:, ::2] on all ranks: True

--- silent layout trap: M.T (F-contiguous) is accepted by the buffer protocol ---
M.T flags: C_CONTIGUOUS=False F_CONTIGUOUS=True
rank 1 received[0,1]=0.568688; M.T[0,1]=0.906321; M[0,1]=0.568688 -> receiver got M (memory order), not M.T: True
# exit code: 0
<<<END CAPTURED OUTPUT>>>
"""
import statistics

import numpy as np
import psutil
from mpi4py import MPI

from mpilab_common import S, banner, log, table

SHAPE = (4096, 4096)
WARMUP, ITERS = 2, 15


def timed(comm, fn):
    comm.Barrier()
    t0 = MPI.Wtime()
    out = fn()
    dt = MPI.Wtime() - t0
    return comm.allreduce(dt, op=MPI.MAX), out


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    banner(comm, "Lab 1.3 pickle (bcast) vs buffer protocol (Bcast), 4096x4096 float64")
    M = np.random.default_rng(S).random(SHAPE) if rank == 0 else None
    nbytes = SHAPE[0] * SHAPE[1] * 8
    if rank == 0:
        log(f"matrix {SHAPE} float64 = {nbytes / 2**20:.0f} MiB, sum={M.sum():.6f}; "
            f"free RAM {psutil.virtual_memory().available / 2**20:.0f} MiB")

    # (a) lowercase bcast (pickle)
    t_pickle = []
    for i in range(WARMUP + ITERS):
        dt, got = timed(comm, lambda: comm.bcast(M, root=0))
        if i == WARMUP:
            ok_a = comm.allreduce(bool(np.array_equal(got, comm.bcast(M, root=0))), op=MPI.LAND)
        del got
        if i >= WARMUP:
            t_pickle.append(dt)

    # (b) uppercase Bcast (buffer protocol)
    buf = M if rank == 0 else np.empty(SHAPE, dtype=np.float64)
    t_buf = []
    for i in range(WARMUP + ITERS):
        dt, _ = timed(comm, lambda: comm.Bcast(buf, root=0))
        if i >= WARMUP:
            t_buf.append(dt)
    ref = comm.bcast(float(M.sum()) if rank == 0 else None, root=0)
    ok_b = comm.allreduce(bool(buf.sum() == ref), op=MPI.LAND)

    if rank == 0:
        def row(name, ts):
            med = statistics.median(ts)
            return [name, f"{1e3 * min(ts):.1f}", f"{1e3 * med:.1f}", f"{1e3 * statistics.mean(ts):.1f}",
                    f"{1e3 * max(ts):.1f}", f"{nbytes / med / 2**30:.2f}"]
        log("\nper-iteration times (ms, max over ranks):")
        log("  bcast : " + " ".join(f"{1e3 * t:.0f}" for t in t_pickle))
        log("  Bcast : " + " ".join(f"{1e3 * t:.0f}" for t in t_buf))
        log("\n" + table([row("comm.bcast (pickle)", t_pickle), row("comm.Bcast (buffer)", t_buf)],
                         ["method", "min ms", "median ms", "mean ms", "max ms", "GiB/s @median"]))
        log(f"speed-up Bcast vs bcast (median): {statistics.median(t_pickle) / statistics.median(t_buf):.2f}x")
        log(f"data verified on all ranks: bcast={ok_a}  Bcast={ok_b}")

    # ---------------- non-contiguous slice
    if rank == 0:
        log("\n--- non-contiguous column slice M[:, ::2] passed directly to comm.Bcast ---")
    src = M if rank == 0 else np.zeros(SHAPE)
    view = src[:, ::2]
    if rank == 0:
        log(f"view shape={view.shape} strides={view.strides} C_CONTIGUOUS={view.flags.c_contiguous} "
            f"F_CONTIGUOUS={view.flags.f_contiguous} OWNDATA={view.flags.owndata}")
    try:
        comm.Bcast(view, root=0)
        err = "no exception"
    except Exception as e:  # noqa: BLE001 - we want to show whatever mpi4py raises
        err = f"{type(e).__module__}.{type(e).__name__}: {e}"
    errs = comm.gather(err, root=0)
    if rank == 0:
        for r, e in enumerate(errs):
            log(f"  rank {r}: {e}")

    # fix: contiguous copy on root, contiguous receive buffer elsewhere
    dt_copy = 0.0
    if rank == 0:
        t0 = MPI.Wtime()
        fixed = np.ascontiguousarray(view)
        dt_copy = MPI.Wtime() - t0
    else:
        fixed = np.empty((SHAPE[0], SHAPE[1] // 2), dtype=np.float64)
    dt, _ = timed(comm, lambda: comm.Bcast(fixed, root=0))
    want = comm.bcast(float(M[:, ::2].sum()) if rank == 0 else None, root=0)
    ok = comm.allreduce(bool(fixed.sum() == want), op=MPI.LAND)
    if rank == 0:
        log(f"fix: np.ascontiguousarray copy {1e3 * dt_copy:.1f} ms + Bcast {1e3 * dt:.1f} ms "
            f"(64 MiB); received == M[:, ::2] on all ranks: {ok}")

    # silent variant: F-contiguous transpose is accepted, layout information is lost
    tview = src.T
    recv = tview if rank == 0 else np.empty(SHAPE, dtype=np.float64)  # receiver assumes C order
    comm.Bcast(recv, root=0)
    if rank == 0:
        log("\n--- silent layout trap: M.T (F-contiguous) is accepted by the buffer protocol ---")
        log(f"M.T flags: C_CONTIGUOUS={tview.flags.c_contiguous} F_CONTIGUOUS={tview.flags.f_contiguous}")
    chk = comm.bcast((float(M[0, 1]), float(M.T[0, 1])) if rank == 0 else None, root=0)
    if rank == 1:
        log(f"rank 1 received[0,1]={recv[0, 1]:.6f}; M.T[0,1]={chk[1]:.6f}; M[0,1]={chk[0]:.6f} -> "
            f"receiver got M (memory order), not M.T: {recv[0, 1] == chk[0] and recv[0, 1] != chk[1]}")


if __name__ == "__main__":
    main()
