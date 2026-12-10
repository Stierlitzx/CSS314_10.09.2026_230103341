r"""Lab 4.1 - Strided column extraction with an MPI derived vector datatype (-np 2).

Rank 0 owns a (1000, 1000) C-order float64 matrix from ``default_rng(S)``. Column
``c = S % 1000`` is a strided sequence in memory: element (i, c) is at byte
8 * (1000 * i + c). The datatype

    col = MPI.DOUBLE.Create_vector(count=1000, blocklength=1, stride=1000); col.Commit()

describes exactly that pattern (1000 blocks of 1 double, 1000 doubles apart). Rank 0 sends
``[M.reshape(-1)[c:], 1, col]``. ``M.reshape(-1)[c:]`` is a *view* that starts at element
(0, c) (``np.shares_memory`` with M is True, OWNDATA False), so MPI walks M's own memory and
no intermediate column copy is created. ``tracemalloc`` (NumPy reports its allocations to
it) measures the Python/NumPy memory allocated during the Send to show this.
Rank 1 receives into a contiguous ``np.empty(1000)``, rebuilds M from S, and compares the
raw bytes with column c (bit-for-bit). Finally ``col.Free()``.

ANALYSIS
--------
c = S % 1000 = 32. The committed vector type has size 8000 bytes (the 1000 doubles that
are actually sent) and an extent of 7,992,008 bytes = (999*1000 + 1)*8: it spans from
element (0, 32) to element (999, 32). The send buffer is a view that begins 256 bytes
(= 32 doubles) into M, shares memory with M and owns no data, and it is long enough for
that extent. During the Send only 128 bytes of new Python-level memory were allocated
(mpi4py's small buffer-descriptor object). A copied column would have been 8000 bytes, so
no intermediate slice copy exists: MS-MPI packs the strided doubles itself, straight from
M's memory. Rank 1 received a contiguous 1000-element array whose bytes equal column 32 of
the matrix rebuilt from S (identical SHA-256 5e3e6f87...800d on both sides). ``col.Free()``
left MPI.DATATYPE_NULL on both ranks.

CAPTURED OUTPUT (pasted by run_labs.py)
---------------------------------------
<<<BEGIN CAPTURED OUTPUT>>>
$ "C:\Program Files\Microsoft MPI\Bin\mpiexec.EXE" -n 2 python lab11_derived_vector.py
# 2026-12-10 15:04:57  (free RAM before run: 301 MiB)
==============================================================================
Lab 4.1 zero-copy strided column transfer with Create_vector
user=aiblb  host=R1  S=998666032  (0x3b866f30)
MPI: Microsoft MPI 10.1.12498.16 | mpi4py 4.1.2 | Python 3.12.0 | ranks=2
rank PIDs: r0=47852, r1=16520
==============================================================================
column index c = S % 1000 = 32
vector datatype: size = 8000 bytes (1000 doubles), lower bound = 0, extent = 7992008 bytes (= (999*1000 + 1) * 8 = 7992008)
send buffer: view of M starting at element (0,32); np.shares_memory(view, M) = True; OWNDATA = False; byte offset into M = 256; elements available 999968 >= extent/8 999001: True
comm.Send with the vector type: 667.3 us; new Python/NumPy allocations during the send: 128 bytes (a copied column would be 8000 bytes)
for comparison, M[:, c] is a strided view: C_CONTIGUOUS = False (would need ascontiguousarray -> 8000-byte copy, Lab 1.3)
sha256 of column c on rank 0: 5e3e6f8760f02e8e4610dd52742a7ef32d61b4d8726f1cc0e6af17947aa9800d
rank 1 received 1000 doubles into a contiguous buffer; first 3 = [0.76942129 0.55557148 0.96937936]
sha256 of received column : 5e3e6f8760f02e8e4610dd52742a7ef32d61b4d8726f1cc0e6af17947aa9800d
bit-for-bit equal to column 32 of the matrix rebuilt from S: True; array_equal: True
col.Free() on both ranks, handle is MPI.DATATYPE_NULL: True
# exit code: 0
<<<END CAPTURED OUTPUT>>>
"""
import hashlib
import tracemalloc

import numpy as np
from mpi4py import MPI

from mpilab_common import S, banner, log

ROWS = COLS = 1000


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    banner(comm, "Lab 4.1 zero-copy strided column transfer with Create_vector")
    c = S % COLS
    col = MPI.DOUBLE.Create_vector(count=ROWS, blocklength=1, stride=COLS)
    col.Commit()
    lb, extent = col.Get_extent()
    if rank == 0:
        log(f"column index c = S % 1000 = {c}")
        log(f"vector datatype: size = {col.Get_size()} bytes (1000 doubles), lower bound = {lb}, "
            f"extent = {extent} bytes (= (999*1000 + 1) * 8 = {(999 * 1000 + 1) * 8})")
        M = np.random.default_rng(S).random((ROWS, COLS))
        start = M.reshape(-1)[c:]
        log(f"send buffer: view of M starting at element (0,{c}); np.shares_memory(view, M) = "
            f"{np.shares_memory(start, M)}; OWNDATA = {start.flags.owndata}; "
            f"byte offset into M = {start.__array_interface__['data'][0] - M.__array_interface__['data'][0]}"
            f"; elements available {start.size} >= extent/8 {extent // 8}: {start.size >= extent // 8}")
        tracemalloc.start()
        snap0 = tracemalloc.take_snapshot()
        t0 = MPI.Wtime()
        comm.Send([start, 1, col], dest=1, tag=41)
        dt = MPI.Wtime() - t0
        snap1 = tracemalloc.take_snapshot()
        tracemalloc.stop()
        grew = sum(s.size_diff for s in snap1.compare_to(snap0, "filename") if s.size_diff > 0
                   and "tracemalloc" not in str(s.traceback))
        log(f"comm.Send with the vector type: {1e6 * dt:.1f} us; new Python/NumPy allocations during "
            f"the send: {grew} bytes (a copied column would be 8000 bytes)")
        log(f"for comparison, M[:, c] is a strided view: C_CONTIGUOUS = {M[:, c].flags.c_contiguous} "
            f"(would need ascontiguousarray -> 8000-byte copy, Lab 1.3)")
        log(f"sha256 of column c on rank 0: {hashlib.sha256(M[:, c].tobytes()).hexdigest()}")
    else:
        recv = np.empty(ROWS, dtype=np.float64)
        comm.Recv(recv, source=0, tag=41)
        ref = np.ascontiguousarray(np.random.default_rng(S).random((ROWS, COLS))[:, c])
        same = recv.tobytes() == ref.tobytes()
        log(f"rank 1 received {recv.size} doubles into a contiguous buffer; first 3 = {recv[:3]}")
        log(f"sha256 of received column : {hashlib.sha256(recv.tobytes()).hexdigest()}")
        log(f"bit-for-bit equal to column {c} of the matrix rebuilt from S: {same}; "
            f"array_equal: {np.array_equal(recv, ref)}")
        assert same
    comm.Barrier()
    col.Free()
    ok = comm.allreduce(col == MPI.DATATYPE_NULL, op=MPI.LAND)
    if rank == 0:
        log(f"col.Free() on both ranks, handle is MPI.DATATYPE_NULL: {ok}")


if __name__ == "__main__":
    main()
