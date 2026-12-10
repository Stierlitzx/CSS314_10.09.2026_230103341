r"""Lab 2.2 - Uneven Scatterv / Gatherv displacement corruption (-np 3, 5, 7).

L = 1000 + (S % 313) elements are spread over P ranks (remainder elements one each to the
lowest ranks), every rank applies x -> sin(x) + rank, and rank 0 gathers the result.

The three bugs in the faulty snippet
  1. Element loss (counts/displs): ``counts = [L // size] * size`` and
     ``displs = [i * (L // size)]`` cover only ``size * (L // size)`` elements. The last
     ``L % size`` elements are never scattered and the matching slots of ``out_arr`` are
     never written (they keep whatever was in memory: NaN below, garbage with np.empty).
  2. Buffer sizing: ``local_buf = np.empty(L // size)`` is the same size on every rank, but a
     correct decomposition gives ``L // size + 1`` elements to the first ``L % size`` ranks.
     Fixing only the counts while keeping this buffer makes MPI fail with a truncation error
     (receive buffer smaller than the message); ``out_arr`` is also never allocated in the
     snippet (it must be a length-L float64 array on root and may be None elsewhere).
  3. Type/layout assumption: the buffer spec says ``MPI.DOUBLE`` but nothing makes
     ``global_arr`` a contiguous float64 array. If it is built like ``np.arange(L)`` (int64)
     the bytes of each int64 are read as a double (a denormal ~1e-323), so the result is
     wrong although no error is raised. The fix declares and enforces the layout
     (``np.ascontiguousarray(..., dtype=np.float64)``).

The fix: counts[r] = L // P + (1 if r < L % P else 0), displs = exclusive prefix sum of
counts, ``local_buf = np.empty(counts[rank], float64)``, float64 contiguous input and output.
The result is compared with a serial NumPy reference ``sin(x) + owner`` (owner = the rank
that holds each element under the same rule) using ``np.array_equal`` - zero tolerance.

ANALYSIS
--------
L = 1094 for this machine's S, so L % P = 2, 4, 2 for P = 3, 5, 7.

Bug 1 observed: the faulty run silently leaves the last L % P output slots unwritten (NaN
sentinel): [1092, 1093] for P = 3 and 7, [1090..1093] for P = 5. There is no error at all.
A few written slots are also wrong (3, 10, 11 of them) because the faulty map moves the
rank boundaries, so those elements get "+ rank" from the wrong rank.

Bug 2 observed: with corrected counts but the snippet's ``np.empty(L // size)`` buffer,
rank 1 (which must receive L // P + 1 elements) gets ``MPI_ERR_TRUNCATE``: "2920 bytes
received but buffer size is 2912" for P = 3. The first version of this script triggered the
mismatch inside Scatterv itself, and the whole job hung (an error in one rank's part of a
collective leaves the others waiting). The demonstration therefore uses a point-to-point
message of the identical size, which fails cleanly.

Bug 3 observed: ``np.arange(L)`` is int64. Declared as ``MPI.DOUBLE``, the integer 5 is read
as the double 2.47e-323, so sin(x) + rank is computed on denormals: 1091 of 1092 written
values are wrong (only element 0, all-zero bits, survives). Again no error: MPI trusts the
datatype in the buffer spec and does not check the NumPy dtype.

Fixed version: counts are L // P or L // P + 1 (the extra element goes to the lowest
ranks), displs are the exclusive prefix sum, the sum of counts is L, the receive buffer is
counts[rank] long, and the input is forced to contiguous float64. ``np.array_equal`` with
the serial reference is True (max |diff| = 0.0) for P = 3, 5 and 7, for float input and for
the int64 input after conversion. Exact equality is valid because every element goes
through the same ``np.sin`` and one addition of a small integer in both paths.

CAPTURED OUTPUT (pasted by run_labs.py)
---------------------------------------
<<<BEGIN CAPTURED OUTPUT>>>
$ "C:\Program Files\Microsoft MPI\Bin\mpiexec.EXE" -n 3 python lab06_scatterv_repair.py
# 2026-12-10 15:00:17  (free RAM before run: 699 MiB)
==============================================================================
Lab 2.2 Scatterv/Gatherv repair, L = 1000 + S % 313 = 1094, P = 3
user=aiblb  host=R1  S=998666032  (0x3b866f30)
MPI: Microsoft MPI 10.1.12498.16 | mpi4py 4.1.2 | Python 3.12.0 | ranks=3
rank PIDs: r0=44656, r1=41772, r2=32156
==============================================================================
[faulty, float64 input] L % P = 2 -> 2 output slots never written: indices [1092, 1093]
  written slots equal to the correct result: 1089/1092 (owner shift: element i belongs to rank floor(i / 364) in the faulty map)
[faulty buffer size with corrected counts] counts=[365, 365, 364], local_buf size L//P=364
  rank 1: message of 365 doubles into local_buf of 364 -> MPI.Exception class=14 (MPI.ERR_TRUNCATE=14): Message truncated, error stack:
MPI_Recv(buf=0x000001FBD776C4E0, count=364, MPI_DOUBLE, src=0, tag=22, MPI_COMM_WORLD, status=0x0000000000000001) failed
Message from rank 0 and tag 22 truncated; 2920 bytes received but buffer size is 2912
[faulty, int64 input np.arange(L) sent as MPI.DOUBLE] dtype=int64, element 5 reinterpreted as double = 2.470e-323
  out[5]=np.float64(2.5e-323) vs correct sin(5.0)+0=np.float64(-0.9589242746631385); wrong values among written slots: 1091/1092

[fixed]
rank | count | displ | last index
-----+-------+-------+-----------
0    | 365   | 0     | 364       
1    | 365   | 365   | 729       
2    | 364   | 730   | 1093      
sum(counts) = 1094 == L = 1094: True
np.array_equal(parallel, serial reference) float64 input: True; int64 input after ascontiguousarray(float64): True; max |diff| = 0.0
ZERO-TOLERANCE ASSERT PASSED for P = 3
# exit code: 0

$ "C:\Program Files\Microsoft MPI\Bin\mpiexec.EXE" -n 5 python lab06_scatterv_repair.py
# 2026-12-10 15:00:18  (free RAM before run: 563 MiB)
==============================================================================
Lab 2.2 Scatterv/Gatherv repair, L = 1000 + S % 313 = 1094, P = 5
user=aiblb  host=R1  S=998666032  (0x3b866f30)
MPI: Microsoft MPI 10.1.12498.16 | mpi4py 4.1.2 | Python 3.12.0 | ranks=5
rank PIDs: r0=45372, r1=24736, r2=36724, r3=43672, r4=41488
==============================================================================
[faulty, float64 input] L % P = 4 -> 4 output slots never written: indices [1090, 1091, 1092, 1093]
  written slots equal to the correct result: 1080/1090 (owner shift: element i belongs to rank floor(i / 218) in the faulty map)
[faulty buffer size with corrected counts] counts=[219, 219, 219, 219, 218], local_buf size L//P=218
  rank 1: message of 219 doubles into local_buf of 218 -> MPI.Exception class=14 (MPI.ERR_TRUNCATE=14): Message truncated, error stack:
MPI_Recv(buf=0x00000263D2D6AD10, count=218, MPI_DOUBLE, src=0, tag=22, MPI_COMM_WORLD, status=0x0000000000000001) failed
Message from rank 0 and tag 22 truncated; 1752 bytes received but buffer size is 1744
[faulty, int64 input np.arange(L) sent as MPI.DOUBLE] dtype=int64, element 5 reinterpreted as double = 2.470e-323
  out[5]=np.float64(2.5e-323) vs correct sin(5.0)+0=np.float64(-0.9589242746631385); wrong values among written slots: 1089/1090

[fixed]
rank | count | displ | last index
-----+-------+-------+-----------
0    | 219   | 0     | 218       
1    | 219   | 219   | 437       
2    | 219   | 438   | 656       
3    | 219   | 657   | 875       
4    | 218   | 876   | 1093      
sum(counts) = 1094 == L = 1094: True
np.array_equal(parallel, serial reference) float64 input: True; int64 input after ascontiguousarray(float64): True; max |diff| = 0.0
ZERO-TOLERANCE ASSERT PASSED for P = 5
# exit code: 0

$ "C:\Program Files\Microsoft MPI\Bin\mpiexec.EXE" -n 7 python lab06_scatterv_repair.py
# 2026-12-10 15:00:18  (free RAM before run: 568 MiB)
==============================================================================
Lab 2.2 Scatterv/Gatherv repair, L = 1000 + S % 313 = 1094, P = 7
user=aiblb  host=R1  S=998666032  (0x3b866f30)
MPI: Microsoft MPI 10.1.12498.16 | mpi4py 4.1.2 | Python 3.12.0 | ranks=7
rank PIDs: r0=35128, r1=30384, r2=39080, r3=27920, r4=5144, r5=824, r6=28300
==============================================================================
[faulty, float64 input] L % P = 2 -> 2 output slots never written: indices [1092, 1093]
  written slots equal to the correct result: 1081/1092 (owner shift: element i belongs to rank floor(i / 156) in the faulty map)
[faulty buffer size with corrected counts] counts=[157, 157, 156, 156, 156, 156, 156], local_buf size L//P=156
  rank 1: message of 157 doubles into local_buf of 156 -> MPI.Exception class=14 (MPI.ERR_TRUNCATE=14): Message truncated, error stack:
MPI_Recv(buf=0x0000016AB1722C30, count=156, MPI_DOUBLE, src=0, tag=22, MPI_COMM_WORLD, status=0x0000000000000001) failed
Message from rank 0 and tag 22 truncated; 1256 bytes received but buffer size is 1248
[faulty, int64 input np.arange(L) sent as MPI.DOUBLE] dtype=int64, element 5 reinterpreted as double = 2.470e-323
  out[5]=np.float64(2.5e-323) vs correct sin(5.0)+0=np.float64(-0.9589242746631385); wrong values among written slots: 1091/1092

[fixed]
rank | count | displ | last index
-----+-------+-------+-----------
0    | 157   | 0     | 156       
1    | 157   | 157   | 313       
2    | 156   | 314   | 469       
3    | 156   | 470   | 625       
4    | 156   | 626   | 781       
5    | 156   | 782   | 937       
6    | 156   | 938   | 1093      
sum(counts) = 1094 == L = 1094: True
np.array_equal(parallel, serial reference) float64 input: True; int64 input after ascontiguousarray(float64): True; max |diff| = 0.0
ZERO-TOLERANCE ASSERT PASSED for P = 7
# exit code: 0
<<<END CAPTURED OUTPUT>>>
"""
import numpy as np
from mpi4py import MPI

from mpilab_common import S, banner, log, table


def faulty(comm, L, global_arr):
    rank, size = comm.Get_rank(), comm.Get_size()
    out_arr = np.full(L, np.nan) if rank == 0 else None
    # ---- FAULTY SNIPPET (as given) ----
    counts = [L // size] * size
    displs = [i * (L // size) for i in range(size)]
    local_buf = np.empty(L // size, dtype=np.float64)
    comm.Scatterv([global_arr, counts, displs, MPI.DOUBLE], local_buf, root=0)
    local_buf = np.sin(local_buf) + rank
    comm.Gatherv(local_buf, [out_arr, counts, displs, MPI.DOUBLE], root=0)
    # -----------------------------------
    return out_arr


def split(L, P):
    counts = [L // P + (1 if r < L % P else 0) for r in range(P)]
    displs = [sum(counts[:r]) for r in range(P)]
    return counts, displs


def fixed(comm, L, global_arr):
    rank, size = comm.Get_rank(), comm.Get_size()
    counts, displs = split(L, size)
    if rank == 0:
        global_arr = np.ascontiguousarray(global_arr, dtype=np.float64)
        out_arr = np.empty(L, dtype=np.float64)
    else:
        global_arr = out_arr = None
    local_buf = np.empty(counts[rank], dtype=np.float64)
    comm.Scatterv([global_arr, counts, displs, MPI.DOUBLE], local_buf, root=0)
    local_buf = np.sin(local_buf) + rank
    comm.Gatherv(local_buf, [out_arr, counts, displs, MPI.DOUBLE], root=0)
    return out_arr, counts, displs


def reference(x, P):
    counts, _ = split(len(x), P)
    owner = np.repeat(np.arange(P), counts)
    return np.sin(x) + owner


def main():
    comm = MPI.COMM_WORLD
    rank, P = comm.Get_rank(), comm.Get_size()
    L = 1000 + (S % 313)
    banner(comm, f"Lab 2.2 Scatterv/Gatherv repair, L = 1000 + S % 313 = {L}, P = {P}")
    x = np.random.default_rng(S).uniform(-10, 10, L) if rank == 0 else None
    ref = reference(x, P) if rank == 0 else None

    # --- bug 1: element loss
    out = faulty(comm, L, x)
    if rank == 0:
        lost = np.flatnonzero(np.isnan(out))
        good = ~np.isnan(out)
        log(f"[faulty, float64 input] L % P = {L % P} -> {len(lost)} output slots never written: "
            f"indices {lost.tolist()}")
        log(f"  written slots equal to the correct result: {int((out[good] == ref[good]).sum())}/{int(good.sum())}"
            f" (owner shift: element i belongs to rank floor(i / {L // P}) in the faulty map)")

    # --- bug 2: buffer sizing - correct counts, but the snippet's fixed-size local buffer.
    # An error inside a collective cannot be recovered portably (in a first attempt here the
    # truncated Scatterv left the job hung), so the same message/buffer mismatch is shown
    # with a point-to-point message of exactly the size Scatterv would deliver to rank 1.
    counts, displs = split(L, P)
    if rank == 0:
        log(f"[faulty buffer size with corrected counts] counts={counts}, local_buf size L//P={L // P}")
        comm.Send(x[displs[1]:displs[1] + counts[1]], dest=1, tag=22)
    elif rank == 1:
        local_buf = np.empty(L // P, dtype=np.float64)
        try:
            comm.Recv(local_buf, source=0, tag=22)
            err = "no error"
        except MPI.Exception as e:
            err = f"MPI.Exception class={e.Get_error_class()} (MPI.ERR_TRUNCATE={MPI.ERR_TRUNCATE}): " \
                  f"{e.Get_error_string().strip()}"
        log(f"  rank 1: message of {counts[1]} doubles into local_buf of {L // P} -> {err}")
    comm.Barrier()

    # --- bug 3: type/layout - integer input declared as MPI.DOUBLE
    xi = np.arange(L) if rank == 0 else None
    out_i = faulty(comm, L, xi)
    if rank == 0:
        ok_i = ~np.isnan(out_i)
        want_i = reference(np.arange(L, dtype=np.float64), P)
        log(f"[faulty, int64 input np.arange(L) sent as MPI.DOUBLE] dtype={xi.dtype}, "
            f"element 5 reinterpreted as double = {xi[5:6].view(np.float64)[0]:.3e}")
        log(f"  out[5]={out_i[5]!r} vs correct sin(5.0)+0={want_i[5]!r}; wrong values among written slots: "
            f"{int((out_i[ok_i] != want_i[ok_i]).sum())}/{int(ok_i.sum())}")

    # --- fixed version
    out_f, counts, displs = fixed(comm, L, x)
    out_fi, _, _ = fixed(comm, L, xi)
    if rank == 0:
        log("\n[fixed]")
        log(table([[r, counts[r], displs[r], displs[r] + counts[r] - 1] for r in range(P)],
                  ["rank", "count", "displ", "last index"]))
        exact = np.array_equal(out_f, ref)
        exact_i = np.array_equal(out_fi, reference(np.arange(L, dtype=np.float64), P))
        log(f"sum(counts) = {sum(counts)} == L = {L}: {sum(counts) == L}")
        log(f"np.array_equal(parallel, serial reference) float64 input: {exact}; "
            f"int64 input after ascontiguousarray(float64): {exact_i}; max |diff| = "
            f"{np.max(np.abs(out_f - ref))}")
        assert sum(counts) == L and exact and exact_i, "zero-tolerance verification failed"
        log(f"ZERO-TOLERANCE ASSERT PASSED for P = {P}")


if __name__ == "__main__":
    main()
