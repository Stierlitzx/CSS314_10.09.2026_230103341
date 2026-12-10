r"""Lab 4.3 - Parallel binary file I/O with collective file views (-np 4).

All 4 ranks write ONE shared file ``output_<S>.bin``:
    rank r: local_arr[k] = S + r * 100_000 + k,  k = 0..24_999  (int64)
    fh = MPI.File.Open(comm, name, MODE_CREATE | MODE_WRONLY)
    fh.Set_view(disp=r * 25_000 * 8, etype=MPI.INT64_T, filetype=MPI.INT64_T)
    fh.Write_all(local_arr)        # collective write
    fh.Close()
``disp`` is in bytes and moves each rank's view to its own 200,000-byte slice. Inside the
view, offsets count int64 elements. After Close and a Barrier, rank 0 reads the file with
plain ``np.fromfile`` (no MPI). It checks the size (exactly 800,000 bytes, no holes and no
overlap), that the 4 blocks are back to back in rank order, that every value is exactly
the expected one, and that the sequence is strictly increasing. Then it deletes the file.

ANALYSIS
--------
The single shared file ``output_998666032.bin`` is exactly 800,000 bytes = 4 x 25,000 x 8, so
the four views have no gaps and no overlaps. ``np.fromfile`` reads 100,000 int64 values that
are element-for-element equal to the expected layout: rank 0's block is S..S+24999 at
bytes 0-199,999, rank 1's block S+100000.. at 200,000, and so on. The sequence is strictly
increasing: +1 inside a block, +75,001 at each block boundary. So "contiguous" holds for
the file layout (blocks back to back in rank order), while the *values* jump between
blocks, as the formula S + r*100000 + k says. Each Write_all took about 1 ms. The file was
deleted after the check (exists: False). Nothing in this check uses MPI, so it is an
independent check of the collective write. MS-MPI's ROMIO-based MPI-IO wrote the views
correctly on NTFS.

CAPTURED OUTPUT (pasted by run_labs.py)
---------------------------------------
<<<BEGIN CAPTURED OUTPUT>>>
$ "C:\Program Files\Microsoft MPI\Bin\mpiexec.EXE" -n 4 python lab13_mpi_io.py
# 2026-12-10 15:05:00  (free RAM before run: 703 MiB)
==============================================================================
Lab 4.3 MPI-IO collective write with file views
user=aiblb  host=R1  S=998666032  (0x3b866f30)
MPI: Microsoft MPI 10.1.12498.16 | mpi4py 4.1.2 | Python 3.12.0 | ranks=4
rank PIDs: r0=41812, r1=32804, r2=42476, r3=25160
==============================================================================
rank | view disp (bytes) | first value | last value | Write_all ms
-----+-------------------+-------------+------------+-------------
0    | 0                 | 998666032   | 998691031  | 0.81        
1    | 200000            | 998766032   | 998791031  | 0.93        
2    | 400000            | 998866032   | 998891031  | 1.42        
3    | 600000            | 998966032   | 998991031  | 1.34        

file output_998666032.bin: 800000 bytes (expected 800000); np.fromfile read 100,000 int64
sha256 = 59f968b79adef98591766a6e650a1b08275709380e6a114269fec6081d14f3ce
block boundaries in rank order: True; strictly increasing: True; element-wise equal to expected layout: True
steps inside a block are +1, at each block boundary +75001 (= 100,000 - 24,999)
verified and deleted; file still exists: False
# exit code: 0
<<<END CAPTURED OUTPUT>>>
"""
import hashlib
import os

import numpy as np
from mpi4py import MPI

from mpilab_common import S, banner, log, table

NLOC = 25_000


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    banner(comm, "Lab 4.3 MPI-IO collective write with file views")
    fname = f"output_{S}.bin"
    if rank == 0 and os.path.exists(fname):
        os.remove(fname)                    # never verify a stale file from an older run
    comm.Barrier()

    local = S + rank * 100_000 + np.arange(NLOC, dtype=np.int64)
    fh = MPI.File.Open(comm, fname, MPI.MODE_CREATE | MPI.MODE_WRONLY)
    disp = rank * NLOC * 8
    fh.Set_view(disp=disp, etype=MPI.INT64_T, filetype=MPI.INT64_T)
    t0 = MPI.Wtime()
    fh.Write_all(local)
    dt = MPI.Wtime() - t0
    fh.Close()
    info = comm.gather((rank, disp, int(local[0]), int(local[-1]), dt), root=0)
    comm.Barrier()

    if rank == 0:
        log(table([[r, d, a, b, f"{1e3 * t:.2f}"] for r, d, a, b, t in info],
                  ["rank", "view disp (bytes)", "first value", "last value", "Write_all ms"]))
        nbytes = os.path.getsize(fname)
        data = np.fromfile(fname, dtype=np.int64)
        expect = np.concatenate([S + r * 100_000 + np.arange(NLOC, dtype=np.int64) for r in range(size)])
        blocks_ok = all(data[r * NLOC] == S + r * 100_000 and data[(r + 1) * NLOC - 1] == S + r * 100_000 + NLOC - 1
                        for r in range(size))
        increasing = bool(np.all(np.diff(data) > 0))
        exact = bool(np.array_equal(data, expect))
        log(f"\nfile {fname}: {nbytes} bytes (expected {size * NLOC * 8}); np.fromfile read {data.size:,} int64")
        log(f"sha256 = {hashlib.sha256(data.tobytes()).hexdigest()}")
        log(f"block boundaries in rank order: {blocks_ok}; strictly increasing: {increasing}; "
            f"element-wise equal to expected layout: {exact}")
        log(f"steps inside a block are +1, at each block boundary +{int(data[NLOC] - data[NLOC - 1])} "
            f"(= 100,000 - 24,999)")
        assert nbytes == size * NLOC * 8 and data.size == size * NLOC and blocks_ok and increasing and exact
        os.remove(fname)
        log(f"verified and deleted; file still exists: {os.path.exists(fname)}")


if __name__ == "__main__":
    main()
