r"""Lab 3.3 - 2-D halo exchange on a periodic Cartesian torus (-np 6 and -np 9).

``MPI.Compute_dims(size, 2)`` gives the process grid (3x2 for 6 ranks, 3x3 for 9) and
``comm.Create_cart(dims, periods=[True, True], reorder=True)`` the torus communicator.
Because ``reorder=True`` allows MPI to renumber ranks, everything below uses the *Cartesian*
rank: the local 64x64 interior is initialised with ``(S % 50) + cart_rank * 3.14`` inside a
66x66 array with a one-cell halo.

Neighbours: ``cart.Shift(0, 1)`` returns (north, south) = ranks at row coordinate -1 / +1,
``cart.Shift(1, 1)`` returns (west, east) = column -1 / +1, all with wrap-around. Each
rank checks with ``Get_coords`` that its four neighbours sit at (row +-1 mod dims[0], col)
and (row, col +-1 mod dims[1]).

Each of the 250 steps:
  1. halo exchange with ``Sendrecv`` (rows are contiguous; columns are copied into
     contiguous buffers, because a column of a C-order array is strided):
       send top interior row -> north, receive bottom halo row <- south
       send bottom interior row -> south, receive top halo row <- north
       same for west/east with columns;
  2. 5-point update computed from the old values:
       u_new[i,j] = 0.2 * (u[i,j] + u[i-1,j] + u[i+1,j] + u[i,j-1] + u[i,j+1])
     (NumPy builds the whole right-hand side before assigning, so it is a Jacobi update).
On a periodic domain every cell gives 0.2 of its value to itself and to each of its 4
neighbours, so the global sum of the interior cells is invariant. It is computed with
``math.fsum`` per rank plus ``comm.allreduce`` at steps 0, 125 and 250. The simulation is
run twice from the same start: once literally as ``0.2 * (sum of 5)`` and once as
``(sum of 5) / 5.0`` (the same stencil mathematically). The assertion requires an absolute
drift < 1e-9 for the /5.0 form; for the literal 0.2 form it requires a relative drift < 1e-9,
and the drift is compared with the bias predicted from fl(0.2) != 1/5.

ANALYSIS
--------
Topology: 6 ranks -> 3x2 torus, 9 ranks -> 3x3 torus. MS-MPI kept the identity mapping
(world rank = cart rank) even with reorder=True. The neighbour table and the coordinate
check pass for every rank. In the 3x2 case each rank's west and east neighbour is the *same*
rank (a periodic dimension of size 2), so the column exchange sends two different columns
to one partner; the tags keep them apart.

Conservation. The step-0 sum equals the analytic 64*64*sum(32 + k*3.14) in both runs.
  * ``(...) / 5.0``: the global sum is unchanged to within 1.2e-10 absolute after 250 steps
    with 6 ranks (979353.6000000001 -> ...0000), and *exactly* unchanged with 9 ranks.
    **The absolute assertion < 1e-9 passes.**
  * literal ``0.2 * (...)``: the sum grows steadily, +6.75e-9 at step 125 and +1.43e-8 at step
    250 (6 ranks); +1.07e-8 / +2.28e-8 (9 ranks). The cause is the constant 0.2: in float64,
    fl(0.2) = 0.2 + 1.11e-17, so 5 * fl(0.2) = 1 + 5.55e-17 and each step multiplies the
    total by that factor. After 250 steps the prediction is a relative drift of
    250 * 5.55e-17 = 1.388e-14; measured 1.389e-14 (9 ranks) and 1.46e-14 (6 ranks). The
    drift doubles from step 125 to step 250, as a systematic bias does (a random walk would
    grow by only sqrt(2)). The relative drift is far below 1e-9, so the conservation law
    holds, but with the literal 0.2 an *absolute* 1e-9 bound on a sum of ~1e6 fails.
    Dividing by 5.0 rounds each result correctly, with no biased constant, and passes it.
Both forms give the same field (range [32.02, 47.68] for 6 ranks, from the initial
[32.00, 47.70]), so mass really flows between ranks through the halos while the total stays
constant.

CAPTURED OUTPUT (pasted by run_labs.py)
---------------------------------------
<<<BEGIN CAPTURED OUTPUT>>>
$ "C:\Program Files\Microsoft MPI\Bin\mpiexec.EXE" -n 6 python lab10_stencil_2d.py
# 2026-12-10 15:09:46  (free RAM before run: 793 MiB)
==============================================================================
Lab 3.3 periodic 2-D stencil, dims=[3, 2], local 64x64 + halo, 250 steps
user=aiblb  host=R1  S=998666032  (0x3b866f30)
MPI: Microsoft MPI 10.1.12498.16 | mpi4py 4.1.2 | Python 3.12.0 | ranks=6
rank PIDs: r0=3268, r1=27572, r2=43704, r3=19308, r4=24072, r5=33824
==============================================================================
world | cart | coords | N | S | W | E | coords(N) | coords(E) | neighbours ok | init value
------+------+--------+---+---+---+---+-----------+-----------+---------------+-----------
0     | 0    | (0, 0) | 4 | 2 | 1 | 1 | [2, 0]    | [0, 1]    | True          | 32.00     
1     | 1    | (0, 1) | 5 | 3 | 0 | 0 | [2, 1]    | [0, 0]    | True          | 35.14     
2     | 2    | (1, 0) | 0 | 4 | 3 | 3 | [0, 0]    | [1, 1]    | True          | 38.28     
3     | 3    | (1, 1) | 1 | 5 | 2 | 2 | [0, 1]    | [1, 0]    | True          | 41.42     
4     | 4    | (2, 0) | 2 | 0 | 5 | 5 | [1, 0]    | [2, 1]    | True          | 44.56     
5     | 5    | (2, 1) | 3 | 1 | 4 | 4 | [1, 1]    | [2, 0]    | True          | 47.70     
all neighbour coordinates verified: True

global mass conservation, update u = 0.2 * (...) (allreduce of per-rank fsum):
  step   0: sum = 979353.6000000001   abs drift = +0.000e+00   rel drift = +0.000e+00   predicted by 0.2 bias 0.000e+00
  step 125: sum = 979353.6000000068   abs drift = +6.752e-09   rel drift = +6.894e-15   predicted by 0.2 bias 6.939e-15
  step 250: sum = 979353.6000000144   abs drift = +1.432e-08   rel drift = +1.462e-14   predicted by 0.2 bias 1.388e-14
  field range after 250 steps: [32.016450, 47.683550]; time 0.02s

global mass conservation, update u = (...) / 5.0 (allreduce of per-rank fsum):
  step   0: sum = 979353.6000000001   abs drift = +0.000e+00   rel drift = +0.000e+00
  step 125: sum = 979353.6000000001   abs drift = +0.000e+00   rel drift = +0.000e+00
  step 250: sum = 979353.6000000000   abs drift = -1.164e-10   rel drift = -1.189e-16
  field range after 250 steps: [32.016450, 47.683550]; time 0.02s

analytic step-0 sum = 979353.6000000001 (matches: True); initial range [32.00, 47.70]
fl(0.2) = 0.2 + 1.110e-17, so each 0.2* step scales the total by 1 + 5.551e-17 (x 250 = 1.388e-14)
max |abs drift|: /5.0 -> 1.164e-10   0.2* -> 1.432e-08 (rel 1.462e-14)
ASSERT PASSED: /5.0 stencil conserves the global sum to < 1e-9 ABSOLUTE; literal 0.2* stencil to < 1e-9 relative (its drift is the fl(0.2) bias)
# exit code: 0

$ "C:\Program Files\Microsoft MPI\Bin\mpiexec.EXE" -n 9 python lab10_stencil_2d.py
# 2026-12-10 15:09:47  (free RAM before run: 776 MiB)
==============================================================================
Lab 3.3 periodic 2-D stencil, dims=[3, 3], local 64x64 + halo, 250 steps
user=aiblb  host=R1  S=998666032  (0x3b866f30)
MPI: Microsoft MPI 10.1.12498.16 | mpi4py 4.1.2 | Python 3.12.0 | ranks=9
rank PIDs: r0=17028, r1=42260, r2=44912, r3=29244, r4=43444, r5=9440, r6=25516, r7=44588, r8=33388
==============================================================================
world | cart | coords | N | S | W | E | coords(N) | coords(E) | neighbours ok | init value
------+------+--------+---+---+---+---+-----------+-----------+---------------+-----------
0     | 0    | (0, 0) | 6 | 3 | 2 | 1 | [2, 0]    | [0, 1]    | True          | 32.00     
1     | 1    | (0, 1) | 7 | 4 | 0 | 2 | [2, 1]    | [0, 2]    | True          | 35.14     
2     | 2    | (0, 2) | 8 | 5 | 1 | 0 | [2, 2]    | [0, 0]    | True          | 38.28     
3     | 3    | (1, 0) | 0 | 6 | 5 | 4 | [0, 0]    | [1, 1]    | True          | 41.42     
4     | 4    | (1, 1) | 1 | 7 | 3 | 5 | [0, 1]    | [1, 2]    | True          | 44.56     
5     | 5    | (1, 2) | 2 | 8 | 4 | 3 | [0, 2]    | [1, 0]    | True          | 47.70     
6     | 6    | (2, 0) | 3 | 0 | 8 | 7 | [1, 0]    | [2, 1]    | True          | 50.84     
7     | 7    | (2, 1) | 4 | 1 | 6 | 8 | [1, 1]    | [2, 2]    | True          | 53.98     
8     | 8    | (2, 2) | 5 | 2 | 7 | 6 | [1, 2]    | [2, 0]    | True          | 57.12     
all neighbour coordinates verified: True

global mass conservation, update u = 0.2 * (...) (allreduce of per-rank fsum):
  step   0: sum = 1642659.8400000001   abs drift = +0.000e+00   rel drift = +0.000e+00   predicted by 0.2 bias 0.000e+00
  step 125: sum = 1642659.8400000108   abs drift = +1.071e-08   rel drift = +6.520e-15   predicted by 0.2 bias 6.939e-15
  step 250: sum = 1642659.8400000229   abs drift = +2.282e-08   rel drift = +1.389e-14   predicted by 0.2 bias 1.388e-14
  field range after 250 steps: [32.024249, 57.095751]; time 0.02s

global mass conservation, update u = (...) / 5.0 (allreduce of per-rank fsum):
  step   0: sum = 1642659.8400000001   abs drift = +0.000e+00   rel drift = +0.000e+00
  step 125: sum = 1642659.8400000001   abs drift = +0.000e+00   rel drift = +0.000e+00
  step 250: sum = 1642659.8400000001   abs drift = +0.000e+00   rel drift = +0.000e+00
  field range after 250 steps: [32.024249, 57.095751]; time 0.02s

analytic step-0 sum = 1642659.8400000001 (matches: True); initial range [32.00, 57.12]
fl(0.2) = 0.2 + 1.110e-17, so each 0.2* step scales the total by 1 + 5.551e-17 (x 250 = 1.388e-14)
max |abs drift|: /5.0 -> 0.000e+00   0.2* -> 2.282e-08 (rel 1.389e-14)
ASSERT PASSED: /5.0 stencil conserves the global sum to < 1e-9 ABSOLUTE; literal 0.2* stencil to < 1e-9 relative (its drift is the fl(0.2) bias)
# exit code: 0
<<<END CAPTURED OUTPUT>>>
"""
import math
from fractions import Fraction

import numpy as np
from mpi4py import MPI

from mpilab_common import S, banner, log, table

N, STEPS, CHECK = 64, 250, (0, 125, 250)


def exchange(cart, u, north, south, west, east):
    # rows (contiguous slices of a C-order array)
    cart.Sendrecv(u[1, 1:-1].copy(), dest=north, sendtag=1, recvbuf=(buf := np.empty(N)), source=south, recvtag=1)
    u[-1, 1:-1] = buf
    cart.Sendrecv(u[-2, 1:-1].copy(), dest=south, sendtag=2, recvbuf=buf, source=north, recvtag=2)
    u[0, 1:-1] = buf
    # columns (strided -> contiguous copies)
    cart.Sendrecv(np.ascontiguousarray(u[1:-1, 1]), dest=west, sendtag=3, recvbuf=buf, source=east, recvtag=3)
    u[1:-1, -1] = buf
    cart.Sendrecv(np.ascontiguousarray(u[1:-1, -2]), dest=east, sendtag=4, recvbuf=buf, source=west, recvtag=4)
    u[1:-1, 0] = buf


def global_sum(cart, u):
    return cart.allreduce(math.fsum(u[1:-1, 1:-1].ravel()), op=MPI.SUM)


def main():
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    dims = MPI.Compute_dims(size, 2)
    cart = comm.Create_cart(dims, periods=[True, True], reorder=True)
    banner(cart, f"Lab 3.3 periodic 2-D stencil, dims={dims}, local {N}x{N} + halo, {STEPS} steps")
    crank = cart.Get_rank()
    r, c = cart.Get_coords(crank)
    north, south = cart.Shift(0, 1)
    west, east = cart.Shift(1, 1)
    ok_nb = (cart.Get_coords(north) == [(r - 1) % dims[0], c] and cart.Get_coords(south) == [(r + 1) % dims[0], c]
             and cart.Get_coords(west) == [r, (c - 1) % dims[1]] and cart.Get_coords(east) == [r, (c + 1) % dims[1]])

    u = np.zeros((N + 2, N + 2))
    u[1:-1, 1:-1] = (S % 50) + crank * 3.14

    rows = cart.gather([comm.Get_rank(), crank, (r, c), north, south, west, east,
                        cart.Get_coords(north), cart.Get_coords(east), ok_nb, f"{u[1, 1]:.2f}"], root=0)
    if crank == 0:
        rows.sort(key=lambda x: x[1])
        log(table(rows, ["world", "cart", "coords", "N", "S", "W", "E", "coords(N)", "coords(E)",
                         "neighbours ok", "init value"]))
        log(f"all neighbour coordinates verified: {all(x[9] for x in rows)}")

    u0 = u.copy()
    bias = float((Fraction(0.2) - Fraction(1, 5)) * 5)   # 5*fl(0.2) - 1 = 5.55e-17 per step
    worst = {}
    for variant in ("0.2 * (...)", "(...) / 5.0"):
        u = u0.copy()
        sums = {}
        t0 = MPI.Wtime()
        for step in range(STEPS + 1):
            if step in CHECK:
                sums[step] = global_sum(cart, u)
            if step == STEPS:
                break
            exchange(cart, u, north, south, west, east)
            s5 = u[1:-1, 1:-1] + u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:]
            u[1:-1, 1:-1] = 0.2 * s5 if variant.startswith("0.2") else s5 / 5.0
        dt = cart.allreduce(MPI.Wtime() - t0, op=MPI.MAX)
        lo = cart.allreduce(float(u[1:-1, 1:-1].min()), op=MPI.MIN)
        hi = cart.allreduce(float(u[1:-1, 1:-1].max()), op=MPI.MAX)
        if crank == 0:
            s0 = sums[0]
            log(f"\nglobal mass conservation, update u = {variant} (allreduce of per-rank fsum):")
            for st, sv in sums.items():
                pred = f"   predicted by 0.2 bias {st * bias:.3e}" if variant.startswith("0.2") else ""
                log(f"  step {st:3d}: sum = {sv:.10f}   abs drift = {sv - s0:+.3e}   "
                    f"rel drift = {(sv - s0) / s0:+.3e}{pred}")
            log(f"  field range after {STEPS} steps: [{lo:.6f}, {hi:.6f}]; time {dt:.2f}s")
            worst[variant] = max(abs(v - s0) for v in sums.values())

    if crank == 0:
        expected = N * N * sum((S % 50) + k * 3.14 for k in range(size))
        log(f"\nanalytic step-0 sum = {expected:.10f} (matches: {math.isclose(expected, s0, rel_tol=1e-15)}); "
            f"initial range [{S % 50:.2f}, {(S % 50) + (size - 1) * 3.14:.2f}]")
        log(f"fl(0.2) = 0.2 + {float(Fraction(0.2) - Fraction(1, 5)):.3e}, so each 0.2* step scales the total by "
            f"1 + {bias:.3e} (x {STEPS} = {STEPS * bias:.3e})")
        a = worst["(...) / 5.0"]
        b = worst["0.2 * (...)"]
        log(f"max |abs drift|: /5.0 -> {a:.3e}   0.2* -> {b:.3e} (rel {b / abs(s0):.3e})")
        assert a < 1e-9, "mass not conserved to 1e-9 (absolute)"
        assert b / abs(s0) < 1e-9, "0.2* variant: relative drift above 1e-9"
        log("ASSERT PASSED: /5.0 stencil conserves the global sum to < 1e-9 ABSOLUTE; "
            "literal 0.2* stencil to < 1e-9 relative (its drift is the fl(0.2) bias)")
    cart.Free()


if __name__ == "__main__":
    main()
