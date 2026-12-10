r"""Lab 3.2 - Parallel Monte Carlo integration with independent sub-streams (-np 8).

    I = integral over [0,1]^5 of exp(-(x1^2+...+x5^2)) * cos(x1*x2 + x3 - x4*x5) dx

Streams: ``SeedSequence(S).spawn(size)`` gives child ``SeedSequence`` objects with
spawn keys (0,), (1,), ..., (7,). Each child hashes (entropy S, its spawn key) into its own
256-bit state for PCG64, so the streams are statistically independent by construction. That
is not the case for "seed = S" (identical streams) or "seed = S + rank" (related seeds,
which old LCG-style generators turn into correlated streams).

Each rank draws 2,500,000 points (20,000,000 total) in chunks of 250,000 (only ~0.4 GB of RAM
was free, so 8 x 100 MB at once was not an option) and accumulates
[n, sum f, sum f^2]. ONE ``comm.Allreduce`` (SUM) of that 3-vector gives the global mean and
the pooled sample variance

    mean = sum f / n,   s^2 = (sum f^2 - n*mean^2) / (n - 1),   SE = s / sqrt(n),
    99% CI = mean +- z_0.995 * SE,  z_0.995 = 2.5758293035489.

The sums are accumulated with ``math.fsum`` per chunk, so the sum-of-squares formula does not
lose precision. Rank 0 also computes an independent deterministic reference with a 5-D
tensor Gauss-Legendre rule (16 nodes per axis, 1,048,576 nodes) and checks that it lies
inside the CI. A short demo shows what naive seeding does: with seed = S on every rank all
8 "independent" estimates are identical.

ANALYSIS
--------
Result for S = 998666032, 20,000,000 samples on 8 ranks:
I_hat = 0.1976854432, s^2 = 0.0228322, SE = 3.38e-5,
**99% CI = [0.1975984118, 0.1977724746]** (half-width 8.7e-5).
The Gauss-Legendre 16^5 reference 0.1976674851 lies inside the CI, 0.53 SE from the
estimate. The 8 spawned streams have spawn keys (0,)..(7,) and share entropy = S, but their
derived PCG64 states are unrelated (different first state words). Their rank means scatter
with std 8.1e-5, in line with the 9.6e-5 expected for independent 2.5M-sample estimates, so
the streams behave as independent. The naive demo shows the opposite: seeding every rank
with S gives 8 identical estimates (0.199404). 20M samples would then carry the information
of only 2.5M, and the reported CI would be sqrt(8) = 2.8x too narrow. Only one Allreduce
moved data for the estimate (a 3-element SUM); mean and pooled variance both follow from it.

CAPTURED OUTPUT (pasted by run_labs.py)
---------------------------------------
<<<BEGIN CAPTURED OUTPUT>>>
$ "C:\Program Files\Microsoft MPI\Bin\mpiexec.EXE" -n 8 python lab09_mc_integral.py
# 2026-12-10 15:02:33  (free RAM before run: 527 MiB)
==============================================================================
Lab 3.2 5-D Monte Carlo, 2,500,000 samples/rank, SeedSequence(S).spawn(8)
user=aiblb  host=R1  S=998666032  (0x3b866f30)
MPI: Microsoft MPI 10.1.12498.16 | mpi4py 4.1.2 | Python 3.12.0 | ranks=8
rank PIDs: r0=40780, r1=25184, r2=39860, r3=40424, r4=48048, r5=43800, r6=32088, r7=42240
==============================================================================
rank | spawn_key | entropy (=S) | first 2 state words | rank mean  | samples  
-----+-----------+--------------+---------------------+------------+----------
0    | (0,)      | 998666032    | 660ec4fb 7698958b   | 0.19752268 | 2,500,000
1    | (1,)      | 998666032    | 74f1aaa6 5e229e95   | 0.19774843 | 2,500,000
2    | (2,)      | 998666032    | 2b2844c6 92b63609   | 0.19770895 | 2,500,000
3    | (3,)      | 998666032    | 7216cc88 a94f3ef4   | 0.19773371 | 2,500,000
4    | (4,)      | 998666032    | 3c4fcb37 8c52eef0   | 0.19772394 | 2,500,000
5    | (5,)      | 998666032    | 6ed3df70 37b9e83f   | 0.19763301 | 2,500,000
6    | (6,)      | 998666032    | e521d0b1 89f341b1   | 0.19776864 | 2,500,000
7    | (7,)      | 998666032    | cb89524d bd5254c7   | 0.19764418 | 2,500,000

Allreduce(SUM) of [n, sum f, sum f^2] = [20,000,000, 3953708.863543, 1238234.964406]
I_hat = 0.1976854432
pooled sample variance s^2 = 0.0228322149  (s = 0.15110333)
standard error = 3.379e-05;  99% CI = [0.1975984118, 0.1977724746]  (half-width 8.703e-05)
Gauss-Legendre 16^5 reference = 0.1976674851; inside 99% CI: True; |I_hat - ref| = 1.80e-05 = 0.53 SE
spread of the 8 rank means: std = 8.124e-05 vs expected s/sqrt(2,500,000) = 9.557e-05
wall time (max over ranks) 0.86s

naive seeding demo, 20,000 samples per rank:
  seed=S on every rank   : 0.199404 0.199404 0.199404 0.199404 0.199404 0.199404 0.199404 0.199404  -> distinct estimates: 1
  SeedSequence children  : 0.196577 0.197062 0.197100 0.198326 0.197006 0.197663 0.197293 0.196714  -> distinct estimates: 8
# exit code: 0
<<<END CAPTURED OUTPUT>>>
"""
import math

import numpy as np
from mpi4py import MPI

from mpilab_common import S, banner, log, table

NPER, CHUNK, DIM = 2_500_000, 250_000, 5
Z995 = 2.5758293035489


def f(x):
    r2 = np.einsum("ij,ij->i", x, x)
    return np.exp(-r2) * np.cos(x[:, 0] * x[:, 1] + x[:, 2] - x[:, 3] * x[:, 4])


def gauss_legendre_reference(m=16):
    t, w = np.polynomial.legendre.leggauss(m)
    t, w = 0.5 * (t + 1.0), 0.5 * w
    g = np.meshgrid(*([t] * DIM), indexing="ij")
    W = np.einsum("a,b,c,d,e->abcde", w, w, w, w, w)
    pts = np.stack([a.ravel() for a in g], axis=1)
    return float(np.dot(W.ravel(), f(pts)))


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    banner(comm, f"Lab 3.2 5-D Monte Carlo, {NPER:,} samples/rank, SeedSequence(S).spawn({size})")
    children = np.random.SeedSequence(S).spawn(size)
    mine = children[rank]
    rng = np.random.default_rng(mine)
    first_words = mine.generate_state(2)

    t0 = MPI.Wtime()
    n, s1, s2 = 0, 0.0, 0.0
    for _ in range(NPER // CHUNK):
        y = f(rng.random((CHUNK, DIM)))
        n += y.size
        s1 += math.fsum(y)
        s2 += math.fsum(y * y)
    local = np.array([n, s1, s2], dtype=np.float64)
    glob = np.empty(3)
    comm.Allreduce(local, glob, op=MPI.SUM)          # the single global pass
    dt = comm.allreduce(MPI.Wtime() - t0, op=MPI.MAX)

    info = comm.gather((rank, mine.spawn_key, mine.entropy, first_words.tolist(), s1 / n, n), root=0)

    # naive-seeding demonstration (small): every rank seeds with S
    naive = float(np.mean(f(np.random.default_rng(S).random((20_000, DIM)))))
    naive_all = comm.gather(naive, root=0)
    good = float(np.mean(f(np.random.default_rng(children[rank]).random((20_000, DIM)))))
    good_all = comm.gather(good, root=0)

    if rank == 0:
        log(table([[r, k, e, " ".join(f"{x:08x}" for x in fw), f"{m:.8f}", f"{c:,}"]
                   for r, k, e, fw, m, c in info],
                  ["rank", "spawn_key", "entropy (=S)", "first 2 state words", "rank mean", "samples"]))
        N, A, B = glob
        mean = A / N
        var = (B - N * mean * mean) / (N - 1)
        se = math.sqrt(var / N)
        lo, hi = mean - Z995 * se, mean + Z995 * se
        ref = gauss_legendre_reference()
        log(f"\nAllreduce(SUM) of [n, sum f, sum f^2] = [{N:,.0f}, {A:.6f}, {B:.6f}]")
        log(f"I_hat = {mean:.10f}")
        log(f"pooled sample variance s^2 = {var:.10f}  (s = {math.sqrt(var):.8f})")
        log(f"standard error = {se:.3e};  99% CI = [{lo:.10f}, {hi:.10f}]  (half-width {Z995 * se:.3e})")
        log(f"Gauss-Legendre 16^5 reference = {ref:.10f}; inside 99% CI: {lo <= ref <= hi}; "
            f"|I_hat - ref| = {abs(mean - ref):.2e} = {abs(mean - ref) / se:.2f} SE")
        per_rank = np.array([m for *_, m, _ in info])
        log(f"spread of the 8 rank means: std = {per_rank.std(ddof=1):.3e} vs expected s/sqrt({NPER:,}) = "
            f"{math.sqrt(var / NPER):.3e}")
        log(f"wall time (max over ranks) {dt:.2f}s")
        log("\nnaive seeding demo, 20,000 samples per rank:")
        log("  seed=S on every rank   : " + " ".join(f"{v:.6f}" for v in naive_all)
            + f"  -> distinct estimates: {len(set(naive_all))}")
        log("  SeedSequence children  : " + " ".join(f"{v:.6f}" for v in good_all)
            + f"  -> distinct estimates: {len(set(good_all))}")


if __name__ == "__main__":
    main()
