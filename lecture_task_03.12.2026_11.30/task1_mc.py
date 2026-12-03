"""Task 1 - embarrassingly parallel quasi-Monte Carlo, weak scaling W(p) = p * N1.

Integrates exp(-|x|^2) over [0,1]^4 with a randomly shifted Kronecker (R4) lattice.
Each worker's shift comes from sha256(node:login:worker_id).  Exact value = (sqrt(pi)/2 * erf(1))^4.
"""
import math
import random
import time

import labcommon as lc

BLOCK = 2_000_000


def _kronecker():
    g = 2.0
    for _ in range(200):
        g = (1.0 + g) ** (1.0 / 5.0)  # root of x^5 = x + 1
    return [(1.0 / g) ** k % 1.0 for k in range(1, 5)]


A1, A2, A3, A4 = _kronecker()
EXACT = (0.5 * math.sqrt(math.pi) * math.erf(1.0)) ** 4


def qmc_chunk(n, x, y, z, w):
    exp = math.exp
    s = 0.0
    for _ in range(n):
        x = (x + A1) % 1.0
        y = (y + A2) % 1.0
        z = (z + A3) % 1.0
        w = (w + A4) % 1.0
        s += exp(-(x * x + y * y + z * z + w * w))
    return s, x, y, z, w


def worker(arg):
    wid, n = arg
    b = lc.worker_begin()
    rng = random.Random(int(lc.seed_hex(wid), 16))
    x, y, z, w = rng.random(), rng.random(), rng.random(), rng.random()
    parts = []
    left = n
    while left > 0:
        m = min(BLOCK, left)
        s, x, y, z, w = qmc_chunk(m, x, y, z, w)
        parts.append(s)
        left -= m
    return {"wid": wid, "n": n, "sum": math.fsum(parts), "tele": lc.worker_end(b)}


def reduce_fn(results):
    results = sorted(results, key=lambda r: r["wid"])
    n = sum(r["n"] for r in results)
    est = math.fsum(r["sum"] for r in results) / n
    digest = lc.digest_of(*[f"{r['wid']}:{r['n']}:{r['sum'].hex()}" for r in results])
    return {"samples": n, "estimate": est, "abs_error": abs(est - EXACT)}, digest


def calibrate(target):
    probe = 4_000_000
    t = time.perf_counter()
    qmc_chunk(probe, 0.1, 0.2, 0.3, 0.4)
    rate = probe / (time.perf_counter() - t)
    return {"n1": int(rate * target), "probe_rate_per_s": rate}


def rescale(state, t_meas, target):
    return {**state, "n1": int(state["n1"] * target / t_meas)}


def run_trial(item, state):
    p = item["p"]
    return lc.pool_trial(p, worker, [(w, state["n1"]) for w in range(p)], reduce_fn)


if __name__ == "__main__":
    args = lc.parse_args("task1", target=198.0)
    sched = [{"p": p, "trial": t} for p in lc.P_LIST for t in (1, 2, 3)]
    band = (180.0, 210.0) if not args.smoke else (0.0, 1e9)
    lc.run_task("task1", args, sched, calibrate, run_trial, rescale, band)
