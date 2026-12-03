"""Task 2 - memory bandwidth / cache contention under weak scaling, W(p) = p * M1.

Each worker owns a private array('Q') of M1 elements and does 40 pseudo-random-stride
read-modify-write sweeps over it (stride coprime to M1, so every sweep visits every slot
exactly once while defeating the prefetcher).  Total footprint = p * M1 * 8 bytes.

Deviation from the brief: the machine has only ~2 GB free RAM, so M1 is capped (MAX_M1)
and T1 lands a little below the 150 s target if the cap binds.  p=8 still touches
8 * 8 * M1 bytes >> the 16 MB L3.
"""
import hashlib
import math
import random
import time
from array import array

import labcommon as lc

SWEEPS = 40
MASK = (1 << 64) - 1
MULT = 6364136223846793005
MAX_M1 = 18_000_000


def sweep(a, m, stride, i):
    for _ in range(m):
        a[i] = (a[i] * MULT + i) & MASK
        i += stride
        if i >= m:
            i -= m
    return i


def pick_stride(rng, m):
    s = rng.randrange(m // 4, m // 2) | 1
    while math.gcd(s, m) != 1:
        s += 2
    return s


def worker(arg):
    wid, m, sweeps = arg
    b = lc.worker_begin()
    rng = random.Random(int(lc.seed_hex(wid), 16))
    t_a = time.perf_counter()
    a = array("Q", [0]) * m
    t_alloc = time.perf_counter() - t_a
    i = rng.randrange(m)
    for _ in range(sweeps):
        i = sweep(a, m, pick_stride(rng, m), i)
    dig = hashlib.sha256(memoryview(a)).hexdigest()
    return {"wid": wid, "m": m, "digest": dig, "t_alloc_s": t_alloc, "tele": lc.worker_end(b)}


def reduce_fn(results):
    results = sorted(results, key=lambda r: r["wid"])
    digest = lc.digest_of(*[f"{r['wid']}:{r['digest']}" for r in results])
    m = results[0]["m"]
    return {"m1": m, "footprint_bytes": 8 * m * len(results)}, digest


def calibrate(target):
    m = 1 << 23
    a = array("Q", [0]) * m
    t = time.perf_counter()
    sweep(a, m, (m // 3) | 1, 5)
    tau = (time.perf_counter() - t) / m
    want = int(target / (SWEEPS * tau))
    return {"m1": min(want, MAX_M1), "wanted_m1": want, "capped": want > MAX_M1,
            "ns_per_visit": tau * 1e9, "sweeps": SWEEPS}


def rescale(state, t_meas, target):
    want = int(state["m1"] * target / t_meas)
    return {**state, "m1": min(want, MAX_M1), "wanted_m1": want, "capped": want > MAX_M1}


def run_trial(item, state):
    p = item["p"]
    return lc.pool_trial(p, worker, [(w, state["m1"], state["sweeps"]) for w in range(p)], reduce_fn)


if __name__ == "__main__":
    args = lc.parse_args("task2", target=150.0)
    sched = [{"p": p, "trial": t} for p in lc.P_LIST for t in (1, 2)]
    band = (132.0, 168.0) if not args.smoke else (0.0, 1e9)
    lc.run_task("task2", args, sched, calibrate, run_trial, rescale, band)
