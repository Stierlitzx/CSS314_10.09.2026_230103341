"""Task 4 - skewed Mandelbrot escape-time workload and chunk-size sensitivity.

M points on a 512-wide raster over re in [-2.0, 0.6], im in [0, 1.2], row-major from im=0 upward.  Points inside the
set cost MAXIT iterations, points outside cost a handful -> heavy-tailed, and the heavy rows are all at the front,
so static contiguous blocks are badly unbalanced.  Regimes at p=4,8: static (M//p), medium (M//(8p)), fine (1)."""
import hashlib
import os
import time

import kf_common as kf

WD = 512
RE0, RE1, IM0, IM1 = -2.0, 0.6, 0.0, 1.2
MAXIT = 6000


def escape(i):
    hd = kf.PARAMS["HD"] if kf.PARAMS else _HD
    x = RE0 + (i % WD) * (RE1 - RE0) / WD
    y = IM0 + (i // WD) * (IM1 - IM0) / hd
    zr = zi = 0.0
    n = 0
    while n < MAXIT:
        zr2, zi2 = zr * zr, zi * zi
        if zr2 + zi2 > 4.0:
            break
        zi = 2.0 * zr * zi + y
        zr = zr2 - zi2 + x
        n += 1
    return n


_HD = 64


def trial(item, state):
    global _HD
    p, regime, M, HD = item["p"], item.get("regime", ""), state["M"], state["M"] // WD
    _HD = HD
    t0 = time.perf_counter_ns()
    pool, pids, worker_cpu = None, [], None
    if p > 1:
        pool, pids = kf.start_pool(p, {"HD": HD})
    t1 = time.perf_counter_ns()
    cs = {"static": M // p, "medium": M // (8 * p), "fine": 1}.get(regime, 0)
    try:
        if p == 1:
            counts = [escape(i) for i in range(M)]
        else:
            counts = pool.map_async(escape, range(M), chunksize=cs).get(state["hang_s"])
        t2 = time.perf_counter_ns()
        worker_cpu = kf.cpu_of(pids) if p > 1 else None
    finally:
        if pool is not None:
            pool.terminate()
    digest = hashlib.sha256(b"".join(c.to_bytes(2, "big") for c in counts)).hexdigest()
    t3 = time.perf_counter_ns()
    straggler = None
    if worker_cpu and all(worker_cpu):
        straggler = max(worker_cpu) / (sum(worker_cpu) / len(worker_cpu))
    return {"parent_pid": os.getpid(), "worker_pids": pids, "worker_cpu_s": worker_cpu,
            "perf_counter_ns_start": t0, "perf_counter_ns_end": t3, "chunksize": cs, "M": M,
            "total_iterations": sum(counts), "straggler_ratio_cpu_max_over_mean": straggler,
            "t_setup_s": (t1 - t0) / 1e9, "t_parallel_s": (t2 - t1) / 1e9, "t_reduce_s": (t3 - t2) / 1e9,
            "t_total_s": (t3 - t0) / 1e9, "workers": [], "result": {"M": M, "cost_max": max(counts)},
            "digest": digest}


def main():
    global _HD
    a = kf.parse_args("task4", target=18.0)
    if a.smoke:
        a.target = 1.5
    hd0 = 32
    _HD = hd0
    idx = range(0, WD * hd0, 37)
    t = time.perf_counter()
    for i in idx:
        escape(i)
    per_item = (time.perf_counter() - t) / len(idx)
    M = max(WD * 8, int(a.target / per_item) // WD * WD)  # WD=512 is a multiple of 64 -> M//p, M//(8p) exact
    state = {"M": M, "per_item_s_probe": per_item, "target_s": a.target, "spec_target_s": 240, "hang_s": 900.0}
    cfgs = [(p, rg) for p in (4, 8) for rg in ("static", "medium", "fine") if p in a.plist]
    sched = []
    for r in range(1, a.rounds + 1):
        sched.append({"p": 1, "trial": r, "variant": "serial", "workload": "mandelbrot"})
        for p, rg in cfgs:
            sched.append({"p": p, "trial": r, "variant": "pool_map", "regime": rg, "workload": "mandelbrot"})
    kf.run_task("task4", a, sched, state, trial)


if __name__ == "__main__":
    main()
