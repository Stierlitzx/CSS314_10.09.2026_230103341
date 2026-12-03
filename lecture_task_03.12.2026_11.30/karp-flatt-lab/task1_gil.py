"""Task 1 - GIL vs process isolation.

Kernel (pure Python, deterministic, seeded by sha256(node:login)):
  per unit: ITEMS chained SHA-256 "proof-of-work" steps, each followed by a 256-bit modular exponentiation,
  then SIEVES segmented prime sieves (prime count + max prime gap).  All hashlib inputs are < 2048 bytes, so
  hashlib keeps the GIL (larger inputs would release it and blur the thread result).
Work = N units, split into p contiguous ranges.  A unit's digest never depends on p; the final digest is
sha256 over unit digests in unit order.

Workloads: "N" (full, p=1 only, the spec's calibration run) and "N/4" (the 21-run sweep: p=1 x3 baseline,
threads/processes at p=2,4,8, 3 trials each) as allowed by the assignment for machines with < 8 physical cores.
"""
import hashlib
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
import threading

import kf_common as kf

MOD = 2 ** 256 - 2 ** 32 - 977
EXP = 0xC2B4A9D7E1F3586B
ITEMS = 1500
SIEVES = 1
SIEVE_W = 1 << 15
LO0 = 10 ** 9


def _base_primes(limit=63246):
    s = bytearray(b"\x01") * (limit + 1)
    s[0:2] = b"\x00\x00"
    for i in range(2, int(limit ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = bytes(len(range(i * i, limit + 1, i)))
    return [i for i in range(limit + 1) if s[i]]


BASE = _base_primes()


def sieve_window(lo):
    w, hi = SIEVE_W, lo + SIEVE_W
    seg = bytearray(b"\x01") * w
    for q in BASE:
        if q * q >= hi:
            break
        s = max(q * q, -(-lo // q) * q) - lo
        seg[s::q] = bytes(len(range(s, w, q)))
    cnt = best = 0
    last = -1
    i = seg.find(1)
    while i != -1:
        cnt += 1
        if last >= 0 and i - last > best:
            best = i - last
        last = i
        i = seg.find(1, i + 1)
    return cnt, best


def run_unit(seed, u):
    h = hashlib.sha256
    acc = h(seed + u.to_bytes(8, "big")).digest()
    for i in range(ITEMS):
        d = h(acc + i.to_bytes(4, "big")).digest()
        y = pow(int.from_bytes(d, "big") | 1, EXP, MOD)
        acc = h(d + y.to_bytes(32, "big")).digest()
    pi = gap = 0
    for k in range(SIEVES):
        c, g = sieve_window(LO0 + (u * SIEVES + k) * SIEVE_W)
        pi += c
        gap = max(gap, g)
    return h(acc + pi.to_bytes(8, "big") + gap.to_bytes(4, "big")).digest()


def run_range(arg):
    seed, u0, u1 = arg
    t = kf.tele_begin()
    digs = [run_unit(seed, u) for u in range(u0, u1)]
    return {"u0": u0, "digests": digs, "tele": kf.tele_end(t)}


def reduce_fn(results):
    digs = []
    for r in sorted(results, key=lambda r: r["u0"]):
        digs.extend(r["digests"])
    return {"units": len(digs)}, hashlib.sha256(b"".join(digs)).hexdigest()


def ranges(n, p):
    return [(i * n // p, (i + 1) * n // p) for i in range(p)]


def _thread_warm(barrier):
    barrier.wait(300)
    return threading.get_native_id()


def trial(item, state):
    p, variant = item["p"], item["variant"]
    n = state["n_full"] if item["workload"] == "N" else state["n_full"] // 4
    seed = kf.seed_bytes()
    args = [(seed, a, b) for a, b in ranges(n, p)]
    t0 = time.perf_counter_ns()
    pids, tids, worker_cpu, ex = [os.getpid()], [], None, None
    if variant == "serial":
        t1 = time.perf_counter_ns()
        results = [run_range(args[0])]
        t2 = time.perf_counter_ns()
    elif variant == "threads":
        ex = ThreadPoolExecutor(max_workers=p)
        bar = threading.Barrier(p)
        tids = [f.result(timeout=300) for f in [ex.submit(_thread_warm, bar) for _ in range(p)]]
        t1 = time.perf_counter_ns()
        results = [f.result(timeout=state["hang_s"]) for f in [ex.submit(run_range, a) for a in args]]
        t2 = time.perf_counter_ns()
    else:
        ex, pids = kf.start_executor(p)
        t1 = time.perf_counter_ns()
        try:
            results = [f.result(timeout=state["hang_s"]) for f in [ex.submit(run_range, a) for a in args]]
            t2 = time.perf_counter_ns()
            worker_cpu = kf.cpu_of(pids)
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
    summary, digest = reduce_fn(results)
    t3 = time.perf_counter_ns()
    if ex is not None:
        ex.shutdown(wait=True)
    return {"parent_pid": os.getpid(), "worker_pids": pids, "thread_native_ids": tids,
            "perf_counter_ns_start": t0, "perf_counter_ns_end": t3, "n_units": n,
            "t_setup_s": (t1 - t0) / 1e9, "t_parallel_s": (t2 - t1) / 1e9, "t_reduce_s": (t3 - t2) / 1e9,
            "t_total_s": (t3 - t0) / 1e9, "workers": [r["tele"] for r in results],
            "worker_cpu_s": worker_cpu, "result": summary, "digest": digest}


def main():
    a = kf.parse_args("task1", target_full=60.0)
    if a.smoke:
        a.target_full = 1.6
    t = time.perf_counter()
    run_unit(kf.seed_bytes(), 0)
    run_unit(kf.seed_bytes(), 1)
    unit_s = (time.perf_counter() - t) / 2
    n_full = max(8, int(round(a.target_full / unit_s / 4)) * 4)
    state = {"unit_s_probe": unit_s, "n_full": n_full, "target_full_s": a.target_full,
             "spec_target_full_s": [720, 900], "hang_s": max(900.0, 20 * a.target_full)}
    sched = [{"p": 1, "trial": 1, "variant": "serial", "workload": "N"}]
    for r in range(1, a.rounds + 1):
        for p in a.plist:
            if p == 1:
                sched.append({"p": 1, "trial": r, "variant": "serial", "workload": "N/4"})
            else:
                for v in ("threads", "procs"):
                    sched.append({"p": p, "trial": r, "variant": v, "workload": "N/4"})
    kf.run_task("task1", a, sched, state, trial)


if __name__ == "__main__":
    main()
