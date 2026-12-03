"""Task 3 - parallel feature extraction followed by a serial global merge (expanding alpha_p).

Each of p workers makes K1 candidate records: a DEPTH-long sha256 chain seeded from
(node:login:worker_id, i); 1 in 8 records survives the local filter and is packed into
one uint64 = key(40 bit) << 24 | worker(4 bit) << 20 | i mod 2^20.
The parent then does, single-threaded: concatenate all p * K1/8 survivors, sort them
(timsort = merge sort), de-duplicate equal keys and count cross-worker key collisions
(the "cross-correlation"), and hash the merged result.  That is Treduce.
alpha_p = (Tsetup + Treduce) / Tp.
"""
import hashlib
import time
from array import array
from itertools import chain

import labcommon as lc

DEPTH = 24
KEEP_MASK = 0x07  # keep when (h[5] & 7) == 0  -> 1/8


def extract(wid, k, start=0):
    prefix = hashlib.sha256(lc.seed_hex(wid).encode()).digest()
    sha = hashlib.sha256
    out = array("Q")
    app = out.append
    frm = int.from_bytes
    for i in range(start, start + k):
        h = sha(prefix + i.to_bytes(8, "little")).digest()
        for _ in range(DEPTH - 1):
            h = sha(h).digest()
        if not (h[5] & KEEP_MASK):
            app((frm(h[:5], "big") << 24) | (wid << 20) | (i & 0xFFFFF))
    return out


def worker(arg):
    wid, k = arg
    b = lc.worker_begin()
    out = extract(wid, k)
    return {"wid": wid, "k": k, "kept": out, "tele": lc.worker_end(b)}


def reduce_fn(results):
    results = sorted(results, key=lambda r: r["wid"])
    merged = sorted(chain.from_iterable(r["kept"] for r in results))
    total = len(merged)
    uniq = array("Q")
    dups = cross = 0
    prev_key = -1
    prev_w = -1
    for v in merged:
        key = v >> 24
        w = (v >> 20) & 15
        if key == prev_key:
            dups += 1
            if w != prev_w:
                cross += 1
            continue
        uniq.append(v)
        prev_key, prev_w = key, w
    digest = hashlib.sha256(memoryview(uniq)).hexdigest()
    return {"candidates": total, "unique": len(uniq), "duplicate_keys": dups,
            "cross_worker_collisions": cross, "k1": results[0]["k"]}, digest


def calibrate(target):
    k = 60_000
    t = time.perf_counter()
    extract(0, k)
    rate = k / (time.perf_counter() - t)
    return {"k1": int(rate * target), "probe_rate_per_s": rate, "depth": DEPTH}


def rescale(state, t_meas, target):
    return {**state, "k1": int(state["k1"] * target / t_meas)}


def run_trial(item, state):
    p = item["p"]
    return lc.pool_trial(p, worker, [(w, state["k1"]) for w in range(p)], reduce_fn)


if __name__ == "__main__":
    args = lc.parse_args("task3", target=150.0)
    sched = [{"p": p, "trial": t} for p in lc.P_LIST for t in (1, 2)]
    band = (132.0, 168.0) if not args.smoke else (0.0, 1e9)
    lc.run_task("task3", args, sched, calibrate, run_trial, rescale, band)
