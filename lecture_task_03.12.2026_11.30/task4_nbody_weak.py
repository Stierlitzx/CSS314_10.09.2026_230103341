"""Task 4 - iso-work N-body weak scaling, N(p) = round(sqrt(p) * N1), 25 time steps.

All-pairs gravity (softened, 3-D).  Work per worker = (N/p) * N = N1^2 pair interactions per
step, constant in p.  Two state-exchange mechanisms:
  ipc : Pool.map ships the full coordinate arrays to every worker every step
  shm : workers share SharedMemory position buffers (double buffered) and sync on Barrier(p)
Both use the same force routine and the same update expressions, so the final SHA-256 of
positions+velocities must match exactly.
"""
import hashlib
import math
import os
import random
import time
from array import array
from multiprocessing import shared_memory

import multiprocessing as mp

import labcommon as lc

STEPS = 25
DT = 1e-3
EPS2 = 1e-4


def make_particles(n):
    rng = random.Random(int(hashlib.sha256(f"nbody:{n}".encode()).hexdigest(), 16))
    x = [rng.random() for _ in range(n)]
    y = [rng.random() for _ in range(n)]
    z = [rng.random() for _ in range(n)]
    m = [(0.5 + rng.random()) / n for _ in range(n)]
    return x, y, z, m


def accel(xs, ys, zs, ms, lo, hi):
    """Acceleration of particles lo..hi-1 against all N (j summed in index order)."""
    sqrt = math.sqrt
    ax_, ay_, az_ = [], [], []
    for i in range(lo, hi):
        xi, yi, zi = xs[i], ys[i], zs[i]
        ax = ay = az = 0.0
        for xj, yj, zj, mj in zip(xs, ys, zs, ms):
            dx = xj - xi
            dy = yj - yi
            dz = zj - zi
            r2 = dx * dx + dy * dy + dz * dz + EPS2
            f = mj / (r2 * sqrt(r2))
            ax += dx * f
            ay += dy * f
            az += dz * f
        ax_.append(ax)
        ay_.append(ay)
        az_.append(az)
    return ax_, ay_, az_


def bounds(n, p, w):
    return n * w // p, n * (w + 1) // p


def final_digest(x, y, z, vx, vy, vz):
    h = hashlib.sha256()
    for arr in (x, y, z, vx, vy, vz):
        h.update(array("d", arr).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- (a) Pool.map, full arrays every step
_BAR = None


def _init(barrier):
    global _BAR
    _BAR = barrier


def _warm(_):
    _BAR.wait(180)
    return os.getpid()


def _force_task(arg):
    xs, ys, zs, ms, lo, hi = arg  # full arrays arrive pickled
    t = time.perf_counter()
    r = accel(list(xs), list(ys), list(zs), list(ms), lo, hi)
    return r, time.perf_counter() - t, lc.snapshot()


def run_ipc(p, n):
    ctx = mp.get_context("spawn")
    s0 = lc.snapshot()
    t0 = time.perf_counter_ns()
    bar = ctx.Barrier(p)
    pool = ctx.Pool(p, initializer=_init, initargs=(bar,))
    pids = sorted(pool.map(_warm, range(p), chunksize=1))
    t1 = time.perf_counter_ns()
    x, y, z, m = make_particles(n)
    vx = [0.0] * n
    vy = [0.0] * n
    vz = [0.0] * n
    ax_, ay_, az_ = array("d", x), array("d", y), array("d", z)
    ma = array("d", m)
    compute_max = 0.0
    last = {}
    for _ in range(STEPS):
        jobs = [(ax_, ay_, az_, ma, *bounds(n, p, w)) for w in range(p)]
        out = pool.map(_force_task, jobs, chunksize=1)
        compute_max += max(o[1] for o in out)
        for w, o in enumerate(out):
            last[o[2]["pid"]] = o[2]
            lo, _hi = bounds(n, p, w)
            ax, ay, az = o[0]
            for k in range(len(ax)):
                i = lo + k
                vx[i] = vx[i] + ax[k] * DT
                vy[i] = vy[i] + ay[k] * DT
                vz[i] = vz[i] + az[k] * DT
                x[i] = x[i] + vx[i] * DT
                y[i] = y[i] + vy[i] * DT
                z[i] = z[i] + vz[i] * DT
        ax_, ay_, az_ = array("d", x), array("d", y), array("d", z)
    t2 = time.perf_counter_ns()
    digest = final_digest(x, y, z, vx, vy, vz)
    t3 = time.perf_counter_ns()
    pool.close()
    pool.join()
    t4 = time.perf_counter_ns()
    par = (t2 - t1) / 1e9
    return {"parent_pid": os.getpid(), "worker_pids": pids,
            "t_setup_s": (t1 - t0) / 1e9, "t_parallel_s": par, "t_reduce_s": (t3 - t2) / 1e9,
            "t_teardown_s": (t4 - t3) / 1e9, "t_total_s": (t3 - t0) / 1e9,
            "parent": lc.delta(s0, lc.snapshot()),
            "workers": [{"pid": pid, "cpu_user_s": v["cpu_user_s"], "cpu_sys_s": v["cpu_sys_s"],
                         "peak_rss_bytes": v["peak_rss_bytes"], "source": v["source"]}
                        for pid, v in sorted(last.items())],
            "result": {"n": n, "steps": STEPS, "sum_max_worker_compute_s": compute_max,
                       "comm_and_serial_s": par - compute_max},
            "digest": digest}


# ---------------------------------------------------------------- (b) SharedMemory + Barrier(p)
def _shm_worker(w, p, n, names, ready, bar, q):
    b = lc.worker_begin()
    shs = [shared_memory.SharedMemory(name=nm) for nm in names]
    pos = [s.buf.cast("d") for s in shs[:2]]  # two position buffers: [x(n) y(n) z(n)]
    mas = shs[2].buf.cast("d")
    vel = shs[3].buf.cast("d")
    ms = mas[:n].tolist()
    lo, hi = bounds(n, p, w)
    ready.wait(180)
    cur = 0
    wait_t = 0.0
    for _ in range(STEPS):
        src, dst = pos[cur], pos[1 - cur]
        xs, ys, zs = src[:n].tolist(), src[n:2 * n].tolist(), src[2 * n:].tolist()
        ax, ay, az = accel(xs, ys, zs, ms, lo, hi)
        for k in range(hi - lo):
            i = lo + k
            vx = vel[i] + ax[k] * DT
            vy = vel[n + i] + ay[k] * DT
            vz = vel[2 * n + i] + az[k] * DT
            vel[i], vel[n + i], vel[2 * n + i] = vx, vy, vz
            dst[i] = xs[i] + vx * DT
            dst[n + i] = ys[i] + vy * DT
            dst[2 * n + i] = zs[i] + vz * DT
        tw = time.perf_counter()
        bar.wait(600)
        wait_t += time.perf_counter() - tw
        cur = 1 - cur
    tele = lc.worker_end(b)
    tele["barrier_wait_s"] = wait_t
    for v in pos + [mas, vel]:
        v.release()
    for s in shs:
        s.close()
    q.put({"w": w, "tele": tele})


def run_shm(p, n):
    ctx = mp.get_context("spawn")
    s0 = lc.snapshot()
    t0 = time.perf_counter_ns()
    x, y, z, m = make_particles(n)
    size = 3 * n * 8
    shs = [shared_memory.SharedMemory(create=True, size=size),
           shared_memory.SharedMemory(create=True, size=size),
           shared_memory.SharedMemory(create=True, size=n * 8),
           shared_memory.SharedMemory(create=True, size=size)]
    pos0 = shs[0].buf.cast("d")
    pos0[:n], pos0[n:2 * n], pos0[2 * n:] = array("d", x), array("d", y), array("d", z)
    mv = shs[2].buf.cast("d")
    mv[:] = array("d", m)
    vv = shs[3].buf.cast("d")
    vv[:] = array("d", [0.0]) * (3 * n)
    ready = ctx.Barrier(p + 1)
    bar = ctx.Barrier(p)
    q = ctx.Queue()
    names = [s.name for s in shs]
    procs = [ctx.Process(target=_shm_worker, args=(w, p, n, names, ready, bar, q)) for w in range(p)]
    for pr in procs:
        pr.start()
    ready.wait(180)
    t1 = time.perf_counter_ns()
    tele = [q.get() for _ in range(p)]
    for pr in procs:
        pr.join()
    t2 = time.perf_counter_ns()
    fin = shs[STEPS % 2].buf.cast("d")
    digest = final_digest(fin[:n].tolist(), fin[n:2 * n].tolist(), fin[2 * n:].tolist(),
                          vv[:n].tolist(), vv[n:2 * n].tolist(), vv[2 * n:].tolist())
    t3 = time.perf_counter_ns()
    for v in (fin, pos0, mv, vv):
        v.release()
    for s in shs:
        s.close()
        s.unlink()
    t4 = time.perf_counter_ns()
    tele.sort(key=lambda r: r["w"])
    return {"parent_pid": os.getpid(), "worker_pids": sorted(pr.pid for pr in procs),
            "t_setup_s": (t1 - t0) / 1e9, "t_parallel_s": (t2 - t1) / 1e9, "t_reduce_s": (t3 - t2) / 1e9,
            "t_teardown_s": (t4 - t3) / 1e9, "t_total_s": (t3 - t0) / 1e9,
            "parent": lc.delta(s0, lc.snapshot()), "workers": [r["tele"] for r in tele],
            "result": {"n": n, "steps": STEPS,
                       "max_barrier_wait_s": max(r["tele"]["barrier_wait_s"] for r in tele)},
            "digest": digest}


def calibrate(target):
    n = 600
    x, y, z, m = make_particles(n)
    t = time.perf_counter()
    accel(x, y, z, m, 0, 100)  # 100 * n pair interactions
    per_pair = (time.perf_counter() - t) / (100 * n)
    n1 = int(math.sqrt(target / (STEPS * per_pair)))
    return {"n1": n1, "ns_per_pair": per_pair * 1e9, "steps": STEPS}


def rescale(state, t_meas, target):
    return {**state, "n1": int(state["n1"] * math.sqrt(target / t_meas))}


def run_trial(item, state):
    p = item["p"]
    n = int(round(math.sqrt(p) * state["n1"]))
    fn = run_ipc if item["variant"] == "ipc" else run_shm
    return fn(p, n)


if __name__ == "__main__":
    args = lc.parse_args("task4", target=160.0)
    sched = [{"p": p, "trial": 1, "variant": v} for p in lc.P_LIST for v in ("ipc", "shm")]
    band = (144.0, 176.0) if not args.smoke else (0.0, 1e9)
    lc.run_task("task4", args, sched, calibrate, run_trial, rescale, band, group=lambda r: r["variant"])
