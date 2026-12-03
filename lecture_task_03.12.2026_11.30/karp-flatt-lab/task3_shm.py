"""Task 3 - same stencil as Task 2 on shared_memory.SharedMemory with double buffering and Barrier(p).
Workers read buffer A, write buffer B, meet at the barrier, swap.  Same fixed config as Task 2 => same SHA-256.
Row slices are 2048 B aligned (a multiple of the 64 B cache line), so slices never share a cache line."""
import os
import time
from multiprocessing import shared_memory

import kf_common as kf
import kf_stencil as st


def shm_worker(name_a, name_b, H, W, steps, r0, r1, barrier, start, q, wid, hang_s):
    a = shared_memory.SharedMemory(name=name_a)
    b = shared_memory.SharedMemory(name=name_b)
    bufs = [a.buf, b.buf]
    start.wait(300)
    tele0 = kf.tele_begin()
    src, dst = 0, 1
    comp_ns = wait_ns = 0
    for _ in range(steps):
        sb, db = bufs[src], bufs[dst]
        c0 = time.perf_counter_ns()
        top = bytes(sb[((r0 - 1) % H) * W:((r0 - 1) % H + 1) * W])
        bot = bytes(sb[(r1 % H) * W:(r1 % H + 1) * W])
        mid = sb[r0 * W:r1 * W]
        o = r0 * W
        for row in st.step_rows(mid, top, bot, r1 - r0, W):
            db[o:o + W] = row
            o += W
        del mid
        c1 = time.perf_counter_ns()
        barrier.wait(hang_s)
        c2 = time.perf_counter_ns()
        comp_ns += c1 - c0
        wait_ns += c2 - c1
        src, dst = dst, src
    t = kf.tele_end(tele0)
    t.update(wid=wid, rows=[r0, r1], compute_s=comp_ns / 1e9, barrier_wait_s=wait_ns / 1e9,
             cpu_total_s=kf.proc_cpu_s())
    sb = db = None
    bufs = None
    try:
        a.close()
        b.close()
    except BufferError:
        pass
    q.put(t)


def trial(item, state):
    import multiprocessing as mp
    p, H, W, steps = item["p"], state["H"], state["W"], state["steps"]
    ctx = mp.get_context("spawn")
    seed = kf.seed_bytes()
    t0 = time.perf_counter_ns()
    grid = st.init_grid(seed, H, W)
    A = shared_memory.SharedMemory(create=True, size=H * W)
    B = shared_memory.SharedMemory(create=True, size=H * W)
    procs = []
    try:
        A.buf[:H * W] = grid
        barrier, start, q = ctx.Barrier(p), ctx.Barrier(p + 1), ctx.Queue()
        rg = [(i * H // p, (i + 1) * H // p) for i in range(p)]
        for i, (r0, r1) in enumerate(rg):
            pr = ctx.Process(target=shm_worker, args=(A.name, B.name, H, W, steps, r0, r1, barrier, start, q, i,
                                                      state["hang_s"]))
            pr.start()
            procs.append(pr)
        start.wait(300)
        t1 = time.perf_counter_ns()
        tele = [q.get(timeout=state["hang_s"]) for _ in range(p)]
        t2 = time.perf_counter_ns()
        final = A if steps % 2 == 0 else B
        digest = st.digest_grid(final.buf[:H * W])
        t3 = time.perf_counter_ns()
        for pr in procs:
            pr.join(60)
    finally:
        for pr in procs:
            if pr.is_alive():
                pr.terminate()
        final = None
        for s in (A, B):
            try:
                s.close()
            except BufferError:
                pass
            try:
                s.unlink()
            except (FileNotFoundError, OSError):
                pass
    tele.sort(key=lambda t: t["wid"])
    return {"parent_pid": os.getpid(), "worker_pids": [pr.pid for pr in procs],
            "worker_cpu_s": [t["cpu_total_s"] for t in tele],
            "perf_counter_ns_start": t0, "perf_counter_ns_end": t3,
            "t_setup_s": (t1 - t0) / 1e9, "t_parallel_s": (t2 - t1) / 1e9, "t_reduce_s": (t3 - t2) / 1e9,
            "t_total_s": (t3 - t0) / 1e9, "workers": tele,
            "barrier_wait_mean_s": sum(t["barrier_wait_s"] for t in tele) / p,
            "result": {"H": H, "W": W, "steps": steps}, "digest": digest}


def main():
    a = kf.parse_args("task3", H=st.H, steps=st.STEPS)
    if a.smoke:
        a.H, a.steps = 32, 20
    state = {"H": a.H, "W": st.W, "steps": a.steps, "hang_s": 900.0}
    sched = []
    for r in range(1, a.rounds + 1):
        for p in a.plist:
            sched.append({"p": p, "trial": r, "variant": "shm_barrier", "workload": "stencil"})
    kf.run_task("task3", a, sched, state, trial)


if __name__ == "__main__":
    main()
