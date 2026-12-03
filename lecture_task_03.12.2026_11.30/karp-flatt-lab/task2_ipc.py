"""Task 2 - stencil with Pool.map: every step the parent scatters slices + ghost rows (pickled through pipes)
and gathers the new slices from the return values.  p=1 is the plain in-process serial loop."""
import os
import time

import kf_common as kf
import kf_stencil as st


def block_worker(block):
    w = kf.PARAMS["W"]
    n = len(block) // w - 2
    mv = memoryview(block)
    return b"".join(st.step_rows(mv[w:w * (n + 1)], mv[:w], mv[w * (n + 1):], n, w))


def trial(item, state):
    p, H, W, steps = item["p"], state["H"], state["W"], state["steps"]
    seed = kf.seed_bytes()
    t0 = time.perf_counter_ns()
    grid = st.init_grid(seed, H, W)
    pids, pool, worker_cpu = [os.getpid()], None, None
    sent = scatter_ns = gather_ns = 0
    if p > 1:
        pool, pids = kf.start_pool(p, {"W": W})
    t1 = time.perf_counter_ns()
    try:
        if p == 1:
            for _ in range(steps):
                grid = b"".join(st.step_rows(memoryview(grid), grid[-W:], grid[:W], H, W))
        else:
            rg = [(i * H // p, (i + 1) * H // p) for i in range(p)]
            for _ in range(steps):
                s0 = time.perf_counter_ns()
                args = []
                for r0, r1 in rg:
                    top = grid[((r0 - 1) % H) * W:((r0 - 1) % H + 1) * W]
                    bot = grid[(r1 % H) * W:(r1 % H + 1) * W]
                    args.append(b"".join((top, grid[r0 * W:r1 * W], bot)))
                s1 = time.perf_counter_ns()
                parts = pool.map_async(block_worker, args, chunksize=1).get(state["hang_s"])
                s2 = time.perf_counter_ns()
                grid = b"".join(parts)
                s3 = time.perf_counter_ns()
                scatter_ns += s1 - s0
                gather_ns += s3 - s2
                sent += sum(len(a) for a in args) + sum(len(x) for x in parts)
        t2 = time.perf_counter_ns()
        worker_cpu = kf.cpu_of(pids) if p > 1 else None
    finally:
        if pool is not None:
            pool.terminate()
    digest = st.digest_grid(grid)
    t3 = time.perf_counter_ns()
    return {"parent_pid": os.getpid(), "worker_pids": pids if p > 1 else [], "worker_cpu_s": worker_cpu,
            "perf_counter_ns_start": t0, "perf_counter_ns_end": t3,
            "t_setup_s": (t1 - t0) / 1e9, "t_parallel_s": (t2 - t1) / 1e9, "t_reduce_s": (t3 - t2) / 1e9,
            "t_total_s": (t3 - t0) / 1e9, "bytes_through_pipes": sent,
            "parent_scatter_s": scatter_ns / 1e9, "parent_gather_s": gather_ns / 1e9,
            "workers": [], "result": {"H": H, "W": W, "steps": steps}, "digest": digest}


def main():
    a = kf.parse_args("task2", H=st.H, steps=st.STEPS)
    if a.smoke:
        a.H, a.steps = 32, 20
    state = {"H": a.H, "W": st.W, "steps": a.steps, "hang_s": 900.0}
    sched = []
    for r in range(1, a.rounds + 1):
        for p in a.plist:
            sched.append({"p": p, "trial": r, "variant": "serial" if p == 1 else "pool_map", "workload": "stencil"})
    kf.run_task("task2", a, sched, state, trial)


if __name__ == "__main__":
    main()
