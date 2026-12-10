r"""Lab 2.3 - Collective divergence and the conditional-barrier deadlock (-np 4).

Faulty solver (every rank):
    for it in range(1, 500):
        res = abs(np.sin(S + rank * it))
        if res < 0.05: break                       # <- local decision
        global_max = comm.allreduce(res, op=MPI.MAX)  # <- collective
A collective must be called by *every* rank of the communicator the same number of times.
The first rank that breaks stops calling allreduce, and the others wait forever in the
allreduce of that iteration.

``python lab07_collective_sync.py`` (driver mode, MPI not initialised):
  1. predicts every rank's local exit iteration from the formula (pure NumPy);
  2. runs the faulty loop as ``mpiexec -n 4 ... --faulty``. Each rank has a watchdog
     thread: if its iteration counter stops moving for 3 s it reports the iteration and
     call it is blocked in and exits (``os._exit``); the driver then kills the process tree;
  3. runs the fixed protocol ``--fixed``: every rank computes its residual, then ONE
     collective per iteration is called unconditionally by all ranks, and the loop exit
     depends only on the collective result, so all ranks leave on the same iteration.
     The fixed run also evaluates LOR (any rank converged), LAND (all converged) and the
     global MAX residual every iteration and reports when each criterion is first met.

ANALYSIS
--------
Divergence iteration for S = 998666032: rank 2 is the first to satisfy its local test,
|sin(S + 22)| = 0.049129 < 0.05 at **it = 11**. It breaks out of the loop and never calls
allreduce #11. Ranks 0, 1 and 3 enter allreduce #11 and wait for rank 2 forever; their
watchdogs all report "blocked in allreduce at it=11" (prediction and run agree). Rank 2
itself finalised and exited. Ranks 1 and 3 would have left at it = 22, and rank 0 never
would: for rank 0 the formula is |sin(S + 0*it)| = |sin(S)| = 0.057968 on every iteration,
which is above the tolerance.

Fixed protocol: the decision to stop is made from a collective result that every rank
computes in the same iteration, so every rank calls exactly the same sequence of
collectives. Outcomes of the three criteria over it = 1..499:
  * LOR  (any rank converged)          : first true at it = 11
  * LAND (all ranks converged)          : never - rank 0 cannot converge
  * global MAX residual < 0.05          : never (same as LAND); best value 0.057968
Since LAND/MAX can never be met with this seed (the loop would just run to the 499 cap), the
production loop uses MPI.LOR: all four ranks leave together at **it = 11**. The converged
residual is the MIN over ranks, 0.049129 (rank 2). The MAX over ranks at that iteration,
0.999000 (rank 3), is printed too, to show that the other ranks are *not* converged: LOR
means "stop when the first sub-problem converges", which is the same stopping point the
faulty code reached, minus the hang. If the application needs every rank converged, use
LAND / MAX with an iteration cap. For this S it would hit the cap, because rank 0's
residual is constant. That is a property of the test formula, not of MPI.

CAPTURED OUTPUT (pasted by run_labs.py)
---------------------------------------
<<<BEGIN CAPTURED OUTPUT>>>
$ python lab07_collective_sync.py
# 2026-12-10 15:00:36  (free RAM before run: 388 MiB)
==============================================================================
Lab 2.3 collective divergence (driver mode)
user=aiblb  host=R1  S=998666032  (0x3b866f30)  driver pid=29412
==============================================================================
predicted local exit iteration of each rank (first it with |sin(S + rank*it)| < 0.05):
  rank 0: never (|sin(S)| = 0.057968 for every it)
  rank 1: it=22
  rank 2: it=11
  rank 3: it=22
=> first rank to leave: rank(s) [2] at it=11; the others must hang inside allreduce #11

--- FAULTY run (mpiexec -n 4 ... --faulty) ---
  EXIT  rank 2 pid 43124: local res=0.049129 < 0.05 at it=11 -> breaks out of the loop (stops calling allreduce)
  HANG  rank 3 pid 42704: no progress for 3 s, blocked in allreduce at it=11
  HANG  rank 0 pid 37012: no progress for 3 s, blocked in allreduce at it=11
  HANG  rank 1 pid 11300: no progress for 3 s, blocked in allreduce at it=11
  job ended after 3.7s with exit code 4294967293 (watchdog-terminated hang)

--- FIXED run (mpiexec -n 4 ... --fixed) ---
==============================================================================
Lab 2.3 fixed termination protocol
user=aiblb  host=R1  S=998666032  (0x3b866f30)
MPI: Microsoft MPI 10.1.12498.16 | mpi4py 4.1.2 | Python 3.12.0 | ranks=4
rank PIDs: r0=42324, r1=43872, r2=35428, r3=22276
==============================================================================
criterion first met (iteration, global max residual, global min residual):
  LOR     : it=11  max=0.999000  min=0.049129
  LAND    : never in 1..499; smallest global max residual = 0.057968 (rank 0: |sin(S + 0*it)| = |sin(S)| is constant)
  MAX<tol : never in 1..499; smallest global max residual = 0.057968 (rank 0: |sin(S + 0*it)| = |sin(S)| is constant)

production protocol: stop together when ANY rank converges (MPI.LOR)
rank | pid   | left loop at it | local res | local res < 0.05
-----+-------+-----------------+-----------+-----------------
0    | 42324 | 11              | 0.057968  | False           
1    | 43872 | 11              | 0.998565  | False           
2    | 35428 | 11              | 0.049129  | True            
3    | 22276 | 11              | 0.999000  | False           
ALL RANKS TERMINATED TOGETHER at it=11; global residual (MAX over ranks) = 0.999000, global MIN residual = 0.049129
  job finished in 0.7s with exit code 0
# exit code: 0
<<<END CAPTURED OUTPUT>>>
"""
import os
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

from mpilab_common import HOST, S, USER, log, table

NP, TOL, MAXIT = 4, 0.05, 500
HERE = os.path.dirname(os.path.abspath(__file__))


def predict(size=NP):
    exits = {}
    for r in range(size):
        exits[r] = next((it for it in range(1, MAXIT) if abs(np.sin(S + r * it)) < TOL), None)
    return exits


# ------------------------------------------------------------------ MPI jobs
def job_faulty():
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    state = {"it": 0, "where": "start", "t": time.time()}

    def watchdog():
        while True:
            time.sleep(0.2)
            if time.time() - state["t"] > 3.0:
                print(f"HANG  rank {rank} pid {os.getpid()}: no progress for 3 s, blocked in "
                      f"{state['where']} at it={state['it']}", flush=True)
                os._exit(4)

    threading.Thread(target=watchdog, daemon=True).start()
    comm.Barrier()
    state["t"] = time.time()
    # ---- FAULTY SNIPPET ----
    for it in range(1, 500):
        res = abs(np.sin(S + rank * it))
        state.update(it=it, where="allreduce", t=time.time())
        if res < 0.05:
            print(f"EXIT  rank {rank} pid {os.getpid()}: local res={res:.6f} < 0.05 at it={it} "
                  f"-> breaks out of the loop (stops calling allreduce)", flush=True)
            state.update(where="post-loop MPI_Finalize")
            break
        global_max = comm.allreduce(res, op=MPI.MAX)  # noqa: F841
    # ------------------------
    state["t"] = time.time()
    # the rank that left the loop now finalises; finalisation never completes either,
    # because the other ranks never get there - the watchdog reports that too


def job_fixed():
    from mpi4py import MPI
    from mpilab_common import banner
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    banner(comm, "Lab 2.3 fixed termination protocol")

    # (a) diagnostic sweep: all ranks run every iteration, every criterion is collective
    first = {"LOR": None, "LAND": None, "MAX<tol": None}
    max_hist = []
    for it in range(1, MAXIT):
        res = abs(np.sin(S + rank * it))
        local = np.array([res, -res, float(res < TOL)])
        glob = np.empty(3)
        comm.Allreduce(local, glob, op=MPI.MAX)
        gmax, gmin = glob[0], -glob[1]
        anyc = comm.allreduce(res < TOL, op=MPI.LOR)
        allc = comm.allreduce(res < TOL, op=MPI.LAND)
        max_hist.append(gmax)
        for k, cond in (("LOR", anyc), ("LAND", allc), ("MAX<tol", gmax < TOL)):
            if cond and first[k] is None:
                first[k] = (it, gmax, gmin)
    if rank == 0:
        log("criterion first met (iteration, global max residual, global min residual):")
        for k, v in first.items():
            log(f"  {k:8s}: " + (f"it={v[0]}  max={v[1]:.6f}  min={v[2]:.6f}" if v else
                                 f"never in 1..{MAXIT - 1}; smallest global max residual = "
                                 f"{min(max_hist):.6f} (rank 0: |sin(S + 0*it)| = |sin(S)| is constant)"))

    # (b) production protocol: one collective per iteration, called unconditionally
    it_done, gres = None, None
    for it in range(1, MAXIT):
        res = abs(np.sin(S + rank * it))
        converged_any = comm.allreduce(res < TOL, op=MPI.LOR)   # every rank, every iteration
        if converged_any:
            gres = comm.allreduce(res, op=MPI.MAX)
            gmin = comm.allreduce(res, op=MPI.MIN)
            it_done = it
            break
    trace = comm.gather((rank, os.getpid(), it_done, abs(np.sin(S + rank * it_done))), root=0)
    if rank == 0:
        log("\nproduction protocol: stop together when ANY rank converges (MPI.LOR)")
        log(table([[r, pid, i, f"{v:.6f}", v < TOL] for r, pid, i, v in trace],
                  ["rank", "pid", "left loop at it", "local res", "local res < 0.05"]))
        log(f"ALL RANKS TERMINATED TOGETHER at it={it_done}; global residual (MAX over ranks) = "
            f"{gres:.6f}, global MIN residual = {gmin:.6f}")


# ------------------------------------------------------------------ driver
def mpirun(arg, timeout):
    cmd = [shutil.which("mpiexec") or "mpiexec", "-n", str(NP), sys.executable,
           os.path.abspath(__file__), arg]
    p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    try:
        out, _ = p.communicate(timeout=timeout)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
        out, _ = p.communicate()
        rc = "killed by driver timeout"
    return out, rc, time.time() - t0


def driver():
    log("=" * 78)
    log("Lab 2.3 collective divergence (driver mode)")
    log(f"user={USER}  host={HOST}  S={S}  (0x{S:08x})  driver pid={os.getpid()}")
    log("=" * 78)
    ex = predict()
    log("predicted local exit iteration of each rank (first it with |sin(S + rank*it)| < 0.05):")
    for r, it in ex.items():
        log(f"  rank {r}: " + (f"it={it}" if it else f"never (|sin(S)| = {abs(np.sin(S)):.6f} for every it)"))
    first = min(it for it in ex.values() if it)
    log(f"=> first rank to leave: rank(s) {[r for r, i in ex.items() if i == first]} at it={first}; "
        f"the others must hang inside allreduce #{first}")

    log("\n--- FAULTY run (mpiexec -n 4 ... --faulty) ---")
    out, rc, dt = mpirun("--faulty", timeout=60)
    for line in out.splitlines():
        if line.startswith(("EXIT", "HANG")):
            log("  " + line)
    log(f"  job ended after {dt:.1f}s with exit code {rc} (watchdog-terminated hang)")

    log("\n--- FIXED run (mpiexec -n 4 ... --fixed) ---")
    out, rc, dt = mpirun("--fixed", timeout=120)
    log(out.rstrip())
    log(f"  job finished in {dt:.1f}s with exit code {rc}")


if __name__ == "__main__":
    if "--faulty" in sys.argv:
        job_faulty()
    elif "--fixed" in sys.argv:
        job_fixed()
    else:
        driver()
