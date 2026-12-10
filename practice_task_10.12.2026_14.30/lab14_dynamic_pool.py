r"""Lab 4.4 - Master-worker dynamic task pool with poison-pill termination (-np 6).

Rank 0 is the scheduler and ranks 1-5 are the workers. Task t (t = 0..63) factorises
    N_t = 10^12 + (S % 10^6) + t * 9973
by trial division (2, then odd d while d*d <= remaining cofactor), so it also decides whether
N_t is prime. The cost changes a lot between tasks: a small factor shrinks the cofactor and
ends the search early, while a prime N_t needs ~5*10^5 trial divisions.

Protocol (TAG_WORK = 1, TAG_STOP = 2, TAG_RESULT = 3):
  1. rank 0 sends one task to each worker;
  2. event loop: ``comm.probe(source=ANY_SOURCE, tag=TAG_RESULT)`` -> receive the result from
     whichever worker finished first, record result + execution time, and immediately send
     that worker the next unscheduled task;
  3. when all 64 results are in, a TAG_STOP poison pill goes to every worker. A worker leaves
     its loop when it receives one.
Workers measure their busy time with ``time.process_time()`` (CPU) and ``perf_counter``.
After the pool has shut down, rank 0 runs all 64 tasks serially (so the baseline does not
compete with workers), checks that both runs found the same factorisations, and reports the
speed-up. From the measured per-task times it also computes the makespan a static
round-robin split (task t -> worker 1 + t % 5) would have had.

ANALYSIS
--------
Task costs are very uneven: 0.03 ms (N_t has only small factors) up to 108 ms (N_t prime,
~5*10^5 trial divisions), a 4204x spread. 4 of the 64 numbers are prime.

Load balance: workers processed 5 / 19 / 20 / 11 / 9 tasks. The counts are deliberately
unequal: worker 1 drew the expensive t = 0 and the prime t = 47, so it took few tasks, while
workers 2 and 3 cycled through many cheap ones. Busy time is nevertheless close to even
(0.12-0.20 s wall, max/mean 1.19). Note on the CPU column: on Windows ``process_time()``
advances in clock ticks of 1/64 s = 15.625 ms. Every value in that column is a multiple of
it (0.171875 = 11 ticks, 0.109375 = 7, ...), and a sub-millisecond task reads as 0 or 1
tick. The CPU column is only accurate to +-15.6 ms, so the busy-wall column
(``perf_counter``) is the one used for the load-balance figures. A static round-robin split of the *same* measured task times
would have had a makespan of 0.263 s (max/mean 1.59) instead of 0.197 s, so dynamic
scheduling cut the makespan by 25% here. The remaining imbalance comes from the
last prime tasks starting late, and no scheduler can split a single task.

Speed-up: serial baseline 0.777 s vs 0.198 s with 5 workers = **3.93x (79% efficiency)**.
The ideal is limited by (a) the longest single task (108 ms, more than half of the parallel
time), (b) the round-trip of a pickled send/recv per task (tens of microseconds, which is
large next to the many sub-millisecond tasks), and (c) the whole job being only ~0.2 s, so
start-up effects matter. Results are identical to the serial run and every factorisation
multiplies back to N_t. All workers received TAG_STOP, returned their statistics and exited.

CAPTURED OUTPUT (pasted by run_labs.py)
---------------------------------------
<<<BEGIN CAPTURED OUTPUT>>>
$ "C:\Program Files\Microsoft MPI\Bin\mpiexec.EXE" -n 6 python lab14_dynamic_pool.py
# 2026-12-10 15:05:01  (free RAM before run: 647 MiB)
==============================================================================
Lab 4.4 dynamic task pool: 64 factorisation tasks, 5 workers
user=aiblb  host=R1  S=998666032  (0x3b866f30)
MPI: Microsoft MPI 10.1.12498.16 | mpi4py 4.1.2 | Python 3.12.0 | ranks=6
rank PIDs: r0=30496, r1=34464, r2=1812, r3=17156, r4=29128, r5=43100
==============================================================================
N_0 = 1,000,000,666,032  (S % 10^6 = 666032),  N_63 = 1,000,001,294,331
sample of tasks (t, N_t, factorisation, wall ms, worker):
  t= 0 N=1000000666032 = 2 * 2 * 2 * 2 * 3 * 20833347209             14.73 ms  worker 1
  t= 1 N=1000000676005 = 5 * 61 * 317 * 563 * 18371                   0.06 ms  worker 2
  t= 2 N=1000000685978 = 2 * 7 * 173 * 251 * 1644949                  0.14 ms  worker 3
  t= 3 N=1000000695951 = 3 * 3 * 3 * 29 * 5659 * 225683               0.42 ms  worker 4
  t= 4 N=1000000705924 = 2 * 2 * 11 * 11 * 2066117161                 5.00 ms  worker 5
  t= 5 N=1000000715897 = 367 * 2724797591                             5.29 ms  worker 2
  t=29 N=1000000955249 = 1000000955249                               89.42 ms  worker 2  PRIME
  t=43 N=1000001094871 = 1000001094871                               96.51 ms  worker 4  PRIME
  t=47 N=1000001134763 = 1000001134763                              108.04 ms  worker 1  PRIME
task wall time: min 0.03 ms, max 108.04 ms, ratio 4204x; primes among the 64: 4

worker | tasks | busy CPU s (process_time) | busy wall s | utilisation of parallel wall
-------+-------+---------------------------+-------------+-----------------------------
1      | 5     | 0.172                     | 0.193       | 97.4%                       
2      | 19    | 0.109                     | 0.121       | 61.0%                       
3      | 20    | 0.125                     | 0.141       | 71.3%                       
4      | 11    | 0.172                     | 0.174       | 88.1%                       
5      | 9     | 0.188                     | 0.197       | 99.4%                       
tasks per worker: [5, 19, 20, 11, 9] (sum 64); busy-time imbalance max/mean = 1.191
static round-robin (t -> worker 1 + t % 5) makespan from the same task times: 0.263s (max/mean 1.593) vs dynamic 0.197s

parallel wall time (5 workers, dispatch to last result): 0.198s
serial baseline on rank 0:                               0.777s
speed-up = 3.93x on 5 workers (efficiency 79%)
results identical to serial run: True; every factorisation multiplies back to N_t: True
poison pills sent to all workers; all workers returned their statistics and exited cleanly
# exit code: 0
<<<END CAPTURED OUTPUT>>>
"""
import math
import time

from mpi4py import MPI

from mpilab_common import S, banner, log, table

TAG_WORK, TAG_STOP, TAG_RESULT = 1, 2, 3
NTASKS = 64


def task_n(t):
    return 10 ** 12 + (S % 10 ** 6) + t * 9973


def factorize(n):
    f, m = [], n
    while m % 2 == 0:
        f.append(2)
        m //= 2
    d = 3
    while d * d <= m:
        while m % d == 0:
            f.append(d)
            m //= d
        d += 2
    if m > 1:
        f.append(m)
    return f


def worker(comm):
    st = MPI.Status()
    busy_cpu = busy_wall = 0.0
    done = 0
    while True:
        msg = comm.recv(source=0, tag=MPI.ANY_TAG, status=st)
        if st.Get_tag() == TAG_STOP:
            break
        t, n = msg
        c0, w0 = time.process_time(), time.perf_counter()
        fac = factorize(n)
        cpu, wall = time.process_time() - c0, time.perf_counter() - w0
        busy_cpu += cpu
        busy_wall += wall
        done += 1
        comm.send((t, fac, cpu, wall), dest=0, tag=TAG_RESULT)
    return done, busy_cpu, busy_wall


def scheduler(comm, nworkers):
    results, owner, log_lines = {}, {}, []
    nxt = 0
    t0 = MPI.Wtime()
    for w in range(1, nworkers + 1):              # 1. initial dispatch
        comm.send((nxt, task_n(nxt)), dest=w, tag=TAG_WORK)
        owner[nxt] = w
        nxt += 1
    st = MPI.Status()
    while len(results) < NTASKS:                 # 2. event loop
        comm.probe(source=MPI.ANY_SOURCE, tag=TAG_RESULT, status=st)
        src = st.Get_source()
        t, fac, cpu, wall = comm.recv(source=src, tag=TAG_RESULT)
        results[t] = (fac, cpu, wall, src)
        if nxt < NTASKS:
            comm.send((nxt, task_n(nxt)), dest=src, tag=TAG_WORK)
            owner[nxt] = src
            nxt += 1
    t_par = MPI.Wtime() - t0
    for w in range(1, nworkers + 1):              # 3. poison pills
        comm.send(None, dest=w, tag=TAG_STOP)
    return results, t_par


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    banner(comm, f"Lab 4.4 dynamic task pool: {NTASKS} factorisation tasks, {size - 1} workers")
    if rank == 0:
        results, t_par = scheduler(comm, size - 1)
        stats = comm.gather(None, root=0)
    else:
        stats = worker(comm)
        comm.gather(stats, root=0)
        return

    # serial baseline after the workers have stopped
    t0 = time.perf_counter()
    serial = {t: factorize(task_n(t)) for t in range(NTASKS)}
    t_ser = time.perf_counter() - t0

    same = all(serial[t] == results[t][0] for t in range(NTASKS))
    products_ok = all(math.prod(results[t][0]) == task_n(t) for t in range(NTASKS))
    primes = [t for t in range(NTASKS) if len(results[t][0]) == 1]
    walls = [results[t][2] for t in range(NTASKS)]

    log(f"N_0 = {task_n(0):,}  (S % 10^6 = {S % 10 ** 6}),  N_63 = {task_n(63):,}")
    log("sample of tasks (t, N_t, factorisation, wall ms, worker):")
    for t in list(range(0, 6)) + sorted(primes)[:3]:
        fac, cpu, wall, w = results[t]
        log(f"  t={t:2d} N={task_n(t)} = {' * '.join(map(str, fac)):<40} {1e3 * wall:8.2f} ms  worker {w}"
            + ("  PRIME" if len(fac) == 1 else ""))
    log(f"task wall time: min {1e3 * min(walls):.2f} ms, max {1e3 * max(walls):.2f} ms, "
        f"ratio {max(walls) / min(walls):.0f}x; primes among the 64: {len(primes)}")

    rows = []
    for w in range(1, size):
        done, cpu, wall = stats[w]
        rows.append([w, done, f"{cpu:.3f}", f"{wall:.3f}", f"{100 * wall / t_par:.1f}%"])
    log("\n" + table(rows, ["worker", "tasks", "busy CPU s (process_time)", "busy wall s",
                            "utilisation of parallel wall"]))
    busy = [stats[w][2] for w in range(1, size)]
    log(f"tasks per worker: {[stats[w][0] for w in range(1, size)]} (sum {sum(s[0] for s in stats[1:])}); "
        f"busy-time imbalance max/mean = {max(busy) / (sum(busy) / len(busy)):.3f}")
    static = [sum(walls[t] for t in range(NTASKS) if 1 + t % (size - 1) == w) for w in range(1, size)]
    log(f"static round-robin (t -> worker 1 + t % 5) makespan from the same task times: {max(static):.3f}s "
        f"(max/mean {max(static) / (sum(static) / len(static)):.3f}) vs dynamic {max(busy):.3f}s")
    log(f"\nparallel wall time (5 workers, dispatch to last result): {t_par:.3f}s")
    log(f"serial baseline on rank 0:                               {t_ser:.3f}s")
    log(f"speed-up = {t_ser / t_par:.2f}x on {size - 1} workers (efficiency {100 * t_ser / t_par / (size - 1):.0f}%)")
    log(f"results identical to serial run: {same}; every factorisation multiplies back to N_t: {products_ok}")
    log("poison pills sent to all workers; all workers returned their statistics and exited cleanly")


if __name__ == "__main__":
    main()
