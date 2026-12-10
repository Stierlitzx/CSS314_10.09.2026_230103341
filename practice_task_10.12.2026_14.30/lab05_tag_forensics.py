r"""Lab 2.1 - Wildcard tag collision and out-of-order envelope matching (-np 5).

Rank 0 collects, ranks 1-4 each send phase 1 then phase 2 (tag = phase). The faulty
collector receives 8 messages with ``source=ANY_SOURCE, tag=ANY_TAG`` and files them under
``results[(source, step)]`` where ``step`` is simply the arrival counter, so the aggregation
assumes steps 0-3 are phase 1 and steps 4-7 are phase 2.

MPI's only ordering guarantee is *non-overtaking per (sender, communicator, tag-match)*:
messages from the same worker arrive in send order, so phase 2 of worker w can never beat
phase 1 of worker w. Across different workers there is no order at all.

The faulty pattern is run 20 times (a Barrier separates rounds so no message leaks into the
next round). For every round we log the arrival sequence and count
  * inversions: pairs (phase-2 msg from worker a) received before (phase-1 msg from worker
    b != a);
  * misfiled slots: phase-2 messages that land in steps 0-3 (and so phase-1 messages in 4-7).
Variant A is the snippet exactly as given; variant B adds a seeded random delay of 0-3 ms
before each worker's sends (``default_rng(S + 1000*round + rank)``), which is how real
workers with uneven compute times behave.

The fix keeps ``MPI.ANY_SOURCE`` (workers are still served in arrival order inside a phase)
but matches only the current phase tag: ``comm.probe(source=ANY_SOURCE, tag=phase,
status=st)``, then ``comm.recv(source=st.Get_source(), tag=phase)``. Phase-2 messages that
arrive early simply wait in MPI's unexpected-message queue until phase 1 is complete.

ANALYSIS
--------
Empirical out-of-order frequency on this machine (20 rounds each):
  * snippet as given: 20/20 rounds (100%) had a phase-2 message from one worker received
    before a phase-1 message from another worker (97 inversions in total). 66 of 160
    messages were filed in the wrong phase slot and step-aligned aggregation was correct in
    0/20 rounds. Without any delay a worker's two sends are only microseconds apart and both
    fit under the eager limit, so the typical arrival order is *worker by worker*
    (``w2p1 w2p2 w3p1 w3p2 ...``) - the opposite of phase by phase.
  * with 0-3 ms seeded jitter: 15/20 rounds (75%) inverted, 32 inversions, 5/20 rounds
    happened to come out phase-ordered by luck.
  * In every sequence a worker's own p1 precedes its own p2: MPI's non-overtaking rule holds
    per sender; only the interleaving across senders is undefined.
The fault is therefore not rare - with fast workers it is the normal case. A program that
ever produced the "right" answer with this code did so by timing luck.

Fixed protocol: ``probe(ANY_SOURCE, tag=phase)`` + ``recv(source=that source, tag=phase)``
gave 0 inversions, 0 misfiled messages and correct aggregation in 40/40 rounds (with and
without jitter). Workers are still accepted in whatever order they arrive *within* a phase
(``ANY_SOURCE``), but a phase-2 envelope can never match while phase 1 is being collected; it
waits in the unexpected-message queue. The probe-then-receive-from-that-source pair also
makes sure the message that was probed is exactly the one received.

CAPTURED OUTPUT (pasted by run_labs.py)
---------------------------------------
<<<BEGIN CAPTURED OUTPUT>>>
$ "C:\Program Files\Microsoft MPI\Bin\mpiexec.EXE" -n 5 python lab05_tag_forensics.py
# 2026-12-10 14:53:54  (free RAM before run: 1606 MiB)
==============================================================================
Lab 2.1 wildcard tag collision / out-of-order envelope matching
user=aiblb  host=R1  S=998666032  (0x3b866f30)
MPI: Microsoft MPI 10.1.12498.16 | mpi4py 4.1.2 | Python 3.12.0 | ranks=5
rank PIDs: r0=44136, r1=46432, r2=29264, r3=28108, r4=38980
==============================================================================

--- FAULTY A: ANY_SOURCE+ANY_TAG, snippet as given ---
  round  0: w2p1 w2p2 w3p1 w3p2 w4p1 w4p2 w1p1 w1p2   inversions= 6 misfiled=4 aggregation_ok=False
  round  1: w1p1 w1p2 w4p1 w2p1 w2p2 w3p1 w3p2 w4p2   inversions= 4 misfiled=2 aggregation_ok=False
  round  2: w3p1 w2p1 w2p2 w3p2 w4p1 w4p2 w1p1 w1p2   inversions= 5 misfiled=4 aggregation_ok=False
  round  3: w3p1 w2p1 w2p2 w3p2 w4p1 w4p2 w1p1 w1p2   inversions= 5 misfiled=4 aggregation_ok=False
  round  4: w3p1 w2p1 w2p2 w3p2 w4p1 w4p2 w1p1 w1p2   inversions= 5 misfiled=4 aggregation_ok=False
  round  5: w2p1 w2p2 w3p1 w3p2 w4p1 w4p2 w1p1 w1p2   inversions= 6 misfiled=4 aggregation_ok=False
  round  6: w2p1 w2p2 w3p1 w3p2 w4p1 w4p2 w1p1 w1p2   inversions= 6 misfiled=4 aggregation_ok=False
  round  7: w3p1 w2p1 w2p2 w3p2 w4p1 w4p2 w1p1 w1p2   inversions= 5 misfiled=4 aggregation_ok=False
  round  8: w3p1 w2p1 w2p2 w3p2 w4p1 w4p2 w1p1 w1p2   inversions= 5 misfiled=4 aggregation_ok=False
  round  9: w4p1 w2p1 w2p2 w3p1 w3p2 w4p2 w1p1 w1p2   inversions= 4 misfiled=2 aggregation_ok=False
  round 10: w4p1 w2p1 w2p2 w3p1 w3p2 w4p2 w1p1 w1p2   inversions= 4 misfiled=2 aggregation_ok=False
  round 11: w4p1 w2p1 w2p2 w3p1 w3p2 w4p2 w1p1 w1p2   inversions= 4 misfiled=2 aggregation_ok=False
  round 12: w2p1 w2p2 w3p1 w3p2 w4p1 w4p2 w1p1 w1p2   inversions= 6 misfiled=4 aggregation_ok=False
  round 13: w3p1 w2p1 w2p2 w3p2 w4p1 w4p2 w1p1 w1p2   inversions= 5 misfiled=4 aggregation_ok=False
  round 14: w4p1 w2p1 w2p2 w3p1 w3p2 w4p2 w1p1 w1p2   inversions= 4 misfiled=2 aggregation_ok=False
  round 15: w4p1 w2p1 w2p2 w3p1 w3p2 w4p2 w1p1 w1p2   inversions= 4 misfiled=2 aggregation_ok=False
  round 16: w4p1 w2p1 w2p2 w4p2 w3p1 w3p2 w1p1 w1p2   inversions= 5 misfiled=4 aggregation_ok=False
  round 17: w4p1 w2p1 w2p2 w3p1 w3p2 w4p2 w1p1 w1p2   inversions= 4 misfiled=2 aggregation_ok=False
  round 18: w3p1 w2p1 w2p2 w3p2 w4p1 w4p2 w1p1 w1p2   inversions= 5 misfiled=4 aggregation_ok=False
  round 19: w4p1 w2p1 w4p2 w2p2 w3p1 w3p2 w1p1 w1p2   inversions= 5 misfiled=4 aggregation_ok=False
  => rounds with phase-2-before-phase-1 (other worker): 20/20 (100%), total inversions 97, misfiled messages 66, rounds with correct aggregation 0/20

--- FAULTY B: same, workers with seeded 0-3 ms jitter ---
  round  0: w2p1 w1p1 w1p2 w3p1 w4p1 w2p2 w3p2 w4p2   inversions= 2 misfiled=2 aggregation_ok=False
  round  1: w2p1 w1p1 w4p1 w1p2 w3p1 w2p2 w3p2 w4p2   inversions= 1 misfiled=2 aggregation_ok=False
  round  2: w4p1 w1p1 w4p2 w2p1 w3p1 w1p2 w3p2 w2p2   inversions= 2 misfiled=2 aggregation_ok=False
  round  3: w3p1 w4p1 w1p1 w4p2 w2p1 w1p2 w3p2 w2p2   inversions= 1 misfiled=2 aggregation_ok=False
  round  4: w4p1 w3p1 w1p1 w2p1 w4p2 w3p2 w2p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round  5: w1p1 w2p1 w4p1 w1p2 w3p1 w4p2 w2p2 w3p2   inversions= 1 misfiled=2 aggregation_ok=False
  round  6: w4p1 w1p1 w4p2 w3p1 w2p1 w1p2 w2p2 w3p2   inversions= 2 misfiled=2 aggregation_ok=False
  round  7: w4p1 w4p2 w2p1 w3p1 w1p1 w2p2 w3p2 w1p2   inversions= 3 misfiled=2 aggregation_ok=False
  round  8: w2p1 w1p1 w3p1 w3p2 w2p2 w4p1 w4p2 w1p2   inversions= 2 misfiled=2 aggregation_ok=False
  round  9: w2p1 w3p1 w2p2 w1p1 w3p2 w4p1 w1p2 w4p2   inversions= 3 misfiled=2 aggregation_ok=False
  round 10: w4p1 w3p1 w2p1 w4p2 w1p1 w1p2 w3p2 w2p2   inversions= 1 misfiled=2 aggregation_ok=False
  round 11: w1p1 w4p1 w3p1 w4p2 w2p1 w1p2 w3p2 w2p2   inversions= 1 misfiled=2 aggregation_ok=False
  round 12: w1p1 w4p1 w1p2 w4p2 w2p1 w3p1 w2p2 w3p2   inversions= 4 misfiled=4 aggregation_ok=False
  round 13: w4p1 w3p1 w4p2 w2p1 w1p1 w2p2 w1p2 w3p2   inversions= 2 misfiled=2 aggregation_ok=False
  round 14: w1p1 w4p1 w3p1 w2p1 w3p2 w2p2 w1p2 w4p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 15: w4p1 w4p2 w2p1 w3p1 w1p1 w3p2 w2p2 w1p2   inversions= 3 misfiled=2 aggregation_ok=False
  round 16: w2p1 w3p1 w1p1 w4p1 w1p2 w2p2 w4p2 w3p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 17: w2p1 w1p1 w2p2 w3p1 w3p2 w1p2 w4p1 w4p2   inversions= 4 misfiled=2 aggregation_ok=False
  round 18: w1p1 w2p1 w3p1 w4p1 w2p2 w1p2 w3p2 w4p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 19: w4p1 w2p1 w3p1 w1p1 w4p2 w2p2 w1p2 w3p2   inversions= 0 misfiled=0 aggregation_ok=True
  => rounds with phase-2-before-phase-1 (other worker): 15/20 (75%), total inversions 32, misfiled messages 32, rounds with correct aggregation 5/20

--- FIXED  A: probe(ANY_SOURCE, tag=phase), no jitter ---
  round  0: w2p1 w3p1 w4p1 w1p1 w2p2 w3p2 w4p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round  1: w4p1 w2p1 w3p1 w1p1 w2p2 w3p2 w4p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round  2: w1p1 w2p1 w3p1 w4p1 w2p2 w3p2 w4p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round  3: w4p1 w2p1 w3p1 w1p1 w2p2 w3p2 w4p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round  4: w4p1 w2p1 w3p1 w1p1 w2p2 w3p2 w4p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round  5: w4p1 w2p1 w3p1 w1p1 w2p2 w3p2 w4p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round  6: w4p1 w2p1 w3p1 w1p1 w2p2 w3p2 w4p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round  7: w4p1 w2p1 w3p1 w1p1 w2p2 w3p2 w4p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round  8: w4p1 w2p1 w3p1 w1p1 w2p2 w3p2 w4p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round  9: w4p1 w2p1 w3p1 w1p1 w2p2 w3p2 w4p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 10: w2p1 w3p1 w4p1 w1p1 w2p2 w3p2 w4p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 11: w4p1 w2p1 w3p1 w1p1 w2p2 w3p2 w4p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 12: w4p1 w2p1 w3p1 w1p1 w2p2 w3p2 w4p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 13: w4p1 w2p1 w3p1 w1p1 w2p2 w3p2 w4p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 14: w4p1 w2p1 w3p1 w1p1 w2p2 w3p2 w4p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 15: w4p1 w2p1 w3p1 w1p1 w2p2 w3p2 w4p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 16: w4p1 w2p1 w3p1 w1p1 w2p2 w3p2 w4p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 17: w4p1 w1p1 w3p1 w2p1 w4p2 w1p2 w3p2 w2p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 18: w3p1 w2p1 w4p1 w1p1 w2p2 w3p2 w4p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 19: w4p1 w2p1 w3p1 w1p1 w2p2 w3p2 w4p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  => rounds with phase-2-before-phase-1 (other worker): 0/20 (0%), total inversions 0, misfiled messages 0, rounds with correct aggregation 20/20

--- FIXED  B: probe(ANY_SOURCE, tag=phase), with jitter ---
  round  0: w1p1 w2p1 w3p1 w4p1 w1p2 w2p2 w3p2 w4p2   inversions= 0 misfiled=0 aggregation_ok=True
  round  1: w1p1 w2p1 w4p1 w3p1 w1p2 w2p2 w3p2 w4p2   inversions= 0 misfiled=0 aggregation_ok=True
  round  2: w1p1 w4p1 w3p1 w2p1 w4p2 w1p2 w3p2 w2p2   inversions= 0 misfiled=0 aggregation_ok=True
  round  3: w3p1 w1p1 w4p1 w2p1 w1p2 w4p2 w2p2 w3p2   inversions= 0 misfiled=0 aggregation_ok=True
  round  4: w4p1 w2p1 w3p1 w1p1 w4p2 w1p2 w2p2 w3p2   inversions= 0 misfiled=0 aggregation_ok=True
  round  5: w1p1 w2p1 w4p1 w3p1 w1p2 w4p2 w2p2 w3p2   inversions= 0 misfiled=0 aggregation_ok=True
  round  6: w4p1 w1p1 w3p1 w2p1 w4p2 w1p2 w3p2 w2p2   inversions= 0 misfiled=0 aggregation_ok=True
  round  7: w4p1 w3p1 w1p1 w2p1 w4p2 w3p2 w2p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round  8: w2p1 w3p1 w1p1 w4p1 w2p2 w3p2 w4p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round  9: w2p1 w3p1 w4p1 w1p1 w2p2 w3p2 w1p2 w4p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 10: w4p1 w3p1 w2p1 w1p1 w4p2 w1p2 w3p2 w2p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 11: w4p1 w1p1 w3p1 w2p1 w4p2 w1p2 w3p2 w2p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 12: w4p1 w1p1 w2p1 w3p1 w1p2 w4p2 w2p2 w3p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 13: w4p1 w3p1 w2p1 w1p1 w4p2 w2p2 w1p2 w3p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 14: w1p1 w4p1 w2p1 w3p1 w3p2 w2p2 w1p2 w4p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 15: w4p1 w2p1 w3p1 w1p1 w4p2 w3p2 w2p2 w1p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 16: w2p1 w3p1 w1p1 w4p1 w1p2 w2p2 w4p2 w3p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 17: w2p1 w1p1 w3p1 w4p1 w2p2 w3p2 w1p2 w4p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 18: w1p1 w3p1 w2p1 w4p1 w2p2 w1p2 w3p2 w4p2   inversions= 0 misfiled=0 aggregation_ok=True
  round 19: w4p1 w2p1 w3p1 w1p1 w2p2 w4p2 w1p2 w3p2   inversions= 0 misfiled=0 aggregation_ok=True
  => rounds with phase-2-before-phase-1 (other worker): 0/20 (0%), total inversions 0, misfiled messages 0, rounds with correct aggregation 20/20

variant                                             | rounds with inversion | inversions | misfiled msgs | correct aggregation
----------------------------------------------------+-----------------------+------------+---------------+--------------------
FAULTY A: ANY_SOURCE+ANY_TAG, snippet as given      | 20/20                 | 97         | 66            | 0/20               
FAULTY B: same, workers with seeded 0-3 ms jitter   | 15/20                 | 32         | 32            | 5/20               
FIXED  A: probe(ANY_SOURCE, tag=phase), no jitter   | 0/20                  | 0          | 0             | 20/20              
FIXED  B: probe(ANY_SOURCE, tag=phase), with jitter | 0/20                  | 0          | 0             | 20/20
# exit code: 0
<<<END CAPTURED OUTPUT>>>
"""
import time

import numpy as np
from mpi4py import MPI

from mpilab_common import S, banner, log, table

ROUNDS = 20


def worker(comm, rank, jitter_rng):
    for phase in [1, 2]:
        if jitter_rng is not None:
            time.sleep(jitter_rng.uniform(0, 0.003))
        payload = (S + rank * 100 + phase)
        comm.send(payload, dest=0, tag=phase)


def faulty_collector(comm):
    results, order = {}, []
    for step in range(8):
        status = MPI.Status()
        val = comm.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
        results[(status.Get_source(), step)] = val
        order.append((status.Get_source(), status.Get_tag()))
    return results, order


def fixed_collector(comm, nworkers):
    results, order = {}, []
    for phase in [1, 2]:                       # strict phase barrier
        for _ in range(nworkers):              # asynchronous arrival inside the phase
            st = MPI.Status()
            comm.probe(source=MPI.ANY_SOURCE, tag=phase, status=st)
            src = st.Get_source()
            results[(src, phase)] = comm.recv(source=src, tag=phase)
            order.append((src, phase))
    return results, order


def inversions(order):
    inv = 0
    for i, (sa, ta) in enumerate(order):
        if ta == 2:
            inv += sum(1 for sb, tb in order[i + 1:] if tb == 1 and sb != sa)
    return inv


def run_variant(comm, name, jitter, fixed):
    rank, size = comm.Get_rank(), comm.Get_size()
    stats = []
    for rnd in range(ROUNDS):
        comm.Barrier()
        if rank == 0:
            res, order = fixed_collector(comm, size - 1) if fixed else faulty_collector(comm)
            inv = inversions(order)
            misfiled = sum(1 for k, (src, tag) in enumerate(order) if (k < 4) != (tag == 1))
            if fixed:
                correct = all(res[(w, p)] == S + w * 100 + p for w in range(1, size) for p in (1, 2))
            else:
                # step-aligned aggregation: phase = 1 for steps 0-3, 2 for steps 4-7
                correct = all(v == S + src * 100 + (1 if step < 4 else 2) for (src, step), v in res.items())
            stats.append((rnd, order, inv, misfiled, correct))
        else:
            rng = np.random.default_rng(S + 1000 * rnd + rank) if jitter else None
            worker(comm, rank, rng)
    comm.Barrier()
    if rank == 0:
        log(f"\n--- {name} ---")
        for rnd, order, inv, mis, ok in stats:
            seq = " ".join(f"w{s}p{t}" for s, t in order)
            log(f"  round {rnd:2d}: {seq}   inversions={inv:2d} misfiled={mis} aggregation_ok={ok}")
        n_bad = sum(1 for s in stats if s[2] > 0)
        log(f"  => rounds with phase-2-before-phase-1 (other worker): {n_bad}/{ROUNDS} "
            f"({100 * n_bad / ROUNDS:.0f}%), total inversions {sum(s[2] for s in stats)}, "
            f"misfiled messages {sum(s[3] for s in stats)}, "
            f"rounds with correct aggregation {sum(1 for s in stats if s[4])}/{ROUNDS}")
        return [name, f"{n_bad}/{ROUNDS}", sum(s[2] for s in stats), sum(s[3] for s in stats),
                f"{sum(1 for s in stats if s[4])}/{ROUNDS}"]


def main():
    comm = MPI.COMM_WORLD
    banner(comm, "Lab 2.1 wildcard tag collision / out-of-order envelope matching")
    rows = [
        run_variant(comm, "FAULTY A: ANY_SOURCE+ANY_TAG, snippet as given", jitter=False, fixed=False),
        run_variant(comm, "FAULTY B: same, workers with seeded 0-3 ms jitter", jitter=True, fixed=False),
        run_variant(comm, "FIXED  A: probe(ANY_SOURCE, tag=phase), no jitter", jitter=False, fixed=True),
        run_variant(comm, "FIXED  B: probe(ANY_SOURCE, tag=phase), with jitter", jitter=True, fixed=True),
    ]
    if comm.Get_rank() == 0:
        log("\n" + table(rows, ["variant", "rounds with inversion", "inversions", "misfiled msgs",
                                "correct aggregation"]))


if __name__ == "__main__":
    main()
