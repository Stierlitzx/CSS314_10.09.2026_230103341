r"""Lab 1.1 - Process identity, oversubscription and pinning telemetry (-np 6).

Each rank collects: PID, parent PID (and the parent's / grandparent's executable name),
MPI processor name and CPU affinity set. ``comm.gather`` (lowercase, pickle) brings the
records to rank 0, which prints them as a table sorted by rank.

Platform note: this workstation runs Windows 11 with Microsoft MPI, so
``os.sched_getaffinity`` does not exist; the handout's psutil fallback is used
(``psutil.Process().cpu_affinity()``, which wraps GetProcessAffinityMask). MS-MPI's
mpiexec has no ``--bind-to core`` / ``--oversubscribe``; its equivalent of
``--bind-to core`` is ``-affinity`` (= ``-affinity_layout spr:L``: one logical core per
process, spread as far apart as possible). Oversubscription is not needed: the CPU has
6 physical / 12 logical cores, so 6 ranks fit.

ANALYSIS
--------
Parent-PID structure. In both runs all six ranks report the *same* parent PID, and that
parent is ``smpd.exe``, whose own parent is ``mpiexec.exe``. MS-MPI never forks ranks
from mpiexec directly: mpiexec contacts the per-node process-manager daemon (SMPD, here a
private instance started for this job) and the daemon creates one child process per
rank with CreateProcess. So the tree is ``mpiexec -> smpd -> {rank0..rank5}``; ranks are
siblings, not children of each other or of rank 0. (Open MPI on Linux shows the same
shape with ``prted``/``orted`` as the shared parent, and Hydra with ``hydra_pmi_proxy``.)
Each run gets fresh smpd/mpiexec PIDs (compare the two tables) because the daemon lives
only as long as the job. All processor names are ``R1`` (single host).

Affinity. Run A (no binding): every rank's mask is the full 0-11, i.e. all 12 logical
CPUs; the Windows scheduler may move any rank to any core, and two ranks can land on
the two SMT siblings of one physical core. Run B (``-affinity``, MS-MPI's
``--bind-to core``): every rank is pinned to exactly one logical CPU, and the CPUs are
0, 2, 4, 6, 8, 10 - one per *physical* core. The core map printed by the script (read
with GetLogicalProcessorInformation, RelationProcessorCore) shows that this
6-core/12-thread CPU pairs SMT siblings as (2k, 2k+1), so the "spread" layout puts the 6
ranks on 6 different physical cores and leaves the hyper-thread siblings (odd CPUs) idle. No two
ranks share a core, so there is no SMT contention and no migration; the cost is that a
rank can no longer use an idle core if its own core is busy with another program.

CAPTURED OUTPUT (pasted by run_labs.py)
---------------------------------------
<<<BEGIN CAPTURED OUTPUT>>>
$ "C:\Program Files\Microsoft MPI\Bin\mpiexec.EXE" -n 6 python lab01_topology.py --label "run A: default launch (no binding flag)"
# 2026-12-10 15:09:04  (free RAM before run: 1408 MiB)
==============================================================================
Lab 1.1 topology telemetry - run A: default launch (no binding flag)
user=aiblb  host=R1  S=998666032  (0x3b866f30)
MPI: Microsoft MPI 10.1.12498.16 | mpi4py 4.1.2 | Python 3.12.0 | ranks=6
rank PIDs: r0=40144, r1=42212, r2=6320, r3=44704, r4=46412, r5=44852
==============================================================================
OS core map (physical core -> logical CPUs): core0:[0, 1]  core1:[2, 3]  core2:[4, 5]  core3:[6, 7]  core4:[8, 9]  core5:[10, 11]
rank | pid   | ppid  | parent   | gppid | grandparent | processor | #cpus | affinity set | physical cores
-----+-------+-------+----------+-------+-------------+-----------+-------+--------------+---------------
0    | 40144 | 31780 | smpd.exe | 40916 | mpiexec.exe | R1        | 12    | 0-11         | 0-5           
1    | 42212 | 31780 | smpd.exe | 40916 | mpiexec.exe | R1        | 12    | 0-11         | 0-5           
2    | 6320  | 31780 | smpd.exe | 40916 | mpiexec.exe | R1        | 12    | 0-11         | 0-5           
3    | 44704 | 31780 | smpd.exe | 40916 | mpiexec.exe | R1        | 12    | 0-11         | 0-5           
4    | 46412 | 31780 | smpd.exe | 40916 | mpiexec.exe | R1        | 12    | 0-11         | 0-5           
5    | 44852 | 31780 | smpd.exe | 40916 | mpiexec.exe | R1        | 12    | 0-11         | 0-5           
logical CPUs on host: 12  physical cores: 6
distinct parent PIDs across ranks: 1 -> [31780]
distinct affinity sets: 1; every rank owns its own physical core (no two ranks can share one): False
# exit code: 0

$ "C:\Program Files\Microsoft MPI\Bin\mpiexec.EXE" -n 6 -affinity python lab01_topology.py --label "run B: -affinity  (MS-MPI 'spr:L', equivalent of --bind-to core)"
# 2026-12-10 15:09:05  (free RAM before run: 1352 MiB)
==============================================================================
Lab 1.1 topology telemetry - run B: -affinity  (MS-MPI 'spr:L', equivalent of --bind-to core)
user=aiblb  host=R1  S=998666032  (0x3b866f30)
MPI: Microsoft MPI 10.1.12498.16 | mpi4py 4.1.2 | Python 3.12.0 | ranks=6
rank PIDs: r0=30372, r1=35436, r2=13296, r3=44796, r4=40540, r5=40444
==============================================================================
OS core map (physical core -> logical CPUs): core0:[0, 1]  core1:[2, 3]  core2:[4, 5]  core3:[6, 7]  core4:[8, 9]  core5:[10, 11]
rank | pid   | ppid  | parent   | gppid | grandparent | processor | #cpus | affinity set | physical cores
-----+-------+-------+----------+-------+-------------+-----------+-------+--------------+---------------
0    | 30372 | 14908 | smpd.exe | 37852 | mpiexec.exe | R1        | 1     | 10           | 5             
1    | 35436 | 14908 | smpd.exe | 37852 | mpiexec.exe | R1        | 1     | 4            | 2             
2    | 13296 | 14908 | smpd.exe | 37852 | mpiexec.exe | R1        | 1     | 8            | 4             
3    | 44796 | 14908 | smpd.exe | 37852 | mpiexec.exe | R1        | 1     | 2            | 1             
4    | 40540 | 14908 | smpd.exe | 37852 | mpiexec.exe | R1        | 1     | 6            | 3             
5    | 40444 | 14908 | smpd.exe | 37852 | mpiexec.exe | R1        | 1     | 0            | 0             
logical CPUs on host: 12  physical cores: 6
distinct parent PIDs across ranks: 1 -> [14908]
distinct affinity sets: 6; every rank owns its own physical core (no two ranks can share one): True
# exit code: 0
<<<END CAPTURED OUTPUT>>>
"""
import argparse
import os

import psutil
from mpi4py import MPI

from mpilab_common import banner, log, table


def proc_name(pid):
    try:
        return psutil.Process(pid).name()
    except (psutil.Error, TypeError):
        return "?"


def affinity():
    if hasattr(os, "sched_getaffinity"):  # Linux path from the handout
        return sorted(os.sched_getaffinity(0))
    return sorted(psutil.Process().cpu_affinity())  # psutil fallback (Windows)


def core_map():
    """physical core index -> list of logical CPUs (SMT siblings), read from the OS."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class INFO(ctypes.Structure):  # SYSTEM_LOGICAL_PROCESSOR_INFORMATION
            _fields_ = [("mask", ctypes.c_size_t), ("rel", ctypes.c_int), ("u", ctypes.c_byte * 16)]
        n = wintypes.DWORD(0)
        k32 = ctypes.windll.kernel32
        k32.GetLogicalProcessorInformation(None, ctypes.byref(n))
        buf = (INFO * (n.value // ctypes.sizeof(INFO)))()
        k32.GetLogicalProcessorInformation(buf, ctypes.byref(n))
        cores = [[b for b in range(64) if i.mask >> b & 1] for i in buf if i.rel == 0]  # RelationProcessorCore
    else:
        sib = set()
        for cpu in sorted(os.sched_getaffinity(0)):
            path = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
            with open(path) as fh:
                sib.add(fh.read().strip())
        cores = [[int(x) for x in t.replace("-", ",").split(",")] for t in sorted(sib)]
    return dict(enumerate(cores))


def compress(cpus):
    """[0,1,2,5] -> '0-2,5'"""
    out, i = [], 0
    while i < len(cpus):
        j = i
        while j + 1 < len(cpus) and cpus[j + 1] == cpus[j] + 1:
            j += 1
        out.append(str(cpus[i]) if i == j else f"{cpus[i]}-{cpus[j]}")
        i = j + 1
    return ",".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    banner(comm, f"Lab 1.1 topology telemetry - {a.label}")

    me = psutil.Process()
    ppid = os.getppid()
    try:
        gppid = psutil.Process(ppid).ppid()
    except psutil.Error:
        gppid = None
    cpus = affinity()
    rec = {
        "rank": rank, "pid": os.getpid(), "ppid": ppid, "parent": proc_name(ppid),
        "gppid": gppid, "grandparent": proc_name(gppid),
        "proc_name": MPI.Get_processor_name(),
        "ncpu": len(cpus), "affinity": compress(cpus),
        "cpu_now": getattr(me, "cpu_num", lambda: "n/a")(),
    }
    cmap = core_map()
    rec["cores"] = sorted(c for c, lcpus in cmap.items() if set(lcpus) & set(cpus))
    allrec = comm.gather(rec, root=0)
    if rank == 0:
        allrec.sort(key=lambda r: r["rank"])
        log("OS core map (physical core -> logical CPUs): "
            + "  ".join(f"core{c}:{l}" for c, l in cmap.items()))
        rows = [[r["rank"], r["pid"], r["ppid"], r["parent"], r["gppid"], r["grandparent"],
                 r["proc_name"], r["ncpu"], r["affinity"], compress(r["cores"])] for r in allrec]
        log(table(rows, ["rank", "pid", "ppid", "parent", "gppid", "grandparent",
                         "processor", "#cpus", "affinity set", "physical cores"]))
        log(f"logical CPUs on host: {psutil.cpu_count()}  physical cores: {psutil.cpu_count(False)}")
        ppids = {r["ppid"] for r in allrec}
        log(f"distinct parent PIDs across ranks: {len(ppids)} -> {sorted(ppids)}")
        sets = [r["affinity"] for r in allrec]
        cores = [tuple(r["cores"]) for r in allrec]
        exclusive = all(len(c) == 1 for c in cores) and len(set(cores)) == len(cores)
        log(f"distinct affinity sets: {len(set(sets))}; every rank owns its own physical core "
            f"(no two ranks can share one): {exclusive}")


if __name__ == "__main__":
    main()
