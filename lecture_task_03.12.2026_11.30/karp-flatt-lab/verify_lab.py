"""Audit logs/task1..4.jsonl: hash parity, telemetry presence, runtime gate, and a unified ASCII Karp-Flatt table.
Tolerates partial logs (the lab was stopped at a hard deadline). Exit code 1 on a hard failure (hash mismatch,
missing telemetry); the 7,000 s runtime gate is reported as PASS/FAIL but is not a hard failure for partial runs.
Usage:  python verify_lab.py | tee RESULTS.txt
"""
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import kf_common as kf

HERE = Path(__file__).resolve().parent
GATE_S = 7000.0
NEEDED = ("parent_pid", "worker_pids", "perf_counter_ns_start", "perf_counter_ns_end", "digest", "t_total_s")
fails = []


LOGDIR = sys.argv[1] if len(sys.argv) > 1 else "logs"


def load(n):
    f = HERE / LOGDIR / f"task{n}.jsonl"
    return kf.read_jsonl(f) if f.exists() else []


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def fmt(x, w=8, d=2):
    return f"{'-':>{w}}" if x is None else f"{x:{w}.{d}f}"


def main():
    print("KARP-FLATT LAB - verification report")
    print("=" * 118)
    total = 0.0
    base_digest = {}
    task_digest = {}
    for n in (1, 2, 3, 4):
        recs = load(n)
        host = [r for r in recs if r["kind"] == "host"]
        tr = [r for r in recs if r["kind"] == "trial"]
        print(f"\nTask {n}: {len(tr)} timed trials logged" + (f"  (seed sha256 {host[0]['seed_sha256'][:16]}.., "
              f"GIL enabled={host[0]['gil_enabled']}, node={host[0]['node']})" if host else "  (NO LOG)"))
        if not tr:
            continue
        for r in tr:
            miss = [k for k in NEEDED if k not in r]
            if miss:
                fails.append(f"task{n} trial p={r['p']} missing telemetry {miss}")
        total += sum(r["t_total_s"] for r in tr)
        # baseline T1 and baseline digest per workload
        t1, bd = {}, {}
        for r in tr:
            if r["p"] == 1:
                t1.setdefault(r["workload"], []).append(r["t_total_s"])
                bd.setdefault(r["workload"], set()).add(r["digest"])
        for w, ds in bd.items():
            if len(ds) != 1:
                fails.append(f"task{n} workload {w}: p=1 trials disagree on hash")
            base_digest[(n, w)] = next(iter(ds))
        t1m = {w: statistics.fmean(v) for w, v in t1.items()}
        bad = [r for r in tr if r["p"] > 1 and (n, r["workload"]) in base_digest
               and r["digest"] != base_digest[(n, r["workload"])]]
        for r in tr:
            if r["p"] > 1 and (n, r["workload"]) not in base_digest:
                fails.append(f"task{n} p={r['p']} has no p=1 baseline in its workload yet")
        for r in bad:
            fails.append(f"task{n} p={r['p']} {r.get('variant')}{r.get('regime')} hash != p=1 baseline")
        print(f"  hash check vs p=1 baseline: {'OK' if not bad else 'MISMATCH'} "
              f"({sum(1 for r in tr if r['p'] > 1) - len(bad)}/{sum(1 for r in tr if r['p'] > 1)} multi-worker trials match)")
        if n in (2, 3):
            task_digest[n] = {r["digest"] for r in tr}
        groups = defaultdict(list)
        for r in tr:
            groups[(r["workload"], r["variant"], r["regime"], r["p"])].append(r)
        print(f"  {'workload':<10}{'variant':<12}{'regime':<8}{'p':>3}{'n':>3}{'T1(s)':>9}{'Tp(s)':>9}{'S(p)':>8}"
              f"{'E(p)':>8}{'e(p)':>9}{'other-cores':>12}{'in-band':>9}")
        for key in sorted(groups, key=lambda k: (k[0], k[3], k[1], k[2])):
            w, v, rg, p = key
            g = groups[key]
            tp = statistics.fmean(r["t_total_s"] for r in g)
            t1v = t1m.get(w)
            s = e_eff = e_kf = None
            if t1v:
                s, e_eff, e_kf = kf.karp_flatt(t1v, tp, p)
            oc = mean(r.get("other_cpu_cores_avg") for r in g)
            print(f"  {w:<10}{v:<12}{rg:<8}{p:>3}{len(g):>3}{fmt(t1v, 9, 1)}{fmt(tp, 9, 2)}{fmt(s)}{fmt(e_eff)}"
                  f"{fmt(e_kf, 9, 3)}{fmt(oc, 12, 1)}{'':>9}")
    if 2 in task_digest and 3 in task_digest:
        ok = task_digest[2] == task_digest[3] and len(task_digest[2]) == 1
        print(f"\nTask 3 vs Task 2 final-grid SHA-256 parity: {'OK (bit-for-bit)' if ok else 'MISMATCH'}")
        if not ok:
            fails.append("task2/task3 final hashes differ")
    elif 2 in task_digest or 3 in task_digest:
        print("\nTask 3 vs Task 2 parity: not checkable (one task has no trials)")
    print("\nTask 2 vs Task 3 e(p) (Karp-Flatt, mean over trials) -- IPC pickle vs shared memory:")
    e = {}
    for n in (2, 3):
        tr = [r for r in load(n) if r["kind"] == "trial"]
        b = [r["t_total_s"] for r in tr if r["p"] == 1]
        for p in (2, 4, 8):
            g = [r["t_total_s"] for r in tr if r["p"] == p]
            if b and g:
                e[(n, p)] = kf.karp_flatt(statistics.fmean(b), statistics.fmean(g), p)[2]
    print(f"  {'p':>3}{'e2(p) pool':>14}{'e3(p) shm':>14}")
    for p in (2, 4, 8):
        print(f"  {p:>3}{fmt(e.get((2, p)), 14, 3)}{fmt(e.get((3, p)), 14, 3)}")
    print(f"\nTotal recorded wall-clock across all timed trials: {total:.0f} s ({total / 60:.1f} min); "
          f"gate >= {GATE_S:.0f} s: {'PASS' if total >= GATE_S else 'FAIL (scaled-down / deadline-limited run)'}")
    try:
        out = subprocess.run(["git", "--no-optional-locks", "log", "--format=%h %ad %s", "--date=format:%H:%M:%S", "--",
                              "."], cwd=HERE, capture_output=True, text=True).stdout.strip().splitlines()
        print(f"Git commits touching this lab so far: {len(out)}")
        for ln in out[:10]:
            print("   " + ln.encode("ascii", "replace").decode())
    except Exception:  # noqa: BLE001
        pass
    print("\nCaveat: all four tasks ran concurrently with each other AND with the Gustafson lab, at the user's request,")
    print("so e(p) values include CPU-contention effects (see other-cores column). Treat as telemetry, not as clean physics.")
    if fails:
        print("\nHARD FAILURES:")
        for f in fails:
            print("  - " + f)
        return 1
    print("\nNo hard failures.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
