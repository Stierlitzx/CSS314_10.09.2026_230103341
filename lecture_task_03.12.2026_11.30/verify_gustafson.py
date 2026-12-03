"""Audit the four JSONL logs, check hashes, enforce the 95-minute gate, print the ASCII summary."""
import argparse
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECT = {"task1": (12, ""), "task2": (8, ""), "task3": (8, ""), "task4": (8, "")}
REQ = ("task", "p", "trial", "parent_pid", "worker_pids", "t_setup_s", "t_parallel_s", "t_reduce_s",
       "t_total_s", "alpha_p", "e_weak", "s_scaled", "digest", "workers", "parent")
WREQ = ("pid", "cpu_user_s", "cpu_sys_s", "peak_rss_bytes")
GATE_S = 5700.0
fails = []


def check(ok, msg):
    print(("[ OK ] " if ok else "[FAIL] ") + msg)
    if not ok:
        fails.append(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", default=str(HERE / "logs"))
    ap.add_argument("--no-git", action="store_true")
    a = ap.parse_args()
    data = {}
    for t in EXPECT:
        f = Path(a.logdir) / f"{t}.jsonl"
        if not f.exists():
            check(False, f"{f.name} exists")
            continue
        data[t] = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]

    total = 0.0
    for t, recs in data.items():
        trials = [r for r in recs if r["kind"] == "trial"]
        n_exp = EXPECT[t][0]
        check(len(trials) == n_exp, f"{t}: {len(trials)} counted trials (expected {n_exp})")
        check(any(r["kind"] == "calibration" for r in recs), f"{t}: calibration record present")
        miss = [k for r in trials for k in REQ if k not in r]
        check(not miss, f"{t}: all required fields present")
        bad = [r for r in trials
               if len(r["worker_pids"]) != r["p"] or len(r["workers"]) != r["p"]
               or not all(k in w for w in r["workers"] for k in WREQ)
               or not re.fullmatch(r"[0-9a-f]{64}", r["digest"])]
        check(not bad, f"{t}: p worker PIDs, per-worker telemetry, sha256 digest on every trial")
        by = {}
        for r in trials:
            by.setdefault((r.get("variant", ""), r["p"]), set()).add(r["digest"])
        check(all(len(v) == 1 for v in by.values()), f"{t}: digest identical across repeated trials of same p")
        t1s = [r for r in trials if r["p"] == 1]
        inb = [r.get("in_band") for r in t1s]
        print(f"        {t}: p=1 times " + ", ".join(f"{r['t_total_s']:.1f}s" for r in t1s)
              + f" (in time band: {inb})")
        total += sum(r["t_total_s"] for r in trials)

    if "task4" in data:
        d = {}
        for r in data["task4"]:
            if r["kind"] == "trial":
                d.setdefault(r["p"], {})[r["variant"]] = r["digest"]
        check(all(len(v) == 2 and v["ipc"] == v["shm"] for v in d.values()) and len(d) == 4,
              "task4: Pool.map (ipc) and SharedMemory (shm) digests identical at p=1,2,4,8")

    check(total >= GATE_S, f"cumulative counted trial time {total:.0f}s ({total / 60:.1f} min) >= {GATE_S:.0f}s")

    if not a.no_git:
        try:
            out = subprocess.run(["git", "log", "--format=%ct", "--", str(HERE / "logs")], cwd=HERE,
                                 capture_output=True, text=True, check=True).stdout.split()
            ts = sorted(int(x) for x in out)
            n = len(ts)
            span = (ts[-1] - ts[0]) / 60 if ts else 0
            check(n >= 4 and span >= 95, f"git: {n} log commits spanning {span:.1f} min (>= 95)")
        except Exception as e:  # noqa
            check(False, f"git history readable ({e})")

    for t, recs in data.items():
        print(f"\n{t}  (T1 = mean p=1 time; alpha_p = (Tsetup+Treduce)/Tp; E_weak = T1/Tp; S = p-alpha*(p-1))")
        print("variant |  p | W(p)/W1 | trials |    Tp (s) | alpha_p | E_weak | S_scaled")
        print("--------+----+---------+--------+-----------+---------+--------+---------")
        groups = {}
        for r in recs:
            if r["kind"] == "trial":
                groups.setdefault((r.get("variant", ""), r["p"]), []).append(r)
        for (v, p), rs in sorted(groups.items()):
            m = lambda k: statistics.fmean(x[k] for x in rs)  # noqa
            print(f"{v or '-':7} | {p:2d} | {p:7.2f} | {len(rs):6d} | {m('t_total_s'):9.2f} | "
                  f"{m('alpha_p'):7.4f} | {m('e_weak'):6.3f} | {m('s_scaled'):8.3f}")
    print("\nRESULT:", "PASS" if not fails else f"FAIL ({len(fails)} checks)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
