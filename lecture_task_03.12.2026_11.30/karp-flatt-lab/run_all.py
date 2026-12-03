"""Driver: runs the four tasks CONCURRENTLY (user request, hard commit deadline), commits partial telemetry
logs periodically, stops at the hard deadline, runs verify_lab.py -> RESULTS.txt and commits everything."""
import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

import kf_common as kf

HERE = kf.LAB_DIR
TASKS = ["task1_gil.py", "task2_ipc.py", "task3_shm.py", "task4_granularity.py"]
LOGS = [f"logs/task{i}.jsonl" for i in range(1, 5)]
today = dt.date.today()


def at(hh, mm):
    return dt.datetime.combine(today, dt.time(hh, mm)).timestamp()


NO_NEW_TRIAL = at(13, 8)
HARD_STOP = at(13, 12)
(HERE / "run").mkdir(exist_ok=True)
procs = []
for t in TASKS:
    out = open(HERE / "run" / (t[:5] + ".out"), "w", buffering=1)
    procs.append(subprocess.Popen([sys.executable, "-u", t, "--deadline", str(NO_NEW_TRIAL)], cwd=HERE,
                                  stdout=out, stderr=subprocess.STDOUT))
print("started", [p.pid for p in procs], flush=True)
kf.commit_safe(["kf_common.py", "kf_stencil.py", "task1_gil.py", "task2_ipc.py", "task3_shm.py",
                "task4_granularity.py", "run_all.py", ".gitignore"],
               "Karp-Flatt lab: task scripts and driver (03.12.2026)")
last = time.time()
while time.time() < HARD_STOP and any(p.poll() is None for p in procs):
    time.sleep(5)
    if time.time() - last > 420:
        kf.commit_safe(LOGS, "Karp-Flatt lab: partial telemetry logs (in progress)")
        last = time.time()
for p, t in zip(procs, TASKS):
    if p.poll() is None:
        print(f"hard stop: killing {t}", flush=True)
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    else:
        print(f"{t} exited rc={p.returncode}", flush=True)
v = subprocess.run([sys.executable, "verify_lab.py"], cwd=HERE, capture_output=True, text=True)
(HERE / "RESULTS.txt").write_text(v.stdout + v.stderr, encoding="utf-8")
print(v.stdout[-3000:], flush=True)
kf.commit_safe(LOGS + ["RESULTS.txt", "verify_lab.py"], "Karp-Flatt lab: final telemetry logs and RESULTS.txt", wait_s=150)
print("driver done", flush=True)
