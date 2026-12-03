"""Shared helpers for the Karp-Flatt lab (pure standard library, Windows-aware).

Windows deviations from the assignment text:
  * `resource` does not exist  -> ctypes GetProcessTimes / GetProcessMemoryInfo + time.process_time_ns()
  * ru_nvcsw / ru_nivcsw       -> not exposed by Win32; logged as null with a `source` note
  * os.uname().nodename        -> platform.node()
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

try:
    import resource  # POSIX only
except ImportError:
    resource = None

LAB_DIR = Path(__file__).resolve().parent
P_LIST = (1, 2, 4, 8)
TRAILER = ("\n\nCo-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>\n"
           "Claude-Session: https://claude.ai/code/session_01CCLnVrYgq75rVcUajsTtNK\n")
PARAMS = None      # per-worker params set by the pool initializer
_BARRIER = None


# ----------------------------------------------------------------------------- identity
def identity():
    node = platform.node()
    try:
        login = os.getlogin()
    except OSError:
        import getpass
        login = getpass.getuser()
    return node, login


def seed_hex():
    node, login = identity()
    return hashlib.sha256(f"{node}:{login}".encode()).hexdigest()


def seed_bytes():
    return bytes.fromhex(seed_hex())


# ----------------------------------------------------------------------------- win32 telemetry
_W = {}


def _win():
    if _W or sys.platform != "win32":
        return _W
    import ctypes
    from ctypes import wintypes

    class FT(ctypes.Structure):
        _fields_ = [("lo", wintypes.DWORD), ("hi", wintypes.DWORD)]

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

    class SPS(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                    ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                    ("BatteryLifeTime", wintypes.DWORD), ("BatteryFullLifeTime", wintypes.DWORD)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(FT)] * 4
    k32.GetSystemTimes.argtypes = [ctypes.POINTER(FT)] * 3
    k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.GetSystemPowerStatus.argtypes = [ctypes.POINTER(SPS)]
    k32.SetThreadExecutionState.argtypes = [wintypes.DWORD]
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    _W.update(ctypes=ctypes, FT=FT, PMC=PMC, SPS=SPS, k32=k32, psapi=psapi)
    return _W


def _ft(f):
    return ((f.hi << 32) | f.lo) / 1e7


def proc_cpu_s(pid=None):
    """Kernel+user CPU seconds of a live process (None if unavailable)."""
    w = _win()
    if not w:
        return None
    k32, c = w["k32"], w["ctypes"]
    own = pid is None or pid == os.getpid()
    h = k32.GetCurrentProcess() if own else k32.OpenProcess(0x1000, False, pid)
    if not h:
        return None
    try:
        a, b, k, u = (w["FT"]() for _ in range(4))
        ok = k32.GetProcessTimes(h, c.byref(a), c.byref(b), c.byref(k), c.byref(u))
        return _ft(k) + _ft(u) if ok else None
    finally:
        if not own:
            k32.CloseHandle(h)


def pid_alive(pid):
    w = _win()
    if not w:
        return False
    h = w["k32"].OpenProcess(0x00100000, False, pid)
    if not h:
        return False
    try:
        return w["k32"].WaitForSingleObject(h, 0) == 258
    finally:
        w["k32"].CloseHandle(h)


def sys_busy_s():
    """(busy CPU seconds summed over all logical CPUs since boot) or None."""
    w = _win()
    if not w:
        return None
    c = w["ctypes"]
    i, k, u = (w["FT"]() for _ in range(3))
    w["k32"].GetSystemTimes(c.byref(i), c.byref(k), c.byref(u))
    return _ft(k) + _ft(u) - _ft(i)


def snapshot():
    d = {"pid": os.getpid(), "tid": threading.get_native_id(),
         "perf_counter_ns": time.perf_counter_ns(), "process_time_ns": time.process_time_ns(),
         "thread_time_ns": time.thread_time_ns()}
    if resource is not None:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        d.update(peak_rss_bytes=ru.ru_maxrss * 1024, nvcsw=ru.ru_nvcsw, nivcsw=ru.ru_nivcsw,
                 page_faults=ru.ru_minflt, source="resource.getrusage")
    else:
        w = _win()
        c = w["ctypes"]
        pmc = w["PMC"]()
        pmc.cb = c.sizeof(pmc)
        w["psapi"].GetProcessMemoryInfo(w["k32"].GetCurrentProcess(), c.byref(pmc), pmc.cb)
        d.update(peak_rss_bytes=int(pmc.PeakWorkingSetSize), page_faults=int(pmc.PageFaultCount),
                 nvcsw=None, nivcsw=None,
                 source="win32 GetProcessMemoryInfo + process_time_ns; Windows has no ru_nvcsw/ru_nivcsw")
    return d


def tele_begin():
    return snapshot()


def tele_end(s0):
    s1 = snapshot()
    return {"pid": s1["pid"], "tid": s1["tid"],
            "perf_counter_ns_start": s0["perf_counter_ns"], "perf_counter_ns_end": s1["perf_counter_ns"],
            "wall_s": (s1["perf_counter_ns"] - s0["perf_counter_ns"]) / 1e9,
            "process_time_ns": s1["process_time_ns"] - s0["process_time_ns"],
            "thread_time_ns": s1["thread_time_ns"] - s0["thread_time_ns"],
            "peak_rss_bytes": s1["peak_rss_bytes"], "page_faults": s1["page_faults"] - s0["page_faults"],
            "nvcsw": None if s1["nvcsw"] is None else s1["nvcsw"] - s0["nvcsw"],
            "nivcsw": None if s1["nivcsw"] is None else s1["nivcsw"] - s0["nivcsw"],
            "source": s1["source"]}


def power_status():
    w = _win()
    if not w:
        return {"ac_line": None}
    s = w["SPS"]()
    w["k32"].GetSystemPowerStatus(w["ctypes"].byref(s))
    return {"ac_line": {0: "battery", 1: "ac"}.get(s.ACLineStatus, "unknown"),
            "battery_percent": s.BatteryLifePercent}


def keep_awake():
    w = _win()
    if w:
        w["k32"].SetThreadExecutionState(0x80000000 | 0x00000001)


def below_normal():
    w = _win()
    if w:
        w["k32"].SetPriorityClass(w["k32"].GetCurrentProcess(), 0x4000)


class Meter:
    """System-wide CPU consumed by *other* processes during a trial (the contention we cannot avoid)."""

    def start(self):
        self.b0, self.c0, self.t0 = sys_busy_s(), time.process_time_ns(), time.perf_counter_ns()

    def stop(self, worker_cpu_s):
        b1, c1, t1 = sys_busy_s(), time.process_time_ns(), time.perf_counter_ns()
        wall = (t1 - self.t0) / 1e9
        own = (c1 - self.c0) / 1e9 + sum(x for x in (worker_cpu_s or []) if x)
        if self.b0 is None or b1 is None:
            return {"other_cpu_cores_avg": None}
        other = max(0.0, (b1 - self.b0) - own)
        return {"system_busy_cpu_s": b1 - self.b0, "own_cpu_s": own, "other_cpu_s": other,
                "other_cpu_cores_avg": other / wall, "logical_cpus": os.cpu_count()}


def cpu_of(pids):
    return [proc_cpu_s(p) for p in pids]


# ----------------------------------------------------------------------------- pools
def pool_init(barrier, params=None):
    global _BARRIER, PARAMS
    _BARRIER, PARAMS = barrier, params


def pool_warm(_i):
    _BARRIER.wait(300)
    return os.getpid()


def start_executor(p, params=None):
    ctx = mp.get_context("spawn")
    ex = ProcessPoolExecutor(max_workers=p, mp_context=ctx, initializer=pool_init,
                             initargs=(ctx.Barrier(p), params))
    pids = [f.result(timeout=300) for f in [ex.submit(pool_warm, i) for i in range(p)]]
    return ex, sorted(pids)


def start_pool(p, params=None):
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(p, initializer=pool_init, initargs=(ctx.Barrier(p), params))
    pids = pool.map_async(pool_warm, range(p), chunksize=1).get(300)
    return pool, sorted(pids)


# ----------------------------------------------------------------------------- logging / CLI
def parse_args(task, **defaults):
    ap = argparse.ArgumentParser(description=task)
    ap.add_argument("--smoke", action="store_true", help="tiny low-priority run for testing")
    ap.add_argument("--logdir", default=str(LAB_DIR / "logs"))
    ap.add_argument("--plist", default="1,2,4,8")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--deadline", type=float, default=0.0, help="unix time after which no new trial starts")
    for k, v in defaults.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    a = ap.parse_args()
    if a.smoke:
        below_normal()
    a.plist = tuple(int(x) for x in a.plist.split(","))
    return a


def write_jsonl(path, rec):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def karp_flatt(t1, tp, p):
    s = t1 / tp
    e = (1.0 / s - 1.0 / p) / (1.0 - 1.0 / p) if p > 1 else None
    return s, s / p, e


def digest_of(*parts):
    h = hashlib.sha256()
    for x in parts:
        h.update(x if isinstance(x, (bytes, bytearray, memoryview)) else str(x).encode())
        h.update(b"|")
    return h.hexdigest()


def run_task(name, args, schedule, state, run_trial):
    """Append one JSONL record per finished trial (fsynced) so a partial log is always valid."""
    keep_awake()
    node, login = identity()
    log = Path(args.logdir) / f"{name}.jsonl"
    if log.exists():
        log.unlink()
    write_jsonl(log, {"kind": "host", "task": name, "node": node, "login": login,
                      "seed_sha256": seed_hex(), "python": sys.version.split()[0],
                      "gil_enabled": getattr(sys, "_is_gil_enabled", lambda: None)(),
                      "platform": platform.platform(), "cpu_count": os.cpu_count(),
                      "physical_cores_note": "Ryzen 5 7640HS: 6 cores / 12 threads",
                      "power": power_status(), "state": state, "unix_time": time.time(),
                      "note": "run concurrently with other jobs at user request; see other_cpu_cores_avg per trial"})
    print(f"[{name}] start state={state}", flush=True)
    for item in schedule:
        if args.deadline and time.time() > args.deadline:
            print(f"[{name}] deadline reached; stopping before {item}", flush=True)
            break
        t_start = time.time()
        m = Meter()
        m.start()
        rec = run_trial(item, state)
        rec.update(m.stop(rec.pop("worker_cpu_s", None)))
        rec.update(kind="trial", task=name, p=item["p"], trial=item["trial"],
                   variant=item.get("variant", ""), workload=item.get("workload", ""),
                   regime=item.get("regime", ""), state=dict(state), unix_start=t_start,
                   unix_end=time.time(), power=power_status())
        write_jsonl(log, rec)
        print(f"[{name}] p={item['p']} {item.get('variant', '')}{item.get('regime', '')} "
              f"{item.get('workload', '')} trial={item['trial']} Ttot={rec['t_total_s']:.2f}s "
              f"other_cores={rec.get('other_cpu_cores_avg')}", flush=True)


# ----------------------------------------------------------------------------- safe git commit
_GUST = re.compile(r"lecture_task_03\.12\.2026_11\.30[\\/]task\d_\w+\.py", re.I)


def _proc_table():
    ps = ("Get-CimInstance Win32_Process | ForEach-Object { "
          "$a = if ($_.CreationDate) { [int]((Get-Date) - $_.CreationDate).TotalSeconds } else { -1 }; "
          "'{0}|{1}|{2}|{3}' -f $_.ProcessId, $_.Name, $a, $_.CommandLine }")
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                       capture_output=True, text=True, timeout=90)
    rows = []
    for line in r.stdout.splitlines():
        parts = line.split("|", 3)
        if len(parts) == 4 and parts[0].strip().isdigit():
            try:
                rows.append((int(parts[0]), parts[1], int(parts[2]), parts[3]))
            except ValueError:
                pass
    return rows


def _git_window():
    """Return a pid to trust, or 0 if nothing to wait for, or None if unsafe right now.

    The other lab's driver runs `git add/commit` with no retry between its tasks. We only touch git while one of
    its task scripts has been alive >10 s (so its driver is blocked), or when its driver is gone.
    """
    rows = _proc_table()
    if any(n.lower().startswith("git") for _, n, _, _ in rows):
        return None
    lab_alive = any("run_lab.py" in c for _, n, _, c in rows if n.lower().startswith("python"))
    if not lab_alive:
        return 0
    for pid, n, age, c in rows:
        if _GUST.search(c) and age >= 10:
            return pid
    return None


def commit_safe(paths, message, wait_s=900):
    paths = [str(p) for p in paths if Path(LAB_DIR, p).exists()]
    if not paths:
        return False
    gitdir = subprocess.run(["git", "--no-optional-locks", "rev-parse", "--absolute-git-dir"], cwd=LAB_DIR,
                            capture_output=True, text=True).stdout.strip()
    lock = Path(gitdir) / "index.lock"
    deadline = time.time() + wait_s
    while time.time() < deadline:
        try:
            trust = _git_window()
        except Exception as e:  # noqa: BLE001
            print(f"[git] window check failed: {e}", flush=True)
            trust = None
        if trust is not None and not lock.exists() and (trust == 0 or pid_alive(trust)):
            r1 = subprocess.run(["git", "add", "--"] + paths, cwd=LAB_DIR, capture_output=True, text=True)
            r2 = subprocess.run(["git", "commit", "-m", message + TRAILER, "--"] + paths, cwd=LAB_DIR,
                                capture_output=True, text=True)
            if r1.returncode == 0 and r2.returncode == 0:
                print(f"[git] committed: {message}", flush=True)
                return True
            print(f"[git] commit failed: {r1.stderr.strip()} {r2.stdout.strip()} {r2.stderr.strip()}", flush=True)
            if "nothing to commit" in r2.stdout + r2.stderr or "no changes added" in r2.stdout:
                return False
        time.sleep(3)
    print(f"[git] gave up committing: {message}", flush=True)
    return False
