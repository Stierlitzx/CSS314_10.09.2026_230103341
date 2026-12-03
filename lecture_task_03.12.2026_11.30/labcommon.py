"""Shared helpers for the Gustafson weak-scaling lab (pure standard library).

Windows notes (this lab was run on Windows 11, where several POSIX APIs from the
assignment do not exist):
  * `resource` is missing      -> ctypes GetProcessMemoryInfo (peak working set) + os.times()
  * ru_nvcsw / ru_nivcsw       -> not exposed by Win32; logged as null with a `source` note
  * os.uname().nodename        -> platform.node()
"""
import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

try:
    import resource  # POSIX only
except ImportError:
    resource = None

LAB_DIR = Path(__file__).resolve().parent
P_LIST = (1, 2, 4, 8)


# --------------------------------------------------------------------------- identity
def identity():
    node = platform.node()  # stands in for os.uname().nodename (absent on Windows)
    try:
        login = os.getlogin()
    except OSError:
        import getpass
        login = getpass.getuser()
    return node, login


def seed_hex(worker_id):
    node, login = identity()
    return hashlib.sha256(f"{node}:{login}:{worker_id}".encode()).hexdigest()


# --------------------------------------------------------------------------- kernel telemetry
_WIN = {}


def _win_setup():
    if _WIN:
        return
    import ctypes
    from ctypes import wintypes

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
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    k32.GetSystemPowerStatus.argtypes = [ctypes.POINTER(SPS)]
    k32.SetThreadExecutionState.argtypes = [wintypes.DWORD]
    _WIN.update(ctypes=ctypes, PMC=PMC, SPS=SPS, k32=k32, psapi=psapi)


def snapshot():
    """pid, cumulative CPU times, peak RSS, page faults, context switches (where the OS has them)."""
    t = os.times()
    d = {"pid": os.getpid(), "cpu_user_s": t.user, "cpu_sys_s": t.system}
    if resource is not None:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        d.update(peak_rss_bytes=ru.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
                 nvcsw=ru.ru_nvcsw, nivcsw=ru.ru_nivcsw, page_faults=ru.ru_minflt,
                 source="resource.getrusage")
    else:
        _win_setup()
        c = _WIN["ctypes"]
        pmc = _WIN["PMC"]()
        pmc.cb = c.sizeof(pmc)
        _WIN["psapi"].GetProcessMemoryInfo(_WIN["k32"].GetCurrentProcess(), c.byref(pmc), pmc.cb)
        d.update(peak_rss_bytes=int(pmc.PeakWorkingSetSize), nvcsw=None, nivcsw=None,
                 page_faults=int(pmc.PageFaultCount),
                 source="win32 GetProcessMemoryInfo + os.times; Windows has no ru_nvcsw/ru_nivcsw")
    return d


def delta(s0, s1):
    return {"pid": s1["pid"],
            "cpu_user_s": round(s1["cpu_user_s"] - s0["cpu_user_s"], 4),
            "cpu_sys_s": round(s1["cpu_sys_s"] - s0["cpu_sys_s"], 4),
            "peak_rss_bytes": s1["peak_rss_bytes"],
            "page_faults": s1["page_faults"] - s0["page_faults"],
            "nvcsw": None if s1["nvcsw"] is None else s1["nvcsw"] - s0["nvcsw"],
            "nivcsw": None if s1["nivcsw"] is None else s1["nivcsw"] - s0["nivcsw"],
            "source": s1["source"]}


def power_status():
    if resource is not None:
        return {"ac_line": None}
    _win_setup()
    s = _WIN["SPS"]()
    _WIN["k32"].GetSystemPowerStatus(_WIN["ctypes"].byref(s))
    return {"ac_line": {0: "battery", 1: "ac"}.get(s.ACLineStatus, "unknown"),
            "battery_percent": s.BatteryLifePercent}


def keep_awake():
    """Ask Windows not to sleep while this process lives (changes no settings)."""
    if resource is None:
        _win_setup()
        _WIN["k32"].SetThreadExecutionState(0x80000000 | 0x00000001)


# --------------------------------------------------------------------------- process pool with a spawn handshake
_BARRIER = None


def _pool_init(barrier):
    global _BARRIER
    _BARRIER = barrier


def _pool_warm(_i):
    _BARRIER.wait(180)  # releases only once all p workers exist
    return os.getpid()


def start_executor(p):
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(p)
    ex = ProcessPoolExecutor(max_workers=p, mp_context=ctx, initializer=_pool_init, initargs=(barrier,))
    pids = [f.result() for f in [ex.submit(_pool_warm, i) for i in range(p)]]
    return ex, sorted(pids)


def pool_trial(p, worker, args_list, reduce_fn):
    """Time one weak-scaling trial: Tsetup (spawn all p workers), Tparallel, Treduce."""
    s0 = snapshot()
    t0 = time.perf_counter_ns()
    ex, pids = start_executor(p)
    t1 = time.perf_counter_ns()
    futs = [ex.submit(worker, a) for a in args_list]
    results = [f.result() for f in futs]
    t2 = time.perf_counter_ns()
    summary, digest = reduce_fn(results)
    t3 = time.perf_counter_ns()
    ex.shutdown(wait=True)
    t4 = time.perf_counter_ns()
    s1 = snapshot()
    return {"parent_pid": os.getpid(), "worker_pids": pids,
            "t_setup_s": (t1 - t0) / 1e9, "t_parallel_s": (t2 - t1) / 1e9,
            "t_reduce_s": (t3 - t2) / 1e9, "t_teardown_s": (t4 - t3) / 1e9,
            "t_total_s": (t3 - t0) / 1e9,
            "parent": delta(s0, s1), "workers": [r["tele"] for r in results],
            "result": summary, "digest": digest}


def worker_begin():
    return time.perf_counter_ns(), snapshot()


def worker_end(begin):
    t0, s0 = begin
    d = delta(s0, snapshot())
    d["wall_s"] = (time.perf_counter_ns() - t0) / 1e9
    return d


# --------------------------------------------------------------------------- logging / CLI
def parse_args(task, target, default_log=None):
    ap = argparse.ArgumentParser(description=task)
    ap.add_argument("--smoke", action="store_true", help="tiny run for testing; logs go to --logdir")
    ap.add_argument("--target", type=float, default=target, help="seconds for T1")
    ap.add_argument("--logdir", default=str(default_log or LAB_DIR / "logs"))
    a = ap.parse_args()
    if a.smoke:
        a.target = 2.0 if a.target == target else a.target
    return a


def write_jsonl(path, rec):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def derive(recs, group=lambda r: ""):
    """Fill alpha_p, e_weak, s_scaled for accepted trials. T1 = mean p=1 trial time of the same group."""
    base = {}
    for r in recs:
        if r.get("kind") == "trial" and r["p"] == 1:
            base.setdefault(group(r), []).append(r["t_total_s"])
    base = {g: statistics.fmean(v) for g, v in base.items()}
    for r in recs:
        if r.get("kind") != "trial":
            continue
        tp = r["t_total_s"]
        p = r["p"]
        a = (r["t_setup_s"] + r["t_reduce_s"]) / tp
        r["alpha_p"] = a
        r["t1_baseline_s"] = base.get(group(r))
        r["e_weak"] = base[group(r)] / tp if group(r) in base else None
        r["s_scaled"] = p - a * (p - 1)
    return recs


def rewrite_jsonl(path, recs):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def run_task(name, args, schedule, calibrate, run_trial, rescale, band, group=lambda r: "", attempts=3):
    """Calibrate, run the schedule, adapt the first p=1 run into the time band, then add derived metrics.

    Runs that miss the band are logged as kind='calibration_run' and are NOT counted in the 95-minute gate.
    """
    keep_awake()
    node, login = identity()
    log = Path(args.logdir) / f"{name}.jsonl"
    if log.exists():
        log.unlink()
    tc0 = time.perf_counter()
    state = calibrate(args.target)
    host = {"kind": "calibration", "task": name, "state": state, "target_s": args.target,
            "band_s": list(band), "probe_wall_s": time.perf_counter() - tc0,
            "node": node, "login": login, "python": sys.version.split()[0],
            "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "power": power_status(), "unix_time": time.time(),
            "note": "node uses platform.node(); calibration probe time is not counted in the 95-minute gate"}
    write_jsonl(log, host)
    print(f"[{name}] calibration: {state}", flush=True)
    first = True
    for item in schedule:
        n_try = attempts if (first and item["p"] == 1 and not args.smoke) else 1
        for k in range(n_try):
            t_start = time.time()
            rec = run_trial(item, state)
            rec.update(task=name, p=item["p"], trial=item["trial"], variant=item.get("variant", ""),
                       w_rel=item["p"], state=dict(state), unix_start=t_start, power=power_status())
            tt = rec["t_total_s"]
            ok = band[0] <= tt <= band[1]
            if first and item["p"] == 1 and not ok and k < n_try - 1:
                rec["kind"] = "calibration_run"
                write_jsonl(log, rec)
                state = rescale(state, tt, args.target)
                print(f"[{name}] p=1 took {tt:.1f}s outside {band}; rescaled -> {state}", flush=True)
                continue
            rec["kind"] = "trial"
            rec["in_band"] = ok if item["p"] == 1 else None
            write_jsonl(log, rec)
            print(f"[{name}] p={item['p']} trial={item['trial']} {item.get('variant', '')} "
                  f"Tsetup={rec['t_setup_s']:.2f} Tpar={rec['t_parallel_s']:.2f} "
                  f"Tred={rec['t_reduce_s']:.2f} Ttot={tt:.2f}s", flush=True)
            break
        first = False
    recs = derive(read_jsonl(log), group)
    rewrite_jsonl(log, recs)
    tot = sum(r["t_total_s"] for r in recs if r["kind"] == "trial")
    print(f"[{name}] done: {tot:.0f}s of counted trial time", flush=True)
    return recs


def digest_of(*parts):
    h = hashlib.sha256()
    for p_ in parts:
        h.update(p_ if isinstance(p_, (bytes, bytearray, memoryview)) else str(p_).encode())
        h.update(b"|")
    return h.hexdigest()
