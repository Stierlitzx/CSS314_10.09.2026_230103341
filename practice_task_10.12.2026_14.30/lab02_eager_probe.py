r"""Lab 1.2 - Eager-limit threshold and the synchronous deadlock trap (-np 2).

Both ranks call blocking ``comm.Send(buf, dest=peer, tag=10)`` *before* ``comm.Recv``
with a contiguous int64 NumPy array of N elements. Below the eager limit MPI copies the
payload into a pre-posted buffer at the receiver and Send returns at once, so both
ranks reach Recv. Above it MPI switches to rendezvous: Send waits for the matching Recv
to be posted, both ranks wait for each other, and the job hangs.

How it is measured (``python lab02_eager_probe.py``, driver mode, MPI not initialised):
  * each probe is a separate job ``mpiexec -n 2 python lab02_eager_probe.py --probe N``;
  * inside the job, after a Barrier (so Windows process start-up is not timed), every
    rank arms a 2-second watchdog thread (``threading.Timer``). If Send+Recv has not
    finished after 2 s it prints DEADLOCK and calls ``os._exit(3)``; mpiexec then tears
    the job down. The driver also has an outer timeout and kills the whole process tree
    with ``taskkill /F /T`` and sweeps for orphaned python.exe ranks;
  * coarse search over N = 2^k, k = 4..20, then a binary search on N between the last
    safe 2^(k-1) and the first deadlocking 2^k, giving the boundary to one element
    (8 bytes); both sides of the boundary are re-probed 3 times;
  * cross-check: the same search with ``-env MSMPI_SHM_EAGER_LIMIT 32768`` must move the
    boundary, which proves it is the eager limit and not something else;
  * fix: ``comm.Sendrecv`` (``--sendrecv N``). Each rank fills its buffer from
    ``default_rng(S + rank)``; the receiver rebuilds the peer's buffer from
    ``S + peer`` and compares SHA-256 digests.

ANALYSIS
--------
Exact boundary on this machine (MS-MPI 10.1, shared-memory channel, 2 ranks on one host):
last safe payload N = 16000 int64 = 128000 bytes, first deadlock N = 16001 = 128008 bytes.
Both sides were re-probed 3x with the same result (0/3 vs 3/3 hangs), so this is a sharp
protocol switch, not a timing accident. 128000 bytes is exactly MS-MPI's documented
default for MSMPI_SHM_EAGER_LIMIT (``mpiexec -help3``: "The default is 128000"), and the limit is inclusive (payload <= limit goes
eager). The cross-check moves the boundary to exactly 32768 / 32776 bytes when
``-env MSMPI_SHM_EAGER_LIMIT 32768`` is set, which proves the hang is caused by the
eager -> rendezvous switch and nothing else.

Why it deadlocks: at 128008 B the Send cannot complete until rank peer posts a matching
Recv (rendezvous handshake), but the peer is itself stuck in its own Send, so neither
ever reaches Recv - a circular wait. Code like this is "unsafe" by the MPI standard
even when it happens to work below the limit. ``comm.Sendrecv`` lets the library post
the receive and the send together, which removes the cycle: it completed for 128 B,
128008 B (the first deadlocking size) and 8 MiB, and every received buffer's SHA-256
equals the SHA-256 of the buffer rebuilt from ``default_rng(S + peer)``.

CAPTURED OUTPUT (pasted by run_labs.py)
---------------------------------------
<<<BEGIN CAPTURED OUTPUT>>>
$ python lab02_eager_probe.py
# 2026-12-10 14:47:59  (free RAM before run: 1262 MiB)
==============================================================================
Lab 1.2 eager-limit probe (driver mode; every probe is its own 2-rank mpiexec job)
user=aiblb  host=R1  S=998666032  (0x3b866f30)  driver pid=42384
==============================================================================

sample probe output (PIDs of both ranks):
  OK rank=0 pid=45132 N=16 bytes=128 t=0.27ms data_ok=True
  OK rank=1 pid=24036 N=16 bytes=128 t=0.14ms data_ok=True

--- coarse search, N = 2^k, k = 4..20  [default] ---
  probe N=      16  bytes=     128  -> ok
  probe N=      32  bytes=     256  -> ok
  probe N=      64  bytes=     512  -> ok
  probe N=     128  bytes=    1024  -> ok
  probe N=     256  bytes=    2048  -> ok
  probe N=     512  bytes=    4096  -> ok
  probe N=    1024  bytes=    8192  -> ok
  probe N=    2048  bytes=   16384  -> ok
  probe N=    4096  bytes=   32768  -> ok
  probe N=    8192  bytes=   65536  -> ok
  probe N=   16384  bytes=  131072  -> DEADLOCK
--- binary search between N=8192 (safe) and N=16384 (deadlock)  [default] ---
  probe N=   12288  bytes=   98304  -> ok
  probe N=   14336  bytes=  114688  -> ok
  probe N=   15360  bytes=  122880  -> ok
  probe N=   15872  bytes=  126976  -> ok
  probe N=   16128  bytes=  129024  -> DEADLOCK
  probe N=   16000  bytes=  128000  -> ok
  probe N=   16064  bytes=  128512  -> DEADLOCK
  probe N=   16032  bytes=  128256  -> DEADLOCK
  probe N=   16016  bytes=  128128  -> DEADLOCK
  probe N=   16008  bytes=  128064  -> DEADLOCK
  probe N=   16004  bytes=  128032  -> DEADLOCK
  probe N=   16002  bytes=  128016  -> DEADLOCK
  probe N=   16001  bytes=  128008  -> DEADLOCK
--- re-probing both sides of the boundary 3x  [default] ---
  N=16000: deadlock in 0/3 repeats;  N=16001: deadlock in 3/3 repeats
RESULT [default]: last safe N=16000 (128000 bytes), first deadlock N=16001 (128008 bytes)

--- coarse search, N = 2^k, k = 4..20  [MSMPI_SHM_EAGER_LIMIT=32768] ---
  probe N=      16  bytes=     128  -> ok
  probe N=      32  bytes=     256  -> ok
  probe N=      64  bytes=     512  -> ok
  probe N=     128  bytes=    1024  -> ok
  probe N=     256  bytes=    2048  -> ok
  probe N=     512  bytes=    4096  -> ok
  probe N=    1024  bytes=    8192  -> ok
  probe N=    2048  bytes=   16384  -> ok
  probe N=    4096  bytes=   32768  -> ok
  probe N=    8192  bytes=   65536  -> DEADLOCK
--- binary search between N=4096 (safe) and N=8192 (deadlock)  [MSMPI_SHM_EAGER_LIMIT=32768] ---
  probe N=    6144  bytes=   49152  -> DEADLOCK
  probe N=    5120  bytes=   40960  -> DEADLOCK
  probe N=    4608  bytes=   36864  -> DEADLOCK
  probe N=    4352  bytes=   34816  -> DEADLOCK
  probe N=    4224  bytes=   33792  -> DEADLOCK
  probe N=    4160  bytes=   33280  -> DEADLOCK
  probe N=    4128  bytes=   33024  -> DEADLOCK
  probe N=    4112  bytes=   32896  -> DEADLOCK
  probe N=    4104  bytes=   32832  -> DEADLOCK
  probe N=    4100  bytes=   32800  -> DEADLOCK
  probe N=    4098  bytes=   32784  -> DEADLOCK
  probe N=    4097  bytes=   32776  -> DEADLOCK
--- re-probing both sides of the boundary 3x  [MSMPI_SHM_EAGER_LIMIT=32768] ---
  N=4096: deadlock in 0/3 repeats;  N=4097: deadlock in 3/3 repeats
RESULT [MSMPI_SHM_EAGER_LIMIT=32768]: last safe N=4096 (32768 bytes), first deadlock N=4097 (32776 bytes)

search wall time: 90.8s

--- fix: comm.Sendrecv, SHA-256 verification against buffers rebuilt from S + rank ---
  Sendrecv N=      16 (     128 B) rank 0 pid 46148: recv sha256=fa0c428915a47fec... expected(S+1)=fa0c428915a47fec... match=True  t=0.58ms
  Sendrecv N=      16 (     128 B) rank 1 pid 46924: recv sha256=1abca3531596040a... expected(S+0)=1abca3531596040a... match=True  t=0.56ms
  Sendrecv N=   16001 (  128008 B) rank 0 pid 34676: recv sha256=1a1c057d739d5400... expected(S+1)=1a1c057d739d5400... match=True  t=0.23ms
  Sendrecv N=   16001 (  128008 B) rank 1 pid 32904: recv sha256=4a4b1e33ce4a6b0f... expected(S+0)=4a4b1e33ce4a6b0f... match=True  t=0.32ms
  Sendrecv N= 1048576 ( 8388608 B) rank 0 pid 42332: recv sha256=55548b3991b4a9af... expected(S+1)=55548b3991b4a9af... match=True  t=5.69ms
  Sendrecv N= 1048576 ( 8388608 B) rank 1 pid 30080: recv sha256=4232bb00180322ba... expected(S+0)=4232bb00180322ba... match=True  t=5.66ms

sample deadlock output (N = first deadlocking size):
  DEADLOCK rank=1 pid=18044 N=16001 bytes=128008 (Send blocked > 2.0s)
  DEADLOCK rank=0 pid=9368 N=16001 bytes=128008 (Send blocked > 2.0s)
  
  job aborted:
  [ranks] message
  
  [0-1] process exited without calling finalize
  
  ---- error analysis -----
  
  [0-1] on R1
  C:\Users\aiblb\AppData\Local\Programs\Python\Python312\python.exe ended prematurely and may have crashed. exit code 3
  
  ---- error analysis -----
# exit code: 0
<<<END CAPTURED OUTPUT>>>
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

from mpilab_common import HOST, S, USER, log

WATCHDOG_S = 2.0
HERE = os.path.dirname(os.path.abspath(__file__))
MPIEXEC = shutil.which("mpiexec") or "mpiexec"


# ----------------------------------------------------------------- MPI job modes
def make_buf(seed, n):
    return np.random.default_rng(seed).integers(-2**62, 2**62, size=n, dtype=np.int64)


def job_probe(n):
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, peer = comm.Get_rank(), 1 - comm.Get_rank()
    sbuf = np.full(n, rank, dtype=np.int64)
    rbuf = np.empty(n, dtype=np.int64)
    comm.Barrier()

    def fire():
        print(f"DEADLOCK rank={rank} pid={os.getpid()} N={n} bytes={8 * n} "
              f"(Send blocked > {WATCHDOG_S}s)", flush=True)
        os._exit(3)

    dog = threading.Timer(WATCHDOG_S, fire)
    dog.daemon = True
    dog.start()
    t0 = time.perf_counter()
    comm.Send(sbuf, dest=peer, tag=10)   # both ranks send first ...
    comm.Recv(rbuf, source=peer, tag=10)  # ... then receive
    dog.cancel()
    ok = bool((rbuf == peer).all())
    print(f"OK rank={rank} pid={os.getpid()} N={n} bytes={8 * n} "
          f"t={1e3 * (time.perf_counter() - t0):.2f}ms data_ok={ok}", flush=True)


def job_sendrecv(n):
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, peer = comm.Get_rank(), 1 - comm.Get_rank()
    sbuf = make_buf(S + rank, n)
    rbuf = np.empty(n, dtype=np.int64)
    comm.Barrier()
    t0 = MPI.Wtime()
    comm.Sendrecv(sbuf, dest=peer, sendtag=10, recvbuf=rbuf, source=peer, recvtag=10)
    dt = MPI.Wtime() - t0
    got = hashlib.sha256(rbuf.tobytes()).hexdigest()
    want = hashlib.sha256(make_buf(S + peer, n).tobytes()).hexdigest()
    res = comm.gather((rank, os.getpid(), got, want, dt), root=0)
    if rank == 0:
        for r, pid, g, w, t in res:
            log(f"  Sendrecv N={n:>8} ({8 * n:>8} B) rank {r} pid {pid}: recv sha256={g[:16]}... "
                f"expected(S+{1 - r})={w[:16]}... match={g == w}  t={1e3 * t:.2f}ms")
        if not all(g == w for _, _, g, w, _ in res):
            raise SystemExit("checksum mismatch")


# ----------------------------------------------------------------- driver mode
def sweep_orphans():
    import psutil
    killed = 0
    for p in psutil.process_iter(["name", "cmdline"]):
        cl = " ".join(p.info["cmdline"] or [])
        if "lab02_eager_probe.py" in cl and "--probe" in cl:
            try:
                p.kill()
                killed += 1
            except psutil.Error:
                pass
    return killed


def mpirun(args, env_flags=()):
    cmd = [MPIEXEC, "-n", "2", *env_flags, sys.executable, os.path.join(HERE, __file__), *args]
    p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        out, _ = p.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
        out, _ = p.communicate()
        out += "\nOUTER-TIMEOUT"
    return out


def probe(n, env_flags=(), verbose=True):
    out = mpirun(["--probe", str(n)], env_flags)
    orphans = sweep_orphans()
    dead = "DEADLOCK" in out or "OUTER-TIMEOUT" in out or "OK rank=1" not in out
    if verbose:
        log(f"  probe N={n:>8}  bytes={8 * n:>8}  -> {'DEADLOCK' if dead else 'ok'}"
            + (f"  (killed {orphans} orphan ranks)" if orphans else ""))
    return dead


def find_boundary(env_flags=(), label="default"):
    log(f"\n--- coarse search, N = 2^k, k = 4..20  [{label}] ---")
    first_k = None
    for k in range(4, 21):
        if probe(2 ** k, env_flags):
            first_k = k
            break
    if first_k is None:
        log("no deadlock up to 2^20 elements")
        return None
    lo, hi = 2 ** (first_k - 1), 2 ** first_k  # lo safe, hi deadlocks
    log(f"--- binary search between N={lo} (safe) and N={hi} (deadlock)  [{label}] ---")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if probe(mid, env_flags):
            hi = mid
        else:
            lo = mid
    log(f"--- re-probing both sides of the boundary 3x  [{label}] ---")
    confirm_lo = [probe(lo, env_flags, verbose=False) for _ in range(3)]
    confirm_hi = [probe(hi, env_flags, verbose=False) for _ in range(3)]
    log(f"  N={lo}: deadlock in {sum(confirm_lo)}/3 repeats;  N={hi}: deadlock in {sum(confirm_hi)}/3 repeats")
    log(f"RESULT [{label}]: last safe N={lo} ({8 * lo} bytes), first deadlock N={hi} ({8 * hi} bytes)")
    return lo, hi


def driver():
    log("=" * 78)
    log("Lab 1.2 eager-limit probe (driver mode; every probe is its own 2-rank mpiexec job)")
    log(f"user={USER}  host={HOST}  S={S}  (0x{S:08x})  driver pid={os.getpid()}")
    log("=" * 78)
    log("\nsample probe output (PIDs of both ranks):")
    for line in mpirun(["--probe", "16"]).splitlines():
        log("  " + line)
    t0 = time.time()
    res = find_boundary()
    res2 = find_boundary(("-env", "MSMPI_SHM_EAGER_LIMIT", "32768"), "MSMPI_SHM_EAGER_LIMIT=32768")
    log(f"\nsearch wall time: {time.time() - t0:.1f}s")
    log("\n--- fix: comm.Sendrecv, SHA-256 verification against buffers rebuilt from S + rank ---")
    sizes = [16, res[1] if res else 2 ** 14, 2 ** 20]
    for n in sizes:
        out = mpirun(["--sendrecv", str(n)])
        for line in out.splitlines():
            log(line)
    log("\nsample deadlock output (N = first deadlocking size):")
    for line in mpirun(["--probe", str(res[1])]).splitlines():
        log("  " + line)
    sweep_orphans()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", type=int)
    ap.add_argument("--sendrecv", type=int)
    a = ap.parse_args()
    if a.probe:
        job_probe(a.probe)
    elif a.sendrecv:
        job_sendrecv(a.sendrecv)
    else:
        driver()
