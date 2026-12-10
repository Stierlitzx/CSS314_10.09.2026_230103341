"""Shared helpers for the MPI (mpi4py) practice labs (10.12.2026, 14:30).

Machine-bound seeding rule from the handout:

    S = int(sha256(f"{getpass.getuser()}@{socket.gethostname()}").hexdigest()[:8], 16)

Every lab calls ``banner(comm, "labXX ...")`` first. Rank 0 gathers every rank's PID
and prints the username, hostname, S and the PID table, so each log is tied to this
workstation.
"""
import getpass
import hashlib
import os
import socket
import sys

USER = getpass.getuser()
HOST = socket.gethostname()
S = int(hashlib.sha256(f"{USER}@{HOST}".encode()).hexdigest()[:8], 16)


def log(*args, **kw):
    """print() that always flushes, so mpiexec forwards lines in time order."""
    print(*args, **kw, flush=True)


def banner(comm, title):
    """Print the machine-bound header and the PID of every rank (on rank 0)."""
    from mpi4py import MPI  # imported lazily so driver-mode scripts never initialise MPI
    info = comm.gather((comm.Get_rank(), os.getpid(), MPI.Get_processor_name()), root=0)
    if comm.Get_rank() == 0:
        log("=" * 78)
        log(title)
        log(f"user={USER}  host={HOST}  S={S}  (0x{S:08x})")
        log(f"MPI: {MPI.Get_library_version().strip()} | mpi4py {sys.modules['mpi4py'].__version__}"
            f" | Python {sys.version.split()[0]} | ranks={comm.Get_size()}")
        log("rank PIDs: " + ", ".join(f"r{r}={pid}" for r, pid, _ in info))
        log("=" * 78)
    comm.Barrier()


def table(rows, headers):
    """Plain fixed-width text table (no third-party dependency)."""
    cols = [headers] + [[str(c) for c in r] for r in rows]
    w = [max(len(r[i]) for r in cols) for i in range(len(headers))]
    line = "-+-".join("-" * x for x in w)
    out = [" | ".join(h.ljust(w[i]) for i, h in enumerate(headers)), line]
    out += [" | ".join(c.ljust(w[i]) for i, c in enumerate(r)) for r in cols[1:]]
    return "\n".join(out)
