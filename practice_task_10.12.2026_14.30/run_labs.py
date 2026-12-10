"""Driver: runs the labs, saves raw logs, and pastes each log into its module docstring.

Usage (from this folder, with the Python that has mpi4py + numpy + psutil):

    python run_labs.py                 # all labs, one at a time
    python run_labs.py lab01 lab05     # only these

For every lab it:
  1. runs each configured command (``mpiexec -n N [flags] <python> labXX.py [args]``,
     or the lab's own driver mode for labs that must survive a deliberate deadlock),
  2. writes the combined stdout/stderr to ``logs/labXX_<name>.txt``,
  3. replaces the text between the CAPTURED OUTPUT markers in the lab's docstring.

Every command runs with a hard timeout. On a timeout the whole process tree under
mpiexec is killed with ``taskkill /F /T`` (killing only mpiexec.exe on Windows leaves
the python.exe ranks running).
"""
import datetime
import pathlib
import re
import shutil
import subprocess
import sys

import psutil

HERE = pathlib.Path(__file__).resolve().parent
LOGS = HERE / "logs"
PY = sys.executable
MPIEXEC = shutil.which("mpiexec") or "mpiexec"
BEGIN = "<<<BEGIN CAPTURED OUTPUT>>>"
END = "<<<END CAPTURED OUTPUT>>>"

# lab id -> (script, [ (np or None for driver mode, mpiexec flags, script args), ... ])
LABS = {
    "lab01": ("lab01_topology.py", [
        (6, [], ["--label", "run A: default launch (no binding flag)"]),
        (6, ["-affinity"], ["--label", "run B: -affinity  (MS-MPI 'spr:L', equivalent of --bind-to core)"]),
    ]),
    "lab02": ("lab02_eager_probe.py", [(None, [], [])]),
    "lab03": ("lab03_buffer_bench.py", [(4, [], [])]),
    "lab04": ("lab04_ring_overlap.py", [(8, [], [])]),
    "lab05": ("lab05_tag_forensics.py", [(5, [], [])]),
    "lab06": ("lab06_scatterv_repair.py", [(3, [], []), (5, [], []), (7, [], [])]),
    "lab07": ("lab07_collective_sync.py", [(None, [], [])]),
    "lab08": ("lab08_custom_op.py", [(6, [], [])]),
    "lab09": ("lab09_mc_integral.py", [(8, [], [])]),
    "lab10": ("lab10_stencil_2d.py", [(6, [], []), (9, [], [])]),
    "lab11": ("lab11_derived_vector.py", [(2, [], [])]),
    "lab12": ("lab12_comm_split.py", [(8, [], [])]),
    "lab13": ("lab13_mpi_io.py", [(4, [], [])]),
    "lab14": ("lab14_dynamic_pool.py", [(6, [], [])]),
}


def kill_tree(pid):
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)


def run(cmd, timeout):
    p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace")
    try:
        out, _ = p.communicate(timeout=timeout)
        return p.returncode, out
    except subprocess.TimeoutExpired:
        kill_tree(p.pid)
        out, _ = p.communicate()
        return "TIMEOUT", out + f"\n[run_labs] TIMEOUT after {timeout}s, process tree killed\n"


def inject(script, text):
    path = HERE / script
    src = path.read_text(encoding="utf-8")
    text = text.replace('"""', "'''")
    new, n = re.subn(re.escape(BEGIN) + r".*?" + re.escape(END),
                     lambda _m: f"{BEGIN}\n{text.rstrip()}\n{END}", src, count=1, flags=re.S)
    if n != 1:
        raise SystemExit(f"{script}: captured-output markers not found")
    path.write_text(new, encoding="utf-8")


def main(selected):
    LOGS.mkdir(exist_ok=True)
    for lab in selected:
        script, runs = LABS[lab]
        blocks = []
        for i, (n, flags, args) in enumerate(runs):
            if n is None:
                cmd = [PY, script, *args]
            else:
                cmd = [MPIEXEC, "-n", str(n), *flags, PY, script, *args]
            avail = psutil.virtual_memory().available / 2**20
            stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            shown = " ".join(c if " " not in c else f'"{c}"' for c in cmd).replace(PY, "python")
            head = f"$ {shown}\n# {stamp}  (free RAM before run: {avail:.0f} MiB)\n"
            print(head, end="", flush=True)
            rc, out = run(cmd, timeout=1800)
            block = head + out.rstrip() + f"\n# exit code: {rc}\n"
            print(out.rstrip() + f"\n# exit code: {rc}\n", flush=True)
            distinct_np = len({r[0] for r in runs}) == len(runs)
            suffix = "" if len(runs) == 1 else (f"_np{n}" if distinct_np else f"_run{i + 1}")
            (LOGS / f"{lab}{suffix}.txt").write_text(block, encoding="utf-8")
            blocks.append(block)
        inject(script, "\n".join(blocks))


if __name__ == "__main__":
    main(sys.argv[1:] or list(LABS))
