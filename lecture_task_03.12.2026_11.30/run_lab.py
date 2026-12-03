"""Run the four tasks in order and commit each task's log the moment it finishes."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAILER = ("\n\nCo-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>\n"
           "Claude-Session: https://claude.ai/code/session_01CCLnVuqWSVWV7EsE9nhe9B\n")
TASKS = [("task1_mc.py", "task1", "Task 1: quasi-Monte Carlo weak scaling"),
         ("task2_membw.py", "task2", "Task 2: memory-bandwidth weak scaling"),
         ("task3_serial_dom.py", "task3", "Task 3: serial-merge expanding alpha_p"),
         ("task4_nbody_weak.py", "task4", "Task 4: N-body IPC vs SharedMemory")]

for script, name, msg in TASKS:
    rc = subprocess.call([sys.executable, "-u", str(HERE / script)], cwd=HERE)
    if rc != 0:
        sys.exit(f"{script} failed with {rc}; not committing")
    log = f"logs/{name}.jsonl"
    subprocess.check_call(["git", "add", "--", log], cwd=HERE)
    subprocess.check_call(["git", "commit", "-m", f"Gustafson lab {msg} (03.12.2026)" + TRAILER,
                           "--", log], cwd=HERE)
    print(f"committed {log}", flush=True)
