import os
import signal
import subprocess

me, pp = os.getpid(), os.getppid()
out = subprocess.check_output(["ps", "-eo", "pid,cmd"]).decode()
for line in out.splitlines()[1:]:
    if "multiprocessing.spawn" in line or "sakura.orchestrator" in line:
        pid = int(line.split()[0])
        if pid not in (me, pp):
            try:
                os.kill(pid, signal.SIGTERM)
                print("killed", pid)
            except ProcessLookupError:
                pass
