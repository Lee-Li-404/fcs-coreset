"""Run the commands of /content/queue.json in order, for about --budget seconds, then stop.

Every command is resumable, so calling this script again continues where it stopped. Prints
QUEUE_DONE when no command has anything left to do, QUEUE_ERROR if a command failed. After each
call the local work folder is copied to Google Drive if Drive is mounted.

    python q.py 600
"""
import json
import os
import subprocess
import sys
import time

QUEUE = "/content/queue.json"
LOCAL = "/content/work2"
DRIVE = "/content/drive/MyDrive/260d/work"


def main():
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 600.0
    t0 = time.time()
    cmds = json.load(open(QUEUE))
    left, stopped = 0, False
    for c in cmds:
        rem = budget - (time.time() - t0)
        if rem <= 0:
            stopped = True
            break
        args = [sys.executable, "-u"] + c
        if c[0] == "xrun.py":
            args += ["--time-budget", f"{rem:.0f}"]
        print("\n$ " + " ".join(c), flush=True)
        p = subprocess.Popen(args, cwd=os.path.dirname(os.path.abspath(__file__)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        n_left = 0
        for line in p.stdout:
            print(line, end="", flush=True)
            if line.startswith("LEFT "):
                n_left = int(line.split()[1])
        if p.wait() != 0:
            print("QUEUE_ERROR " + " ".join(c), flush=True)
            sys.exit(1)
        left += n_left
        if n_left:
            stopped = True
            break
    if os.path.isdir(DRIVE):
        r = subprocess.run(["rsync", "-a", "--ignore-existing", LOCAL + "/", DRIVE + "/"], capture_output=True, text=True)
        print("synced to Drive" if r.returncode == 0 else "DRIVE_SYNC_FAILED " + r.stderr[-300:], flush=True)
    n_res = len(os.listdir(LOCAL + "/results_x")) if os.path.isdir(LOCAL + "/results_x") else 0
    print(f"CHUNK_END results={n_res} elapsed={time.time() - t0:.0f}s", flush=True)
    if not stopped and left == 0:
        print("QUEUE_DONE", flush=True)


if __name__ == "__main__":
    main()
