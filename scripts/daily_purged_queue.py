"""Runs jobs from a TSV file (name, est_GB, command) niced, at most --slots at once and within a --budget GB estimate.
Skips jobs already done. Estimates by name prefix can be raised in scripts/daily_purged_mem.json while it runs.
Run: .venv/bin/python scripts/daily_purged_queue.py jobs.tsv. Logs to results/daily_purged_queue.log.
"""

import argparse
import json
import pathlib
import subprocess
import time

ap = argparse.ArgumentParser()
ap.add_argument("jobs")
ap.add_argument("--slots", type=int, default=4)
ap.add_argument("--budget", type=float, default=55.0)
ap.add_argument("--margin", type=float, default=8.0)
args = ap.parse_args()
LOG = pathlib.Path("results/daily_purged_queue.log")
MEM = pathlib.Path("scripts/daily_purged_mem.json")
DONE = pathlib.Path("results/daily_purged_done")
DONE.mkdir(exist_ok=True)


def log(msg):
    with LOG.open("a") as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n")


def available_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 2**20
    return 0.0


def estimate(name, default):
    over = json.loads(MEM.read_text()) if MEM.exists() else {}
    best = [v for k, v in over.items() if name.startswith(k)]
    return max(best) if best else default


jobs = []
for line in open(args.jobs):
    if line.strip() and not line.startswith("#"):
        name, gb, cmd = line.rstrip("\n").split("\t")
        if not (DONE / name).exists():
            jobs.append((name, float(gb), cmd))
log(f"queue start: {len(jobs)} jobs")
running = {}
while jobs or running:
    for name, (proc, gb, t0) in list(running.items()):
        if proc.poll() is not None:
            del running[name]
            ok = proc.returncode == 0
            if ok:
                (DONE / name).touch()
            log(f"{'done' if ok else 'FAILED rc=' + str(proc.returncode)} {name} {(time.time() - t0) / 60:.1f} min")
    started = False
    used = sum(g for _, g, _ in running.values())
    fits = [i for i, (n, g, _) in enumerate(jobs)
            if used + estimate(n, g) <= args.budget and available_gb() >= estimate(n, g) + args.margin]
    if fits and len(running) < args.slots:  # The first job in the list that fits.
        name, gb, cmd = jobs.pop(fits[0])
        gb = estimate(name, gb)
        full = f"nice -n 10 /usr/bin/time -v {cmd}"
        running[name] = (subprocess.Popen(["bash", "-c", full]), gb, time.time())
        log(f"start {name} (est {gb:.0f} GB, queue est {used + gb:.0f} GB, avail {available_gb():.0f} GB)")
        started = True
    if not started:
        time.sleep(20)
log("queue empty")
