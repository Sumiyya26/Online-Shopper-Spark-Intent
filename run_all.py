"""
run_all.py: runs everything from the raw data to results/, with no manual steps.

    python run_all.py

Order of the steps:
    1. prepare_data.py    clean the raw data, write data/online_shoppers.csv
    2. src/stage3.py      split by row id, Spark pipeline fitted on train, Spark plan
    3. src/leakage.py     leakage check on the training rows
    4. src/models.py      models, bootstrap intervals, results/metrics.csv  (added later)

Every random choice uses SEED = 808, so a rerun gives the same numbers.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

if "--demo" in sys.argv:
    sys.exit("This is the real project, not the course template. There is no --demo here.")

RAW = "data/raw_online_shoppers_intention.csv"
if not os.path.exists(RAW):
    sys.exit(f"{RAW} not found. Put the raw CSV there first.")

STEPS = [
    ("prepare_data.py", "clean the data"),
    ("src/stage3.py", "split, Spark pipeline, Spark plan"),
    ("src/leakage.py", "leakage check"),
    ("src/models.py", "models, bootstrap intervals, metrics.csv"),
]

env = dict(os.environ)
env["PYTHONHASHSEED"] = "0"            # same hash order on every run
env.setdefault("PYSPARK_PYTHON", sys.executable)
env.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

start = time.time()
for script, what in STEPS:
    if not os.path.exists(script):
        print(f"--- skipped {script} (not written yet)")
        continue
    print(f"\n=== {script}: {what}")
    t = time.time()
    result = subprocess.run([sys.executable, script], env=env)
    if result.returncode != 0:
        sys.exit(f"\nSTOPPED: {script} failed (exit code {result.returncode}).")
    print(f"--- done in {time.time() - t:.0f} s")

print(f"\nAll steps finished in {time.time() - start:.0f} s. Results are in results/.")