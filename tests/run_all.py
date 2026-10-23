# Runs every tests/test_*.py and reports which ones pass.
#
# Run from the repository root:
#   python tests/run_all.py

import glob
import os
import subprocess
import sys
import time

TESTS = os.path.dirname(os.path.abspath(__file__))

failed = []
for path in sorted(glob.glob(os.path.join(TESTS, 'test_*.py'))):
    name = os.path.basename(path)
    start = time.time()
    run = subprocess.run([sys.executable, path], capture_output=True, text=True)
    status = 'PASS' if run.returncode == 0 else 'FAIL'
    print(f"{status}  {name:30s} {time.time() - start:5.1f} s")
    if run.returncode != 0:
        failed.append(name)
        print(run.stdout[-2000:], run.stderr[-2000:], sep='\n')

print(f"\n{len(failed)} failed" if failed else "\nall tests passed")
sys.exit(1 if failed else 0)
