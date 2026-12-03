"""Regenerate every dataset, figure, document and the report from scratch.

    python run_all.py           # full pipeline (about 1 h on a 10-core laptop)
    python run_all.py --from 4  # restart from script 04

Each script records the numbers it produces in data/results.json; the report
and docs/RESULTS.md are generated from that file only.
"""
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = sorted((ROOT / "scripts").glob("[0-9][0-9]_*.py"))

if __name__ == "__main__":
    start = int(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else 1
    for s in SCRIPTS:
        if int(s.name[:2]) < start:
            continue
        print(f"\n=== {s.name} ===", flush=True)
        subprocess.run([sys.executable, str(s)], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT, check=True)
