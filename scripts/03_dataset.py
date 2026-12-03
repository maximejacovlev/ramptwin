"""Full-physics evaluation of space-filling design samples.

- data/test_set.csv   : 300 Latin-hypercube designs, never used for training
- data/random_set.csv : 400 Latin-hypercube designs (passive training baseline)
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from common import DATA, evaluate_many, lhs_designs, record

if __name__ == "__main__":
    for name, n, seed in [("test_set", 300, 1), ("random_set", 400, 2)]:
        path = DATA / f"{name}.csv"
        if path.exists():
            print("exists:", path); continue
        t0 = time.time()
        rows = evaluate_many(lhs_designs(n, seed))
        df = pd.DataFrame(rows)
        df.to_csv(path, index=False)
        print(name, len(df), "designs in", round(time.time() - t0), "s;",
              "errors:", df.get("error", pd.Series(dtype=str)).notna().sum())
        record("dataset", {f"{name}_n": len(df),
                           f"{name}_seconds": time.time() - t0})
