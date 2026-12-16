"""Run the full pipeline: prepare -> features -> backtest -> inventory -> exports."""
import time

from src import backtest, exports, features, inventory, prepare

for name, mod in [("prepare", prepare), ("features", features), ("backtest", backtest),
                  ("inventory", inventory), ("exports", exports)]:
    t = time.time()
    print(f"\n=== {name} ===")
    mod.main()
    print(f"[{name}] {time.time() - t:.0f}s")
