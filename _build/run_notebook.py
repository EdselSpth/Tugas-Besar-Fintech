"""Run a notebook's code cells in order, like "Run all", and report each cell's output and time.

Usage: python run_notebook.py <notebook.ipynb> <output folder>
Downloads from Yahoo are cached in the output folder, so every notebook sees exactly the same prices.
"""
import ast
import json
import pickle
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import pandas as pd
import yfinance as yf

pd.set_option("display.width", 250, "display.max_columns", 50, "display.max_rows", 100)
path, out = Path(sys.argv[1]), Path(sys.argv[2])
cache_file = out / "yf_cache.pkl"
_download = yf.download


def cached_download(tickers, **kw):
    key = repr((sorted(tickers), sorted(kw.items())))
    store = pickle.loads(cache_file.read_bytes()) if cache_file.exists() else {}
    if key not in store:
        store[key] = _download(tickers, **kw)
        cache_file.write_bytes(pickle.dumps(store))
    return store[key]


yf.download = cached_download


def display(*objs):
    for o in objs:
        print(o.to_string() if hasattr(o, "to_string") else o)


g = {"__name__": "__main__", "display": display}
nb = nbformat.read(path, as_version=4)
start = time.time()
for i, cell in enumerate(nb.cells):
    if cell.cell_type != "code":
        continue
    print(f"\n===== cell {i}: {cell.source.splitlines()[0][:100]}")
    t0 = time.time()
    tree = ast.parse(cell.source)
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    exec(compile(tree, f"<cell {i}>", "exec"), g)
    if last is not None:  # show the last expression, as a notebook does, unless it ends with ";"
        value = eval(compile(ast.Expression(last.value), f"<cell {i}>", "eval"), g)
        if value is not None and not cell.source.rstrip().endswith(";"):
            display(value)
    print(f"----- {time.time() - t0:.1f} s")
print(f"\nTOTAL {time.time() - start:.1f} s")

for n in plt.get_fignums():
    plt.figure(n).savefig(out / f"{path.stem}_fig{n}.png", dpi=110, bbox_inches="tight")
if "summ" in g:
    (out / f"{path.stem}_summ.json").write_text(json.dumps({k: float(v) for k, v in g["summ"].items()}, indent=1))
if "table" in g:
    g["table"].to_csv(out / f"{path.stem}_table.csv")
