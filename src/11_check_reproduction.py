"""Compare a rerun against saved results: python src/11_check_reproduction.py PATH_TO_OTHER_COPY_OF_THIS_REPO
Checks data/processed/*.csv and results/*.csv and *.json to 1e-9."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

A = Path(__file__).resolve().parent.parent
B = Path(sys.argv[1]).resolve()

def same_json(x, y, path=""):
    if isinstance(x, dict) and isinstance(y, dict):
        if set(x) != set(y): return [f"{path}: keys differ"]
        return [d for k in x for d in same_json(x[k], y[k], f"{path}/{k}")]
    if isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y): return [f"{path}: length differs"]
        return [d for i, (p, q) in enumerate(zip(x, y)) for d in same_json(p, q, f"{path}[{i}]")]
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        return [] if np.isclose(x, y, atol=1e-9, rtol=0) else [f"{path}: {x} vs {y}"]
    return [] if x == y else [f"{path}: {x!r} vs {y!r}"]

def same_csv(p, q):
    a, b = pd.read_csv(p), pd.read_csv(q)
    if a.shape != b.shape or list(a.columns) != list(b.columns): return [f"shape/columns differ {a.shape} vs {b.shape}"]
    bad = []
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            if not np.allclose(a[c].astype(float), b[c].astype(float), atol=1e-9, rtol=0, equal_nan=True): bad.append(c)
        elif not a[c].fillna("").astype(str).equals(b[c].fillna("").astype(str)): bad.append(c)
    return [f"columns differ: {bad[:6]}"] if bad else []

n_ok, problems, only = 0, [], []
for sub, pats in [("data/processed", ["*.csv"]), ("results", ["*.csv", "*.json"])]:
    for pat in pats:
        names = {f.name for f in (A / sub).glob(pat)} | {f.name for f in (B / sub).glob(pat)}
        for name in sorted(names):
            p, q = A / sub / name, B / sub / name
            if not (p.exists() and q.exists()): only.append(f"{sub}/{name} (only in {'this' if p.exists() else 'other'} folder)"); continue
            diff = same_csv(p, q) if name.endswith(".csv") else same_json(json.load(open(p)), json.load(open(q)))
            if diff: problems.append((f"{sub}/{name}", diff[:3]))
            else: n_ok += 1
print(f"{n_ok} files identical")
for f in only: print("NOTE", f)
for f, d in problems: print("DIFF", f, d)
print("RESULT:", "OK, reproduced" if not problems else f"{len(problems)} file(s) differ")
