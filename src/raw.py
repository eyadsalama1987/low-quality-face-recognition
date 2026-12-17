"""Save the per-split (or per-fold) values behind every results table, so that
confidence intervals can be computed from the raw values (results/raw/*.json)."""
import json
import os

import numpy as np


def dump_raw(name, table):
    """table: {key tuple: [ {metric: value} per split ]}  or  {name: [values per fold]}"""
    out = {}
    for k, runs in table.items():
        key = " | ".join(str(x) for x in k) if isinstance(k, tuple) else str(k)
        if len(runs) and isinstance(runs[0], dict):
            out[key] = [{m: float(v) for m, v in r.items() if not str(m).startswith("_")} for r in runs]
        else:
            out[key] = [float(v) for v in runs]
    os.makedirs("results/raw", exist_ok=True)
    with open(f"results/raw/{name}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


def ci95(values):
    """mean and half-width of the two-sided 95% CI of the mean (t-distribution)."""
    from scipy.stats import t
    v = np.asarray(values, dtype=float)
    n = len(v)
    return v.mean(), t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
