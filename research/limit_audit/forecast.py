"""Withheld-point test: fit every point but the largest basis, then predict its value.

Run from the repository root with PYTHONPATH=src. The muon, small-dataset and new-dataset
files have no reference limits, but the largest basis is a known target. It tests the next
finite basis size, not the infinite limit. Error is |prediction - y| / |last fitted value - y|.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from candidates import HALF
from extraplus import estimate_limit, extrapolate

DATA = Path(__file__).resolve().parents[1] / "data"
MODELS = ("exponential", "sqrt_exponential", "power_law")


def local_power(x, y, target):
    """Median of the nested three-point power laws behind estimate_limit, evaluated at target."""
    if estimate_limit(x, y).status != "estimated":
        return y[-1]
    out = []
    for i in range(len(x) - 2):
        j = (i + len(x) - 1) // 2
        r = estimate_limit(x[[i, j, -1]], y[[i, j, -1]])
        if r.status != "estimated":
            out.append(y[-1])
            continue
        if r.value == y[-1]:                         # already converged at this precision
            out.append(y[-1])
            continue
        p = np.log((y[j] - r.value) / (y[-1] - r.value)) / np.log(x[-1] / x[j])
        out.append(r.value + (y[-1] - r.value) * (target / x[-1]) ** -p)
    return float(np.median(out))


def linked(x, y, energy, gamma, target):
    """estimate_limit's energy-linked limit, moved to target with the energy forecast."""
    r = estimate_limit(x, y, energy=energy, gamma=gamma)
    if r.status != "linked":
        return y[-1]
    left = (local_power(x, energy, target) - r.energy_limit) / (energy[-1] - r.energy_limit)
    return r.value + (y[-1] - r.value) * max(left, 0.0) ** gamma


def series():
    for group in ("muon", "small-dataset", "new-dataset"):
        for file in sorted((DATA / group).glob("*.csv")):
            df = pd.read_csv(file).astype(float)
            if group == "new-dataset":
                df = df.iloc[:-1]                    # the last row holds errors, not values
            size = df.columns[0]
            for col in df.columns[1:]:
                d = df[[size, col, "Energy"]].dropna() if col != "Energy" else df[[size, col]].dropna()
                if len(d) >= 4:
                    yield group, file.stem, col, d[size].to_numpy(), d[col].to_numpy(), d["Energy"].to_numpy()


def main():
    rows = []
    for group, name, col, x, y, e in series():
        a, b, last = x[:-1], y[:-1], abs(y[-2] - y[-1])
        if last == 0 or np.ptp(b) == 0:
            continue
        step = np.diff(b)
        out = {}
        for m in MODELS:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                out[m] = float(np.asarray(extrapolate(a, b, model=m).predict(x[-1])))
        out["local_power"] = local_power(a, b, x[-1])
        if col != "Energy":
            out["energy_linked"] = linked(a, b, e[:-1], 0.5 if col in HALF else 1.0, x[-1])
        for m, v in out.items():
            rows.append(dict(group=group, file=name, observable=col, kind="energy" if col == "Energy" else "property",
                             steady=bool((step >= 0).all() or (step <= 0).all()), n=len(a), method=m,
                             error=abs(v - y[-1]) / last))
    d = pd.DataFrame(rows)
    if len(sys.argv) > 1:
        d.to_csv(sys.argv[1], index=False)
    print("Steady means the fitted points move in one direction; the withheld point is not used to select.")
    for label, part in (("steady series", d[d.steady]), ("all series", d)):
        t = part.groupby(["group", "kind", "method"], sort=False).error.agg(
            series="size", median="median", p90=lambda v: v.quantile(.9), worst="max",
            better_than_last=lambda v: (v < 1).mean())
        print(f"\n{label}\n" + t.round(2).to_string())


if __name__ == "__main__":
    main()
