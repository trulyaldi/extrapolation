"""Run from repository root with PYTHONPATH=src. No reference enters the solver."""
import argparse
import csv
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from extraplus import extrapolate

DATA = Path(__file__).resolve().parents[1] / "data"
MODELS = ("exponential", "sqrt_exponential", "power_law")


def cases(check=False):
    ref = {}
    with open(DATA / "large-dataset/reference_vals.txt") as stream:
        next(stream)
        for line in stream:
            if line.strip():
                name, col, target, unc, source = line.split()
                ref[name[3:-3].lower(), col] = (float(target), float(unc), source)
    for group in ("large-dataset", "new-dataset", "small-dataset", "muon"):
        for file in sorted((DATA / group).glob("*")):
            if file.suffix not in (".csv", ".xls"):
                continue
            df = pd.read_csv(file, dtype=str).astype(float)
            if group == "new-dataset":
                # The row labelled 30000 contains errors, not observables.
                assert df.iloc[-1, 0] == 30000
                df = df.iloc[:-1]
            assert df.iloc[:, 0].is_monotonic_increasing
            for col in df.columns[1:]:
                d = df[[df.columns[0], col]].dropna().to_numpy(float)
                if len(d) < 4:
                    continue
                x, y = d.T
                target, unc, source = ref.get((file.stem.lower(), col),
                                              (y[-1], np.nan, "finite_proxy"))
                designs = {}
                if check and source == "finite_proxy":
                    continue
                if check:
                    for cut in [4000, 5000]:
                        available = x[x <= cut]
                        for n in [3, 6, 10]:
                            designs[f"dense{cut}", n] = np.arange(len(available)-n, len(available))
                            grid = np.linspace(1000, cut, n)
                            designs[f"spread{cut}", n] = np.abs(available[:,None]-grid).argmin(0)
                elif source != "finite_proxy":
                    x, y = x[x <= 6000], y[x <= 6000]
                    for n in range(3, 11):
                        designs["dense", n] = np.arange(len(x)-n, len(x))
                        designs["step500", n] = np.flatnonzero(x % 500 == 0)[-n:]
                        designs["spread", n] = np.abs(x[:, None] - np.linspace(1000, 6000, n)).argmin(0)
                    designs["full", len(x)] = np.arange(len(x))
                else:
                    x, y = x[:-1], y[:-1]
                    for n in sorted(set([3, 5, 10, len(x)])):
                        if n <= len(x):
                            designs["proxy", n] = np.arange(len(x)-n, len(x))
                for (design, n), idx in designs.items():
                    a, b = x[idx], y[idx]
                    assert len(np.unique(a)) == n
                    info = dict(system=file.stem, observable=col, design=design, n=n,
                                basis=" ".join(f"{v:g}" for v in a), source=source,
                                target=target, u_ref=unc, last=b[-1], span=np.ptp(b),
                                monotone=bool(np.all(np.diff(b)>=0) or np.all(np.diff(b)<=0)))
                    yield info, a, b


def baseline(info, x, y, rates):
    out = {}
    key = info["system"], info["basis"]
    if np.ptp(y) == 0:
        return dict(exponential=np.nan, r2=np.nan, rate=np.nan, sqrt_exponential=np.nan, power_law=np.nan, inherited=np.nan)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for m in MODELS:
            r = extrapolate(x, y, model=m)
            out[m] = r.value
            if m == "exponential":
                out["r2"] = r.r2
                out["rate"] = r.decay_rate
                if info["observable"] == "Energy":
                    rates[key] = r.decay_rate
        # Match the direct class' default rate rule with its exponential family.
        col = info["observable"]
        if col == "Energy" or key not in rates:
            out["inherited"] = out["exponential"]
        else:
            singular = col == "drach_MV" or ("drach_" not in col and
                                            any(s in col for s in ["MV", "delta", "prval"]))
            out["inherited"] = extrapolate(x, y, b_fixed=rates[key] / (2 if singular else 1)).value
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if not args.baseline:
        from candidates import candidates
    rates = {}
    with open(args.output, "w", newline="") as stream:
        for i, (info, x, y) in enumerate(cases(args.check)):
            row = dict(case=i, **info)
            row.update(baseline(info, x, y, rates) if args.baseline else candidates(x, y, info["system"], info["observable"], rates))
            if i == 0:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            if i % 500 == 0:
                print(i, info["system"], flush=True)


if __name__ == "__main__":
    main()
