"""Additional comparisons for the two remaining inherited-rate models."""
from benchmark import cases, extrapolate, MODELS, np, pd, warnings
import sys

rates = {}
rows = []
for k, (info, x, y) in enumerate(cases()):
    if info["design"] == "proxy":
        continue
    key = info["system"], info["basis"]
    col = info["observable"]
    row = dict(case=k)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for m in MODELS[1:]:
            if col == "Energy":
                r = extrapolate(x, y, model=m)
                rates[key,m] = r.decay_rate
            else:
                singular = col == "drach_MV" or ("drach_" not in col and
                                                any(s in col for s in ["MV", "delta", "prval"]))
                r = extrapolate(x, y, model=m, b_fixed=rates[key,m] / (2 if singular else 1))
            row["inherited_"+m] = r.value
    rows.append(row)
pd.DataFrame(rows).to_csv(sys.argv[1],index=False)
