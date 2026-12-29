"""Merge predictions, verify the pairings and report scores, including fallbacks."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

root = Path(sys.argv[1])


def read(prefix):
    return pd.read_csv(root / (prefix+".csv"), dtype=str).fillna("")


def paired(a, b):
    old, new = read(a), read(b)
    assert old.iloc[:, :12].equals(new.iloc[:, :12])
    return pd.concat([old, new.iloc[:, 12:]], axis=1)


main = paired("baseline", "new")
other = paired("checkbase", "checknew")
main = main.merge(read("extra"), how="left", on="case", validate="1:1")
main = main.merge(read("profile"), how="left", on="case", validate="1:1")
main["sample"] = np.where(main.design == "proxy", "proxy", "primary")
other["sample"] = "earlier"
data = pd.concat([main, other], ignore_index=True)
methods = ["last", "exponential", "sqrt_exponential", "power_law", "inherited",
           "inherited_sqrt_exponential", "inherited_power_law", "vp_exp", "vp_power",
           "local_power", "local_sqrt", "local_exp", "proposed"]
for field in methods + ["target", "u_ref", "span", "n", "r2"]:
    data[field] = data[field].replace("", np.nan).astype(float)
data["n"] = data.n.astype(int)
data["kind"] = np.where(data.observable == "Energy", "energy", "property")
data["outside_range"] = abs(data["last"] - data.target) > data.span
for m in methods:
    data["ae_"+m] = abs(data[m] - data.target)
data["q_proposed"] = data.ae_proposed / data.ae_last.replace(0, np.nan)
data.to_csv(root / "cases.csv", index=False)
rows = []
for (sample, kind), group in data.groupby(["sample", "kind"]):
    subsets = {"all": group, **dict(list(group.groupby("design")))}
    if sample == "primary":
        short = group[group.n<=10]
        subsets["short"] = short
        subsets["3-5"] = short[short.n<=5]
        subsets["6-10"] = short[short.n>=6]
        subsets["nonzero_ref"] = group[group.target != 0.]
        subsets["above_u"] = group[group.ae_last > group.u_ref]
        subsets["monotonic"] = group[group.monotone == "True"]
        subsets["reversals"] = group[group.monotone == "False"]
        subsets["finite_r2"] = group[np.isfinite(group.r2)]
        for col in ("system", "n", "observable"):
            for key, part in group.groupby(col):
                subsets[f"{col}={key}"] = part
    for subset, df in subsets.items():
        for m in methods:
            err = df["ae_"+m]
            ok = np.isfinite(err)
            if not ok.any():
                continue
            a = err[ok]
            q = a / df.ae_last[ok].replace(0, np.nan)
            p = df.ae_proposed[ok]
            rows.append(dict(sample=sample, kind=kind, subset=subset, method=m, n=len(df),
                             finite=ok.sum(), mae=a.mean(), median_ae=a.median(), median_q=q.median(),
                             p90_q=q.quantile(.90), worst_q=q.max(), q_n=q.count(),
                             beats_last=(q<1).sum(), proposed_wins=(p<a).sum(),
                             ties=(p==a).sum(), proposed_losses=(p>a).sum(),
                             proposed_mae_paired=p.mean(), proposed_fallbacks=(df.status=="fallback").sum()))
pd.DataFrame(rows).to_csv(root/"scores.csv", index=False)
