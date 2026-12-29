"""Known-truth stress test. No data from the repository are used."""
import sys
import warnings
import pandas as pd
import numpy as np
from extraplus import extrapolate, estimate_limit

rng = np.random.default_rng(281)
rows = []
for family in ["power_law", "exponential", "sqrt_exponential"]:
    for n in (3, 5, 10, 30):
        x = np.linspace(0.5, 1, n)
        h = {"power_law": np.log(x), "exponential": x, "sqrt_exponential": np.sqrt(x)}[family]
        for depth in (.1, 2., 8.):
            true_gap = np.exp(-depth * (h-h[0]) / np.ptp(h))
            for sigma in (0., .01):
                for replicate in range(1 if sigma == 0 else 12):
                    y = 2. + true_gap + rng.normal(size=n)*sigma*true_gap[-1]
                    results = {"last": y[-1]}
                    for model in dict.fromkeys([family, "power_law", "exponential"]):
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", RuntimeWarning)
                            results["old_"+model] = extrapolate(x, y, model=model).value
                        result = estimate_limit(x, y, model=model)
                        results["new_"+model] = result.value
                    for label, method in [("matched_old","old_"+family), ("matched_new","new_"+family),
                                          ("default_old","old_exponential"), ("power_new","new_power_law"),
                                          ("last","last")]:
                        rows.append(dict(family=family, n=n, decay=depth, noise=sigma,
                                         replicate=replicate, method=label,
                                         abs_error=abs(results[method]-2.),
                                         error_over_gap=abs(results[method]-2.)/true_gap[-1]))
out = pd.DataFrame(rows)
out.to_csv(sys.argv[1], index=False)
print(out.groupby(["noise","method"]).error_over_gap.agg(["median",lambda v:v.quantile(.9),"max"]))
