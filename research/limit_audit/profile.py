"""Original-scale variable projection. Research comparator, no model selection."""
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from benchmark import cases


def profile(x, y, power):
    # z=total decay across the observed interval, h in [0,1].
    h = np.log(x/x[0]) if power else x-x[0]
    h /= h[-1]
    d = y - y[-1]
    scale = np.ptp(d)
    if scale == 0:
        return y[-1], "flat"
    d /= scale
    dc = d - d.mean()

    def fit(z):
        # Regress on 1-exp(-z h), normalized to one at h=1.
        g = -np.expm1(-z*h)/(-np.expm1(-z)) if z else h
        gc = g-g.mean()
        slope = (gc@dc)/(gc@gc)
        res = dc - slope*gc
        limit = d.mean() + slope*(1/(-np.expm1(-z)) - g.mean()) if z else np.nan
        return res@res, limit

    # Small-z linear and large-z step endpoints are explicitly compared.
    eps = np.finfo(float).eps
    zmax = -np.log(eps)/h[1]
    grid = np.exp2(np.arange(np.floor(np.log2(np.sqrt(eps))), np.ceil(np.log2(zmax))+1))
    g = -np.expm1(-grid[:,None]*h)
    gc = g - g.mean(axis=1, keepdims=True)
    slope = (gc@dc)/np.sum(gc*gc, axis=1)
    err = np.sum((dc - slope[:,None]*gc)**2, axis=1)
    peaks = np.flatnonzero((err[1:-1] < err[:-2]) & (err[1:-1] <= err[2:]))+1
    best = min(fit(0)[0], fit(zmax)[0])
    value, state = y[-1], "boundary"
    for j in peaks:
        result = minimize_scalar(lambda s: fit(np.exp(s))[0], method="bounded",
                                 bounds=np.log(grid[[j-1, j+1]]),
                                 options={"xatol": np.sqrt(eps)})
        loss, c = fit(np.exp(result.x))
        if result.success and loss < best and np.isfinite(c):
            best, value, state = loss, y[-1]+scale*c, "interior"
    return value, state


if __name__ == "__main__":
    rows = []
    for k, (info, x, y) in enumerate(cases()):
        if info["design"] != "proxy":
            row = dict(case=k)
            for key, power in (("vp_exp", False), ("vp_power", True)):
                row[key], row[key+"_status"] = profile(x, y, power)
            rows.append(row)
    pd.DataFrame(rows).to_csv(sys.argv[1],index=False)
