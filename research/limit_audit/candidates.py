"""ECG benchmark assumptions, specified separately from the general solver."""
from extraplus import estimate_limit

HALF = {"MV", "drach_MV", "delta(r_1)", "delta(r_12)", "prval(r_1)", "prval(r_12)"}


def candidates(x, y, system, column, cache):
    key = (system, tuple(x))
    if column == "Energy":
        cache[key] = y
    power = estimate_limit(x, y)
    exp = estimate_limit(x, y, model="exponential")
    sqrt = estimate_limit(x, y, model="sqrt_exponential")
    gamma = None
    chosen = power
    if column != "Energy" and key in cache:
        gamma = 0.5 if column in HALF else 1.
        chosen = estimate_limit(x, y, energy=cache[key], gamma=gamma)
    return dict(local_power=power.value, local_exp=exp.value, local_sqrt=sqrt.value,
                proposed=chosen.value, status=chosen.status, flags="|".join(chosen.flags),
                support=chosen.supported, attempted=chosen.attempted, gamma=gamma,
                weight=chosen.shrinkage, energy_limit=chosen.energy_limit,
                correction=chosen.correction, spread_mad=chosen.spread)
