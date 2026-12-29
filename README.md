# extraplus

[![PyPI](https://img.shields.io/pypi/v/extraplus)](https://pypi.org/project/extraplus/)
[![Python](https://img.shields.io/pypi/pyversions/extraplus)](https://pypi.org/project/extraplus/)
[![License: MIT](https://img.shields.io/pypi/l/extraplus)](https://github.com/trulyaldi/extrapolation/blob/main/LICENSE)

Estimate the infinite-basis limit of a converging calculation, with an uncertainty.

```bash
pip install extraplus
```

## Usage

```python
from extraplus import extrapolate

# ground-state energy of the beryllium atom (hartree)
basis  = [1000, 2000, 3000, 4000, 5000, 6000]
energy = [-14.6673531093866, -14.6673559328174, -14.6673563411321,
          -14.6673564430009, -14.6673564779548, -14.6673564920052]

result = extrapolate(basis, energy)
print(result.value, result.uncertainty)   # about -14.6673564955 and 2.9e-09
```

The energies come from [Be_1Se.csv](https://github.com/trulyaldi/extrapolation/blob/main/research/data/large-dataset/Be_1Se.csv).

Fit every column of a table, with all three models:

```python
import pandas as pd

data = pd.read_csv("results.csv")        # first column: basis sizes
res = extrapolate(data, model="all")
print(res)                               # table of value, uncertainty, ...
res["energy", "power_law"].value         # one fit
```

## Options

```python
extrapolate(x, y=None, model="exponential", b_fixed=None, n_fit=None, basis=None)
```

- `model`: `"exponential"` (1), `"sqrt_exponential"` (2), `"power_law"` (3), `"all"`, or a list
- `b_fixed`: fix the decay rate B instead of fitting it
- `n_fit`: fit only the first `n_fit` points
- `y`, `basis`: for a table, the column(s) to fit and the basis column

A single fit returns a `Result` with `value`, `uncertainty`, `decay_rate`, `predict(x)`
and `plot()`.

## Plotting

Every fit returns a Matplotlib figure:

```python
result.plot()                        # data, fitted curve, and the limit ± uncertainty
result.plot_linearized()             # log space: a good fit is a straight line
res["energy", "power_law"].plot()    # one fit from a table

result.plot().savefig("fit.png", dpi=150)
```

All three models on one plot:

```python
import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(data["basis"].min(), 2 * data["basis"].max(), 200)
fig, ax = plt.subplots()
ax.plot(data["basis"], data["energy"], "ko", label="data")
for model in ["exponential", "sqrt_exponential", "power_law"]:
    fit = res["energy", model]
    ax.plot(x, fit.predict(x), label=f"{model}: {fit.value:.8f}")
ax.legend()
plt.show()
```

## Excel

The same functions work in Excel: see the
[Excel add-in guide](https://github.com/trulyaldi/extrapolation/blob/main/excel/README.md).

## License

MIT

## Experimental limit estimator

Use the separate estimator for a converging series with a physically plausible
power tail. Its result is in the original units. Three points can identify a
model-conditional limit, but cannot validate the family or estimate scatter.

```python
from extraplus import estimate_limit

r = estimate_limit(basis, energy)
print(r.value, r.status, r.flags)
```

The default here is a power law. The other two model names also work.
To try a paired observable with an explicit physical assumption, use
`estimate_limit(x, y, energy=E, gamma=1.0)`. This assumes that the property
gap scales like the energy gap to the specified power. The class equivalent
is `extraplus(df, "Basis Size", "OO").fit_limit(energy_col="Energy", gamma=1.0)`.
No transfer occurs unless requested. See [method and evaluation](research/limit_audit/README.md).
The existing `extrapolate`, `fit_linearized` and Excel defaults are unchanged.
