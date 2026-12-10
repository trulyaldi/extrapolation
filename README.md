# extraplus

[![PyPI](https://img.shields.io/pypi/v/extraplus)](https://pypi.org/project/extraplus/)
[![Python](https://img.shields.io/pypi/pyversions/extraplus)](https://pypi.org/project/extraplus/)
[![License: MIT](https://img.shields.io/pypi/l/extraplus)](https://github.com/trulyaldi/extrapolation/blob/main/LICENSE)

**Estimate the infinite-basis limit of a converging calculation, with an uncertainty.**

You ran a calculation with basis sizes 100, 200, 300, … and the energy (or another
property) slowly converges. Give extraplus the basis sizes and the values, and it
tells you the value at an infinite basis, plus how far off that estimate could be.

## Install

```bash
pip install extraplus
```

Requires Python 3.11 or newer.

## Quick start

```python
from extraplus import extrapolate

basis  = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200]
energy = [-14.6661876127332, -14.6667402339119, -14.6672828224583, -14.6673249180953,
          -14.66734057696,   -14.6673445259951, -14.6673478029866, -14.6673503395393,
          -14.6673519816691, -14.6673531093866, -14.6673536576132, -14.6673541629258]

result = extrapolate(basis, energy)
print(result.value, "±", result.uncertainty)
```

```
-14.667354287587385 ± 3.2159761378054196e-07
```

That's it. `result.value` is the infinite-basis limit, `result.uncertainty` how far
off it could be. For a readable overview, use `print(result.summary())`.

## Recipes

The examples below read a CSV file, `results.csv`, with one row per basis size:

```
basis,energy,mv
100,-14.6661876127332,-266.523542606259
200,-14.6667402339119,-268.195613438747
...
1200,-14.6673541629258,-270.56802608585
```

### Use data from a file

`x` and `y` can be lists, NumPy arrays or pandas columns.

```python
import pandas as pd
from extraplus import extrapolate

data = pd.read_csv("results.csv")
result = extrapolate(data["basis"], data["energy"])
print(f"{result.value:.10f} ± {result.uncertainty:.1e}")
```

```
-14.6673542876 ± 3.2e-07
```

Empty cells and text (such as a repeated header) are skipped automatically.

### Try a different model

extraplus can assume three different ways of approaching the limit. The default,
`"exponential"`, suits most cases. Pick another with `model=`:

```python
extrapolate(data["basis"], data["energy"], model="power_law")
```

| `model=` | Shorthand | Assumes the values approach the limit… |
|---|---|---|
| `"exponential"` (default) | `1` | fastest: `y = C + A·e^(−B·x/x_max)` |
| `"sqrt_exponential"` | `2` | slower: `y = C + A·e^(−B·√(x/x_max))` |
| `"power_law"` | `3` | slowest: `y = C + A·(x/x_max)^(−B)` |

**C** is the limit you get back as `result.value`. The shorthand numbers match the
Excel functions `EXTRAP1`, `EXTRAP2`, `EXTRAP3`.

### Compare all three models at once

```python
from extraplus import compare

print(compare(data["basis"], data["energy"])[["value", "uncertainty", "r2"]])
```

```
                      value   uncertainty        r2
model
exponential      -14.667354  3.215976e-07  0.954010
sqrt_exponential -14.667355  5.808009e-07  0.979860
power_law        -14.667355  1.993491e-06  0.979385
```

If the three values agree within their uncertainties, the result does not depend on
the model you choose.

### Check that the limit is stable

Fit only the first `n_fit` points and watch the limit settle as points are added:

```python
for n in [6, 8, 10, 12]:
    r = extrapolate(data["basis"], data["energy"], n_fit=n)
    print(f"{n:2d} points: {r.value:.10f} ± {r.uncertainty:.1e}")
```

```
 6 points: -14.6673455638 ± 1.2e-06
 8 points: -14.6673508137 ± 8.5e-07
10 points: -14.6673533622 ± 5.8e-07
12 points: -14.6673542876 ± 3.2e-07
```

### Reuse the energy's decay rate for another property

Other properties are often noisier than the energy. You can fit the energy first and
fix the decay rate B (`result.decay_rate`) for the other property with `b_fixed=`:

```python
energy_fit = extrapolate(data["basis"], data["energy"])
mv = extrapolate(data["basis"], data["mv"], b_fixed=energy_fit.decay_rate / 2)
print(f"{mv.value:.6f} ± {mv.uncertainty:.1e}")
```

```
-270.628442 ± 5.9e-02
```

The `/ 2` is for singular properties (MV, delta, prval), which extraplus's research
engine fits with half the energy's rate. For other properties, pass
`energy_fit.decay_rate` as it is.

### Predict the value at a larger basis

```python
energy_fit.predict(1500)                 # -14.6673542668355
energy_fit.predict([1500, 2000, 3000])   # one value per basis size
```

### Plot the fit

```python
import matplotlib.pyplot as plt

fig = energy_fit.plot()             # data, fitted curve, and the limit ± uncertainty
fig.savefig("energy_fit.png", dpi=150)
plt.close(fig)
```

`energy_fit.plot_linearized()` shows the fit in log space, where a good fit is a
straight line.

## Reference

### Functions

| Function | Returns |
|---|---|
| `extrapolate(x, y, model="exponential", b_fixed=None, n_fit=None)` | a `Result` for one model |
| `compare(x, y, b_fixed=None, n_fit=None)` | a pandas DataFrame, one row per model |

- **`x`, `y`**: basis sizes and values, in the same order. At least 3 usable pairs.
- **`model`**: `"exponential"`, `"sqrt_exponential"`, `"power_law"`, or `1`, `2`, `3`.
- **`b_fixed`**: fix the decay rate B to this positive number instead of fitting it.
- **`n_fit`**: fit only the first `n_fit` points (at least 3).

### The `Result`

| Attribute | Meaning |
|---|---|
| `value` | the infinite-basis limit (C) |
| `uncertainty` | how far off `value` could be; `inf` if the data cannot pin it down |
| `decay_rate` | how fast the values converge (B), fitted or equal to `b_fixed` |
| `amplitude` | the size of the part that vanishes (A) |
| `r2` | quality of the fit in log space; closer to 1 is better |
| `model`, `n_points`, `n_fit_used`, `x_max`, `b_fixed` | how the fit was made |

| Method | Returns |
|---|---|
| `summary()` | a readable text summary |
| `to_dict()` | the attributes as a plain `dict` |
| `predict(x)` | the fitted curve at basis size `x` (a number or a list) |
| `plot()` | a Matplotlib figure of the fit |
| `plot_linearized()` | a Matplotlib figure of the fit in log space |

### Errors and warnings

- Input that cannot be fitted raises a `ValueError` with a plain message, for example
  `At least three paired numeric x/y observations are required.`
- If the uncertainty is infinite, you get a `RuntimeWarning`, but the result is still
  returned.
- `extrapolate()` and `compare()` never print anything.

<details>
<summary>All error messages</summary>

- `x and y must have the same length.`
- `At least three paired numeric x/y observations are required.`
- `x must contain at least two distinct values.`
- `The largest x value cannot be zero because x is scaled by x_max.`
- `y is constant, so an extrapolation cannot be fitted.`
- `b_fixed must be a number.` / `b_fixed must be finite.` / `b_fixed must be greater than zero.`
- `n_fit must be a number.` / `n_fit must be finite.` / `n_fit must be at least 3.`
- `model must be 'exponential', 'sqrt_exponential', 'power_law', 1, 2 or 3.`
- From `predict()`: `target is required.` / `target must be a number.` /
  `target must be finite.` / `target must be greater than zero.`

</details>

### Speed

Results are cached: calling `extrapolate()` or `compare()` again with the same data
returns the stored result instantly, identical to a fresh fit. The cache lasts while
Python runs. `extraplus.cache_info()` shows how often it was used,
`extraplus.clear_cache()` empties it, and the environment variable
`EXTRAPLUS_CACHE=off` turns it off.

## Excel

The same functions are available in Excel on Windows, for example
`=EXTRAP1(A2:A20, B2:B20)`. See the
[Excel add-in guide](https://github.com/trulyaldi/extrapolation/blob/main/excel/README.md).

## Research engine

`extrapolate()` is built on the `extraplus` class, which fits all three models on a
pandas DataFrame in one run and prints its progress:

```python
from extraplus import extraplus

fitter = extraplus(data, x_col="basis", y_col="energy")
fitter.fit_linearized()
```

For a column other than `"Energy"`, it takes the decay rate from the DataFrame's
`"Energy"` column automatically (halved for MV, delta and prval). Turn that off with
`use_energy_b=False`. Other options: `b_init`, `n_fit`, and `inf_df` / `err_df`
(a known limit and its error, drawn by `fitter.plot()` for comparison).

## Development

```bash
git clone https://github.com/trulyaldi/extrapolation
cd extrapolation
pip install -e ".[dev]"
pytest
```

The repository holds the library (`src/extraplus/`), the Excel add-in (`excel/`),
research notebooks and data (`research/`) and the earlier `extrapolator.py`
(`legacy/`).

**Releasing:** bump `version` in `pyproject.toml`, add an entry to
[CHANGELOG.md](https://github.com/trulyaldi/extrapolation/blob/main/CHANGELOG.md), commit, then
push a tag: `git tag -a v0.5.1 -m "extraplus 0.5.1" && git push origin v0.5.1`. The
GitHub Action tests the package and publishes it to PyPI. Building the Excel add-in:
[excel/build/README.md](https://github.com/trulyaldi/extrapolation/blob/main/excel/build/README.md).

## License

MIT. See [LICENSE](https://github.com/trulyaldi/extrapolation/blob/main/LICENSE).
