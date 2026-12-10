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

## One function: `extrapolate()`

Everything goes through `extrapolate()`. What you pass decides what you get:

| You pass | You get |
|---|---|
| `extrapolate(basis, values)` | one `Result` |
| `extrapolate(table)` | a `Results` table: every column, fitted against the first |
| `extrapolate(table, y="energy")` | one `Result` for that column |
| `..., model="all"` (or a list of models) | a `Results` table with one row per model |

A `Result` holds one fit (`.value`, `.uncertainty`, `.plot()`, ...). A `Results` prints
as a table, and `res["mv", "power_law"]` picks one fit out of it as a `Result`.

## Recipes

The examples below read a CSV file, `results.csv`, with one row per basis size:

```
basis,energy,mv
100,-14.6661876127332,-266.523542606259
200,-14.6667402339119,-268.195613438747
...
1200,-14.6673541629258,-270.56802608585
```

### Fit a whole file at once

Pass the table. The first column is taken as the basis sizes, and every other column
is fitted:

```python
import pandas as pd
from extraplus import extrapolate

data = pd.read_csv("results.csv")
print(extrapolate(data, model="all"))
```

```
                               value     uncertainty  decay_rate           r2
column model
energy exponential      -14.66735429 3.215976138e-07  8.73259972 0.9540101693
       sqrt_exponential -14.66735451 5.808008827e-07 10.94920511 0.9798602164
       power_law         -14.6673555 1.993491401e-06  2.87875265  0.979384504
mv     exponential       -270.595019   0.04825083359 5.821375755 0.9334482684
       sqrt_exponential -270.6280773   0.07833073732 6.428582102 0.9622860123
       power_law        -270.7388752     0.189533578 1.421496175 0.9726670964
```

Options for tables:

- `y="energy"` fits one column (and returns a `Result`); `y=["energy", "mv"]` fits a few.
- `basis="Basis Size"` names the basis column when it is not the first.
- A dict of lists works as well as a DataFrame: `extrapolate({"basis": [...], "energy": [...]})`.
- Empty cells and text are skipped. A column that cannot be fitted (empty, constant)
  shows its error in the table, and the others are still fitted.

### Work with one fit

```python
res = extrapolate(data, model="all")
fit = res["mv", "power_law"]        # or: extrapolate(data, y="mv", model="power_law")

fit.value, fit.uncertainty          # (-270.7388752108685, 0.18953357795332348)
fit.predict(1500)                   # the fitted curve at a larger basis
fit.plot()                          # a Matplotlib figure
```

When the table has a single column or a single model, one key is enough:
`res["power_law"]` or `res["mv"]`.

### Save the results

```python
res.to_frame().to_csv("limits.csv")   # every column of the fit, one row per (column, model)
```

### Choose the model

`model=` takes one model, a list, or `"all"`:

| `model=` | Shorthand | Assumes the values approach the limit… |
|---|---|---|
| `"exponential"` (default) | `1` | fastest: `y = C + A·e^(−B·x/x_max)` |
| `"sqrt_exponential"` | `2` | slower: `y = C + A·e^(−B·√(x/x_max))` |
| `"power_law"` | `3` | slowest: `y = C + A·(x/x_max)^(−B)` |

**C** is the limit you get back as `value`. The shorthand numbers match the Excel
functions `EXTRAP1`, `EXTRAP2`, `EXTRAP3`. If the models agree within their
uncertainties, the result does not depend on the model you choose.

### Check that the limit is stable

Fit only the first `n_fit` points and watch the limit settle as points are added:

```python
for n in [6, 8, 10, 12]:
    r = extrapolate(data, y="energy", n_fit=n)
    print(f"{n:2d} points: {r.value:.10f} ± {r.uncertainty:.1e}")
```

```
 6 points: -14.6673455638 ± 1.2e-06
 8 points: -14.6673508137 ± 8.5e-07
10 points: -14.6673533622 ± 5.8e-07
12 points: -14.6673542876 ± 3.2e-07
```

### Reuse the energy's decay rate for another property

Other properties are often noisier than the energy. Fit the energy first, then fix the
decay rate B for the other property with `b_fixed=`:

```python
energy = extrapolate(data, y="energy")
mv = extrapolate(data, y="mv", b_fixed=energy.decay_rate / 2)
print(f"{mv.value:.6f} ± {mv.uncertainty:.1e}")
```

```
-270.628442 ± 5.9e-02
```

The `/ 2` is for singular properties (MV, delta, prval), which extraplus's research
engine fits with half the energy's rate. For other properties, pass
`energy.decay_rate` as it is.

### Plot the fit

```python
import matplotlib.pyplot as plt

fig = energy.plot()                 # data, fitted curve, and the limit ± uncertainty
fig.savefig("energy_fit.png", dpi=150)
plt.close(fig)
```

`energy.plot_linearized()` shows the fit in log space, where a good fit is a straight
line.

## Reference

### `extrapolate(x, y=None, model="exponential", b_fixed=None, n_fit=None, *, basis=None)`

- **`x`**: the basis sizes (list, array, pandas Series), or a table (DataFrame or dict).
- **`y`**: the values, in the same order as `x`. For a table: a column name, a list of
  names, or nothing (every column except the basis column).
- **`model`**: `"exponential"`, `"sqrt_exponential"`, `"power_law"`, or `1`, `2`, `3`;
  `"all"`, or a list of these.
- **`b_fixed`**: fix the decay rate B to this positive number instead of fitting it.
- **`n_fit`**: fit only the first `n_fit` points (at least 3).
- **`basis`**: for a table, the name of the basis column (default: the first column).

At least 3 usable (x, y) pairs are needed per fit. Returns a `Result` for one series
and one model, otherwise a `Results`.

### `Result`: one fit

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

### `Results`: several fits

| Use | Gives |
|---|---|
| `print(res)` | a table of value, uncertainty, decay rate and r² (and errors, if any) |
| `res["mv", "power_law"]` | one `Result` (the model can also be `1`, `2`, `3`) |
| `res.to_frame()` | a pandas DataFrame with every attribute, one row per (column, model) |
| `res.items()` | `((column, model), Result)` pairs, for loops |
| `res.errors` | `{(column, model): message}` for the fits that failed |

`compare(x, y)` from earlier versions still works: a pandas DataFrame of all three
models, indexed by model. `extrapolate(..., model="all")` replaces it.

### Errors and warnings

- Input that cannot be fitted raises a `ValueError` with a plain message, for example
  `At least three paired numeric x/y observations are required.`
- If the uncertainty of a `Result` is infinite, you get a `RuntimeWarning`, but the
  result is still returned. A `Results` table simply shows `inf`.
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

Fits are cached: calling `extrapolate()` again with the same data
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
