# extraplus

[![PyPI](https://img.shields.io/pypi/v/extraplus)](https://pypi.org/project/extraplus/)
[![Python](https://img.shields.io/pypi/pyversions/extraplus)](https://pypi.org/project/extraplus/)
[![License: MIT](https://img.shields.io/pypi/l/extraplus)](https://github.com/trulyaldi/extrapolation/blob/main/LICENSE)

You computed something (an energy, an expectation value) with a growing basis:
100, 200, 300 … functions. The numbers converge, but you never reach an infinite
basis. **extraplus estimates where the sequence is heading (the infinite-basis
limit) and tells you how far off that estimate could be.**

It works from Python, and from Excel through an add-in that has the same functions.

## Install

You need Python 3.11 or newer.

```bash
pip install extraplus
```

To install the latest version straight from GitHub instead:

```bash
pip install git+https://github.com/trulyaldi/extrapolation
```

This also installs numpy, scipy, pandas and matplotlib. Check that it works:

```bash
python -c "import extraplus; print(extraplus.__version__)"
```

## Quick start

```python
from extraplus import extrapolate

basis  = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200]
energy = [-14.6661876127332, -14.6667402339119, -14.6672828224583, -14.6673249180953,
          -14.66734057696,   -14.6673445259951, -14.6673478029866, -14.6673503395393,
          -14.6673519816691, -14.6673531093866, -14.6673536576132, -14.6673541629258]

result = extrapolate(basis, energy)

print(result.value)         # -14.667354287587385  ← the infinite-basis limit
print(result.uncertainty)   # 3.2e-07              ← how far off it could be
```

`print(result.summary())` gives everything at once:

```
Extrapolation with the exponential model, y = A * exp(-B * x/x_max) + C
  value (C)        -14.6673542875874
  uncertainty      3.22e-07
  decay_rate (B)   8.7326 (fitted)
  amplitude (A)    0.00114211
  r2 (linearized)  0.954010
  points           12 (12 fitted), x_max = 1200
```

## Choosing a model

extraplus fits `y = A·φ(t) + C`, where `t = x / x_max` and **C is the limit you want**.
There are three shapes for φ. Pick one by name, or by number as in Excel:

| `model=` | Number | Fits | Typical use |
|---|---|---|---|
| `"exponential"` (default) | 1 | `A·exp(−B·t) + C` | fast, exponential convergence |
| `"sqrt_exponential"` | 2 | `A·exp(−B·√t) + C` | slower convergence |
| `"power_law"` | 3 | `A·t^(−B) + C` | slowest convergence |

Not sure which one fits? Try all three in one call and compare:

```python
from extraplus import compare

print(compare(basis, energy))
```

```
                      value   uncertainty  decay_rate        r2  ...
model
exponential      -14.667354  3.215976e-07    8.732600  0.954010  ...
sqrt_exponential -14.667355  5.808009e-07   10.949205  0.979860  ...
power_law        -14.667355  1.993491e-06    2.878753  0.979385  ...
```

## Options

```python
extrapolate(x, y, model="exponential", b_fixed=None, n_fit=None)
```

- **`x`, `y`**: basis sizes and values in the same order. They can be lists, tuples,
  NumPy arrays or pandas Series. Pairs with a missing (`None`), text or non-finite
  value are skipped. You need at least 3 usable pairs.
- **`b_fixed`**: fix the decay rate B to this positive number instead of fitting it.
  Useful for applying B from the energy fit to another property.
- **`n_fit`**: fit only the first `n_fit` points (at least 3). Useful for checking
  whether the limit is stable as more points are added.

`compare(x, y, b_fixed=None, n_fit=None)` takes the same options.

## What you get back

`extrapolate()` returns a `Result`:

| Attribute | Meaning |
|---|---|
| `value` | C, the extrapolated limit (in the units of y) |
| `uncertainty` | uncertainty of C; `inf` if the data cannot pin C down |
| `decay_rate` | B, fitted or equal to `b_fixed` |
| `amplitude` | A; positive for a decreasing sequence, negative for an increasing one |
| `r2` | R² of the fit in log space |
| `model`, `n_points`, `n_fit_used`, `x_max`, `b_fixed` | how the fit was made |

And these methods:

| Method | Does |
|---|---|
| `result.summary()` | readable text summary (a string) |
| `result.to_dict()` | the attributes above as a plain `dict` |
| `result.predict(1500)` | the fitted curve at a finite basis size, here 1500 (also takes a list or array) |
| `result.plot()` | Matplotlib figure: data, fitted curve, and C ± uncertainty |
| `result.plot_linearized()` | Matplotlib figure: the fit in log space with a 95% band |

Saving a plot:

```python
import matplotlib.pyplot as plt

fig = result.plot()
fig.savefig("fit.png", dpi=150)
plt.close(fig)
```

## When something goes wrong

Input that cannot be fitted raises a `ValueError` with a plain message, for example
`At least three paired numeric x/y observations are required.` The Excel functions
show the same messages after `Error: `.

If the fit cannot constrain the limit (uncertainty is infinite), you get a
`RuntimeWarning` but still receive the result. The functions never print anything.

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

## Speed

- A fit takes a few milliseconds, and `import extraplus` is quick: matplotlib, pandas
  and scipy.stats load only when you plot or call `compare()`.
- Results are cached in memory, like in the Excel add-in. Calling `extrapolate()`
  or `compare()` again with exactly the same data returns the stored result
  instantly. The cached result is identical to a fresh fit.
- `extraplus.cache_info()` shows hits and misses. `extraplus.clear_cache()` empties
  the cache. To turn it off, set the environment variable `EXTRAPLUS_CACHE=off`
  before importing. The cache lasts as long as your Python process. Unlike Excel's,
  it is not saved to disk.

## Excel

The same functions (`=EXTRAP1(A2:A20, B2:B20)` and friends) are available in Excel
on Windows through an add-in with a one-click installer. See the
[Excel add-in guide](https://github.com/trulyaldi/extrapolation/blob/main/excel/README.md).

## For research use: the `extraplus` class

`extrapolate()` is built on the research engine, `from extraplus import extraplus`.
It takes a pandas DataFrame and fits several models in one run:

```python
from extraplus import extraplus

fitter = extraplus(df, x_col="Basis Size", y_col="MV")
fitter.fit_linearized()
```

Other arguments: `err_df`, `inf_df` (a known limit and its error, drawn by `plot()` for
comparison), `b_init`, `n_fit`, and `use_energy_b` (on by default: B comes from a fit of
the DataFrame's `"Energy"` column, halved for singular properties). The class prints
progress and works in scaled y units internally.

## Development

The repository holds the library (`src/extraplus/`), the Excel add-in (`excel/`),
research notebooks and datasets (`research/`), and the earlier `extrapolator.py`
(`legacy/`).

```bash
git clone https://github.com/trulyaldi/extrapolation
cd extrapolation
pip install -e ".[dev]"      # editable install, with pytest
pytest
```

Making a release:

```bash
python -m build              # creates dist/extraplus-<version>.tar.gz and .whl
twine check dist/*
twine upload dist/*          # publishes to PyPI
```

Building the Excel add-in: see
[excel/build/README.md](https://github.com/trulyaldi/extrapolation/blob/main/excel/build/README.md).
Changes between versions: [CHANGELOG.md](https://github.com/trulyaldi/extrapolation/blob/main/CHANGELOG.md).

## License

MIT. See [LICENSE](https://github.com/trulyaldi/extrapolation/blob/main/LICENSE).
