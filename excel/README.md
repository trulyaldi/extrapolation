# Extraplus for Excel

Extraplus adds functions to Excel that extrapolate a converging calculation to an infinite basis, with an uncertainty.

[Install](#install) · [Use](#use) · [Functions](#functions) · [Update or uninstall](#update-or-uninstall) · [Troubleshooting](#troubleshooting)

## Install

You need Windows, an internet connection and **64-bit** desktop Excel 2016 or newer (check in **File > Account > About Excel**).
You don't need Python or administrator rights.

1. Get `extraplus-excel-vX.Y.Z.zip` from the [Releases page](https://github.com/trulyaldi/extrapolation/releases), under **Assets**. The "Source code" files and **Code > Download ZIP** don't work. If no release has the Excel ZIP, [build it](#build-the-zip).
2. Close all Excel windows.
3. Right-click the ZIP and choose **Extract All**.
4. In the extracted folder, double-click **`install.bat`**. If Windows shows a warning, continue only if you trust where the ZIP came from: **More info > Run anyway**.
5. Wait a few minutes for `SUCCESS`, then open Excel.

To check the installation, type `=EXTRAPLUS_VERSION()` in a cell. It should show a version number.

## Use

1. Copy this table into cell A1:

   | basis | energy |
   |---|---|
   | 100 | -14.66619 |
   | 200 | -14.66674 |
   | 300 | -14.66728 |
   | 400 | -14.66732 |
   | 500 | -14.66734 |
   | 600 | -14.66734 |

2. In an empty cell, type:

   ```text
   =EXTRAP1(A2:A7, B2:B7)
   ```

The result is about **-14.667342**, the energy extrapolated to an infinite basis.

For your own data:

- List the rows from the smallest to the largest basis. The order affects the result.
- Use at least four points. Three give a value, but no uncertainty (`#NUM!`) unless B is fixed.
- If your Excel uses semicolons, write `=EXTRAP1(A2:A7; B2:B7)`.

## Functions

`x` is the range of basis sizes and `y` the range of values. The digit selects the model:

| Digit | Model | Formula |
|---|---|---|
| 1 | Exponential | y = A · exp(-B · x/x_max) + C |
| 2 | Square-root exponential | y = A · exp(-B · √(x/x_max)) + C |
| 3 | Power law | y = A · (x/x_max)^(-B) + C |

C is the extrapolated value, B the decay rate, and x_max the largest basis size in your data.

These functions are shown for model 1. For the other models, change the digit, for example `FINITE_EXTRAP2`.

| Function | Returns |
|---|---|
| `EXTRAP1(x, y)` | Extrapolated value C |
| `FINITE_EXTRAP1(x, y, target)` | Predicted value at the finite basis size `target` |
| `UNCERTAINTY1(x, y)` | Uncertainty of C (not a confidence interval) |
| `DECAY_RATE1(x, y)` | Decay rate B |
| `EXTRAP1_V(x, y)` | C, uncertainty and B in 3 cells, downwards |
| `EXTRAP1_H(x, y)` | C, uncertainty and B in 3 cells, to the right |
| `EXTRAP1_PLOT(x, y)` | Plot of the data and fit, placed below the cell |
| `EXTRAP1_PLOT_LOG(x, y)` | The same fit on a logarithmic scale |

These have no model digit:

| Function | Returns |
|---|---|
| `EXTRAP_ALL_V(x, y)` | All three models in 3 × 3 cells: rows C, uncertainty, B; columns models 1, 2, 3 |
| `EXTRAPLUS_VERSION()` | Installed version |
| `EXTRAPLUS_CACHE_STATS()` | State of the cache that speeds up recalculation |

Examples with the table above:

```text
=FINITE_EXTRAP1(A2:A7, B2:B7, 800)     value expected at basis size 800
=EXTRAP1(A2:A7, B2:B7, 8.5)            B fixed at 8.5
=EXTRAP1(A2:A7, B2:B7, , 5)            only the first 5 points
```

**Optional arguments.** Add `b_fixed` and then `n_fit` at the end of any function with a model digit:

- `b_fixed`: use this B instead of fitting it.
- `n_fit`: fit only the first `n_fit` points (at least 3).

`EXTRAP_ALL_V` accepts only `b_fixed`, as three cells with one B per model.

**Functions that fill several cells**

- `EXTRAP1_V` and `EXTRAP1_H` expand by themselves and **overwrite the two cells next to them**. Keep those cells empty.
- For `EXTRAP_ALL_V`, select 3 × 3 empty cells, type the formula and press **Ctrl+Shift+Enter**.

**Extraplus tab on the ribbon**

- **Write values** replaces finished formulas with their numbers. It saves a backup copy of the workbook first.
- **Convert old formulas** updates workbooks made with Extraplus 0.4.0 or earlier.

These two buttons and the plots have no recorded test inside Excel, so try them on a copy of your workbook first.

## Update or uninstall

- **Update or repair:** close Excel and run `install.bat` from the new (or same) ZIP.
- **Uninstall:** close Excel, then go to **Settings > Apps > Extraplus for Excel > Uninstall**.

## Troubleshooting

> [!WARNING]
> Don't save a workbook whose Extraplus cells show `#NAME?`, `#REF!` or `#VALUE!`. Saving replaces your stored results with the errors.

| Problem | Solution |
|---|---|
| `#NAME?` | Tick **extraplus** in **File > Options > Add-ins > Manage: Excel Add-ins > Go**. If it is missing, run `install.bat` again. If the formula contains `extraplus.xlam`, use **Convert old formulas**. |
| `Error: ...` in a cell | The message says which input to correct |
| "Microsoft Excel is running" | Close Excel, or end `EXCEL.EXE` in Task Manager |
| "32-bit Office detected" | Install 64-bit Office |
| "PowerShell could not run files\install.ps1" | Use **Extract All** first. Don't run `install.bat` from inside the ZIP. |
| Warning about `PYTHONHOME` or `PYTHONPATH` | Other software set these Windows variables. If the functions don't work, remove them. |

Still stuck? Open an [issue](https://github.com/trulyaldi/extrapolation/issues) with the log files `%TEMP%\extraplus-setup.log` and `%LOCALAPPDATA%\Extraplus\extraplus.log`.
Issues are public, so remove private details such as your user name.

## Build the ZIP

Only needed if no release has the Excel ZIP. In Linux or [WSL](https://learn.microsoft.com/windows/wsl/install), with Git, Python 3.11 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/), run:

```bash
git clone https://github.com/trulyaldi/extrapolation.git
cd extrapolation
bash excel/build/make_release.sh
```

Copy `dist/extraplus-excel-vX.Y.Z.zip` to Windows and [install it](#install).
