# Extraplus for Excel

Extraplus adds functions to Microsoft Excel that estimate the infinite-basis limit of a converging calculation, with an uncertainty.
Use it to extrapolate energies and other computed properties directly in your spreadsheet, without programming.

```text
=EXTRAP1(A2:A7, B2:B7)
```

Here `A2:A7` holds the basis sizes and `B2:B7` the computed values. The result is the extrapolated limit.

## Start here

| What do you want to do? | Go to |
|---|---|
| Download the ready-to-use installer (**recommended**) | [Download the ZIP](#option-a--download-the-zip-recommended) |
| Create the installer yourself | [Build the ZIP](#option-b--build-the-zip-yourself) |
| I already have the ZIP | [Install Extraplus](#2-install-extraplus) |
| Check my installation | [Verify installation](#3-verify-your-installation) |
| Learn how to use the functions | [Quick example](#4-your-first-extrapolation) |
| Find a specific function | [Function reference](#6-excel-function-reference) |
| Update or remove Extraplus | [Update or uninstall](#8-update-or-uninstall) |
| Fix a problem | [Troubleshooting](#9-troubleshooting) |

**Is a download available?** On 29 December 2026, no published release contained the Excel ZIP.
[Check the Releases page](https://github.com/trulyaldi/extrapolation/releases) for a file whose name starts with `extraplus-excel-`.
If there is none, see [Option B](#option-b--build-the-zip-yourself).

**Reading this file from the extracted installer folder?** You already have the ZIP: go to [Install Extraplus](#2-install-extraplus).

## 1. Get the installer

The installer is one ZIP file. Download it (Option A) or build it (Option B). You need only one of them.

### Option A — Download the ZIP (recommended)

**[Open the Releases page](https://github.com/trulyaldi/extrapolation/releases)**

1. Open the Releases page with the link above. The newest release is at the top.
2. In the newest release, find the heading **Assets**. Click it if the list is closed.
3. Look for a file named `extraplus-excel-vX.Y.Z.zip`, where `X.Y.Z` is the version number.
4. If it is not there, scroll down and check the older releases. Use the newest one that has it.
5. Click the file name. Browsers normally save it in your **Downloads** folder.
6. Continue to [installation](#2-install-extraplus).

Only one kind of file is the Excel installer:

| File | Should I download it? |
|---|---|
| `extraplus-excel-vX.Y.Z.zip` | **Yes** |
| `extraplus-X.Y.Z-py3-none-any.whl` | No, this is the Python package |
| `extraplus-X.Y.Z.tar.gz` | No, this is the Python package |
| Source code (zip) | No |
| Source code (tar.gz) | No |
| **Code > Download ZIP** | No |

The source archives lack files that are created when the installer is built, so `install.bat` cannot finish from them.

**No Excel ZIP in any release?** Use [Option B](#option-b--build-the-zip-yourself).
If you don't use a terminal, ask a colleague to build it for you, or request it on the [Issues page](https://github.com/trulyaldi/extrapolation/issues).
The finished ZIP can be sent like any other file.

[Already downloaded the ZIP? Continue to installation.](#2-install-extraplus)

### Option B — Build the ZIP yourself

Use this option if:

- you cannot find a published installer;
- you need a version that is not released yet;
- you develop or maintain Extraplus.

Two computers can be involved. They may be the same PC if you use WSL (Linux inside Windows).

| Computer | What it needs |
|---|---|
| The one that **builds** the ZIP | Linux or WSL, and the tools below. Excel is not needed. |
| The one that **installs** Extraplus | Windows and Excel. The build tools are not needed. |

#### Check the build tools

| Tool | How to get it |
|---|---|
| Linux or WSL | [Install WSL on Windows](https://learn.microsoft.com/windows/wsl/install) |
| Git | [Install Git](https://git-scm.com/downloads) |
| Python 3.11 or newer | [Install Python](https://www.python.org/downloads/) |
| uv | [Install uv](https://docs.astral.sh/uv/getting-started/installation/) |

You also need an internet connection. Install the tools inside Linux or WSL, not in Windows.
On Ubuntu, this command installs Git and Python:

```bash
sudo apt update && sudo apt install git python3
```

Use Ubuntu 24.04 or newer. Ubuntu 22.04 comes with Python 3.10, which is too old.

To check the tools, open the Linux or WSL terminal and run:

```bash
git --version
python3 --version
uv --version
```

Each command should print a version number, and `python3` must be 3.11 or newer.
If you have just installed uv and it is not found, close the terminal and open it again.

#### If you have never cloned the repository

Run these commands in the Linux or WSL terminal, one at a time:

```bash
git clone https://github.com/trulyaldi/extrapolation.git
cd extrapolation
bash excel/build/make_release.sh
```

The first command downloads the project into a new folder named `extrapolation`.
The second enters that folder. The third creates the ZIP.

#### If you already have a clone

Run these commands in the folder of your clone:

```bash
git status
git pull
bash excel/build/make_release.sh
```

`git status` lists local changes, `git pull` gets the latest version, and the script creates the ZIP.

The script builds the last commit (`HEAD`) and stops if tracked files have uncommitted changes.
If that happens, commit the changes you want to include. To leave your work untouched, build from a fresh copy in another folder instead:

```bash
git clone https://github.com/trulyaldi/extrapolation.git ~/extraplus-build
cd ~/extraplus-build
bash excel/build/make_release.sh
```

#### Find the ZIP

A successful build prints lines like these, followed by a list of the files in the ZIP:

```text
==> extraplus-excel-vX.Y.Z from <commit>
==> Wrote dist/extraplus-excel-vX.Y.Z.zip (... KiB, 14 files)
```

The ZIP is in the `dist` folder of the project. For version 0.6.1 it is `dist/extraplus-excel-v0.6.1.zip`. To list it:

```bash
ls -lh dist/
```

In WSL, open that folder in Windows Explorer with:

```bash
explorer.exe "$(wslpath -w "$PWD/dist")"
```

Copy the ZIP to an ordinary Windows folder, such as **Downloads**, before you extract it.
To use another Windows computer, move the ZIP there with a USB drive, a shared folder or email.

[The ZIP is ready? Continue to installation.](#2-install-extraplus)

<details>
<summary>Developer notes: test builds and uv location</summary>

- `bash excel/build/make_release.sh --dry-run` skips the check for uncommitted changes and writes `dist/extraplus-excel-vX.Y.Z-DRYRUN.zip`. The archived source **still comes from HEAD**, so your uncommitted changes are not in the ZIP.
- If uv is not on your `PATH`, give its location: `UV=/path/to/uv bash excel/build/make_release.sh`.
- The version number comes from `pyproject.toml`.
- Release notes for maintainers are in [excel/build](https://github.com/trulyaldi/extrapolation/tree/main/excel/build). That folder is not in the ZIP.

</details>

[Back to top](#extraplus-for-excel)

## 2. Install Extraplus

### Before you start

- **Windows** with the desktop version of Excel. Excel for Mac and Excel in the browser are not supported.
- **Excel 2016 or newer, 64-bit.** To check, open Excel and go to **File > Account > About Excel**. The first line ends with "64-bit" or "32-bit".
- **An internet connection** during installation.
- **No administrator rights.** Extraplus is installed only for your Windows account.
- **No Python.** The installer downloads its own private copy.

### Install

1. Save your work and close all Excel windows.
2. Right-click the ZIP and choose **Extract All**, then **Extract**.
3. Open the extracted folder. If it contains only another folder with the same name, open that one too.
4. Double-click **`install.bat`**.
5. Wait. The first installation takes a few minutes.
6. When you see `SUCCESS`, press Enter to close the window.
7. Open Excel. It takes a few seconds longer to start than before.

This is what the extracted folder contains:

| Item | Purpose |
|---|---|
| **`install.bat`** | **Double-click this file** to install, update or repair |
| `uninstall.bat` | Removes Extraplus |
| `README.md` | This guide |
| `files/` | Used by the installer. Keep it next to `install.bat`. |

The installer automatically downloads Python and the scientific packages Extraplus needs.

> [!IMPORTANT]
> Windows may show a security warning because the file came from the internet.
> Continue only if you downloaded the ZIP from the [Extraplus Releases page](https://github.com/trulyaldi/extrapolation/releases), built it yourself, or received it from someone you trust.
> Then click **More info > Run anyway**, or **Run**.

If the window shows `FAILED`, see [Installation problems](#installation-problems).
Keep the ZIP: you need it to [repair the installation](#repair-an-installation).

[Back to top](#extraplus-for-excel)

## 3. Verify your installation

Open a blank workbook, type this formula in any cell and press Enter:

```text
=EXTRAPLUS_VERSION()
```

The cell should show the version you installed, for example `0.6.1`.

| Result | Meaning | Next step |
|---|---|---|
| A version number | Installation successful | [Try an example](#4-your-first-extrapolation) |
| `#NAME?` | The add-in may not be loaded | [Fix #NAME?](#fix-name) |

[Back to top](#extraplus-for-excel)

## 4. Your first extrapolation

This example extrapolates an energy computed with six basis sizes.

Copy this block:

```text
basis	energy
100	-14.66619
200	-14.66674
300	-14.66728
400	-14.66732
500	-14.66734
600	-14.66734
```

1. In a blank sheet, select cell **A1** and paste. The basis sizes go to column A and the energies to column B.
2. Select cell **D2**, type this formula and press Enter:

   ```text
   =EXTRAP1(A2:A7, B2:B7)
   ```

The result is **-14.66734206**. If you see fewer digits, click **Home > Increase Decimal**.

This is the energy the calculation is estimated to reach with an infinitely large basis, in the same units as column B.

> [!NOTE]
> If Excel rejects the formula, your regional settings may use semicolons: `=EXTRAP1(A2:A7; B2:B7)`.
> This applies to every formula in this guide. If your Excel also uses a decimal comma, replace the points in the energies with commas before pasting.

Always list your data **from the smallest to the largest basis**. The order of the rows affects the result.

### Go further with the same data

Type each formula in the cell shown:

| Cell | Goal | Formula | Result |
|---|---|---|---|
| D3 | Uncertainty of the limit | `=UNCERTAINTY1(A2:A7, B2:B7)` | 0.000005 |
| D4 | Decay parameter B | `=DECAY_RATE1(A2:A7, B2:B7)` | 8.518438 |
| D5 | Value at basis size 800 | `=FINITE_EXTRAP1(A2:A7, B2:B7, 800)` | -14.66734200 |

Excel may show small numbers in scientific notation: `5E-06` means 0.000005.

**Compare all three models.** Select the empty cells **F2:H4**, type this formula and press **Ctrl+Shift+Enter**:

```text
=EXTRAP_ALL_V(A2:A7, B2:B7)
```

| | Column F: model 1 | Column G: model 2 | Column H: model 3 |
|---|---|---|---|
| Row 2: limit | -14.66734206 | -14.66734572 | -14.66735712 |
| Row 3: uncertainty | 0.000005 | 0.0000106 | 0.0000353 |
| Row 4: B | 8.518438 | 10.141192 | 2.663999 |

**Draw a plot.** Type this formula in cell **D8**. The picture appears below the cell:

```text
=EXTRAP1_PLOT(A2:A7, B2:B7)
```

[Back to top](#extraplus-for-excel)

## 5. Choose an extrapolation model

The digit in a function name selects the model. `EXTRAP1` uses model 1, `EXTRAP2` model 2 and `EXTRAP3` model 3.

**Model 1: exponential**

```math
y(x) = A\, e^{-B\, x/x_{\max}} + C
```

**Model 2: square-root exponential**

```math
y(x) = A\, e^{-B \sqrt{x/x_{\max}}} + C
```

**Model 3: power law**

```math
y(x) = A \left(\frac{x}{x_{\max}}\right)^{-B} + C
```

The same formulas in plain text:

```text
1:  y = A * exp(-B * x/x_max) + C
2:  y = A * exp(-B * sqrt(x/x_max)) + C
3:  y = A * (x/x_max)^(-B) + C
```

| Symbol | Meaning |
|---|---|
| x | Basis size: the number that measures how large each calculation is |
| y | Computed value at that basis size |
| x_max | Largest basis size in your data |
| C | **Extrapolated limit**: the value for an infinitely large basis |
| B | **Decay parameter**: how fast y approaches C. A larger B means faster convergence. |
| A | Amplitude: positive if y decreases towards C, negative if it increases |

### Which model should I use?

The right choice depends on how your calculation converges, so this guide does not recommend one model for every case.
Compare all three with `EXTRAP_ALL_V`, look at the plots, and check whether the limit stays stable when you use fewer points.

B depends on both the model and x_max. Don't compare B values between models.

### How to read the uncertainty

The uncertainty has the same units as y. It estimates how far C could shift before the misfit grows by about as much as is already present.
It is never smaller than half a unit in the last decimal digit of your data.
In the example above, the energies have five decimals, so the result 0.000005 is exactly this minimum.

Two cautions:

- It is not a statistical confidence interval.
- It describes one model only. It cannot reveal an error that leaves no trace in your data, such as a model that fits these points but fails for larger bases.

If the data do not constrain the limit, the uncertainty is infinite and Excel shows `#NUM!`.
This happens, for example, when B is fitted to only three points. Use at least four.

### Fixing B and limiting the points

- **`b_fixed`** sets B to a positive value you choose. Only A and C are then fitted.
  Because B is defined relative to x_max, reuse a B value only for data with the same largest basis size.
- **`n_fit`** fits only the first `n_fit` usable points (at least 3). Use it to check whether the limit is stable as points are added.
  x_max is still taken from all the data.

[Back to top](#extraplus-for-excel)

## 6. Excel function reference

The examples use model 1 and the data from the [quick example](#4-your-first-extrapolation).
For models 2 and 3, change the digit: `UNCERTAINTY2`, `EXTRAP3_V`, `EXTRAP2_PLOT_LOG`.

### Arguments

Square brackets mark optional arguments:

```text
EXTRAP1(x, y, [b_fixed], [n_fit])
FINITE_EXTRAP1(x, y, target, [b_fixed], [n_fit])
EXTRAP_ALL_V(x, y, [b_fixed])
```

| Argument | Meaning | If left out or blank |
|---|---|---|
| `x` | Cells with the basis sizes | Required |
| `y` | Cells with the values | Required |
| `target` | Basis size to predict at, greater than zero | Required |
| `b_fixed` | Fixed value of B, greater than zero | B is fitted |
| `n_fit` | Number of points to fit, counted from the first | All points are fitted |

`UNCERTAINTY1`, `DECAY_RATE1`, `EXTRAP1_V`, `EXTRAP1_H`, `EXTRAP1_PLOT` and `EXTRAP1_PLOT_LOG` take the same arguments as `EXTRAP1`.

To skip an optional argument, leave its place empty: `=EXTRAP1(A2:A7, B2:B7, , 5)` fits the first five points.

**Input requirements**

- `x` and `y` must have the same number of cells. Each can be a column or a row.
- At least three rows must contain numbers in both `x` and `y`. Four are needed for a finite uncertainty when B is fitted.
- Basis sizes should be positive and sorted from smallest to largest.
- Rows with a blank cell, text or an error in `x` or `y` are skipped.
- The `y` values must not all be equal.

### Extrapolate a value

| Function | Purpose | Example | Output |
|---|---|---|---|
| `EXTRAP1` | Limit C | `=EXTRAP1(A2:A7, B2:B7)` | Number |

### Predict a finite-basis value

| Function | Purpose | Example | Output |
|---|---|---|---|
| `FINITE_EXTRAP1` | Fitted value at basis size `target` | `=FINITE_EXTRAP1(A2:A7, B2:B7, 800)` | Number |

`target` is usually larger than your largest basis. Inside the data range you get the fitted curve, not your data point.

### Calculate uncertainty

| Function | Purpose | Example | Output |
|---|---|---|---|
| `UNCERTAINTY1` | Uncertainty of C | `=UNCERTAINTY1(A2:A7, B2:B7)` | Number, or `#NUM!` if infinite |

### Obtain the decay rate

| Function | Purpose | Example | Output |
|---|---|---|---|
| `DECAY_RATE1` | Decay parameter B | `=DECAY_RATE1(A2:A7, B2:B7)` | Number |

### Return multiple results

| Function | Purpose | Example | Output |
|---|---|---|---|
| `EXTRAP1_V` | C, uncertainty, B | `=EXTRAP1_V(A2:A7, B2:B7)` | 3 cells, top to bottom |
| `EXTRAP1_H` | C, uncertainty, B | `=EXTRAP1_H(A2:A7, B2:B7)` | 3 cells, left to right |

Type the formula in one cell and press Enter. It expands to three cells by itself.

> [!WARNING]
> `EXTRAP1_V`, `EXTRAP1_H` and their model 2 and 3 versions **overwrite the two cells next to the formula**, even if they contain data.
> Leave two empty cells below `_V` formulas and two empty cells to the right of `_H` formulas.

### Compare all models

| Function | Purpose | Example | Output |
|---|---|---|---|
| `EXTRAP_ALL_V` | All three models at once | `=EXTRAP_ALL_V(A2:A7, B2:B7)` | 3 × 3 cells |

The 3 × 3 output is always arranged like this:

| | 1st column | 2nd column | 3rd column |
|---|---|---|---|
| **1st row** | C, model 1 | C, model 2 | C, model 3 |
| **2nd row** | Uncertainty, model 1 | Uncertainty, model 2 | Uncertainty, model 3 |
| **3rd row** | B, model 1 | B, model 2 | B, model 3 |

How to enter it depends on your Excel:

- **Any version:** select 3 × 3 empty cells, type the formula and press **Ctrl+Shift+Enter**.
- **Excel with dynamic arrays** (Microsoft 365, Excel 2021 or newer): entering it in one cell should also fill the 3 × 3 cells. Some Excel 2021 builds don't support this. Use the first method there.

`EXTRAP_ALL_V` does not resize itself. If you select more than 3 × 3 cells, the extra cells show `#N/A`.

It has no `n_fit` argument. Its `b_fixed` must be three cells, one B for each model. A blank cell among the three means that B is fitted.
For example, if another `EXTRAP_ALL_V` fills F2:H4, its B values are in F4:H4.
This formula uses them for a second property in column C, computed with the same basis sizes:

```text
=EXTRAP_ALL_V(A2:A7, C2:C7, F4:H4)
```

### Generate plots

| Function | Purpose | Example | Output |
|---|---|---|---|
| `EXTRAP1_PLOT` | Data, fitted curve and limit | `=EXTRAP1_PLOT(A2:A7, B2:B7)` | Picture |
| `EXTRAP1_PLOT_LOG` | Fit in linearized (logarithmic) form | `=EXTRAP1_PLOT_LOG(A2:A7, B2:B7)` | Picture |

The picture is placed below the cell, and the cell shows a text such as `EXTRAP1_PLOT updated`.
Recalculating replaces the picture instead of adding another one.
In the linearized plot, data that follow the model lie on a straight line.

### Check installation and cache status

| Function | Purpose | Example | Output |
|---|---|---|---|
| `EXTRAPLUS_VERSION` | Installed version | `=EXTRAPLUS_VERSION()` | Text |
| `EXTRAPLUS_CACHE_STATS` | State of the [result cache](#7-advanced-features) | `=EXTRAPLUS_CACHE_STATS()` | Text |

### Blank cells and invalid arguments

- A **blank** `b_fixed` or `n_fit` cell means "use the default".
- An **invalid** `b_fixed` or `n_fit` is never ignored. A cell that shows `#N/A`, for example, gives `Error: b_fixed must be a number.`
- Invalid input gives a readable message in the cell, such as `Error: At least three paired numeric x/y observations are required.`
- Functions that fill several cells show the message in each cell. `EXTRAP_ALL_V` shows it only for the models that failed, unless the problem affects all of them.
- The plot functions don't show these messages. If a plot fails, test the same ranges with `EXTRAP1` to see the reason.

[Back to top](#extraplus-for-excel)

## 7. Advanced features

> [!WARNING]
> **Avoid losing stored results.** If Extraplus formulas show `#NAME?`, `#REF!` or `#VALUE!`, **do not save the workbook**.
> Saving replaces the numbers stored in the file with those errors. Close it without saving, [fix the add-in](#fix-name), then open it again.

Extraplus asks for confirmation before such a save, but don't rely on it. There is no warning if the add-in is not loaded or if Excel's AutoSave is on.

<details>
<summary>Result cache: faster recalculation</summary>

Extraplus remembers each successful fit, so unchanged data are not fitted again when you recalculate a sheet or reopen a file.
A result is reused only for exactly the same input and the same Extraplus version. The numbers are identical to a new calculation.

- The cache is kept in memory and in the file `resultcache\results.sqlite3` in the [install folder](#log-files-and-install-folder).
- The file survives restarts and is meant to be shared by all Excel windows on the PC.
- The file holds about 100,000 results. The oldest are removed first.
- You can delete the file whenever Excel is closed.

`=EXTRAPLUS_CACHE_STATS()` shows the current state. Press **Ctrl+Alt+F9** to refresh it; this recalculates all open workbooks.

**Change the cache setting.** Close Excel, open the Windows **Command Prompt**, run one of these commands, then start Excel again:

| Command | Effect |
|---|---|
| `setx EXTRAPLUS_CACHE off` | No cache |
| `setx EXTRAPLUS_CACHE memory` | Memory only, no file |
| `setx EXTRAPLUS_CACHE on` | Memory and file (default) |

To keep the file in another folder, set `EXTRAPLUS_CACHE_DIR` to that folder in the same way.

</details>

<details>
<summary>Working with large workbooks: replace formulas with numbers (Write values)</summary>

Excel may recalculate thousands of formulas when you open a file, insert a column or update links.
When your results are final, **Write values** replaces the Extraplus formulas with their numbers.

1. Save the workbook in a local folder. Workbooks opened from a web address, such as some OneDrive or SharePoint files, are refused.
2. Select the cells to replace. To process the whole sheet, select a single cell.
3. Click **Extraplus > Write values** on the ribbon and confirm.
4. Read the summary.

What happens:

- **Backup:** before anything is replaced, a copy is saved next to the workbook as `<name> (before Extraplus values <date time>)`.
- **Calculation:** each formula is calculated again from its input cells.
- **Record:** replaced formulas are listed on the sheet **Extraplus values**, with the version and a fingerprint of the inputs.

These formulas are kept and listed:

- formulas that give an error;
- formulas combined with other calculations or functions;
- formulas with arguments other than plain cell references and numbers;
- formulas that use a result that was not replaced, for example as `b_fixed`.

Plot formulas are not changed or listed.

To get the formulas back, open the backup copy, or retype them from the **Extraplus values** sheet.

</details>

<details>
<summary>Converting workbooks made with Extraplus 0.4.0 or earlier</summary>

Older versions used an add-in file named `extraplus.xlam`, and their formulas contain its location:

```text
='C:\Users\Anna\AppData\Local\Extraplus\extraplus.xlam'!EXTRAP1_V(A2:A6,B2:B6)
```

When you open such a workbook, Extraplus offers to convert it. The formula becomes:

```text
=EXTRAP1_V(A2:A6,B2:B6)
```

1. Make a copy of the workbook. The conversion does not create a backup.
2. Open the workbook and choose **Yes** when Extraplus offers the conversion.
3. Check the results, then save the workbook to keep the change.

To convert later, click **Extraplus > Convert old formulas** on the ribbon.
Only the old location and the link to the old file are removed. The rest of each formula stays the same.

</details>

<details>
<summary>Sharing workbooks and compatibility</summary>

- The functions work in any workbook, including `.xlsx` and `.xlsm`, saved in any folder.
- Everyone who needs to recalculate the workbook needs Extraplus. The formulas do not depend on where it is installed.
- To share results with people who don't have Extraplus, use **Write values** first.
- Cells formatted as dates or currency are read as plain numbers.

</details>

### Known limitations

- Only 64-bit desktop Excel on Windows is supported.
- `EXTRAP_ALL_V` has no `n_fit` argument and does not resize itself.
- `_V` and `_H` formulas overwrite the cells they expand into.
- Excel can run only one add-in based on xlOil, the component that connects Extraplus to Excel. A separate xlOil installation can conflict with it.

### What has been tested

The calculations are covered by automated tests in Python. Fewer parts have a recorded test inside Excel itself.
The recorded tests used Excel 2021, 64-bit (build 16.0.14332), while version 0.4.6 was being developed. They covered `FINITE_EXTRAP1` to `3` and the resizing of `_V` and `_H` formulas.
No test inside Excel is recorded for versions 0.5.0 to 0.6.1.

For the current type of add-in (0.4.5 and later), there is **no recorded test on Windows** for:

- **Write values** and **Convert old formulas**, including the offer when a workbook opens;
- the warning before saving;
- two Excel windows sharing the cache file;
- `EXTRAP_ALL_V` entered in a single cell;
- the plot functions;
- updating, repairing or uninstalling;
- other Excel versions.

Try these on **copies** of your workbooks first. A [manual checklist](https://github.com/trulyaldi/extrapolation/blob/main/excel/build/manual-tests-0.4.0.md) is available on GitHub. It was written for 0.4.0, so parts about `extraplus.xlam` no longer apply.

[Back to top](#extraplus-for-excel)

## 8. Update or uninstall

### Update an existing installation

1. [Get the new ZIP](#1-get-the-installer).
2. Close all Excel windows.
3. Extract the new ZIP and double-click its **`install.bat`**.
4. Wait for `SUCCESS`, then [check the version](#3-verify-your-installation).

You don't need to uninstall first. The installer does not change your workbooks.
When updating from 0.4.0 or earlier, Extraplus offers to convert old workbooks when you open them.

### Repair an installation

1. Close all Excel windows.
2. Extract the ZIP again if you deleted the extracted folder.
3. Double-click **`install.bat`** and wait for `SUCCESS`.

### Uninstall Extraplus

1. If you want to keep results as plain numbers, use **Write values** first (see [Advanced features](#7-advanced-features)).
2. Close all Excel windows.
3. Open Windows **Settings > Apps**, find **Extraplus for Excel** and choose **Uninstall**. You can also double-click `uninstall.bat` in the extracted folder.
4. Wait for `SUCCESS`.

This removes the add-in, its private Python, the result cache and its Excel settings. Your workbooks are not deleted.

### Workbooks after uninstalling

Extraplus formulas stay in your workbooks but can no longer be calculated. They show `#NAME?` once Excel recalculates them.
**Do not save a workbook in that state.** Close it without saving and reinstall Extraplus to use the formulas again.

[Back to top](#extraplus-for-excel)

## 9. Troubleshooting

### Getting or building the ZIP

| Problem | Likely cause | Solution |
|---|---|---|
| Cannot find the installer ZIP | The release has no Excel ZIP | Check older releases, then use [Option B](#option-b--build-the-zip-yourself) |
| Downloaded the wrong ZIP | It is a source archive | Get `extraplus-excel-vX.Y.Z.zip`. See [Option A](#option-a--download-the-zip-recommended). |
| "The working tree has uncommitted changes" | Tracked files were changed or deleted | Commit them, or [build from a fresh copy](#if-you-already-have-a-clone) |
| `uv: command not found` | uv is missing or the terminal is outdated | [Install uv](https://docs.astral.sh/uv/getting-started/installation/), then reopen the terminal |
| `No module named 'tomllib'` | Python is older than 3.11 | [Check the build tools](#check-the-build-tools) |

### Installation problems

| Problem | Likely cause | Solution |
|---|---|---|
| Cannot find `install.bat` | The ZIP is not extracted, or it is the wrong ZIP | Use **Extract All** and open the inner folder. See [Install](#install). |
| "Microsoft Excel is running" | Excel is open, perhaps hidden | Close Excel. If no window is visible, end `EXCEL.EXE` in Task Manager. |
| "32-bit Office detected" | Extraplus needs 64-bit Office | Install 64-bit Office, then run `install.bat` again |
| "PowerShell could not run files\install.ps1" | Started from inside the ZIP, or `files` is missing | Use **Extract All**, then start `install.bat` from the extracted folder |
| `FAILED` | The reason is on the same line | Check your internet connection and try again. If it still fails, see [Log files](#log-files-and-install-folder). |

On a managed work or university PC, security rules may block PowerShell or downloads from GitHub and PyPI. Ask your IT support.

### Problems in Excel

| Problem | Likely cause | Solution |
|---|---|---|
| `#NAME?` | The add-in is not loaded, or the name is misspelled | [Fix #NAME?](#fix-name) |
| `#N/A` around `EXTRAP_ALL_V` | More than 3 × 3 cells were selected | Enter it again in [exactly 3 × 3 cells](#compare-all-models) |
| `#NUM!` as uncertainty | The data do not constrain the limit | Use at least four points. See [the uncertainty](#how-to-read-the-uncertainty). |
| `Error: ...` | Invalid input | Read the message and check the [input requirements](#arguments) |
| Excel rejects the formula | Your settings use semicolons | Write `=EXTRAP1(A2:A7; B2:B7)` |
| `EXTRAP_ALL_V` shows one value | It was entered in one cell | Select 3 × 3 cells and press Ctrl+Shift+Enter |
| `_V` or `_H` does not expand | Another array formula may be in the way | Clear the cells next to it and enter the formula again |
| Formula contains `extraplus.xlam` | The workbook was made with 0.4.0 or earlier | Click **Extraplus > Convert old formulas** |

### Fix #NAME?

Don't save the workbook while it shows `#NAME?`. Then check these points in order:

1. Test `=EXTRAPLUS_VERSION()` in a blank workbook. If it shows a version, Extraplus works: check the spelling of your formula, and whether it contains `extraplus.xlam` (see the table above).
2. Close all Excel windows and open Excel again.
3. Go to **File > Options > Add-ins**. Next to **Manage**, choose **Excel Add-ins** and click **Go**. Make sure **extraplus** is ticked.
4. Check that your Excel is [64-bit](#before-you-start). The installer does not detect every 32-bit Office.
5. [Repair the installation](#repair-an-installation) and read the installer window. Two warnings matter here:
   - `PYTHONHOME` or `PYTHONPATH` is set: other Python software set these Windows variables, and they can stop Extraplus from starting. Ask whoever maintains that software before removing them.
   - A separate xlOil installation was found: Excel can run only one. Remove the other one if you don't need it.
6. If it still fails, collect the [log files](#log-files-and-install-folder).

### Log files and install folder

To open a location, press **Windows+R**, paste the path and press Enter.

| File or folder | Location |
|---|---|
| Installation log | `%TEMP%\extraplus-setup.log` |
| Install folder | `%LOCALAPPDATA%\Extraplus` |
| Add-in log | `%LOCALAPPDATA%\Extraplus\extraplus.log` |

- The installation log is replaced each time you install or uninstall. Copy it before you try again.
- If your Windows user name contains special or non-English characters, the install folder is `C:\Extraplus-u` followed by a code. The installer window shows the exact folder.

Still stuck? Describe the problem on the [Issues page](https://github.com/trulyaldi/extrapolation/issues) and attach the logs.
Issues are public and the logs contain your Windows user name, so remove anything private first.

[Back to top](#extraplus-for-excel)
