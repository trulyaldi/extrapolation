# Extraplus • Limit estimation for short basis sequences

[Baseline 1c76f0a](https://github.com/trulyaldi/extrapolation/tree/1c76f0a145bbaf3ed9600b8b4899fb01bd5cd07b) · version 0.6.1 · exploratory analysis

**Recommendation.** For these Li and Be energies, use the median of local power-law limits. For other observables, compare the energy-linked estimate with the existing energy-linked square-root exponential. Keep both available. The original public and Excel defaults remain unchanged.

## 01 / How much accuracy improved

The primary target is the absolute error |Ĉ − Cref|. For an observable with a different scale, use Q = |Ĉ − Cref| / |yₙ − Cref|. A Q of 0.1 means that 10% of the error in the last observation remains. Q above 1 means the last observation was closer. A win means strictly lower absolute error than the public exponential default on the same input.

| Energy inputs | Fits | Default MAE, hartree | New MAE, hartree | Wins | Median Q, new |
|:---|---:|---:|---:|---:|---:|
| 3–5 | 72 | 4.004e−8 | 1.392e−8 | 69 | 0.0965 |
| 6–10 | 120 | 3.688e−8 | 6.076e−9 | 119 | 0.0689 |
| **3–10** | **192** | **3.806e−8** | **9.018e−9** | **188** | **0.0764** |
| 59–60 | 8 | 5.907e−8 | 8.694e−9 | 8 | 0.0927 |
| Earlier cutoffs, separate | 96 | 1.101e−7 | 3.479e−8 | 94 | 0.1112 |

The 3–10 point energy MAE fell by 76.3%. Every system improved on average across the 25 primary designs. The four losses were Be 3Po with 3 points and Be 3Se with 3, 4 or 10 points, all on the dense grid. Two three-point fits were worse than keeping the last energy.

<!--CHART-->

**Sampling advice.** For three energies ending at 6000, the median Q across eight states was 0.070 using 5000, 5500, 6000. It was 0.229 using 5800, 5900, 6000 and 0.511 using 1000, 3500, 6000. The middle spacing was wide enough to show curvature while keeping the fit in the tail. This observation does not establish an optimal universal step.

## 02 / Why the search misses C

The current model is y = C + A exp(−Bt), with t equal to x/xmax, √(x/xmax) or log(x/xmax). In [the search, lines 245–333](https://github.com/trulyaldi/extrapolation/blob/1c76f0a145bbaf3ed9600b8b4899fb01bd5cd07b/src/extraplus/extrap.py#L245-L333), a decreasing fit uses the minimum of the last max(3, ⌊n/5⌋) values as anchor and searches C = anchor − d. The increasing fit mirrors it. In scaled units the lower distance is essentially 0.001 times the tail standard deviation with a floor of 1e−12. The upper distance is the sample range with a floor of 1e−10.

For a strictly monotone exact model, let R = |y₁ − yₙ| and D = B(tₙ − t₁). Then

**|yₙ − C| / R = 1 / (exp(D) − 1).**

The upper cap excludes the truth whenever D &lt; log 2. Increasing grid density or polishing a maximum cannot change this. The tail standard deviation includes deterministic decay, so the lower bound also excludes some rapidly converging curves. For the dense energy design the upper cap excludes the tabulated reference on **63 of 64** inputs. For properties with reversals, distance to the last value alone cannot determine feasibility.

| Exact exponential data at 1, 2, 3 | True C | Legacy C | New C, exponential |
|:---|---:|---:|---:|
| 1, 0.9, 0.81 | 0 | 0.620000 | ≈ 0 |
| 1, 0.01, 0.0001 | 0 | −0.000369041 | ≈ 0 |

**Be 1Se at 5800, 5900, 6000.** The observed range is 1.9991e−9 hartree and the final gap to the reference is 1.6355e−8, a ratio of 8.18. The old result −14.667356494004302 misses by 1.436e−8 despite log R² ≈ 0.994. The new power estimate −14.66735650893439 misses by 5.74e−10. The reference −14.667356508360456 has quoted uncertainty 1.22e−9. Its precision limits the interpretation of the smaller error.

**If retaining log regression.** Keep one fixed sample. For a decreasing sequence define C = min(y) − R exp(s), with s on the real line. Evaluate the log distance as logaddexp(log(yᵢ − min(y)), log R + s), handling the zero gap explicitly. Mirror for increasing data. Expand toward both ends and compare the boundary limits. For free B and d → ∞, the log response becomes a constant plus a scaled copy of y to first order. Its R² tends to corr²(t,y), even as the inferred decay vanishes. Report an unidentified boundary when no isolated optimum is supported. An expanded search alone still ranks log straightness, not limit error.

## 03 / Other findings on main

| Baseline code | Effect | Change or recommendation |
|:---|:---|:---|
| extrap.py 30–52, 85–95 | Scaling precedes n_fit. In particular, a future x changes the meaning of a fixed B for the first two families. Unsorted rows also redefine the tail. | The new path selects a prefix first, sorts paired rows and rejects duplicate, nonfinite or nonpositive basis sizes. |
| 189–242, 360–418 | A moving log-domain mask drops observations when C crosses earlier values. The surviving span can exceed 50% even with discarded points. Scores then compare changing samples. | Use fixed contrasts with visible support counts. For additive errors, compare original-scale fits using all rows. |
| 229–242, 384–416 | Minimum slope and variance gates exclude slow changes. Subtracting raw moments can lose precision on a narrow x interval. | Use stable differences, log1p and expm1. Center before forming regression products. |
| 269–305, 495–532 | An entirely invalid scan returns a placeholder. For x = 1,2,3 and y = 1,2,1 the public default returned C ≈ 0.999529 with R² = −∞. Ten primary property fits had nonfinite default R². | Flag fallback explicitly. Reject invalid candidates before producing amplitudes. Excluding those ten still gives 2558 wins in 3640 property fits. |
| 433–493 and api.py 384–405 | The class can override a supplied rate with a name-based Energy rate. The public API disables transfer. An explicit B and an inherited B carry different information. | Require explicit paired energies and gamma. Reject simultaneous fixed rate and transfer. Benchmark both legacy paths. |
| 513–532, 578–630 | Original-scale residuals and all-one weights can describe different rows from the fit. The noise denominator always uses max(1,n−3), even for fixed B. | Report the actual support and objective. A free fit uses three parameters and a genuinely fixed fit two, conditional on that rate. Zero degrees of freedom cannot estimate scatter. |
| 578–630 | The residual-to-sensitivity ratio is not calibrated coverage. Maximizing R² does not in general make the projected residual orthogonal to its C derivative. The shortest float representation cannot reconstruct input decimal precision. | Report sensitivity as a diagnostic. Accept input bounds from the caller. Propagate rate and model uncertainty separately before claiming coverage. |
| 124–161, 166–183 | The unused bound helper calls range/SD an SNR. With population SD it is at least 2 on nonconstant data apart from numerical floors. The classifier also assigns drach_MV to B/2 by label. | Remove the unused heuristic in a future cleanup. Validate each coupling against independent systems. |

The existing class still initializes legacy state and prints its trend. The new method reads the original columns independently. The standalone API avoids that initialization. The patch leaves historical behavior intact for reproducibility.

## 04 / The replacement estimator

For each i from 1 through n−2 use the ordered triple i, j = ⌊(i+n)/2⌋, n. This selection uses the midpoint in row index. The computation uses the actual spacings u = tⱼ − tᵢ and v = tₙ − tⱼ, so irregular spacing is allowed. Define a = yⱼ − yᵢ and b = yₙ − yⱼ. Subtraction eliminates both the unknown intercept and the amplitude ratio.

**|a/b| = expm1(Bu) / [1 − exp(−Bv)]**

**Ĉ = yₙ + b / expm1(Bv)**

The increments must have the same sign. The right side of the first equation increases from u/v to infinity. Its log derivative is u/(1−exp(−Bu)) − v/expm1(Bv), positive because the first term exceeds 1/B and the second is less than 1/B. A unique B &gt; 0 exists exactly when |a|/u &gt; |b|/v. Equality is the linear boundary. A positive root alone does not establish that it is stable.

For r = u/v, q = Bv and K = log(|a/b|/r), an analytic bracket is K/(1+r) ≤ q ≤ log(1+|a/b|)/r. The lower bound follows from expm1(z)/z ≤ exp(z) for positive z and its negative-argument counterpart. The solver bisects in log q with stable evaluations. With equal transformed steps this reduces to [Aitken Δ²](https://dlmf.nist.gov/3.9). A supplied B directly gives a correction from every earlier point and the last.

**Decision rule.** Each unsupported contrast contributes zero correction. Require a strict majority of supported contrasts and a strict majority for one correction direction. Otherwise return the final observation with fallback status. The median minimizes the sum of absolute deviations from these corrections. It does not optimize error to an unknown reference. The shared final point makes the estimates dependent. The median absolute deviation is descriptive only. Three points yield a saturated conditional fit and no spread. After sorting, work and storage scale linearly at fixed precision.

**Input precision.** With error_bound, both increments must retain the required sign and slope ordering under the specified absolute perturbations. Without it, screening uses only a floating-point safeguard. A tiny positive curvature can give an arbitrarily large correction. The beyond_range flag asks for sensitivity checks, not automatic rejection. If the final point is an outlier, every triple can be affected.

## 05 / Observables with paired energy

Let Ê be the local power energy limit. Assume yᵢ − C = A(Eᵢ − Ê)<sup>γ</sup>. Construct Tᵢ = [(Eᵢ − Ê)/(Eₙ − Ê)]<sup>γ</sup> − 1. This requires a resolved energy below the last energy and earlier energies above the last. Estimate δ = C − yₙ two ways.

- The median of (yₙ − yᵢ)/Tᵢ is robust to individual slope outliers.
- With a = −ΔT and b = Δy, the through-origin least-squares slope is β = (a·b)/(a·a).

Take the median of 0, the first estimate and β. This selects the smaller magnitude if both agree and returns zero on disagreement. Multiply by S/(S+V), where S = β²(a·a) and V = ‖b−βa‖²/(n−2). This is a plug-in shrinkage heuristic motivated by slope variance under independent equal-variance increment errors. Successive differences can be correlated and Ê is estimated. There is no optimality or coverage guarantee. The benchmark uses γ = 1/2 for MV, drach_MV, both raw delta and both prval columns, and 1 otherwise. The first version used 1 for drach_MV. The measured exponent for drach_MV is about 0.39, so 1/2 is closer. On the 192 short drach_MV inputs the result was mixed: wins over the public default rose from 88 to 117, but the 90th percentile Q rose from 1.00 to 1.45 and the MAE from 0.000166 to 0.000181. The library requires the caller to specify γ.

| Properties, 3–10 points | Median Q | 90th percentile Q | New wins against row |
|:---|---:|---:|---:|
| Public exponential | 0.793 | 1.691 | 2470 / 3504 |
| Class exponential with inherited B | 0.700 | 1.090 | 2203 / 3504 |
| Class square-root exponential with inherited B | 0.557 | 1.151 | 2027 / 3504 |
| Class power law with inherited B | 0.558 | 1.651 | 1906 / 3504 |
| New power alone | 1.000 | 1.217 | 2385 / 3504 |
| **New energy-linked** | **0.506** | **1.304** | — |

The linked estimator kept the last observation on 262 of these 3504 inputs. Its 90th percentile is worse than both inherited exponential variants. It also lost on pooled raw MAE to the inherited square-root exponential (0.002315 versus 0.001937). Pooling dissimilar units emphasizes the largest observables. Use the per-observable errors for decisions. In particular, the new estimator did well for inverse-square expectations and regularized delta values. The older inherited square-root exponential was stronger on raw MAE for MV, raw delta and prval. Without energy data, the standalone power estimator should not be the default for noisy properties.

<!--EXPLORER-->

## 06 / Validation and failure modes

- **Primary.** Match system and column names against research/data/large-dataset/reference_vals.txt. Eight states provide 154 usable series including eight energies. Use only points through 6000. Each n from 3 through 10 has a dense suffix (100 step), a 500-step suffix and a grid from 1000 to 6000 snapped to nearest available rows. The full design has 59 or 60 points. This gives 3850 fits per method. Reported inputs include reversals, tiny nonzero observations with zero reference, and flagged fallbacks.
- **Reference limitations.** Only the two Li energies have literature provenance in the file. The other targets are higher-basis calculations with quoted uncertainty. No reference is passed to an estimator. Most designs share data and targets. Method and shrinkage choices were explored on these systems. Win counts are descriptive and cannot be treated as independent trials.
- **Earlier cutoffs.** After choosing the estimator, repeat dense and spread grids ending at 4000 or 5000 with 3, 6 and 10 points. These 1848 cases reuse the same states. Property median Q changed from 0.800 to 0.513, with 1280 wins in 1752. Independent states are still needed.
- **Alternative optimizer.** [Variable projection](https://www.nist.gov/publications/variable-projection-nonlinear-least-squares-problems) eliminates A and C by least squares at each B. The research comparator checks the linear and step boundaries, using persistence at either boundary. For all 200 primary energies, power-law variable projection yielded median Q of 0.222 and 90th percentile 3.77. The local power estimator gave 0.0778 and 0.436. Raw least squares gave early high-amplitude points substantial influence. Removing a cap alone is insufficient.
- **Other 32 files.** No matched limit was available. Compare Ĉ to the last withheld finite row only as a stress test, omitting the error-like 30000 rows in new-dataset. Use 3, 5, 10 and all earlier points when available, deduplicating lengths. Across 2659 proxy cases the proposed energy estimate beat the public default only 9/101 times, with median Q 2.69 versus 0.799. The property median Q was 1.29 versus 1.00. These are poor proxy results. A finite forecast requires evaluation at the target basis size. These figures cannot validate infinite limits. The init and err directories contain companion tables and were not counted as separate datasets.
- **Withheld point.** `forecast.py` repeats that test at the target basis size: fit all but the largest basis, then predict its value. The muon files played no part in choosing the method. For their 24 energies (12 states, two nuclear masses) the median error, relative to the last fitted value, was 0.07 for the local power law, against 0.78 for the public exponential and 0.46 for the square-root exponential. The local power law beat the last value for 23 of 24, but its worst case was 6.4 times worse. On the 381 muon property series whose fitted points move in one direction, the medians were 0.56 (local power), 0.71 (energy-linked), 0.61 (square-root exponential) and 0.80 (exponential), with 90th percentiles of 8.1, 2.8, 7.6 and 2.3. No method is dependable for properties here. This tests the next basis size, not the infinite limit.
- **Synthetic tests.** For all three families, four sizes (3, 5, 10, 30) and three total decays (0.1, 2, 8), known-family noiseless recovery had worst error below 7e−13 of the remaining true gap. Under Gaussian noise with SD 1% of that gap, 432 simulated fits had median error 0.030 gaps versus 0.033 for the corresponding legacy family. The new worst case was 15.1 gaps versus 1.03. Family mismatch also matters. An exact exponential need not be recovered by a power model.
- **Identifiability.** For any decreasing finite observations and any candidate L below the last observation, a continuation y(x) = L + (yₙ−L) exp(−k(x−xₙ)) for x ≥ xₙ and k &gt; 0 has that limit. The observed prefix alone cannot discriminate among them. A universal accuracy guarantee is impossible. Supply the family, uncertainty bounds or additional points when the physical assumption is weak.

## 07 / Run it

Apply the patch from the repository root at the pinned commit or import estimate_limit from the included limit_candidate.py beside an installed extraplus 0.6.1. The Windows Excel tests require a compatible environment.

```bash
git apply --check extraplus-limit.patch
git apply extraplus-limit.patch
export PYTHONPATH="$PWD/src"
python -m pytest -q
bash research/limit_audit/run.sh
```

```python
from extraplus import estimate_limit

result = estimate_limit(x, energy)
print(result.value, result.status, result.flags)
# A paired observable, conditional on its chosen scaling law
prop = estimate_limit(x, observable, energy=energy, gamma=1.0)
# The equivalent research-class method
from extraplus import extraplus
result = extraplus(df, "Basis Size", "Energy").fit_limit()
```

Inspect cases.csv for every prediction and absolute error. scores.csv contains paired counts and summaries by system, observable, design and sample size. Values are double precision. For precision-sensitive reuse, parse the decimal strings with Python float or an equivalent round-trip parser.
