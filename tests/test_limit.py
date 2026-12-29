import numpy as np
import pandas as pd
import pytest

from extraplus import estimate_limit, extraplus


@pytest.mark.parametrize("model", ["power_law", "exponential", "sqrt_exponential"])
@pytest.mark.parametrize("n", [3, 4, 5, 10, 51, 2001])
@pytest.mark.parametrize("sign", [-1, 1])
def test_known_limit_and_invariance(model, n, sign):
    x = np.geomspace(1., 6., n)
    t = x/x[-1]
    u = {"power_law": np.log(t), "exponential": t, "sqrt_exponential": np.sqrt(t)}[model]
    y = 1.25 + sign * 2 * np.exp(-1.5*u)
    for fixed in (None, 1.5):
        r = estimate_limit(x, y, model=model, b_fixed=fixed)
        assert r.status == "estimated"
        assert r.value == pytest.approx(1.25, abs=2e-11)
        r2 = estimate_limit(x[::-1]*1700, 4 - 2*y[::-1], model=model, b_fixed=fixed)
        assert r2.value == pytest.approx(1.5, abs=2e-10)


@pytest.mark.parametrize("r", [.01, .9, .999])
def test_no_range_cap_or_noise_floor(r):
    ans = estimate_limit([1, 2, 3], [1, r, r*r], model=1)
    assert ans.value == pytest.approx(0, abs=1e-9)
    assert "saturated" in ans.flags and ans.spread is None


def test_prefix_and_class():
    t = pd.DataFrame({"x": [1, 2, 3, 1e12], "Energy": [1., .9, .81, 1.e11]})
    obj = extraplus(t, "x", "Energy", n_fit=3)
    assert obj.fit_limit(model=1) == estimate_limit(t.x[:3], t.Energy[:3], model=1)
    assert obj.results == {}
    assert estimate_limit([1, 2, 3, np.nan], [1, .9, .81, np.nan],
                          model=1, n_fit=3).value == pytest.approx(0)


def test_unidentified_data():
    for y in ([3, 2, 1], [1, 2, 1], [3, 2, -1], [1, 1, 0], [1, 0, 0]):
        ans = estimate_limit([1, 2, 3], y, model=1)
        assert ans.status == "fallback" and ans.value == y[-1]
    assert estimate_limit([3, 1, 2], [7, 7, 7]).status == "constant"
    assert estimate_limit([1, 2, 3], [1, .9, .81], model=1, error_bound=.01).status == "fallback"


@pytest.mark.parametrize("gamma", [0.5, 1., 1.3])
def test_property(gamma):
    x = np.array([1., 1.5, 2., 4., 7.])
    e = -7 + x**-2
    y = 3 - (e + 7)**gamma
    ans = estimate_limit(x, y, energy=e, gamma=gamma)
    assert ans.status == "linked"
    assert ans.value == pytest.approx(3., abs=1e-13)
    assert ans.shrinkage == pytest.approx(1.)
    frame = pd.DataFrame(dict(N=x, Energy=e, P=y))
    assert extraplus(frame, "N", "P").fit_limit(energy_col="Energy", gamma=gamma) == ans
    assert estimate_limit(x, y, energy=-e, gamma=gamma).status == "fallback"


@pytest.mark.parametrize("x,y", [([1, 2], [3, 4]), ([1, 1, 2], [1, 2, 3]),
                                  ([1, 2, 3], [1, 2, np.inf]), ([-1, 2, 3], [1, 2, 3]),
                                  ([0, 2, 3], [1, 2, 3]), ([1, 2, 3], [1, 2])])
def test_invalid_inputs(x, y):
    with pytest.raises(ValueError):
        estimate_limit(x, y)


@pytest.mark.parametrize("opts", [dict(b_fixed=-1), dict(energy=[1, 2, 3]),
                                  dict(gamma=1), dict(error_bound=-1), dict(n_fit=2),
                                  dict(b_fixed=1, energy=[1, 2, 3], gamma=.5)])
def test_invalid_options(opts):
    with pytest.raises(ValueError):
        estimate_limit([1, 2, 3], [1, 2, 3], **opts)
