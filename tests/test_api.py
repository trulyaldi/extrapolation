"""Tests for the public Python API: extraplus.extrapolate(), compare() and Result."""

import dataclasses
import doctest
import io
import json
import math
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

import extraplus
from extraplus import Result, compare, extrapolate
from extraplus import _result, _results, api

MODELS = {1: "exponential", 2: "sqrt_exponential", 3: "power_law"}
RESULT_KEYS = ["value", "uncertainty", "decay_rate", "amplitude", "r2",
               "model", "n_points", "n_fit_used", "x_max", "b_fixed"]


def test_public_names():
    assert set(extraplus.__all__) == {"extrapolate", "compare", "Result", "Results", "extraplus",
                                      "__version__", "cache_info", "clear_cache", "CacheInfo",
                                      "estimate_limit", "Limit"}
    assert isinstance(extraplus.__version__, str) and extraplus.__version__
    assert callable(extraplus.extraplus)   # the research engine stays importable


@pytest.mark.parametrize("convert", [
    list, tuple, np.asarray, pd.Series,
    lambda v: np.asarray(v, dtype=float).reshape(-1, 1),   # an Excel column range
], ids=["list", "tuple", "ndarray", "Series", "column"])
def test_array_like_inputs_give_the_same_result(convert, be_xy):
    x, y = be_xy
    assert extrapolate(convert(x), convert(y)) == extrapolate(x, y)


def test_result_fields(be_xy):
    x, y = be_xy
    result = extrapolate(x, y)
    assert isinstance(result, Result)
    assert result.model == "exponential"
    assert result.n_points == result.n_fit_used == 12
    assert result.x_max == 1200.0
    assert result.b_fixed is None
    assert result.value == pytest.approx(-14.66735651, abs=1e-5)
    assert 0.0 < result.uncertainty < 1e-4
    assert result.decay_rate > 0 and result.amplitude > 0 and 0 < result.r2 <= 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.value = 0.0


@pytest.mark.parametrize("number, name", MODELS.items())
def test_models_by_name_and_number(number, name, be_xy):
    by_number, by_name = extrapolate(*be_xy, model=number), extrapolate(*be_xy, model=name)
    assert by_number == by_name and by_name.model == name
    assert extrapolate(*be_xy, model=np.int64(number)) == by_name


@pytest.mark.parametrize("model", ["exp", "Exponential", 0, 4, 1.0, True, None])
def test_unknown_model(model, be_xy):
    message = "model must be 'exponential', 'sqrt_exponential', 'power_law', 1, 2 or 3."
    with pytest.raises(ValueError, match=re.escape(message)):
        extrapolate(*be_xy, model=model)


def test_b_fixed(be_xy):
    result = extrapolate(*be_xy, b_fixed=5.0)
    assert result.b_fixed == 5.0 and result.decay_rate == 5.0
    assert result.value != extrapolate(*be_xy).value
    assert "fixed at 5" in result.summary()


def test_n_fit(be_xy):
    result = extrapolate(*be_xy, n_fit=5)
    assert (result.n_points, result.n_fit_used, result.x_max) == (12, 5, 1200.0)
    assert extrapolate(*be_xy, n_fit=5.7) == result          # truncated to 5
    assert extrapolate(*be_xy, n_fit=100) == extrapolate(*be_xy)   # capped at 12


def test_unusable_pairs_are_skipped(be_xy):
    x, y = be_xy
    padded_x = ["Basis Size", *x, None, "", 1300, float("nan")]
    padded_y = ["Energy", *y, None, "", "n/a", 1.0]
    result = extrapolate(padded_x, padded_y)
    assert result == extrapolate(x, y) and result.n_points == 12


@pytest.mark.parametrize("x, y, kwargs, message", [
    ([100, 200, 300], [1.0, 2.0], {}, "x and y must have the same length."),
    ([100, 200], [1.0, 2.0], {}, "At least three paired numeric x/y observations are required."),
    ([5, 5, 5], [1.0, 2.0, 3.0], {}, "x must contain at least two distinct values."),
    ([-2, -1, 0], [1.0, 2.0, 3.0], {}, "The largest x value cannot be zero because x is scaled by x_max."),
    ([100, 200, 300], [1.0, 1.0, 1.0], {}, "y is constant, so an extrapolation cannot be fitted."),
    ([100, 200, 300, 400], [3.0, 2.0, 1.5, 1.2], {"b_fixed": -1.0}, "b_fixed must be greater than zero."),
    ([100, 200, 300, 400], [3.0, 2.0, 1.5, 1.2], {"b_fixed": float("inf")}, "b_fixed must be finite."),
    ([100, 200, 300, 400], [3.0, 2.0, 1.5, 1.2], {"b_fixed": "abc"}, "b_fixed must be a number."),
    ([100, 200, 300, 400], [3.0, 2.0, 1.5, 1.2], {"n_fit": 2}, "n_fit must be at least 3."),
    ([100, 200, 300, 400], [3.0, 2.0, 1.5, 1.2], {"n_fit": float("nan")}, "n_fit must be finite."),
    ([100, 200, 300, 400], [3.0, 2.0, 1.5, 1.2], {"n_fit": "abc"}, "n_fit must be a number."),
])
def test_invalid_input_raises_value_error(x, y, kwargs, message):
    with pytest.raises(ValueError) as info:
        extrapolate(x, y, **kwargs)
    assert str(info.value) == message
    with pytest.raises(ValueError, match=re.escape(message)):
        compare(x, y, **kwargs)


@pytest.mark.parametrize("kwargs", [{}, {"b_fixed": 5.0}, {"n_fit": 6}, {"b_fixed": 4.0, "n_fit": 7}],
                         ids=["default", "b_fixed", "n_fit", "both"])
@pytest.mark.parametrize("rising", [False, True], ids=["falling", "rising"])
@pytest.mark.parametrize("model", MODELS.values())
def test_predict_equals_the_engine_fitted_values(model, rising, kwargs, be_xy):
    x, y = be_xy
    if rising:
        y = [-v for v in y]
    result = extrapolate(x, y, model, **kwargs)
    solver = result._solver()
    fitted = solver.y_min + solver.y_range * solver.results[model]["y_pred"]
    x_fit = np.asarray(x[:result.n_fit_used], dtype=float)
    np.testing.assert_allclose(result.predict(x_fit), fitted, rtol=1e-12, atol=0)
    assert [result.predict(v) for v in x_fit] == result.predict(x_fit).tolist()


@pytest.mark.parametrize("kwargs", [{}, {"b_fixed": 5.0}, {"n_fit": 6}], ids=["default", "b_fixed", "n_fit"])
@pytest.mark.parametrize("model", ["exponential", "sqrt_exponential"])
def test_predict_tends_to_the_extrapolated_value(model, kwargs, be_xy):
    result = extrapolate(*be_xy, model, **kwargs)
    gaps = [abs(result.predict(x) - result.value) for x in (1300, 2000, 5000, 20000)]
    assert gaps == sorted(gaps, reverse=True) and gaps[0] > 0
    assert result.predict(1e300) == result.value


def test_predict_returns_a_float_or_an_array_of_the_input_shape(be_xy):
    result = extrapolate(*be_xy)
    value = result.predict(1500)
    assert type(value) is float
    assert result.predict(np.float64(1500)) == result.predict("1500") == value
    assert type(result.predict(np.asarray(1500.0))) is float
    targets = [1300, 1500, 2000]
    expected = [result.predict(v) for v in targets]
    for convert in (list, tuple, np.asarray, pd.Series):
        array = result.predict(convert(targets))
        assert isinstance(array, np.ndarray) and array.shape == (3,) and array.tolist() == expected
    assert result.predict(np.reshape(targets, (3, 1))).tolist() == [[v] for v in expected]
    assert result.predict([]).shape == (0,)


@pytest.mark.parametrize("target, message", [
    (None, "target is required."),
    ("", "target is required."),
    (0, "target must be greater than zero."),
    (-1500.0, "target must be greater than zero."),
    ("abc", "target must be a number."),
    (float("inf"), "target must be finite."),
    (float("-inf"), "target must be finite."),
    (float("nan"), "target must be finite."),
    ([1500, 0], "target must be greater than zero."),
])
def test_predict_rejects_invalid_targets(target, message, be_xy):
    result = extrapolate(*be_xy)
    with pytest.raises(ValueError) as info:
        result.predict(target)
    assert str(info.value) == message


def test_summary(be_xy):
    result = extrapolate(*be_xy, model="power_law")
    text = result.summary()
    assert isinstance(text, str)
    assert text.splitlines()[0] == "Extrapolation with the power_law model, y = A * (x/x_max)^(-B) + C"
    assert f"{result.value:.15g}" in text and "(fitted)" in text and "12 (12 fitted)" in text


def test_to_dict(be_xy):
    result = extrapolate(*be_xy, b_fixed=4.0, n_fit=6)
    data = result.to_dict()
    assert list(data) == RESULT_KEYS
    assert data == {key: getattr(result, key) for key in RESULT_KEYS}
    assert data["b_fixed"] == 4.0 and data["n_fit_used"] == 6
    assert json.loads(json.dumps(data)) == data   # plain Python values


def test_compare(be_xy):
    table = compare(*be_xy, n_fit=8)
    assert isinstance(table, pd.DataFrame)
    assert list(table.index) == list(MODELS.values())
    assert list(table.columns) == [key for key in RESULT_KEYS if key != "model"]
    for name in MODELS.values():
        expected = extrapolate(*be_xy, model=name, n_fit=8).to_dict()
        row = table.loc[name]
        for key in ("value", "uncertainty", "decay_rate", "amplitude", "r2", "x_max"):
            assert row[key] == expected[key]
        assert row["n_fit_used"] == 8


@pytest.mark.parametrize("n_fit", [None, 5, 3])
def test_warning_only_when_the_uncertainty_is_not_finite(n_fit, be_xy):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = extrapolate(*be_xy, n_fit=n_fit)
    runtime = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert bool(runtime) == (not math.isfinite(result.uncertainty))
    if runtime:
        assert "not finite" in str(runtime[0].message)
        assert runtime[0].filename == __file__   # points at the caller


@pytest.mark.parametrize("method", ["plot", "plot_linearized"])
def test_plots_return_one_open_figure(method, be_xy):
    before = set(plt.get_fignums())
    fig = getattr(extrapolate(*be_xy, n_fit=6), method)()
    try:
        assert isinstance(fig, Figure)
        assert set(plt.get_fignums()) - before == {fig.number}   # nothing else left open
        fig.savefig(io.BytesIO(), format="png")
    finally:
        plt.close(fig)


def test_nothing_is_printed(capsys, be_xy):
    result = extrapolate(*be_xy, model=2, n_fit=6)
    compare(*be_xy)
    result.summary()
    result.to_dict()
    for fig in (result.plot(), result.plot_linearized()):
        plt.close(fig)
    with pytest.raises(ValueError):
        extrapolate([1, 2], [3, 4])
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("module", [api, _result, _results])
def test_docstring_examples(module):
    failures, tried = doctest.testmod(module, optionflags=doctest.ELLIPSIS)
    assert tried > 0 and failures == 0


# --- in-memory result cache --------------------------------------------------


def test_cache_returns_the_same_result_without_refitting(be_xy, monkeypatch):
    x, y = be_xy
    extraplus.clear_cache()
    first = extrapolate(x, y, 2)
    calls = []
    monkeypatch.setattr(api, "_compute", lambda *a: calls.append(a))
    again = extrapolate(list(x), list(y), "sqrt_exponential")
    assert again is first and not calls
    info = extraplus.cache_info()
    assert (info.hits, info.misses, info.currsize) == (1, 1, 1)


def test_cache_matches_an_uncached_fit_bit_for_bit(be_xy, monkeypatch):
    x, y = be_xy
    extraplus.clear_cache()
    cached = [extrapolate(x, y, n, *args) for n in MODELS for args in [(), (5.0,), (None, 6)]]
    monkeypatch.setattr(api, "_cache_enabled", False)
    fresh = [extrapolate(x, y, n, *args) for n in MODELS for args in [(), (5.0,), (None, 6)]]
    assert extraplus.cache_info().hits == 0
    for a, b in zip(cached, fresh):
        assert a is not b
        assert json.dumps(a.to_dict()) == json.dumps(b.to_dict())
        assert (a._C_scaled, a._A_scaled) == (b._C_scaled, b._A_scaled)


def test_cache_tells_apart_negative_zero():
    extraplus.clear_cache()
    a = extrapolate([1.0, 2.0, 3.0, 4.0], [0.0, -1.0, -1.5, -1.7])
    b = extrapolate([1.0, 2.0, 3.0, 4.0], [-0.0, -1.0, -1.5, -1.7])
    assert a is not b and extraplus.cache_info().misses == 2


def test_cached_result_still_warns(be_xy):
    x, y = be_xy
    extraplus.clear_cache()
    for _ in range(2):
        with pytest.warns(RuntimeWarning, match="not finite"):
            extrapolate(x[:3], y[:3])
    assert extraplus.cache_info().hits == 1


def test_compare_reuses_cached_fits(be_xy):
    x, y = be_xy
    extraplus.clear_cache()
    extrapolate(x, y, 1)
    compare(x, y)
    assert extraplus.cache_info()[:2] == (1, 3)


def test_failed_fits_are_not_cached():
    extraplus.clear_cache()
    for _ in range(2):
        with pytest.raises(ValueError):
            extrapolate([1, 2], [3, 4])
    assert extraplus.cache_info().currsize == 0


def test_cache_is_bounded(monkeypatch):
    extraplus.clear_cache()
    monkeypatch.setattr(api, "_CACHE_MAXSIZE", 2)
    for shift in range(4):
        extrapolate([1, 2, 3, 4], [4.0 + shift, 3.0, 2.5, 2.25])
    assert extraplus.cache_info().currsize == 2


def test_import_does_not_load_matplotlib_scipy_stats_or_pandas():
    import subprocess
    import sys
    code = ("import sys, extraplus; extraplus.extrapolate([1, 2, 3, 4], [4, 3, 2.5, 2.25]); "
            "print([m for m in ('matplotlib', 'scipy.stats', 'pandas') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


# --- extrapolate() with several models or a table ------------------------------


def _table(be_xy):
    x, y = be_xy
    return pd.DataFrame({"basis": x, "energy": y, "rising": [-v for v in y],
                         "empty": [None] * len(x)})


def _same(a, b):
    return json.dumps(a.to_dict()) == json.dumps(b.to_dict()) and \
        (a._C_scaled, a._A_scaled) == (b._C_scaled, b._A_scaled)


@pytest.fixture
def no_cache(monkeypatch):
    monkeypatch.setattr(api, "_cache_enabled", False)


def test_one_series_and_one_model_still_returns_a_result(be_xy):
    x, y = be_xy
    assert isinstance(extrapolate(x, y), Result)
    assert isinstance(extrapolate(_table(be_xy), y="energy"), Result)
    assert isinstance(extrapolate(_table(be_xy), "energy", 3), Result)


@pytest.mark.parametrize("model, expected", [
    ("all", list(MODELS.values())),
    ([3, "exponential", 3], ["power_law", "exponential"]),
    (["sqrt_exponential"], ["sqrt_exponential"]),
])
def test_several_models_give_results_equal_to_single_fits(model, expected, be_xy, no_cache):
    x, y = be_xy
    res = extrapolate(x, y, model, 4.0, 8)
    assert isinstance(res, extraplus.Results) and res.models == expected and res.columns == ["y"]
    for m in expected:
        assert _same(res[m], extrapolate(x, y, m, 4.0, 8))
        assert _same(res["y", m], res[m])


def test_a_table_fits_every_column_except_the_first(be_xy, no_cache):
    x, y = be_xy
    res = extrapolate(_table(be_xy), model="all")
    assert res.columns == ["energy", "rising", "empty"] and len(res) == 9
    assert _same(res["energy", "power_law"], extrapolate(x, y, "power_law"))
    assert _same(res["rising", 1], extrapolate(x, [-v for v in y], 1))
    # a column that cannot be fitted is listed, not raised
    assert res.errors == {("empty", m): "At least three paired numeric x/y observations are required."
                          for m in MODELS.values()}
    with pytest.raises(ValueError, match="empty, exponential: At least three"):
        res["empty", 1]
    assert dict(res.items()).keys() == {(c, m) for c in ("energy", "rising") for m in MODELS.values()}


def test_table_options_basis_y_and_dicts(be_xy):
    x, y = be_xy
    table = _table(be_xy)[["energy", "basis", "rising"]]
    res = extrapolate(table, ["energy", "rising"], basis="basis")
    assert res.columns == ["energy", "rising"] and res.models == ["exponential"]
    assert res["energy"] is extrapolate(x, y)
    assert extrapolate({"basis": x, "energy": y})["energy"] is extrapolate(x, y)


def test_to_frame_and_printing(be_xy):
    res = extrapolate(_table(be_xy), model=[1, 2])
    frame = res.to_frame()
    assert list(frame.index.names) == ["column", "model"] and len(frame) == 6
    assert list(frame.columns) == ["value", "uncertainty", "decay_rate", "amplitude", "r2",
                                   "n_points", "n_fit_used", "x_max", "b_fixed", "error"]
    assert frame.loc[("energy", "exponential"), "value"] == res["energy", 1].value
    assert frame.loc[("energy", "exponential"), "error"] == ""
    assert math.isnan(frame.loc[("empty", "exponential"), "value"])
    text = repr(res)
    assert "energy" in text and "error" in text and "At least three" in text
    assert "<table" in res._repr_html_()


def test_whole_call_errors_raise(be_xy):
    x, y = be_xy
    table = _table(be_xy)
    with pytest.raises(ValueError, match="At least three"):
        extrapolate([1, 2], [3, 4], model="all")          # one series: its data concerns every model
    with pytest.raises(ValueError, match="no column 'nope'"):
        extrapolate(table, "nope")
    with pytest.raises(ValueError, match="no column 'b'"):
        extrapolate(table, basis="b")
    with pytest.raises(ValueError, match="b_fixed must be greater than zero"):
        extrapolate(table, model="all", b_fixed=-1)
    with pytest.raises(ValueError, match="n_fit must be at least 3"):
        extrapolate(table, n_fit=2)
    with pytest.raises(ValueError, match="model must be"):
        extrapolate(x, y, model=["exponential", "cubic"])
    with pytest.raises(TypeError, match="needs y"):
        extrapolate(x)
    with pytest.raises(TypeError, match="first argument must be a table"):
        extrapolate(x, y, basis="basis")
    with pytest.raises(TypeError, match="y must be a column name"):
        extrapolate(table, np.asarray(y))
    with pytest.raises(TypeError, match="y must be a column name"):
        extrapolate(table, list(y))


def test_a_one_column_table_as_x_is_still_the_basis_sizes(be_xy):
    x, y = be_xy
    frame = pd.DataFrame({"basis": x, "energy": y})
    for values in (y, np.asarray(y), frame["energy"], frame[["energy"]]):
        assert extrapolate(frame[["basis"]], values) is extrapolate(x, y)


def test_results_lookup_errors(be_xy):
    res = extrapolate(_table(be_xy), model="all")
    with pytest.raises(KeyError, match=r"res\[column, model\]"):
        res["energy"]                       # several models: the model is needed too
    with pytest.raises(KeyError, match="No column"):
        res["nope", 1]
    with pytest.raises(KeyError, match="was not fitted"):
        extrapolate(_table(be_xy), model=[1])["energy", 2]


def test_results_do_not_warn_but_show_inf(be_xy):
    x, y = be_xy
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = extrapolate(x[:3], y[:3], model="all")
    assert all(math.isinf(r.uncertainty) for _, r in res.items())
