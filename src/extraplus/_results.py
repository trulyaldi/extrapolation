"""Several extrapolations at once: what extrapolate() returns for many columns or models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Hashable, Iterator, Union

from ._result import _PUBLIC_FIELDS, Result
from ._validation import model_name

if TYPE_CHECKING:
    import pandas as pd

_SHOWN = ("value", "uncertainty", "decay_rate", "r2")


class Results:
    """
    The extrapolations of one call to :func:`extraplus.extrapolate` with several
    columns or models: one :class:`Result` per (column, model).

    A fit that failed (for example a column with fewer than three numbers) is
    kept as its error: it shows in the table, and asking for it raises the
    ``ValueError``.

    Examples
    --------
    >>> from extraplus import extrapolate
    >>> data = {"basis": [100, 200, 300, 400, 500], "energy": [1.5, 1.2, 1.1, 1.05, 1.03]}
    >>> res = extrapolate(data, model="all")
    >>> res["energy", "power_law"].model
    'power_law'
    >>> res["exponential"].model            # one column: the model alone is enough
    'exponential'
    >>> list(res.to_frame().index.names)
    ['column', 'model']
    """

    def __init__(self, entries: dict, columns: list, models: list):
        # entries: {(column, model): Result or ValueError}, in column-then-model order
        self._entries = entries
        self.columns = list(columns)
        self.models = list(models)

    def __getitem__(self, key: Union[tuple, Hashable]) -> Result:
        """
        ``res[column, model]``, or ``res[model]`` when there is one column, or
        ``res[column]`` when there is one model.  The model may be a name or
        1, 2, 3.
        """
        column, model = self._resolve(key)
        entry = self._entries[(column, model)]
        if isinstance(entry, Exception):
            raise ValueError(f"{column!s}, {model}: {entry}")
        return entry

    def _resolve(self, key) -> tuple:
        if isinstance(key, tuple) and len(key) == 2:
            column, model = key
            if column not in self.columns:
                raise KeyError(f"No column {column!r}. Columns: {self.columns}")
            model = model_name(model)
            if model not in self.models:
                raise KeyError(f"Model {model!r} was not fitted. Models: {self.models}")
            return column, model
        if len(self.models) == 1 and key in self.columns:
            return key, self.models[0]
        if len(self.columns) == 1:
            try:
                return self._resolve((self.columns[0], key))
            except ValueError:
                pass
        raise KeyError(
            f"Use res[column, model], for example res[{self.columns[0]!r}, {self.models[0]!r}]. "
            f"Columns: {self.columns}; models: {self.models}"
        )

    def items(self) -> Iterator[tuple[tuple, Result]]:
        """``((column, model), Result)`` for every fit that succeeded."""
        for key, entry in self._entries.items():
            if not isinstance(entry, Exception):
                yield key, entry

    @property
    def errors(self) -> dict:
        """``{(column, model): message}`` for every fit that failed."""
        return {key: str(entry) for key, entry in self._entries.items() if isinstance(entry, Exception)}

    def __len__(self) -> int:
        return len(self._entries)

    def to_frame(self) -> "pd.DataFrame":
        """
        A pandas DataFrame with one row per (column, model) and the columns of
        :meth:`Result.to_dict` (except ``model``), plus ``error`` (empty when the
        fit succeeded).
        """
        import pandas as pd

        fields = [name for name in _PUBLIC_FIELDS if name != "model"]
        rows = []
        for (column, model), entry in self._entries.items():
            if isinstance(entry, Exception):
                row = {name: float("nan") for name in fields}
                row.update(n_points=None, n_fit_used=None, b_fixed=None, error=str(entry))
            else:
                row = {name: getattr(entry, name) for name in fields}
                row["error"] = ""
            rows.append(row)
        index = pd.MultiIndex.from_tuples(list(self._entries), names=["column", "model"])
        return pd.DataFrame(rows, index=index, columns=[*fields, "error"])

    def _summary_frame(self) -> "pd.DataFrame":
        frame = self.to_frame()
        shown = list(_SHOWN) + (["error"] if self.errors else [])
        return frame[shown]

    def __repr__(self) -> str:
        import pandas as pd

        with pd.option_context("display.max_rows", 200, "display.width", 120,
                               "display.float_format", "{:.10g}".format):
            return f"{self._summary_frame()}"

    def _repr_html_(self) -> Any:
        return self._summary_frame()._repr_html_()
