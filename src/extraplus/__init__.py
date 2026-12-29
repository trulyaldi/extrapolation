"""
extraplus: extrapolation of basis-set sequences to the complete-basis limit.

The public API is :func:`extrapolate`, which fits one series or a whole
table with one model or several and returns a :class:`Result` or a
:class:`Results`.  :func:`compare` is a shortcut for all three models, and
:func:`cache_info` and :func:`clear_cache` manage the in-memory result cache.  The research engine, the :class:`extraplus`
class, stays importable for existing code.
"""

from importlib.metadata import PackageNotFoundError, version as _version

from ._result import Result
from ._results import Results
from .api import CacheInfo, cache_info, clear_cache, compare, extrapolate
from .extrap import extraplus
from .limit import Limit, estimate_limit

try:
    __version__ = _version("extraplus")
except PackageNotFoundError:  # pragma: no cover - running from an uninstalled source tree
    __version__ = "unknown"

__all__ = [
    "extrapolate", "compare", "Result", "Results", "extraplus",
    "cache_info", "clear_cache", "CacheInfo", "__version__", "Limit", "estimate_limit",
]
