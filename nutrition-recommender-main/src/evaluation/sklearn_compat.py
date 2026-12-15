"""Compatibility helpers for loading persisted scikit-learn artifacts.

The glucose-prediction pipeline may contain estimators serialized with an older
scikit-learn release. The current evaluation environment uses scikit-learn
1.9.0. scikit-learn can often load those artifacts while emitting
``InconsistentVersionWarning``. During evaluation we capture only that warning,
store its structured details in the raw run JSON, and re-emit every unrelated
warning normally.

This module does not mutate or re-save model artifacts and does not suppress
runtime errors. If deserialization or prediction fails, the evaluation run still
fails and records the exception as before.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator
import warnings

import sklearn
from sklearn.exceptions import InconsistentVersionWarning

TESTED_SKLEARN_RUNTIME = "1.9.0"


def runtime_sklearn_metadata() -> dict[str, Any]:
    """Return transparent metadata about the active scikit-learn runtime."""
    current = str(sklearn.__version__)
    return {
        "runtime_version": current,
        "tested_runtime_version": TESTED_SKLEARN_RUNTIME,
        "matches_tested_runtime": current == TESTED_SKLEARN_RUNTIME,
        "artifact_warning_policy": (
            "capture InconsistentVersionWarning in each raw run; "
            "do not mutate artifacts; do not suppress errors"
        ),
    }


def _warning_to_dict(item: warnings.WarningMessage) -> dict[str, Any]:
    message = item.message
    return {
        "category": item.category.__name__,
        "message": str(message),
        "estimator_name": getattr(message, "estimator_name", None),
        "artifact_sklearn_version": getattr(
            message, "original_sklearn_version", None
        ),
        "runtime_sklearn_version": getattr(
            message, "current_sklearn_version", str(sklearn.__version__)
        ),
        "filename": str(item.filename),
        "lineno": int(item.lineno),
    }


@contextmanager
def capture_sklearn_artifact_warnings() -> Iterator[list[dict[str, Any]]]:
    """Capture only estimator-version warnings and preserve all other warnings.

    The yielded list is populated when the context exits. Unrelated warnings are
    emitted after capture so existing diagnostic behavior is preserved.
    """
    captured: list[dict[str, Any]] = []
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        yield captured

    for item in seen:
        if issubclass(item.category, InconsistentVersionWarning):
            captured.append(_warning_to_dict(item))
        else:
            warnings.warn(
                str(item.message),
                category=item.category,
                stacklevel=2,
            )
