"""The one validation path: every train/test split in the workspace (plan §3.2).

GTM training sets are usually repeated snapshots of the same accounts (monthly
churn or conversion panels). A shuffled K-fold puts snapshots of one account on
both sides, so the model memorises the account and CV reports skill a model
does not have on new accounts (ML-13). A time-ordered fold whose training label
looks into the test period reports skill on pure noise (ML-5). :func:`splits`
is the only function that assigns rows to folds; tuning, AutoML, ensembling,
cross-validation, the threshold folds and
:func:`ml_framework.data.split_dataset` all call it.

The rules:

* ``time`` given: forward-chaining folds over the sorted distinct ``time``
  values. Rows that share a value always land on the same side and the test
  side is always later. ``label_horizon`` is required, and training rows whose
  label window reaches the test period are purged (see "Label horizon").
* ``time`` and ``groups`` given: the folds are forward-chaining *and*
  group-disjoint. Each fold holds out its own block of groups: the test side is
  those groups' rows in the test period, the training side is the other groups'
  earlier rows. Held-out groups' earlier rows (and training groups' test-period
  rows) are left out of that fold.
* ``groups`` given (for example the account id): group folds, so one group is
  never on both sides.
* neither: shuffled K-fold. Only safe when every row is a different entity at a
  single point in time.

``y`` stratifies the folds (classification labels); leave it out for
regression targets. Time-ordered folds are never stratified.

Label horizon (purging)
-----------------------
A label such as "churns within the next 3 months" looks ``H`` periods past its
snapshot, so a training row at period ``i`` knows the outcome of periods
``i+1 .. i+H``. ``label_horizon`` is ``H`` in *distinct time periods* (positions
in the sorted distinct ``time`` values): a training row at period ``i`` is kept
only when ``i + label_horizon <= s``, where ``s`` is the first test period.
0 and 1 drop nothing (a label about the snapshot period or the next one).

The shuffled and group folds use scikit-learn (the ``tabular`` extra), imported
when they are built. Time-ordered folds and holdouts need only numpy.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from datetime import UTC, datetime
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "InsufficientFoldsError",
    "RowValues",
    "Split",
    "require_label_horizon",
    "splits",
    "validate_label_horizon",
]

#: Per-row values: a sequence or a 1-D numpy array.
RowValues = Sequence[Any] | np.ndarray

Index = NDArray[np.intp]


class Split(NamedTuple):
    """One split: row positions for training and for testing."""

    train: Index
    test: Index


class InsufficientFoldsError(ValueError):
    """The data cannot form the requested folds or split.

    Raised for too few rows, groups or distinct time values, or a fold left with
    an empty side after purging. It is a ``ValueError``, so existing callers keep
    working, but code that degrades gracefully (for example falling back to a
    default threshold) catches only this type; invalid arguments such as a
    negative ``label_horizon`` or mismatched lengths stay plain ``ValueError``
    and are never swallowed.
    """


def validate_label_horizon(label_horizon: int) -> int:
    """Return ``label_horizon`` as an int after checking it is a whole number >= 0.

    Raises:
        ValueError: A bool, a fraction or a negative number.
    """
    if isinstance(label_horizon, bool) or int(label_horizon) != label_horizon:
        raise ValueError(f"label_horizon must be a whole number of periods, got {label_horizon!r}")
    if label_horizon < 0:
        raise ValueError(f"label_horizon must be >= 0, got {label_horizon}")
    return int(label_horizon)


def require_label_horizon(time: RowValues | None, label_horizon: int | None) -> int | None:
    """Validate ``label_horizon`` and require it whenever ``time`` is given.

    Callers that take ``time_values`` and ``label_horizon`` call this up front so
    a missing horizon fails before any training, not inside the first fold.

    Returns:
        The validated horizon, or None when neither was given.

    Raises:
        ValueError: ``time`` without ``label_horizon``, or an invalid horizon.
    """
    if label_horizon is None:
        if time is not None:
            raise ValueError(
                "label_horizon is required with time-ordered splits: pass how many "
                "periods past its snapshot each label looks (e.g. 3 for 'churns "
                "within 3 months', 1 for a next-period label)"
            )
        return None
    return validate_label_horizon(label_horizon)


def _labels(n: int, values: RowValues | None, *, temporal: bool) -> np.ndarray | None:
    """Check the row count without reading outcomes on time-based splits."""
    if values is None:
        return None
    labels = None if temporal else np.asarray(values)
    count = len(values) if labels is None else len(labels)
    if count != n:
        raise ValueError(f"y has {count} entries but there are {n} rows")
    return labels


def _axis_item(value: Any) -> Any:
    """Preserve exact integer IDs and compare aware clocks by instant, including fold."""
    if isinstance(value, Collection) and not isinstance(value, (str, bytes)):
        raise ValueError("expected scalar")
    if value is None or value != value:
        raise ValueError("missing or non-scalar value")
    if isinstance(value, datetime) and value.utcoffset() is not None:
        return value.astimezone(UTC)
    if isinstance(value, np.integer) and not isinstance(value, np.timedelta64):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            raise ValueError("nonfinite value")
        return value.item() if isinstance(value, np.floating) else value
    return value


def _axis(n: int, name: str, values: RowValues | None) -> np.ndarray | None:
    """Validate the time or group axis before any fold feasibility checks.

    Keep native arrays in their original units. A Python sequence needs an
    object array first, since NumPy inference can merge 1 with "1" or round
    two large integers to the same float. Never mutate caller-owned inputs.
    """
    if values is None:
        return None
    if np.isscalar(values) or getattr(values, "ndim", 1) != 1:
        raise ValueError(f"{name} requires one value per row")
    if len(values) != n:
        raise ValueError(f"{name} has {len(values)} entries but there are {n} rows")
    try:
        axis = values if isinstance(values, np.ndarray) else np.asarray(values, dtype=object)
        if axis.shape != (n,) or np.ma.is_masked(axis):
            raise ValueError("invalid axis")
        if axis.dtype.kind in "fMm" and not np.isfinite(axis).all():
            raise ValueError("missing or nonfinite value")
        if axis.dtype.kind in "biufMmUS":
            return axis
        items = [_axis_item(value) for value in axis]
        # NumPy compares some durations and booleans equal to integer IDs.
        for kind in ((bool, np.bool_), (np.timedelta64,), (np.datetime64,)):
            if sum(isinstance(v, kind) for v in items) not in (0, n):
                raise ValueError("incompatible values")
        if items and isinstance(items[0], (np.timedelta64, np.datetime64)):
            # Sorting across units can wrap a distant date when NumPy chooses
            # a finer unit. Require a lossless conversion before comparing.
            common = np.asarray(items)
            for converted, original in zip(common, items, strict=True):
                if converted.astype(original.dtype) != original:
                    raise ValueError("time conversion lost precision")
            return common
        if name == "groups" and any(isinstance(v, str) for v in items):
            if not all(isinstance(v, (int, str)) for v in items):
                raise ValueError("incompatible group IDs")
            # Give numeric IDs their own ordered range before textual IDs.
            items = [(isinstance(v, str), v) for v in items]
        ordered = np.empty(n, dtype=object)
        ordered[:] = items
        _, ranks = np.unique(ordered, return_inverse=True)
        return np.asarray(ranks, dtype=np.intp)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} requires comparable, nonmissing scalar values") from None


def _can_stratify(y: np.ndarray | None, n_folds: int) -> bool:
    """True when every class has at least ``n_folds`` rows."""
    if y is None:
        return False
    _, counts = np.unique(y, return_counts=True)
    return len(counts) >= 2 and int(counts.min()) >= n_folds


def _group_majority_labels(inverse: np.ndarray, n_groups: int, y_arr: np.ndarray) -> np.ndarray:
    """Each group's most common label, as a string, in one pass over the rows.

    ``inverse`` gives each row's group index. A tie goes to the smallest
    label, the label :func:`numpy.unique` sorts first, as a per-group
    ``np.unique`` and ``argmax`` would pick. Counting (group, label) pairs
    once replaces a scan of every row per group, which made one-row groups
    (one account per row) quadratic in the number of rows.
    """
    labels, label_idx = np.unique(y_arr, return_inverse=True)
    pair = inverse.astype(np.int64) * len(labels) + label_idx.astype(np.int64)
    pairs, counts = np.unique(pair, return_counts=True)
    pair_group, pair_label = pairs // len(labels), pairs % len(labels)
    # Per group: the highest count first, then the smallest label.
    order = np.lexsort((pair_label, -counts, pair_group))
    first = np.ones(order.shape[0], dtype=bool)
    first[1:] = pair_group[order][1:] != pair_group[order][:-1]
    chosen = order[first]
    group_label = np.empty(n_groups, dtype=object)
    group_label[pair_group[chosen]] = [str(v) for v in labels[pair_label[chosen]]]
    return group_label


def _group_holdout(
    group_arr: np.ndarray, y_arr: np.ndarray | None, test_size: float, random_state: int
) -> Split:
    """Hold out whole groups covering about ``test_size`` of the rows.

    With labels, groups are allocated per class (a group's class is its most
    common label) so both sides keep the class mix where the group counts allow.
    """
    indices = np.arange(group_arr.shape[0])
    unique_groups, inverse = np.unique(group_arr, return_inverse=True)
    n_groups = len(unique_groups)
    if n_groups < 2:
        raise InsufficientFoldsError(f"a group holdout needs at least 2 groups, got {n_groups}")
    rng = np.random.default_rng(random_state)
    sizes = np.bincount(inverse, minlength=n_groups)

    if y_arr is not None:
        group_label = _group_majority_labels(inverse, n_groups, y_arr)
        strata = [np.flatnonzero(group_label == c) for c in sorted(set(group_label))]
    else:
        strata = [np.arange(n_groups)]

    test_groups: list[int] = []
    for members in strata:
        target = test_size * float(sizes[members].sum())
        taken = 0
        for g in rng.permutation(members):
            # Stop once adding another group would move further from the target.
            if taken > 0 and abs(taken + sizes[g] - target) >= abs(taken - target):
                break
            test_groups.append(int(g))
            taken += int(sizes[g])

    # Both sides must be non-empty.
    if len(test_groups) == n_groups:
        test_groups = test_groups[:-1]
    test_mask = np.isin(inverse, test_groups)
    return Split(indices[~test_mask], indices[test_mask])


def _group_blocks(group_arr: np.ndarray, n_blocks: int, random_state: int) -> np.ndarray:
    """Give every row the index of its group's block (groups shuffled, dealt evenly)."""
    unique_groups, inverse = np.unique(group_arr, return_inverse=True)
    if len(unique_groups) < n_blocks:
        raise InsufficientFoldsError(
            f"time-and-group CV with {n_blocks} folds needs {n_blocks} groups, "
            f"got {len(unique_groups)}"
        )
    order = np.random.default_rng(random_state).permutation(len(unique_groups))
    block_of_group = np.empty(len(unique_groups), dtype=int)
    block_of_group[order] = np.arange(len(unique_groups)) % n_blocks
    return np.asarray(block_of_group[inverse])


def _purged_sides(
    period: np.ndarray, test_start: int, test_end: int, label_horizon: int
) -> tuple[np.ndarray, np.ndarray]:
    """Masks for one time-ordered split: test periods ``[test_start, test_end)``.

    A training row at period ``i`` is kept only when ``i + label_horizon <=
    test_start``, so its label window ends before the test period begins.
    """
    test_mask = (period >= test_start) & (period < test_end)
    train_mask = (period < test_start) & (period + label_horizon <= test_start)
    return train_mask, test_mask


def _time_folds(
    period: np.ndarray,
    n_times: int,
    n_folds: int,
    label_horizon: int,
    group_arr: np.ndarray | None,
    random_state: int,
) -> list[Split]:
    """Forward-chaining folds over time positions, purged for ``label_horizon``.

    The last ``n_folds`` blocks of ``n_times // (n_folds + 1)`` periods are the
    test blocks (as scikit-learn's ``TimeSeriesSplit``); each fold trains on the
    periods before its block, less the purge. With ``group_arr`` fold ``k`` also
    holds out group block ``k`` (see the module docstring).
    """
    block = n_times // (n_folds + 1)
    first_test = n_times - n_folds * block
    first_train_periods = first_test - max(label_horizon - 1, 0)
    if block < 1 or first_train_periods < 1:
        raise InsufficientFoldsError(
            f"time-ordered CV with {n_folds} folds and label_horizon={label_horizon} over "
            f"{n_times} distinct time values leaves the first fold "
            f"{max(first_train_periods, 0)} training periods after purging; use fewer "
            "folds, a shorter label_horizon or more history"
        )
    indices = np.arange(period.shape[0])
    blocks = None if group_arr is None else _group_blocks(group_arr, n_folds, random_state)
    folds: list[Split] = []
    for k in range(n_folds):
        start = first_test + k * block
        train_mask, test_mask = _purged_sides(period, start, start + block, label_horizon)
        if blocks is not None:
            held_out = blocks == k
            train_mask &= ~held_out
            test_mask &= held_out
        if not train_mask.any() or not test_mask.any():
            raise InsufficientFoldsError(
                f"time-ordered fold {k} has an empty side after purging; use fewer "
                "folds, a shorter label_horizon or more history"
            )
        folds.append(Split(indices[train_mask], indices[test_mask]))
    return folds


def _time_holdout(
    period: np.ndarray,
    n_times: int,
    test_size: float | int,
    label_horizon: int,
    group_arr: np.ndarray | None,
    random_state: int,
) -> Split:
    """Hold out the latest periods: a share of them (float) or a count (int).

    With ``group_arr`` whole groups covering about the same share of rows are
    held out as well: the test side is their test-period rows and the training
    side is the other groups' earlier rows.
    """
    if n_times < 2:
        raise InsufficientFoldsError("a time-ordered holdout needs at least 2 distinct time values")
    if isinstance(test_size, int):
        if test_size >= n_times:
            raise ValueError(
                f"test_size={test_size} periods leaves no training period out of {n_times}"
            )
        n_test_times = test_size
        share = test_size / n_times
    else:
        n_test_times = min(max(1, int(round(n_times * test_size))), n_times - 1)
        share = test_size
    cutoff = n_times - n_test_times
    train_mask, test_mask = _purged_sides(period, cutoff, n_times, label_horizon)
    if group_arr is not None:
        # Group stratification would let future outcomes select training rows.
        _, held_idx = _group_holdout(group_arr, None, share, random_state)
        held_out = np.zeros(period.shape[0], dtype=bool)
        held_out[held_idx] = True
        train_mask &= ~held_out
        test_mask &= held_out
    if not train_mask.any() or not test_mask.any():
        raise InsufficientFoldsError(
            "the time-ordered holdout has an empty side after purging; use a "
            "shorter label_horizon, another test_size or more history"
        )
    indices = np.arange(period.shape[0])
    return Split(indices[train_mask], indices[test_mask])


def _check_test_size(test_size: float | int, has_time: bool) -> float | int:
    """Validate ``test_size``: a share in (0, 1), or with ``time`` a count >= 1."""
    if isinstance(test_size, bool):
        raise ValueError(f"test_size must be a share or a number of periods, got {test_size!r}")
    if isinstance(test_size, int | np.integer):
        if not has_time:
            raise ValueError("a whole-number test_size (periods) needs time; pass a share")
        if test_size < 1:
            raise ValueError(f"a whole-number test_size must be >= 1, got {test_size}")
        return int(test_size)
    if not 0.0 < float(test_size) < 1.0:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")
    return float(test_size)


def _holdout(
    n: int,
    y_arr: np.ndarray | None,
    group_arr: np.ndarray | None,
    time_arr: np.ndarray | None,
    label_horizon: int,
    test_size: float | int,
    random_state: int,
) -> Split:
    """One holdout split; see :func:`splits` for the rules."""
    if time_arr is not None:
        unique_times, period = np.unique(time_arr, return_inverse=True)
        return _time_holdout(
            period, len(unique_times), test_size, label_horizon, group_arr, random_state
        )
    if group_arr is not None:
        return _group_holdout(group_arr, y_arr, test_size, random_state)

    from sklearn.model_selection import train_test_split

    strat = y_arr if _can_stratify(y_arr, 2) else None
    train_idx, test_idx = train_test_split(
        np.arange(n), test_size=test_size, random_state=random_state, stratify=strat
    )
    return Split(np.asarray(train_idx), np.asarray(test_idx))


def splits(
    n: int,
    *,
    y: RowValues | None = None,
    groups: RowValues | None = None,
    time: RowValues | None = None,
    label_horizon: int | None = None,
    n_folds: int = 5,
    test_size: float | int | None = None,
    random_state: int = 42,
) -> list[Split]:
    """Split ``n`` rows into cross-validation folds, or into one holdout.

    Args:
        n: Number of rows.
        y: Class labels for stratification without time. With time, only the
            length is checked. Leave out for regression targets.
        groups: Entity id per row (e.g. account id). An entity is never on both
            sides of a split. Integer and text IDs are distinct.
        time: One sortable period per row. Aware datetimes are compared in
            UTC. Use one time representation throughout. With groups, the
            forward-chaining folds are also group-disjoint.
        label_horizon: Periods past its snapshot that a row's label looks.
            Required with ``time``; training rows whose label window reaches
            the test period are purged. Ignored without ``time``.
        n_folds: Number of folds (>= 2) when ``test_size`` is not given.
        test_size: Give one holdout split instead of folds (``n_folds`` is
            then unused). A float is the share held out: of time periods with
            ``time``, of rows otherwise (whole groups with ``groups``). A whole
            number, with ``time`` only, is the number of latest periods held out.
        random_state: Seed for shuffled folds and for the group blocks.

    Returns:
        ``n_folds`` splits, or a single split when ``test_size`` is given.

    Raises:
        InsufficientFoldsError: Too few rows, groups or time periods for the
            folds and the purge.
        ValueError: ``time`` without ``label_horizon``, an invalid argument, or
            per-row values of the wrong length.
    """
    horizon = require_label_horizon(time, label_horizon)
    y_arr = _labels(n, y, temporal=time is not None)
    group_arr = _axis(n, "groups", groups)
    time_arr = _axis(n, "time", time)

    if test_size is not None:
        size = _check_test_size(test_size, time_arr is not None)
        return [_holdout(n, y_arr, group_arr, time_arr, horizon or 0, size, random_state)]
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")

    if time_arr is not None:
        unique_times, period = np.unique(time_arr, return_inverse=True)
        return _time_folds(
            period, len(unique_times), n_folds, horizon or 0, group_arr, random_state
        )

    indices = np.arange(n)
    stratify = _can_stratify(y_arr, n_folds)
    if group_arr is not None:
        n_groups = len(np.unique(group_arr))
        if n_groups < n_folds:
            raise InsufficientFoldsError(
                f"group CV with {n_folds} folds needs {n_folds} groups, got {n_groups}"
            )
        if stratify:
            from sklearn.model_selection import StratifiedGroupKFold

            sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
            return [Split(tr, te) for tr, te in sgkf.split(indices, y_arr, group_arr)]
        from sklearn.model_selection import GroupKFold

        gkf = GroupKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        return [Split(tr, te) for tr, te in gkf.split(indices, y_arr, group_arr)]

    if n < n_folds:
        raise InsufficientFoldsError(f"{n_folds}-fold CV needs at least {n_folds} rows, got {n}")
    if stratify:
        from sklearn.model_selection import StratifiedKFold

        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        return [Split(tr, te) for tr, te in skf.split(indices, y_arr)]
    from sklearn.model_selection import KFold

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    return [Split(tr, te) for tr, te in kf.split(indices)]
