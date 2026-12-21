"""Aggregate loss changes after shuffling complete validation histories."""

import numpy as np

from .promotion_evidence import FloatArray


def permutation_notes(
    *,
    matrix: FloatArray,
    outcomes: FloatArray,
    predictions: FloatArray,
    weights: FloatArray,
    names: tuple[str, ...],
    sites: tuple[str, ...],
    times: tuple[str, ...],
    seed: int,
    repeats: int,
) -> tuple[str, ...]:
    """Apply the same site permutation to each column separately for paired ranks."""
    histories: dict[str, dict[str, int]] = {}
    for index, (site, time) in enumerate(zip(sites, times, strict=True)):
        entries = histories.setdefault(site, {})
        if time in entries:
            raise ValueError("duplicate validation observation")
        entries[time] = index
    if len(histories) < 2 or repeats < 2:
        return ("Permutation withheld. Multiple histories and repeats are required.",)
    dates = sorted(next(iter(histories.values())))
    if any(sorted(history) != dates for history in histories.values()):
        return ("Permutation withheld because validation histories do not share dates.",)
    order = np.array([[histories[s][d] for d in dates] for s in sorted(histories)])
    rng = np.random.Generator(np.random.PCG64(seed))
    observed = predictions - outcomes
    mae = np.abs(observed).mean()
    changes = np.empty((repeats, len(names)))
    for i in range(repeats):
        donors = order[rng.permutation(len(order))]
        # Reuse the verified linear score. Changing column j alone adds w_j * dx_j.
        delta = (matrix[donors] - matrix[order]) * weights
        changes[i] = np.abs(observed[order, None] + delta).mean(axis=(0, 1)) - mae
    if not np.isfinite(changes).all():
        raise ValueError("nonfinite validation loss change")
    notes = [
        f"Validation MAE increase in USD after {repeats} permutations of complete site histories "
        f"(PCG64 seed {seed}). SD describes repeat variation. Correlation can mask importance "
        "when correlated inputs substitute for one another. No causal interpretation."
    ]
    stable = (changes.min(axis=0) >= 0) | (changes.max(axis=0) <= 0)
    kept = changes[:, stable]
    for j, name in enumerate(names):
        if not stable[j]:
            notes.append(f"{name} withheld because signs were unstable.")
            continue
        sample = changes[:, j]
        ranks = 1 + (kept > sample[:, None]).sum(axis=1)
        notes.append(
            f"{name} mean {sample.mean():.6g}, SD {sample.std(ddof=1):.6g}, "
            f"rank {ranks.min()} to {ranks.max()} among stable inputs. No sign reversal."
        )
    return tuple(notes)
