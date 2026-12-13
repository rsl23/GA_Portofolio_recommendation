"""Daily-return statistics shared by scalar and population scoring."""

from collections import defaultdict
from typing import NamedTuple

import numpy as np

from .progress import check_cancelled


class PreparedCandidate(NamedTuple):
    allocation: np.ndarray
    invested: float
    indices: np.ndarray
    weights: np.ndarray


def daily_statistics(returns):
    """Reduce each candidate independently, in the original session order."""
    initial = np.ones((*returns.shape[:-1], 1))
    equity = np.concatenate((initial, np.cumprod(1.0 + returns, axis=-1)), axis=-1)
    peak = np.maximum.accumulate(equity, axis=-1)
    drawdown = (equity - peak) / np.maximum(peak, 1e-12)
    return (
        returns.mean(axis=-1),
        returns.std(axis=-1),
        drawdown.min(axis=-1),
    )


def population_daily_statistics(config, candidates):
    """Group portfolios by holding count to keep each stock reduction identical."""
    results = [None] * len(candidates)
    if config.data.returns.shape[1] == 0:
        return results
    groups = defaultdict(list)
    for index, candidate in enumerate(candidates):
        if candidate is not None:
            groups[len(candidate.indices)].append(index)

    lookthrough = (config.allow_cash and config.fitness_mode != "baseline"
                   and config.lookthrough_stock_risk)
    for indices in groups.values():
        check_cancelled()
        holdings = [candidates[index] for index in indices]
        active = np.stack([candidate.indices for candidate in holdings])
        returns = config.data.returns[active]
        weights = np.stack([candidate.weights[candidate.indices] for candidate in holdings])
        daily = (returns * weights[:, :, None]).sum(axis=1)
        valid = np.isfinite(daily).all(axis=1)
        stock_stats = (None,) * len(indices)
        if lookthrough:
            stock_weights = np.stack([
                candidate.allocation[candidate.indices] / candidate.invested
                for candidate in holdings
            ])
            stock_daily = (returns * stock_weights[:, :, None]).sum(axis=1)
            valid &= np.isfinite(stock_daily).all(axis=1)
            stock_stats = zip(*daily_statistics(stock_daily[valid]))
        for index, portfolio, stocks in zip(
            np.asarray(indices)[valid], zip(*daily_statistics(daily[valid])), stock_stats,
        ):
            results[index] = (portfolio, stocks)
    return results
