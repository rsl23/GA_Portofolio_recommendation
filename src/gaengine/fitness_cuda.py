"""Optional CUDA batch evaluation for legacy CVaR composition rebalances."""

import logging
import os
from pathlib import Path

import numpy as np

from .decision_utility import prepare_candidate_account
from .fitness_context import current_fitness_inputs
from .hybrid_fitness import hybrid_diagnostics, hybrid_scenarios
from .progress import check_cancelled


logger = logging.getLogger(__name__)
_KERNEL = Path(__file__).with_suffix(".cu")
_EMPTY_RESULT = (None, None, None)


def _cuda_errors(cp):
    return (OSError, RuntimeError, cp.cuda.compiler.CompileException,
            cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError,
            cp.cuda.driver.CUDADriverError)


def initialize_cuda_batch(config, features, limits, profile_measurement):
    if (os.getenv("GA_FITNESS_CUDA") != "1" or not config.is_rebalance
            or config.fitness_policy != "legacy_cvar_v1"):
        return None
    try:
        import cupy as cp
    except (ImportError, OSError) as exc:
        logger.warning("CUDA fitness unavailable, using NumPy: %s", exc)
        return None
    try:
        batch = CudaFitnessBatch(cp, config, features, limits, profile_measurement)
    except (*_cuda_errors(cp), ValueError, OverflowError) as exc:
        logger.warning("CUDA fitness unavailable, using NumPy: %s", exc)
        return None
    logger.info("CUDA fitness enabled for rebalance %s", config.data.price_date)
    return batch


class CudaFitnessBatch:
    def __init__(self, cp, config, features, limits, profile_measurement):
        self.cp, self.config, self.features, self.limits = cp, config, features, limits
        self.profile_measurement = profile_measurement
        self.failed = False
        data = config.data
        history = np.asarray(data.returns, dtype=np.float64)
        prices = np.asarray(data.prices_per_lot, dtype=np.float64)
        scenarios = hybrid_scenarios(config) + 1.0
        old_cash = float(config.old_cash if config.old_cash is not None else config.budget)
        tail = config.cvar_tail_fraction
        cvar_weight = config.lambda_cvar * config.profile.lambda_mdd
        parameters = (old_cash, config.buy_fee_rate, config.sell_fee_rate, cvar_weight)
        if (not np.isfinite(parameters).all() or min(parameters) < 0 or not 0 < tail <= 1
                or not np.isfinite(prices).all() or np.any(prices <= 0)
                or not np.isfinite(history).all() or not np.isfinite(scenarios).all()
                or not np.isfinite(features.covariance).all()):
            raise ValueError("invalid CUDA fitness inputs")

        prepared = current_fitness_inputs(config)
        old_prices = (prepared.hybrid_old_prices if prepared is not None else
                      {**(config.old_prices_per_lot or {}), **dict(zip(data.stock_codes, prices))})
        account = prepare_candidate_account(data.stock_codes, prices, config.old_lots or {}, old_prices, old_cash)
        indices, old_lots, account_prices = zip(*account.rows)
        if any(qty != int(qty) for qty in old_lots):
            raise ValueError("CUDA fitness requires integral previous holdings")
        if prepared is not None:
            prepared.hybrid_account = account

        self.n_stocks, self.n_sessions = history.shape
        self.n_scenarios, self.n_accounts, self.n_sectors = len(scenarios), len(indices), len(features.groups)
        shared_bytes = 8 * max(self.n_sessions, self.n_scenarios + self.n_stocks)
        if shared_bytes + 16 > cp.cuda.Device().attributes["MaxSharedMemoryPerBlock"]:
            raise ValueError("CUDA fitness history exceeds shared memory capacity")
        groups = np.full(self.n_stocks, -1, dtype=np.int32)
        for index, group in enumerate(features.groups):
            groups[group] = index
        self.device_inputs = tuple(cp.asarray(np.ascontiguousarray(array)) for array in (
            history, np.asarray(features.covariance, dtype=np.float64), groups,
            np.asarray(features.core_mask, dtype=np.int32), scenarios,
            np.asarray([i if i is not None else -1 for i in indices], dtype=np.int32),
            np.asarray(old_lots, dtype=np.int64), np.asarray(account_prices, dtype=np.float64), prices,
        ))
        self.constants = tuple(map(np.float64, (
            old_cash, account.initial_wealth, config.buy_fee_rate, config.sell_fee_rate, tail,
        )))
        self.daily_portfolios = 2 if config.allow_cash and config.lookthrough_stock_risk else 1
        self.cvar_template = dict(hybrid_diagnostics(config), lambda_cvar=cvar_weight,
                                  scenario_count=self.n_scenarios, tail_fraction=tail)
        self.kernel = cp.RawKernel(_KERNEL.read_text(encoding="utf-8"), "fitness_inputs", options=("--fmad=false",))
        self.kernel.compile()

    def _batch(self, holdings, chromosomes):
        cp = self.cp
        active = np.concatenate([candidate.indices for candidate in holdings]).astype(np.int32)
        sizes = np.fromiter((len(candidate.indices) for candidate in holdings), dtype=np.int32)
        offsets = np.r_[np.int32(0), np.cumsum(sizes, dtype=np.int32)]
        weights = np.concatenate([
            *[candidate.weights[candidate.indices] for candidate in holdings],
            *[candidate.allocation[candidate.indices] / candidate.invested for candidate in holdings],
        ])
        lots = np.stack([chromosome.lots for chromosome in chromosomes]).astype(np.int64, copy=False)
        count = len(holdings)
        output = cp.empty((count, 3 * self.daily_portfolios + 8), dtype=cp.float64)
        dimensions = (count, self.n_stocks, self.n_sessions, self.n_scenarios, self.n_accounts,
                      self.n_sectors, len(active), self.daily_portfolios)
        self.kernel(
            (count * (self.daily_portfolios + 1),), (128,),
            (*self.device_inputs, cp.asarray(offsets), cp.asarray(active), cp.asarray(weights), cp.asarray(lots),
             output, *map(np.int32, dimensions), *self.constants),
            shared_mem=8 * max(self.n_sessions, self.n_scenarios + int(sizes.max())),
        )
        return cp.asnumpy(output)

    def _cvar(self, values):
        cash, fees, mean, signed = map(float, values)
        if abs(cash + .01) <= 1e-9 or cash < -.01:
            return None  # Keep the scalar cash feasibility check authoritative.
        cash = max(cash, 0.)
        downside = max(0., signed)
        penalty = self.cvar_template["lambda_cvar"] * downside
        diagnostics = dict(
            self.cvar_template, mean_net_return=mean, signed_cvar_loss=signed, downside_cvar=downside,
            cvar_penalty=penalty, utility=mean - penalty, signal_cash_after=cash, signal_transaction_costs=fees,
        )
        return penalty, cash, fees, diagnostics

    def evaluate(self, population, candidates):
        if self.failed:
            return None
        check_cancelled()
        rows = [(i, item, candidate) for i, (item, candidate) in enumerate(zip(population, candidates))
                if candidate is not None]
        results = [_EMPTY_RESULT] * len(population)
        if not rows:
            return results
        positions, chromosomes, holdings = zip(*rows)
        try:
            batch = self._batch(holdings, chromosomes)
        except _cuda_errors(self.cp) as exc:
            self.failed = True
            logger.warning("CUDA fitness failed, continuing on NumPy: %s", exc)
            return None

        split = 3 * self.daily_portfolios
        for index, item, values, finite in zip(positions, chromosomes, batch, np.isfinite(batch).all(axis=1)):
            if not finite:
                continue
            stats = (tuple(values[:3]), tuple(values[3:6]) if self.daily_portfolios == 2 else None)
            profile = None
            if item.budget_ok and item.diversification_ok:
                profile = self.profile_measurement(self.config, self.features, self.limits,
                    *map(float, values[split + 4:]), from_cuda=True)
            results[index] = (stats, self._cvar(values[split:split + 4]), profile)
        return results
