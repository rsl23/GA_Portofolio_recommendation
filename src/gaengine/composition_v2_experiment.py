"""Opt-in research GA with profile-specific risk ceilings.

This module is selected explicitly by the API; the legacy GA remains intact.
Call ``run(config)`` with an existing GAConfig whose MarketData has
``profile_features`` attached (build_market_data(..., include_profile_features=True)).
The shared stock screen, existing fitness, and sparse operators are reused.
All limits and reward coefficients below are uncalibrated research hypotheses.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from .chromosome import Chromosome
from .constrained_operators import (
    InsufficientPortfolioBudget, check_affordability, repair_sparse, sparse_portfolio_mutation,
    sparse_set_crossover,
)
from .operators import tournament_select
from .population import create_initial_population, create_rebalance_population
from .profile_policy import InitialPortfolioUnavailable, ProfileConstraintError, ProfilePolicy, _project
from .profile_operators import ProfilePortfolioOperators
from .progress import check_cancelled, report_candidates, report_generation, report_progress
from .fitness_batch import population_daily_statistics
from .fitness_context import current_fitness_inputs, fitness_inputs_scope
from .ga_config import RiskProfile
from .rebalancer import fit_buys_to_available_cash


@dataclass(frozen=True)
class Limits:
    min_vol_ratio: float
    max_vol_ratio: float | None
    min_core_weight: float
    max_stock_weight: float
    max_sector_weight: float
    upside_coefficient: float

    @property
    def volatility_ceiling(self) -> float:
        return math.inf if self.max_vol_ratio is None else self.max_vol_ratio

    @property
    def min_holdings(self) -> int:
        return math.ceil(1 / (self.max_stock_weight + WEIGHT_TOLERANCE))


POLICY_VERSION = "composition-v2-risk-caps-v5"
ADAPTIVE_POLICY_VERSION = "composition-v2-conservative-adaptive-v2"
WEIGHT_TOLERANCE = 1e-9

LIMITS = {
    "Conservative": Limits(0.0, 1.30, 0.60, 0.20, 0.35, 0.0),
    "Moderate": Limits(0.0, 1.60, 0.30, 0.25, 0.45, 0.10),
    "Aggressive": Limits(0.0, None, 0.00, 0.35, 0.60, 0.25),
}
ADAPTIVE_CONSERVATIVE_LIMITS = Limits(0.0, 1.35, 0.40, 0.22, 0.40, 0.10)
ADAPTIVE_VOLATILITY_PENALTY = 0.30
ADAPTIVE_DRAWDOWN_SESSIONS = 126
ADAPTIVE_DRAWDOWN_LIMIT = 0.12
PROFILE_OPERATOR = "neighborhood_v1"
# Preserve a small share of the original set recombination to explore new
# regions of the feasible portfolio space, alongside parent-based moves.
NEIGHBORHOOD_FRACTION = .95


def uses_adaptive_conservative(config):
    return (config.composition_v2_adaptive and config.is_rebalance
            and config.profile is RiskProfile.CONSERVATIVE
            and config.fitness_policy == "legacy_cvar_v1")


def adaptive_volatility_weight(config):
    if not uses_adaptive_conservative(config):
        return 0.0
    override = config.adaptive_volatility_penalty_override
    return ADAPTIVE_VOLATILITY_PENALTY if override is None else override


def configure_conservative_rebalance(config, market_status):
    """Freeze the signal-date fitness choice for optimization and execution."""
    if (not config.is_rebalance or config.profile is not RiskProfile.CONSERVATIVE
            or config.fitness_policy != "legacy_cvar_v1" or market_status != "normal"):
        return config
    history = np.asarray(config.data.profile_features.benchmark_returns, dtype=float)
    history = history[-ADAPTIVE_DRAWDOWN_SESSIONS:]
    if (history.size < ADAPTIVE_DRAWDOWN_SESSIONS
            or not np.isfinite(history).all() or np.any(history <= -1.0)):
        return config
    wealth = np.cumprod(1.0 + history)
    drawdown = 1.0 - float(wealth[-1]) / max(1.0, float(wealth.max()))
    if drawdown >= ADAPTIVE_DRAWDOWN_LIMIT:
        return config
    return replace(config, composition_v2_adaptive=True, dividend_bonus_override=0.45,
                   mdd_penalty_override=1.30, lambda_cvar=0.65 / config.profile.lambda_mdd)


def _prepare(config):
    if config.profile_policy != "legacy" or config.fitness_mode != "rebalance_aware":
        raise ValueError("Experiment requires profile_policy='legacy' and rebalance_aware fitness.")
    features = getattr(config.data, "profile_features", None)
    if features is None:
        raise ProfileConstraintError("Attach as-of profile_features before running composition_v2.")
    if not hasattr(features, "covariance"):
        features.prepare(config.data)
    if not hasattr(features, "sector_ids"):
        # Older archived MarketData instances already have the covariance and
        # sector groups but do not have the indexed sector representation.
        features.sector_ids = np.empty(len(features.sectors), dtype=int)
        for index, group in enumerate(features.groups):
            features.sector_ids[group] = index
    limits = (ADAPTIVE_CONSERVATIVE_LIMITS if uses_adaptive_conservative(config)
              else LIMITS[config.profile.value])
    if config.upside_coefficient_override is not None:
        limits = replace(limits, upside_coefficient=config.upside_coefficient_override)
    if config.max_stocks * limits.max_stock_weight < 1 - WEIGHT_TOLERANCE:
        raise ProfileConstraintError("max_stocks is too small for the stock-weight cap.")
    if int(features.core_mask.sum()) * limits.max_stock_weight < limits.min_core_weight - 1e-9:
        raise ProfileConstraintError("Too few eligible core stocks for this profile.")
    if len(features.groups) * limits.max_sector_weight < 1 - 1e-9:
        raise ProfileConstraintError("Too few eligible sectors for this profile.")
    return features, limits


def metrics(config, lots, *, prices_per_lot=None):
    """Measure the invested basket at signal or execution prices."""
    features, limits = _prepare(config)
    prices = np.asarray(config.data.prices_per_lot if prices_per_lot is None
                        else prices_per_lot, dtype=float)
    lots = np.asarray(lots, dtype=float)
    if (lots.shape != prices.shape or not np.isfinite(lots).all()
            or not np.isfinite(prices).all() or np.any(lots < 0)
            or np.any(prices <= 0)):
        raise ProfileConstraintError("Invalid lots or prices for profile evaluation.")
    allocation = lots * prices
    total = allocation.sum()
    if total <= 0:
        raise ProfileConstraintError("A profile requires a nonempty invested basket.")
    weights = allocation / total
    active = np.flatnonzero(lots)
    active_weights = weights[active]
    covariance = features.covariance[np.ix_(active, active)]
    volatility = math.sqrt(max(0.0, float(active_weights @ covariance @ active_weights)))
    core = float(weights[features.core_mask].sum())
    stock = float(active_weights.max())
    sector = float(np.bincount(features.sector_ids[active], weights=active_weights).max())
    return _profile_measurement(config, features, limits, volatility, core, stock, sector)


def _profile_measurement(config, features, limits, volatility, core, stock, sector, *, from_cuda=False):
    ratio = volatility / features.benchmark_vol
    distances = {
        "min_vol_ratio": max(0.0, limits.min_vol_ratio - ratio),
        "max_vol_ratio": max(0.0, ratio - limits.volatility_ceiling),
        "min_core_weight": max(0.0, limits.min_core_weight - core),
        "max_stock_weight": max(0.0, stock - limits.max_stock_weight),
        "max_sector_weight": max(0.0, sector - limits.max_sector_weight),
    }
    if from_cuda and any(abs(distance - WEIGHT_TOLERANCE) <= 1e-12 for distance in distances.values()):
        return None  # Let the scalar implementation resolve borderline violations.
    return {
        "version": "composition_v2_experiment",
        "policy_version": ADAPTIVE_POLICY_VERSION if uses_adaptive_conservative(config) else POLICY_VERSION,
        "risk_basis": "invested_equity_basket",
        "profile": config.profile.value,
        "as_of": features.as_of,
        "volatility": volatility,
        "benchmark_volatility": features.benchmark_vol,
        "volatility_ratio": ratio,
        "core_weight": core,
        "max_stock_weight": stock,
        "max_sector_weight": sector,
        "limits": vars(limits).copy(),
        "violations": [name for name, distance in distances.items() if distance > WEIGHT_TOLERANCE],
        "violation_distance": sum(distances.values()),
    }


def validate_execution(config, lots, prices_per_lot):
    result = metrics(config, lots, prices_per_lot=prices_per_lot)
    if result["violations"]:
        raise ProfileConstraintError("Execution violates composition_v2: "
                                     + ", ".join(result["violations"]))
    return result


def _candidate_metrics(config, lots, result=None):
    """Profile measurement including the trading eligibility of candidate lots."""
    if result is None:
        result = metrics(config, lots)
    eligible = config.data.buy_eligible
    if eligible is not None:
        old_lots = config.old_lots or {}
        forbidden = sum(not eligible[i] and lots[i] > old_lots.get(config.data.stock_codes[i], 0)
                        for i in np.flatnonzero(lots))
        if forbidden:
            result["violations"].append("buy_ineligible")
            result["violation_distance"] += forbidden
    return result


def trim_execution_lots(config, planned_lots, prices_per_lot, *, min_lots=None, _risk_search=True):
    """Reduce execution lots to restore composition after a skipped order.

    Never introduce a ticker, increase a lot, or reduce frozen lots. Unspent value remains cash.
    A bounded reduce-only search also tries to restore the volatility band.
    Final execution validation by the caller remains authoritative.
    """
    prices = np.asarray(prices_per_lot, dtype=float)
    lots = np.asarray(planned_lots, dtype=int).copy()
    floor = np.zeros_like(lots) if min_lots is None else np.asarray(min_lots, dtype=int)
    if lots.shape != prices.shape or np.any(lots < 0):
        raise ProfileConstraintError("Invalid execution lots for composition_v2 repair.")
    if floor.shape != lots.shape or np.any(floor < 0) or np.any(floor > lots):
        raise ProfileConstraintError("Frozen execution lots exceed planned composition_v2 lots.")
    features, limits = _prepare(config)
    if np.count_nonzero(lots) * limits.max_stock_weight < 1 - 1e-9:
        raise ProfileConstraintError("Too few traded holdings for the composition_v2 stock-weight cap.")
    if len({features.sectors[i] for i in np.flatnonzero(lots)}) * limits.max_sector_weight < 1 - 1e-9:
        raise ProfileConstraintError("Too few traded sectors for the composition_v2 sector cap.")
    for _ in range(1000):
        result = metrics(config, lots, prices_per_lot=prices)
        violations = result["violations"]
        repairable = {"max_stock_weight", "max_sector_weight", "min_core_weight"}
        if not repairable.intersection(violations):
            break
        values = lots * prices
        total = float(values.sum())
        if "max_stock_weight" in violations:
            index = int(np.argmax(values))
            excess = (values[index] - limits.max_stock_weight * total) / (1 - limits.max_stock_weight)
        elif "max_sector_weight" in violations:
            group = max(features.groups, key=lambda g: float(values[g].sum()))
            removable_group = [int(i) for i in group if lots[i] > floor[i]]
            if not removable_group:
                break
            index = max(removable_group, key=lambda i: values[i])
            excess = (values[group].sum() - limits.max_sector_weight * total) / (1 - limits.max_sector_weight)
        else:
            noncore = np.flatnonzero((~features.core_mask) & (lots > floor))
            if not len(noncore):
                break
            index = int(noncore[np.argmax(values[noncore])])
            excess = total - float(values[features.core_mask].sum()) / limits.min_core_weight
        keep_one = np.count_nonzero(lots) <= config.min_stocks
        removable = int(lots[index] - max(int(floor[index]), int(keep_one)))
        if removable <= 0:
            break
        reduce_by = min(removable, max(1, math.ceil(excess / prices[index] - 1e-10)))
        lots[index] -= reduce_by
        if np.count_nonzero(lots) < config.min_stocks:
            break
    else:
        raise ProfileConstraintError(
            "Execution cannot meet composition_v2 using only the traded planned buys.")
    result = metrics(config, lots, prices_per_lot=prices)
    if repairable.intersection(result["violations"]):
        raise ProfileConstraintError(
            "Execution cannot meet composition_v2 using only the traded planned buys.")
    if not _risk_search or not ({"min_vol_ratio", "max_vol_ratio"} & set(result["violations"])):
        return lots

    def risk_gap(measurement):
        ratio = measurement["volatility_ratio"]
        return max(0., limits.min_vol_ratio-ratio, ratio-limits.volatility_ceiling)

    # The signal-day GA cannot know which next-session orders will fill. At
    # execution, only cancel/reduce planned orders; never select a new ticker.
    for _ in range(30):
        current = metrics(config, lots, prices_per_lot=prices)
        if risk_gap(current) <= 1e-9:
            return lots
        candidates = []
        for index in np.flatnonzero(lots):
            for fraction in (.02, .05, .10, .20, .35, .50):
                trial = lots.copy()
                removable = int(trial[index] - floor[index])
                if removable <= 0:
                    continue
                trial[index] -= min(removable, max(1, math.ceil(trial[index]*fraction)))
                if np.count_nonzero(trial) < config.min_stocks:
                    continue
                try:
                    trial = trim_execution_lots(config, trial, prices, min_lots=floor,
                                                _risk_search=False)
                except ProfileConstraintError:
                    continue
                measurement = metrics(config, trial, prices_per_lot=prices)
                if set(measurement["violations"]) - {"min_vol_ratio", "max_vol_ratio"}:
                    continue
                gap = risk_gap(measurement)
                if gap < risk_gap(current) - 1e-6:
                    candidates.append((gap, -float(trial @ prices), trial))
        if not candidates:
            break
        candidates.sort(key=lambda row: (row[0], row[1]))
        lots = candidates[0][2]
    raise ProfileConstraintError(
        "Execution cannot meet composition_v2 volatility band by reducing "
        "only the traded planned buys; no replacement stock was selected."
    )


class ExperimentalChromosome(Chromosome):
    def __init__(self, config, genes=None, *, planned_lots=None):
        super().__init__(config, genes)
        self._planned_lots = planned_lots
        self._prepared_candidate = None

    def clone(self):
        child = type(self)(self.config, list(self.genes), planned_lots=self._planned_lots)
        child.exposure = self.exposure
        child.fitness = self.fitness
        return child

    def to_lots(self):
        if self._planned_lots is not None:
            return self._planned_lots.copy()
        return super().to_lots()

    def _prepare_fitness(self, lots_override=None):
        self._prepared_candidate = None
        self.profile_constraints_ok = False
        self.profile_metrics = None
        if lots_override is None and self._planned_lots is not None:
            lots_override = self.to_lots()
        return super()._prepare_fitness(lots_override)

    def evaluate_fitness(self, lots_override=None):
        return self._apply_profile_score(super().evaluate_fitness(lots_override))

    def _apply_profile_score(self, base, result=None):
        if self.lots is None or not self.budget_ok or not self.diversification_ok:
            return base
        # Repair has already measured these exact lots. GPU results, when
        # supplied, still take the existing accelerated scoring path.
        if result is None and self.profile_metrics is not None:
            result = self.profile_metrics
        else:
            result = _candidate_metrics(self.config, self.lots, result)
        self.profile_metrics = result
        self.profile_constraints_ok = not result["violations"]
        if not self.profile_constraints_ok:
            self.fitness = -self.config.death_penalty * (1 + result["violation_distance"])
            return self.fitness
        # Historical total-NAV return includes idle cash, as in the base score.
        # The cap prevents an anomalous trailing return from dominating Sharpe.
        upside_ratio = self.roi_annual / result["benchmark_volatility"]
        if self.config.upside_atan_scale is not None:
            signal = 2.0 / math.pi * math.atan(upside_ratio / self.config.upside_atan_scale)
        else:
            signal = float(np.clip(upside_ratio, -2, 2))
        self.upside_signal = signal
        self.fitness = float(base + result["limits"]["upside_coefficient"] * signal)
        self.fitness -= adaptive_volatility_weight(self.config) * result["volatility_ratio"]
        return self.fitness


def _reference_weights(config):
    """Estimate a diverse low-risk direction once per population, as of signal."""
    features, limits = _prepare(config)
    available = np.arange(config.data.n_stocks)
    if config.data.buy_eligible is not None:
        available = available[np.asarray(config.data.buy_eligible, dtype=bool)]
    if not len(available):
        return np.zeros(config.data.n_stocks)
    sectors = np.asarray(features.sectors)[available]
    groups = [np.flatnonzero(sectors == sector) for sector in sorted(set(sectors))]
    core = features.core_mask[available]
    policy = ProfilePolicy(limits.min_core_weight, limits.max_stock_weight,
                           limits.max_sector_weight, limits.volatility_ceiling)
    covariance = features.covariance[np.ix_(available, available)]
    weights = _project(np.ones(len(available)), core, groups, policy)
    step = .8 / max(float(np.linalg.norm(covariance, ord=np.inf)), 1e-9)
    for _ in range(100):
        updated = _project(np.maximum(weights - step * (covariance @ weights), 1e-8),
                           core, groups, policy)
        if np.max(np.abs(updated - weights)) < 1e-7:
            break
        weights = updated
    result = np.zeros(config.data.n_stocks)
    result[available] = weights
    return result


def _guided_genes(config, rng, reference=None, *, preferred=None, exposure=None):
    """A bounded profile-aware proposal; discrete scoring remains authoritative.

    Preserve promising genes where possible, reserve core and sector capacity,
    then project the selected basket toward the profile's risk band.
    """
    features, limits = _prepare(config)
    eligible = config.data.buy_eligible
    available = np.arange(config.data.n_stocks)
    if eligible is not None:
        available = available[np.asarray(eligible, dtype=bool)]
    exposure = (config.max_exposure if exposure is None else exposure) if config.allow_cash else 1.
    limit = config.budget * exposure
    available = available[config.data.prices_per_lot[available] <=
                          limit * (limits.max_stock_weight + WEIGHT_TOLERANCE)]
    maximum = min(config.max_stocks, len(available))
    minimum = max(config.min_stocks, limits.min_holdings)
    if maximum < minimum:
        return None
    core_available = available[features.core_mask[available]]
    required_core = math.ceil(max(0., limits.min_core_weight - WEIGHT_TOLERANCE) /
                              (limits.max_stock_weight + WEIGHT_TOLERANCE))
    if len(core_available) < required_core:
        return None
    core_slots = min(len(core_available), maximum,
                     math.ceil(limits.min_core_weight / (limits.max_stock_weight - .005)))
    count = maximum if preferred is None else min(maximum, max(
        minimum + 1, core_slots, np.count_nonzero(np.asarray(preferred)[available] > 0)))
    reference = _reference_weights(config) if reference is None else reference
    # Randomized ranking preserves exploration even on the same risk reference.
    rank = rng.random(len(reference)) + reference / max(reference.max(), 1e-12)
    raw = None if preferred is None else np.maximum(np.asarray(preferred), 0.)
    if raw is not None:
        rank += 2. * raw / max(raw.max(), 1e-12)
    sector_ids = features.sector_ids
    ranked_available = available[np.argsort(-rank[available], kind="stable")]
    ranked_core = ranked_available[features.core_mask[ranked_available]]
    sector_room = limits.max_sector_weight - np.arange(count + 1) * limits.max_stock_weight
    sector_gain = np.round(np.minimum(limits.max_stock_weight, np.maximum(0., sector_room)), 9)
    selected = []
    selected_mask = np.zeros(config.data.n_stocks, dtype=bool)
    sector_counts = np.zeros(len(features.groups), dtype=int)
    capacity = 0.
    for core_only, needed in ((True, core_slots), (False, count - core_slots)):
        pool = ranked_core if core_only else ranked_available
        target = limits.min_core_weight if core_only else 1.
        for _ in range(needed):
            choices = pool[~selected_mask[pool]]
            if not len(choices):
                return None
            if capacity < target - 1e-9:
                gains = sector_gain[sector_counts[sector_ids[choices]]]
                index = int(choices[np.argmax(gains)])
            else:
                index = int(choices[0])
            sector = sector_ids[index]
            room = limits.max_sector_weight - int(sector_counts[sector]) * limits.max_stock_weight
            capacity += min(limits.max_stock_weight, max(0., room))
            selected.append(index)
            selected_mask[index] = True
            sector_counts[sector] += 1
    indices = np.asarray(selected, dtype=int)
    sectors = sector_ids[indices]
    groups = [np.flatnonzero(sectors == sector) for sector in np.unique(sectors)]
    core = features.core_mask[indices]
    policy = ProfilePolicy(limits.min_core_weight, limits.max_stock_weight,
                           limits.max_sector_weight, limits.volatility_ceiling)
    # Where a cap is attainable only at equality, projection needs the exact
    # limit. Otherwise retain a small margin for whole-lot rounding.
    core_capacity = sum(min(limits.max_sector_weight, core[g].sum() * limits.max_stock_weight)
                        for g in groups)
    if capacity < 1. - WEIGHT_TOLERANCE or core_capacity < limits.min_core_weight - WEIGHT_TOLERANCE:
        return None
    margin = .005 if (capacity > 1. + .005 and
                      (not limits.min_core_weight or core_capacity > limits.min_core_weight + .01)) else 0.
    weights = rng.uniform(.8, 1.2, count)
    if raw is not None and raw[indices].sum() > 0:
        weights = .8 * raw[indices] / raw[indices].sum() + .2 * weights / weights.sum()
    weights = _project(weights, core, groups, policy, margin=margin)
    covariance = features.covariance[np.ix_(indices, indices)]
    step = .5 / max(float(np.linalg.norm(covariance, ord=np.inf)), 1e-9)
    lower = (limits.min_vol_ratio + (.005 if limits.min_vol_ratio else 0)) * features.benchmark_vol
    upper = (limits.volatility_ceiling - .005) * features.benchmark_vol
    for _ in range(32):
        variance = float(weights @ covariance @ weights)
        if lower ** 2 <= variance <= upper ** 2:
            break
        gradient = covariance @ weights
        direction = -1 if variance > upper ** 2 else 1
        updated = _project(np.maximum(weights + direction * step * gradient, 1e-8),
                           core, groups, policy, margin=margin)
        if np.max(np.abs(updated - weights)) < 1e-7:
            break
        weights = updated
    genes = np.zeros(config.data.n_stocks)
    genes[indices] = weights
    return genes.tolist()


def _evaluate_population(population, *, report_initial=False, cuda=None):
    if not population:
        return
    config = population[0].config
    candidates = []
    for chromosome in population:
        candidate = chromosome._prepared_candidate
        if candidate is None:
            candidate = chromosome._prepare_fitness()
        chromosome._prepared_candidate = None
        candidates.append(candidate)
    accelerated = cuda.evaluate(population, candidates) if cuda is not None else None
    if accelerated is None:
        accelerated = ((stats, None, None) for stats in population_daily_statistics(config, candidates))
    for index, (chromosome, candidate, inputs) in enumerate(zip(population, candidates, accelerated)):
        check_cancelled()
        stats, cvar, profile = inputs
        base = chromosome.fitness if candidate is None else chromosome._score_fitness(candidate, stats, cvar=cvar)
        chromosome._apply_profile_score(base, profile)
        if report_initial:
            report_candidates(index + 1, len(population), evaluating=True)


def _feasible(chromosome):
    return (chromosome.lots is not None and chromosome.profile_constraints_ok
            and chromosome.budget_ok and chromosome.diversification_ok)


def _proposal_violation(chromosome):
    """Check the actual lots after rounding and transaction-cost adjustment."""
    candidate = chromosome._prepare_fitness()
    chromosome._prepared_candidate = candidate
    if candidate is None or not chromosome.budget_ok or not chromosome.diversification_ok:
        return math.inf
    result = _candidate_metrics(chromosome.config, chromosome.lots)
    chromosome.profile_metrics = result
    chromosome.profile_constraints_ok = not result["violations"]
    return result["violation_distance"] if result["violations"] else 0.


def _repair_profile_candidate(chromosome, rng, reference, initial_lot_inputs=None):
    """Keep a valid proposal or try bounded, profile-aware repairs before scoring."""
    config = chromosome.config
    best = chromosome
    distance = _proposal_violation(chromosome)
    if distance == 0.:
        return chromosome
    for attempt in range(3):
        check_cancelled()
        exposure = config.max_exposure if attempt == 2 and config.allow_cash else chromosome.exposure
        genes = _guided_genes(config, rng, reference,
                              preferred=chromosome.genes if attempt < 2 else None,
                              exposure=exposure)
        if genes is None:
            continue
        proposal = ExperimentalChromosome(config, genes)
        proposal.exposure = exposure
        violation = _proposal_violation(proposal)
        if violation == 0.:
            return proposal
        if violation < distance:
            best, distance = proposal, violation

    if initial_lot_inputs is not None:
        # With a small budget, projecting continuous weights can still lose
        # essential holdings when flooring. Try the existing integer-lot allocator.
        features, limits = _prepare(config)
        spending_limit, affordable = initial_lot_inputs
        prices = config.data.prices_per_lot
        lot_prices = prices[affordable]
        core = features.core_mask[affordable]
        _, sectors = np.unique(np.asarray(features.sectors)[affordable], return_inverse=True)
        preferred = np.asarray(chromosome.genes)[affordable]
        for attempt in range(4):
            check_cancelled()
            target = spending_limit * (1. if attempt < 2 else rng.uniform(.85, 1.))
            priority = (rng.random(len(affordable)) + preferred / max(preferred.max(), 1e-12)
                        - .3 * features.stock_vols[affordable] / features.benchmark_vol)
            quantities = _fill_lot_proposal(np.argsort(-priority), lot_prices, core, sectors,
                                            target, config, limits, 1. if attempt % 2 else .96)
            cost = float(quantities @ lot_prices)
            if cost <= 0 or cost > spending_limit:
                continue
            lots = np.zeros(len(prices), dtype=int)
            lots[affordable] = quantities
            proposal = ExperimentalChromosome(config, (lots * prices / cost).tolist(), planned_lots=lots)
            violation = _proposal_violation(proposal)
            if violation == 0.:
                return proposal
            if violation < distance:
                best, distance = proposal, violation
    return best


def _experimental_population(config, rng, cuda=None):
    factory = (create_rebalance_population if config.is_rebalance and
               config.old_weights is not None else create_initial_population)
    original = factory(config, rng)
    population = []
    guided_start = len(original) - max(1, len(original) // 5)
    reference = _reference_weights(config)
    initial_lot_inputs = (_affordable_initial_stocks(config, *_prepare(config))
                          if not config.is_rebalance and not config.old_lots else None)
    report_candidates(0, len(original), evaluating=True)
    for index, candidate in enumerate(original):
        chrom = ExperimentalChromosome(config, candidate.genes)
        chrom.exposure = candidate.exposure
        if index >= guided_start:
            guided = _guided_genes(config, rng, reference)
            if guided is not None:
                chrom.genes = guided
        repair_sparse(chrom, preserve_valid=True)
        population.append(_repair_profile_candidate(chrom, rng, reference, initial_lot_inputs))
    feasible = [c for c in population if _feasible(c)]
    if initial_lot_inputs is not None and not feasible:
        # Run the more extensive integer search once, so it can seed evolution
        # even when the continuous initialization could not find a valid basket.
        seed = _search_initial_lots(config, *_prepare(config), *initial_lot_inputs)
        if seed is not None:
            population[0] = seed
            feasible.append(seed)
    # Give unsuccessful initial proposals one additional chance from a valid
    # seed. The same mutation and repair path is used as in later generations.
    if feasible:
        for index, candidate in enumerate(population):
            if _feasible(candidate):
                continue
            parent = feasible[int(rng.integers(len(feasible)))]
            proposal = ExperimentalChromosome(config, parent.genes)
            proposal.exposure = parent.exposure
            sparse_portfolio_mutation(proposal, 0, config.generations, rng)
            proposal = _repair_profile_candidate(proposal, rng, reference, initial_lot_inputs)
            if _feasible(proposal):
                population[index] = proposal
                feasible.append(proposal)
    _evaluate_population(population, report_initial=True, cuda=cuda)
    return population


def _affordable_initial_stocks(config, features, limits):
    """Check necessary lot-level conditions before searching a new portfolio."""
    prices = config.data.prices_per_lot
    exposure = config.max_exposure if config.allow_cash else 1.
    # Execution measures exposure against NAV after buy fees.
    limit = config.budget * exposure / (1 + exposure * config.buy_fee_rate)
    if config.old_cash is not None:
        limit = min(limit, config.old_cash / (1 + config.buy_fee_rate))
    eligible = np.ones(len(prices), dtype=bool)
    if config.data.buy_eligible is not None:
        eligible &= np.asarray(config.data.buy_eligible, dtype=bool)
    cap = limits.max_stock_weight + WEIGHT_TOLERANCE
    affordable = eligible & (prices <= limit * cap)
    min_stocks = max(config.min_stocks, limits.min_holdings)
    min_core = math.ceil(max(0., limits.min_core_weight - WEIGHT_TOLERANCE) / cap)
    if affordable.sum() < min_stocks or np.sort(prices[affordable])[:min_stocks].sum() > limit:
        raise InitialPortfolioUnavailable(
            f"Dana yang dialokasikan ke saham belum cukup untuk profil {config.profile.value}. "
            f"Dibutuhkan minimal {min_stocks} saham dengan batas bobot {limits.max_stock_weight:.0%} per saham.")
    if (affordable & features.core_mask).sum() < min_core:
        raise InitialPortfolioUnavailable(
            f"Dana yang dialokasikan ke saham belum cukup untuk profil {config.profile.value}. "
            f"Dibutuhkan minimal {min_core} saham inti yang terjangkau untuk mencapai "
            f"porsi saham inti {limits.min_core_weight:.0%}.")
    return limit, np.flatnonzero(affordable)


def _fill_lot_proposal(order, lot_prices, core, sectors, target, config, limits, margin):
    """Reserve the core allocation first, then fill the remaining sector and lot capacity."""
    lots = np.zeros(len(lot_prices), dtype=int)
    sector_values = np.zeros(int(sectors.max()) + 1)
    stock_cap = target * limits.max_stock_weight * margin
    sector_cap = target * limits.max_sector_weight * margin
    core_target = min(1., limits.min_core_weight / margin) * target
    remaining = target
    holdings = 0
    for indices, goal in ((order[core[order]], core_target), (order, target)):
        for i in indices:
            if target - remaining >= goal or holdings >= config.max_stocks:
                break
            if lots[i]:
                continue
            sector = sectors[i]
            room = min(remaining, stock_cap, sector_cap - sector_values[sector])
            quantity = math.floor((room + 1e-8) / lot_prices[i])
            if quantity < 1:
                continue
            lots[i] = quantity
            value = quantity * lot_prices[i]
            remaining -= value
            sector_values[sector] += value
            holdings += 1
    return lots


def _search_initial_lots(config, features, limits, spending_limit, affordable):
    """Try bounded, repeatable integer-lot proposals and retain the best valid fitness."""
    report_progress("optimizing", "Memeriksa alternatif jumlah lot",
                    "Mencoba kombinasi lot yang sesuai dengan modal dan batas profil Anda.")
    prices = config.data.prices_per_lot
    lot_prices = prices[affordable]
    core = features.core_mask[affordable]
    _, sectors = np.unique(np.asarray(features.sectors)[affordable], return_inverse=True)
    stock_vols = features.stock_vols[affordable] / features.benchmark_vol
    count = max(config.min_stocks, limits.min_holdings)
    cheapest = np.sort(lot_prices)[:count]
    lower = max(cheapest.sum(), cheapest[-1] / (limits.max_stock_weight + WEIGHT_TOLERANCE))
    targets = np.linspace(spending_limit, min(lower, spending_limit), 18)
    rng = np.random.default_rng(0)
    seen = set()
    best = None
    for target in targets:
        check_cancelled()
        attainable = np.floor((target * limits.max_stock_weight + 1e-8) / lot_prices) * lot_prices / target
        for attempt in range(32):
            # Rotate between low volatility, attainable position size and exploration.
            risk_weight = .55 if attempt % 3 == 0 else .15
            size_weight = 4. if attempt % 3 == 1 else 1.
            priority = rng.random(len(lot_prices)) + risk_weight * stock_vols - size_weight * attainable
            order = np.argsort(priority)
            margin = 1. if attempt % 2 else .96
            proposal = _fill_lot_proposal(order, lot_prices, core, sectors, target, config, limits, margin)
            if np.count_nonzero(proposal) < count:
                continue
            key = tuple(proposal)
            if key in seen:
                continue
            seen.add(key)
            lots = np.zeros(len(prices), dtype=int)
            lots[affordable] = proposal
            cost = float(lots @ prices)
            if cost > spending_limit or metrics(config, lots)["violations"]:
                continue
            candidate = ExperimentalChromosome(config, (lots * prices / cost).tolist(), planned_lots=lots)
            candidate.evaluate_fitness()
            if (candidate.budget_ok and candidate.diversification_ok and candidate.profile_constraints_ok
                    and (best is None or candidate.fitness > best.fitness)):
                best = candidate
    return best


def run(config, *, profile_operator=None):
    """Return (best_chromosome, generation_history) for the selected profile operator.

    The default combines constrained weight moves and integer-lot alternatives.
    ``guided_repair_v1`` retains the previous search for paired experiments.
    Pass an explicit seed for reproducibility.
    """
    config = replace(config, profile_policy="legacy")
    profile_operator = PROFILE_OPERATOR if profile_operator is None else profile_operator
    if profile_operator not in ("guided_repair_v1", "neighborhood_v1", "lot_neighborhood_v1"):
        raise ValueError(f"Unknown profile operator: {profile_operator}")
    from .runtime_performance import evolution_performance
    with evolution_performance(), fitness_inputs_scope(config):
        return _run(config, profile_operator)


def _weight_neighborhood_child(operators, parent, mate, rng, generation, crossover):
    genes, exposure = operators.propose(parent, mate, rng, generation, crossover=crossover)
    child = ExperimentalChromosome(parent.config, genes)
    child.exposure = exposure
    if _proposal_violation(child) == 0. and not np.array_equal(child.lots, parent.lots):
        return child
    return None


def _lot_neighborhood_child(operators, parent, mate, rng, generation, crossover):
    config = parent.config
    if config.old_lots and config.old_cash is None:
        return None
    exposure = parent.exposure if config.allow_cash else 1.
    spending_limit = config.budget * exposure
    cash_before = float(config.old_cash if config.old_cash is not None else config.budget)
    if not config.old_lots and not config.is_rebalance:
        spending_limit = min(spending_limit / (1 + exposure * config.buy_fee_rate),
                             cash_before / (1 + config.buy_fee_rate))
    lots = operators.propose_lots(parent, mate, rng, generation, crossover=crossover,
                                  spending_limit=spending_limit)
    if lots is None:
        return None
    data = config.data
    prices = data.prices_per_lot
    # Validate the exact lot proposal with the same transaction cash fitter as
    # ordinary chromosomes before allowing it to bypass weight-to-lot flooring.
    prepared = current_fitness_inputs(config)
    price_map = (prepared.execution_prices if prepared is not None else
                 {**{code: price / 100. for code, price in (config.old_prices_per_lot or {}).items()},
                  **dict(zip(data.stock_codes, prices / 100.))})
    desired = {data.stock_codes[i]: int(lots[i]) for i in np.flatnonzero(lots)}
    try:
        fitted, _ = fit_buys_to_available_cash(
            config.old_lots or {}, desired, cash_before, price_map,
            {code: quantity * price_map[code] for code, quantity in desired.items()},
            config.min_stocks, config.buy_fee_rate, config.sell_fee_rate)
    except ValueError:
        return None
    if fitted != desired:
        lots = np.asarray([fitted.get(code, 0) for code in data.stock_codes], dtype=int)
    cost = float(lots @ prices)
    if cost <= 0. or np.array_equal(lots, parent.lots):
        return None
    child = ExperimentalChromosome(config, (lots * prices / cost).tolist(), planned_lots=lots)
    child.exposure = exposure
    return child if _proposal_violation(child) == 0. else None


def _neighborhood_child(operators, parent, mate, rng, generation, crossover, *, lot_first):
    first, second = ((_lot_neighborhood_child, _weight_neighborhood_child) if lot_first else
                     (_weight_neighborhood_child, _lot_neighborhood_child))
    child = first(operators, parent, mate, rng, generation, crossover)
    return child if child is not None else second(operators, parent, mate, rng, generation, crossover)


def _run(config, profile_operator=PROFILE_OPERATOR):
    features, limits = _prepare(config)
    operators = (None if profile_operator == "guided_repair_v1" else
                 ProfilePortfolioOperators(config, features, limits))
    initial = not config.is_rebalance and not config.old_lots
    try:
        check_affordability(config)
    except InsufficientPortfolioBudget as exc:
        if not initial:
            raise
        raise InitialPortfolioUnavailable(
            f"Modal belum cukup untuk portofolio {config.profile.value}. "
            "Biaya untuk membeli satu lot pada tiap saham dalam jumlah minimum sudah melebihi dana yang tersedia.") from exc
    initial_lot_inputs = _affordable_initial_stocks(config, features, limits) if initial else None
    from .fitness_cuda import initialize_cuda_batch
    cuda = initialize_cuda_batch(config, features, limits, _profile_measurement)
    rng = np.random.default_rng(config.seed)
    population = _experimental_population(config, rng, cuda)
    reference = _reference_weights(config)
    history = []
    best_feasible = None
    closest = None
    stagnant = 0
    prior_best = None
    neighborhood_count = lot_count = guided_count = parent_fallback_count = 0
    for generation in range(config.generations):
        population.sort(key=lambda c: c.fitness, reverse=True)
        for candidate in population:
            measurement = candidate.profile_metrics
            if measurement is None or not candidate.budget_ok or not candidate.diversification_ok:
                continue
            other_violations = set(measurement["violations"]) - {"min_vol_ratio", "max_vol_ratio"}
            key = (bool(other_violations), measurement["violation_distance"])
            if closest is None or key < closest[0]:
                closest = (key, measurement)
        feasible = [c for c in population if _feasible(c)]
        if feasible and (best_feasible is None or feasible[0].fitness > best_feasible.fitness):
            best_feasible = feasible[0].clone()
            best_feasible.evaluate_fitness()
        leader = population[0]
        report_generation(generation + 1, config.generations, leader.fitness)
        history.append({"generation": generation, "best_fitness": leader.fitness,
                        "population_count": len(population), "feasible_count": len(feasible),
                        "unique_feasible_lots": len({tuple(c.lots) for c in feasible}),
                        "profile_operator": profile_operator,
                        "neighborhood_offspring": neighborhood_count,
                        "lot_neighborhood_offspring": lot_count,
                        "guided_offspring": guided_count,
                        "parent_fallback_count": parent_fallback_count})
        if prior_best is not None and leader.fitness - prior_best < config.improvement_tol:
            stagnant += 1
        else:
            stagnant = 0
        prior_best = max(prior_best, leader.fitness) if prior_best is not None else leader.fitness
        if stagnant >= config.early_stop_patience or generation + 1 == config.generations:
            break
        elite_pool = feasible if operators is not None and feasible else population
        elites = elite_pool[:min(config.elitism_count, config.population_size - 1)]
        children = []
        neighborhood_count = lot_count = guided_count = parent_fallback_count = 0
        while len(elites) + len(children) < config.population_size:
            check_cancelled()
            parents = feasible if feasible and (operators is not None or len(feasible) >= 2) else population
            a = tournament_select(parents, config.tournament_size, rng)
            b = tournament_select(parents, config.tournament_size, rng)
            crossover = rng.random() < config.crossover_rate
            local = (operators is not None and _feasible(a) and _feasible(b)
                     and rng.random() < NEIGHBORHOOD_FRACTION)
            offspring = None
            for index, (parent, mate) in enumerate(((a, b), (b, a))):
                child = (_neighborhood_child(operators, parent, mate, rng, generation, crossover,
                                             lot_first=profile_operator == "lot_neighborhood_v1")
                         if local else None)
                if child is not None:
                    children.append(child)
                    neighborhood_count += 1
                    lot_count += child._planned_lots is not None
                    if len(elites) + len(children) == config.population_size:
                        break
                    continue
                if offspring is None:
                    offspring = (sparse_set_crossover(a, b, rng) if crossover
                                 else (a.clone(), b.clone()))
                child = offspring[index]
                # An exact-lot seed is immutable when scored, but its offspring
                # must derive new lots from the modified genes.
                child._planned_lots = None
                sparse_portfolio_mutation(child, generation, config.generations, rng)
                child = _repair_profile_candidate(child, rng, reference, initial_lot_inputs)
                guided_count += 1
                if not _feasible(child) and feasible:
                    # Keep a valid parent if bounded repair fails. The next
                    # generation can still explore mutations of that parent.
                    alternatives = [parent for parent in (a, b) if _feasible(parent)] or feasible
                    child = alternatives[int(rng.integers(len(alternatives)))].clone()
                    parent_fallback_count += 1
                children.append(child)
                if len(elites) + len(children) == config.population_size:
                    break
        _evaluate_population(children, cuda=cuda)
        population = elites + children
    if best_feasible is None and initial_lot_inputs is not None:
        best_feasible = _search_initial_lots(config, features, limits, *initial_lot_inputs)
    if best_feasible is None:
        detail = ""
        if closest is not None:
            near = closest[1]
            violations = {
                "max_stock_weight": f"bobot saham terbesar {near['max_stock_weight']:.2%} "
                                    f"(maksimum {limits.max_stock_weight:.0%})",
                "max_sector_weight": f"bobot sektor terbesar {near['max_sector_weight']:.2%} "
                                     f"(maksimum {limits.max_sector_weight:.0%})",
                "min_core_weight": f"porsi saham inti {near['core_weight']:.2%} "
                                   f"(minimum {limits.min_core_weight:.0%})",
                "min_vol_ratio": f"volatilitas {near['volatility']:.2%} "
                                 f"(minimum {limits.min_vol_ratio * features.benchmark_vol:.2%})",
                "max_vol_ratio": f"volatilitas {near['volatility']:.2%} "
                                 f"(maksimum {limits.volatility_ceiling * features.benchmark_vol:.2%})",
                "buy_ineligible": "saham yang tidak tersedia untuk dibeli",
            }
            detail = " Kombinasi yang dicoba masih memiliki kendala berupa " + ", ".join(
                violations[name] for name in near["violations"]) + "."
        error = InitialPortfolioUnavailable if initial else ProfileConstraintError
        raise error(
            f"Belum ditemukan kombinasi saham yang memenuhi batas profil {config.profile.value} "
            f"dengan modal ini." + detail)
    best_feasible.evaluate_fitness()
    if not _feasible(best_feasible):
        raise ProfileConstraintError("Final lot validation failed for composition_v2.")
    return best_feasible, history
