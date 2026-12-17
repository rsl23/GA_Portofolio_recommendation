"""Opt-in research GA with profile-specific risk ceilings.

This module is selected explicitly by the API; the legacy GA remains intact.
Call ``run(config)`` with an existing GAConfig whose MarketData has
``profile_features`` attached (build_market_data(..., include_profile_features=True)).
The shared stock screen, existing fitness, and sparse operators are reused.
All limits and reward coefficients below are uncalibrated research hypotheses.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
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
from .progress import check_cancelled, report_candidates, report_generation, report_progress
from .fitness_batch import population_daily_statistics
from .fitness_context import fitness_inputs_scope
from .ga_config import RiskProfile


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


POLICY_VERSION = "composition-v2-risk-caps-v4"
ADAPTIVE_POLICY_VERSION = "composition-v2-conservative-adaptive-v1"
WEIGHT_TOLERANCE = 1e-9

LIMITS = {
    "Conservative": Limits(0.0, 1.10, 0.60, 0.20, 0.35, 0.0),
    "Moderate": Limits(0.0, 1.25, 0.30, 0.25, 0.45, 0.10),
    "Aggressive": Limits(0.0, None, 0.00, 0.35, 0.60, 0.25),
}
ADAPTIVE_CONSERVATIVE_LIMITS = Limits(0.0, 1.15, 0.40, 0.22, 0.40, 0.10)
ADAPTIVE_VOLATILITY_PENALTY = 0.30
ADAPTIVE_DRAWDOWN_SESSIONS = 126
ADAPTIVE_DRAWDOWN_LIMIT = 0.12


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
    if allocation.sum() <= 0:
        raise ProfileConstraintError("A profile requires a nonempty invested basket.")
    weights = allocation / allocation.sum()
    volatility = math.sqrt(max(0.0, float(weights @ features.covariance @ weights)))
    core = float(weights[features.core_mask].sum())
    stock = float(weights.max())
    sector = max(float(weights[group].sum()) for group in features.groups)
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
        "limits": asdict(limits),
        "violations": [name for name, distance in distances.items() if distance > WEIGHT_TOLERANCE],
        "violation_distance": sum(distances.values()),
    }


def validate_execution(config, lots, prices_per_lot):
    result = metrics(config, lots, prices_per_lot=prices_per_lot)
    if result["violations"]:
        raise ProfileConstraintError("Execution violates composition_v2: "
                                     + ", ".join(result["violations"]))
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
        if result is None:
            result = metrics(self.config, self.lots)
        self.profile_metrics = result
        eligible = self.config.data.buy_eligible
        if eligible is not None:
            forbidden = [code for code, quantity, can_buy in
                         zip(self.config.data.stock_codes, self.lots, eligible)
                         if not can_buy and quantity > (self.config.old_lots or {}).get(code, 0)]
            if forbidden:
                result["violations"].append("buy_ineligible")
                result["violation_distance"] += len(forbidden)
        self.profile_constraints_ok = not result["violations"]
        if not self.profile_constraints_ok:
            self.fitness = -self.config.death_penalty * (1 + result["violation_distance"])
            return self.fitness
        # Historical total-NAV return includes idle cash, as in the base score.
        # The cap prevents an anomalous trailing return from dominating Sharpe.
        signal = float(np.clip(self.roi_annual / result["benchmark_volatility"], -2, 2))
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


def _guided_genes(config, rng, reference=None):
    """A bounded profile-aware proposal; discrete scoring remains authoritative.

    Reserve core slots and spread them across sectors, then project the small
    selected basket toward its risk band. Only a minority of the initial
    population uses these proposals; ordinary random and old-holding seeds stay.
    """
    features, limits = _prepare(config)
    eligible = config.data.buy_eligible
    available = np.arange(config.data.n_stocks)
    if eligible is not None:
        available = available[np.asarray(eligible, dtype=bool)]
    count = min(config.max_stocks, len(available))
    if count < config.min_stocks or count * limits.max_stock_weight < 1:
        return None
    core_slots = math.ceil(limits.min_core_weight / (limits.max_stock_weight - .005))
    core_available = available[features.core_mask[available]]
    if len(core_available) < core_slots:
        return None
    reference = _reference_weights(config) if reference is None else reference
    # Covariance-aware seeds support diversification without forcing extra risk.
    # The other 80% of proposals explore freely under the profile's own fitness.
    rank = -reference * rng.uniform(.8, 1.2, len(reference))
    selected, sector_counts = [], {}
    for core_only, needed in ((True, core_slots), (False, count - core_slots)):
        pool = core_available if core_only else available
        for _ in range(needed):
            choices = [int(i) for i in pool if int(i) not in selected]
            if not choices:
                return None
            index = min(choices, key=lambda i: rank[i] *
                        (1 if sector_counts.get(features.sectors[i], 0) < 3 else .1))
            selected.append(index)
            sector = features.sectors[index]
            sector_counts[sector] = sector_counts.get(sector, 0) + 1
    indices = np.asarray(selected, dtype=int)
    sectors = np.asarray(features.sectors)[indices]
    groups = [np.flatnonzero(sectors == sector) for sector in sorted(set(sectors))]
    core = features.core_mask[indices]
    policy = ProfilePolicy(limits.min_core_weight, limits.max_stock_weight,
                           limits.max_sector_weight, limits.volatility_ceiling)
    weights = _project(rng.uniform(.8, 1.2, count), core, groups, policy)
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
        weights = _project(np.maximum(weights + direction * step * gradient, 1e-8),
                           core, groups, policy)
    genes = np.zeros(config.data.n_stocks)
    genes[indices] = weights
    return genes.tolist()


def _evaluate_population(population, *, report_initial=False, cuda=None):
    if not population:
        return
    config = population[0].config
    candidates = [chromosome._prepare_fitness() for chromosome in population]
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


def _experimental_population(config, rng, cuda=None):
    factory = (create_rebalance_population if config.is_rebalance and
               config.old_weights is not None else create_initial_population)
    original = factory(config, rng)
    population = []
    guided_start = len(original) - max(1, len(original) // 5)
    reference = _reference_weights(config)
    report_candidates(0, len(original), evaluating=True)
    for index, candidate in enumerate(original):
        chrom = ExperimentalChromosome(config, candidate.genes)
        chrom.exposure = candidate.exposure
        if index >= guided_start:
            guided = _guided_genes(config, rng, reference)
            if guided is not None:
                chrom.genes = guided
        repair_sparse(chrom, preserve_valid=True)
        population.append(chrom)
    _evaluate_population(population, report_initial=True, cuda=cuda)
    return population


def _affordable_initial_stocks(config, features, limits):
    """Check necessary lot-level conditions before searching a new portfolio."""
    prices = config.data.prices_per_lot
    exposure = config.max_exposure if config.allow_cash else 1.
    # Execution measures exposure against NAV after buy fees.
    limit = config.budget * exposure / (1 + exposure * config.buy_fee_rate)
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


def run(config):
    """Return (best_chromosome, generation_history) without touching production.

    A failed search raises ProfileConstraintError; it is not proof that no
    feasible portfolio exists. Pass an explicit seed for reproducibility.
    """
    config = replace(config, profile_policy="legacy")
    from .runtime_performance import evolution_performance
    with evolution_performance(), fitness_inputs_scope(config):
        return _run(config)


def _run(config):
    features, limits = _prepare(config)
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
    history = []
    best_feasible = None
    closest = None
    stagnant = 0
    prior_best = None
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
        feasible = next((c for c in population if c.profile_constraints_ok and
                         c.budget_ok and c.diversification_ok), None)
        if feasible is not None and (best_feasible is None or feasible.fitness > best_feasible.fitness):
            best_feasible = feasible.clone()
            best_feasible.evaluate_fitness()
        leader = population[0]
        report_generation(generation + 1, config.generations, leader.fitness)
        history.append({"generation": generation, "best_fitness": leader.fitness,
                        "feasible_count": sum(c.profile_constraints_ok and c.budget_ok and
                                              c.diversification_ok for c in population)})
        if prior_best is not None and leader.fitness - prior_best < config.improvement_tol:
            stagnant += 1
        else:
            stagnant = 0
        prior_best = max(prior_best, leader.fitness) if prior_best is not None else leader.fitness
        if stagnant >= config.early_stop_patience:
            break
        elites = population[:min(config.elitism_count, config.population_size - 1)]
        children = []
        while len(elites) + len(children) < config.population_size:
            check_cancelled()
            a = tournament_select(population, config.tournament_size, rng)
            b = tournament_select(population, config.tournament_size, rng)
            if rng.random() < config.crossover_rate:
                offspring = sparse_set_crossover(a, b, rng)
            else:
                offspring = (a.clone(), b.clone())
            for child in offspring:
                sparse_portfolio_mutation(child, generation, config.generations, rng)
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
    if not best_feasible.profile_constraints_ok:
        raise ProfileConstraintError("Final lot validation failed for composition_v2.")
    return best_feasible, history
