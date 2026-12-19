"""Profile-aware genetic moves starting from evaluated feasible portfolios."""
from __future__ import annotations

import numpy as np


class ProfilePortfolioOperators:
    """Preserve continuous composition capacity before validating integer lots."""

    def __init__(self, config, features, limits):
        self.config = config
        self.limits = limits
        self.prices = config.data.prices_per_lot
        self.core = features.core_mask
        self.sectors = features.sector_ids
        self.n_sectors = len(features.groups)
        self.covariance = features.covariance
        self.variance_ceiling = (limits.volatility_ceiling * features.benchmark_vol) ** 2
        self.buyable = (np.ones(len(self.prices), dtype=bool) if config.data.buy_eligible is None
                        else np.asarray(config.data.buy_eligible, dtype=bool))
        self.minimum = max(config.min_stocks, limits.min_holdings)

    def _weights(self, parent):
        return parent.lots * self.prices / parent.cost

    def _move(self, weights, exposure, rng, action, progress, *, donors=None, recipients=None):
        """Transfer part or all of one holding within stock, sector and core limits."""
        active = weights > 0.
        if donors is None:
            donors = np.flatnonzero(active)
        if not len(donors):
            return False
        if recipients is None:
            new_holding = action in ("swap", "add")
            recipients = np.flatnonzero(self.buyable & ((~active) if new_holding else active))
        if not len(recipients):
            return False

        # Draw a donor first, then choose only recipients with enough capacity.
        donor = int(donors[int(rng.integers(len(donors)))])
        recipients = recipients[(recipients != donor) & self.buyable[recipients]]
        if not len(recipients):
            return False
        sector_weights = np.bincount(self.sectors, weights=weights, minlength=self.n_sectors)
        same_sector = self.sectors[recipients] == self.sectors[donor]
        sector_room = np.where(same_sector, np.inf,
                               self.limits.max_sector_weight - sector_weights[self.sectors[recipients]])
        room = np.minimum(self.limits.max_stock_weight - weights[recipients], sector_room)
        if self.core[donor]:
            core_room = float(weights[self.core].sum()) - self.limits.min_core_weight
            room = np.where(self.core[recipients], room, np.minimum(room, core_room))

        target_value = self.config.budget * exposure
        one_lot = self.prices[recipients] / target_value
        full = action in ("swap", "delete")
        if full:
            amount = weights[donor]
            possible = (room >= amount - 1e-9) & (active[recipients] | (one_lot <= amount))
        else:
            donor_room = weights[donor] - self.prices[donor] / target_value
            room = np.minimum(room, donor_room)
            # A transfer should be large enough to change the whole-lot basket.
            minimum = np.where(active[recipients],
                               np.minimum(one_lot, self.prices[donor] / target_value), one_lot)
            possible = (room >= minimum - 1e-9) & (room > 1e-12)
        candidates = np.flatnonzero(possible)
        if not len(candidates):
            return False
        index = int(candidates[int(rng.integers(len(candidates)))])
        recipient = int(recipients[index])
        if not full:
            fraction = float(rng.uniform(.01, .30 - .25 * progress))
            amount = min(room[index], max(minimum[index], weights[donor] * fraction))
        weights[donor] -= amount
        weights[recipient] += amount
        return True

    def propose(self, parent, mate, rng, generation, *, crossover):
        """Blend compatible baskets or exchange a holding, then mutate a bounded weight."""
        weights = self._weights(parent)
        exposure = parent.exposure if self.config.allow_cash else 1.
        progress = generation / max(1, self.config.generations - 1)
        if crossover:
            other = self._weights(mate)
            active, other_active = weights > 0., other > 0.
            if np.count_nonzero(active | other_active) <= self.config.max_stocks:
                mix = float(rng.uniform(.15, .85))
                weights = mix * weights + (1. - mix) * other
            else:
                # Recombine a ticker from the mate while keeping cardinality.
                donors = np.flatnonzero(active & ~other_active)
                recipients = np.flatnonzero(other_active & ~active & self.buyable)
                self._move(weights, exposure, rng, "swap", progress,
                           donors=donors, recipients=recipients)

        count = np.count_nonzero(weights)
        move = rng.random()
        if move < .35:
            action = "transfer"
        elif move < .70:
            action = "swap"
        elif move < .85 and count < self.config.max_stocks:
            action = "add"
        elif move >= .85 and count > self.minimum:
            action = "delete"
        else:
            action = "transfer"
        if not self._move(weights, exposure, rng, action, progress):
            alternative = "swap" if action == "transfer" else "transfer"
            self._move(weights, exposure, rng, alternative, progress)
        if self.config.allow_cash and self.config.min_exposure < self.config.max_exposure and rng.random() < .15:
            exposure = float(np.clip(exposure + rng.normal(0., .04),
                                     self.config.min_exposure, self.config.max_exposure))
        return weights.tolist(), exposure

    def propose_lots(self, parent, mate, rng, generation, *, crossover, spending_limit):
        """Find an affordable integer-lot move by checking candidate recipients together."""
        lots = parent.lots
        active = lots > 0
        count = np.count_nonzero(active)
        progress = generation / max(1, self.config.generations - 1)
        move = rng.random()
        if crossover or move < .40:
            action = "swap"
        elif move < .75:
            action = "transfer"
        elif move < .88 and count < self.config.max_stocks:
            action = "add"
        elif count > self.minimum:
            action = "delete"
        else:
            action = "transfer"
        for attempt in range(2):
            full = action in ("swap", "delete")
            donors = np.flatnonzero(active if full else lots > 1)
            if len(donors):
                if crossover and action == "swap":
                    exclusive = donors[mate.lots[donors] == 0]
                    if len(exclusive):
                        donors = exclusive
                donor = int(donors[int(rng.integers(len(donors)))])
                if full:
                    sell = int(lots[donor])
                else:
                    fraction = float(rng.uniform(.01, .30 - .25 * progress))
                    sell = min(int(lots[donor]) - 1, max(1, round(lots[donor] * fraction)))
                proposal = self._lot_move(parent, mate, donor, sell, action, spending_limit,
                                          rng, crossover=crossover)
                if proposal is not None:
                    return proposal
            # A different move can remain possible when a donor or recipient
            # has no whole-lot capacity, especially at small budgets.
            action = "swap" if action != "swap" else "transfer"
        return None

    def _lot_move(self, parent, mate, donor, sell, action, spending_limit, rng, *, crossover):
        lots = parent.lots.copy()
        lots[donor] -= sell
        values = lots * self.prices
        base_total = float(values.sum())
        recipients = np.flatnonzero(self.buyable & ((lots == 0) if action in ("swap", "add") else (lots > 0)))
        recipients = recipients[recipients != donor]
        if not len(recipients):
            return None

        prices = self.prices[recipients]
        amount = sell * self.prices[donor]
        # Round toward the value released by the donor. Any available cash
        # may cover a higher-priced lot while remaining inside the budget.
        affordable = np.floor(max(0., spending_limit - base_total) / prices).astype(int)
        quantity = np.minimum(affordable, np.maximum(1, np.rint(amount / prices).astype(int)))
        purchase = quantity * prices
        total = base_total + purchase
        stock_limit = (self.limits.max_stock_weight + 1e-9) * total
        sector_limit = (self.limits.max_sector_weight + 1e-9) * total
        sector_values = np.bincount(self.sectors, weights=values, minlength=self.n_sectors)
        core_values = float(values[self.core].sum()) + purchase * self.core[recipients]
        count = np.count_nonzero(lots) + (lots[recipients] == 0)
        valid = ((quantity > 0) & (total <= spending_limit) &
                 (count >= self.minimum) & (count <= self.config.max_stocks) &
                 (values.max() <= stock_limit) & (values[recipients] + purchase <= stock_limit) &
                 (sector_values.max() <= sector_limit) &
                 (sector_values[self.sectors[recipients]] + purchase <= sector_limit) &
                 (core_values >= (self.limits.min_core_weight - 1e-9) * total))
        if np.isfinite(self.variance_ceiling) and valid.any():
            held = np.flatnonzero(lots)
            covariance_values = self.covariance[np.ix_(recipients, held)] @ values[held]
            base_variance = float(values[held] @ self.covariance[np.ix_(held, held)] @ values[held])
            variance = (base_variance + 2 * purchase * covariance_values
                        + purchase ** 2 * self.covariance[recipients, recipients])
            valid &= variance <= self.variance_ceiling * total ** 2
        choices = np.flatnonzero(valid)
        if not len(choices):
            return None
        if crossover:
            inherited = choices[mate.lots[recipients[choices]] > 0]
            if len(inherited):
                choices = inherited
        index = int(choices[int(rng.integers(len(choices)))])
        lots[int(recipients[index])] += int(quantity[index])
        return lots
