"""Price and ownership conventions for the local historical OHLCV snapshot."""

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import math

import numpy as np
import pandas as pd

from src.preprocessing.historical_market_evidence import (
    ActionEvidence, CASH_DIVIDENDS_ON_PRE_BONUS_SHARES, CORROBORATED_ACTIONS,
    VERIFIED_DIVIDENDS, VERIFIED_QUOTES,
)


PRICE_FILE = Path(__file__).resolve().parents[2] / "data" / "Master_OHLCV_15Tahun.parquet"
SPLIT_FILE = PRICE_FILE.with_name("stock_splits_2016_2026_08.parquet")
LEGACY_SPLIT_FILENAME = "stock_splits_2012_2015.parquet"
FIRST_100_SHARE_SESSION = date(2014, 1, 6)
BACKTEST_PRICE_BASIS = "historical_nominal_v3"
BACKTEST_RIGHTS_POLICY = "expire_unexercised"
SOURCE_COLUMNS = ["Date", "Ticker", "Close", "Volume", "Stock Splits"]


class HistoricalPriceError(ValueError):
    """The local archive cannot support the requested trade or position."""


@dataclass(frozen=True)
class ShareAction:
    day: date
    split_ratio: Fraction | None
    price_adjusted: bool = False
    kind: str = "unknown"
    bonus_ratio: Fraction | None = None
    distribution_day: date | None = None
    rights_ratio: Fraction | None = None
    last_exercise_day: date | None = None

    @property
    def quote_share_factor(self):
        return 1 + self.bonus_ratio if self.bonus_ratio is not None else self.split_ratio

    @property
    def unresolved(self):
        return self.kind != "rights" and self.quote_share_factor is None


@dataclass(frozen=True)
class BonusEntitlement:
    ticker: str
    ex_date: date
    distribution_day: date
    lots: Decimal


def _matches_nominal(value, nominal):
    return math.isclose(value, nominal, abs_tol=.003, rel_tol=3e-7)


def _nominal_close(values):
    """Require whole rupiah in the reconstructed quote, allowing float error."""
    rounded = np.rint(values)
    valid = (rounded > 0) & np.isclose(values, rounded, atol=.003, rtol=3e-7)
    return np.where(valid, rounded, np.nan)


def _share_ratio(ratio):
    # Other ratios can represent stock dividends or other distributions.
    # Accept simple subdivisions/consolidations with clear price evidence.
    multiple = max(ratio, 1 / ratio)
    if math.isfinite(multiple) and multiple >= 2 and math.isclose(multiple, round(multiple), rel_tol=1e-6):
        return Fraction(round(multiple)) if ratio > 1 else Fraction(1, round(multiple))
    return None


def _split_price_basis(prices, dates, traded, index, ratio):
    """Use the nearest traded closes to check competing snapshot conventions."""
    before = traded[traded < index]
    after = traded[traded >= index]
    if not len(before) or not len(after):
        return None
    previous, following = before[-1], after[0]
    if dates[following] - dates[previous] > np.timedelta64(14, "D"):
        return None
    change = math.log(prices[following] / prices[previous])
    adjusted = abs(change) < .25
    raw = abs(change + math.log(ratio)) < .25
    if adjusted == raw:
        return None
    return "adjusted" if adjusted else "raw"


def _distribution_price_factor(evidence, index, traded, quote_indices, closes, price_factor):
    if evidence.cum_close is None and not evidence.calibration_days:
        # A confirmed entitlement can be flagged without extrapolating an
        # adjustment for a source whose prices change basis within the period.
        return price_factor
    before = traded[traded < index]
    if not len(before):
        return np.nan
    if not evidence.calibration_days:
        current = closes[before[-1]] * price_factor
        if _matches_nominal(current, evidence.cum_close):
            return price_factor
        if _matches_nominal(current * evidence.price_adjustment, evidence.cum_close):
            return price_factor * evidence.price_adjustment
        return np.nan
    anchors = [quote_indices.get(day) for day in evidence.calibration_days]
    if any(anchor is None or anchor[0] not in before for anchor in anchors):
        return np.nan
    cum_index, (nominal, _) = anchors[0]
    if cum_index != before[-1]:
        return np.nan
    if all(_matches_nominal(closes[row] * price_factor, close) for row, (close, _) in anchors):
        return price_factor
    factor = nominal / closes[cum_index]
    if all(_matches_nominal(closes[row] * factor, close) for row, (close, _) in anchors):
        return factor
    return np.nan


class HistoricalPrices:
    def __init__(self, source, *, corroborated_actions=CORROBORATED_ACTIONS, verified_quotes=None):
        missing = set(SOURCE_COLUMNS) - set(source)
        if missing:
            raise HistoricalPriceError(
                f"Kolom arsip historis tidak lengkap ({', '.join(sorted(missing))})."
            )
        bars = source.loc[:, SOURCE_COLUMNS].copy()
        bars["Date"] = pd.to_datetime(bars["Date"], errors="raise")
        bars["Ticker"] = bars["Ticker"].str.removesuffix(".JK")
        if bars.empty or bars[["Date", "Ticker"]].isna().any().any() or bars.duplicated(["Ticker", "Date"]).any():
            raise HistoricalPriceError("Arsip harga kosong atau memiliki tanggal/ticker kosong atau duplikat.")
        bars.sort_values(["Ticker", "Date"], inplace=True, ignore_index=True)
        self.last_session = bars["Date"].max().date()
        self.actions: dict[str, list[ShareAction]] = {}
        closes = pd.to_numeric(bars["Close"], errors="coerce").to_numpy(dtype=float)
        volumes = pd.to_numeric(bars["Volume"], errors="coerce").to_numpy(dtype=float, copy=True)
        dates = bars["Date"].to_numpy()
        ratios = pd.to_numeric(bars["Stock Splits"], errors="coerce").to_numpy(dtype=float)
        factors = np.ones(len(bars))
        analysis_factors = np.ones(len(bars))
        unresolved = np.zeros(len(bars), dtype=bool)
        adjusted_volume = np.ones(len(bars))
        quote_overrides = {}
        for ticker, indices in bars.groupby("Ticker", sort=False).indices.items():
            first, last = indices[0], indices[-1] + 1
            ticker_dates = dates[first:last]
            quotes = {}
            for day, quote in (verified_quotes or {}).get(ticker, {}).items():
                index = first + ticker_dates.searchsorted(np.datetime64(day))
                if index < last and dates[index] == np.datetime64(day):
                    quotes[day] = (index, quote)
                    quote_overrides[index] = quote
            evidence_by_day = corroborated_actions.get(ticker, {})
            events = {pd.Timestamp(dates[index]).date(): index for index in indices[ratios[indices] != 0]}
            for day in evidence_by_day:
                event_date = np.datetime64(day)
                if ticker_dates[0] <= event_date <= ticker_dates[-1]:
                    events[day] = first + ticker_dates.searchsorted(event_date)
            if not events:
                continue
            traded = indices[(volumes[indices] > 0) & np.isfinite(closes[indices]) & (closes[indices] > 0)]
            price_factor = analysis_factor = 1.
            upper = last
            actions = []
            for day, index in sorted(events.items(), reverse=True):
                evidence = evidence_by_day.get(day)
                if evidence and evidence.kind == "duplicate":
                    continue
                factors[index:upper] = price_factor
                analysis_factors[index:upper] = analysis_factor
                upper = index
                ratio = ratios[index] if dates[index] == np.datetime64(day) else 0.
                share_ratio = (evidence.split_ratio if evidence else
                               _share_ratio(ratio) if np.isfinite(ratio) and ratio > 0 else None)
                split = None
                price_adjusted = False
                bonus_ratio = distribution_day = None
                rights_ratio = last_exercise_day = None
                kind = evidence.kind if evidence else "unknown"
                if evidence and kind in {"rights", "bonus"}:
                    previous_factor = price_factor
                    price_factor = _distribution_price_factor(evidence, index, traded, quotes, closes, price_factor)
                    if kind == "rights":
                        rights_ratio, last_exercise_day = evidence.rights_ratio, evidence.last_exercise_day
                        # Return with lapsed rights includes the actual change
                        # in nominal share price across the ex-date.
                        if np.isfinite(previous_factor):
                            analysis_factor *= price_factor / previous_factor
                    if (kind == "bonus" and evidence.bonus_ratio is not None
                            and evidence.distribution_day is not None and np.isfinite(price_factor)):
                        bonus_ratio, distribution_day = evidence.bonus_ratio, evidence.distribution_day
                        price_adjusted = price_factor != previous_factor
                        if not price_adjusted:
                            analysis_factor /= float(1 + bonus_ratio)
                elif share_ratio is not None:
                    kind = "split"
                    ratio = float(share_ratio)
                    basis = _split_price_basis(closes, dates, traded, index, ratio)
                    if basis == "adjusted":
                        price_factor *= ratio
                        split = share_ratio
                        price_adjusted = True
                    elif basis == "raw":
                        analysis_factor /= ratio
                        split = share_ratio
                    else:
                        price_factor = np.nan
                elif ratio != 1:
                    price_factor = np.nan
                else:
                    continue
                action = ShareAction(day, split, price_adjusted, kind, bonus_ratio, distribution_day,
                                     rights_ratio, last_exercise_day)
                actions.append(action)
                unresolved[index] |= action.unresolved
            factors[first:upper] = price_factor
            analysis_factors[first:upper] = analysis_factor
            self.actions[ticker] = list(reversed(actions))

            # A reconstructed volume is usable as a proxy when the archive
            # shares look compatible with scaling by the embedded price factor.
            # If only the raw convention fits, use the reported volume as-is.
            for factor in np.unique(factors[indices]):
                if not np.isfinite(factor) or factor == 1:
                    continue
                sample = traded[factors[traded] == factor]
                if not len(sample):
                    continue
                shares_per_lot = np.where(dates[sample] < np.datetime64(FIRST_100_SHARE_SESSION), 500, 100)
                nominal = volumes[sample] / shares_per_lot
                scaled = nominal / factor
                observations = np.arange(1, len(sample) + 1)
                raw_match = np.cumsum(np.abs(nominal - np.rint(nominal)) < .03) / observations
                tolerance = np.minimum(.25, .03 + 3e-7 * scaled)
                adjusted_match = np.cumsum(np.abs(scaled - np.rint(scaled)) < tolerance) / observations
                adjusted_volume[sample] = np.select(
                    [adjusted_match >= .75, raw_match >= .75], [factor, 1.], default=np.nan,
                )

        reconstructed = closes * factors
        nominal = _nominal_close(reconstructed)
        analysis = closes * analysis_factors
        estimated_volume = volumes / adjusted_volume
        for index, (close, volume) in quote_overrides.items():
            if np.isfinite(factors[index]):
                analysis[index] = close / factors[index] * analysis_factors[index]
            nominal[index] = close
            if volume is not None:
                volumes[index] = estimated_volume[index] = volume
        bars["Close"] = closes
        bars["Volume"] = np.where(np.isfinite(volumes), volumes, np.nan)
        bars["Execution Close"] = nominal
        bars["Valuation Close"] = np.where(np.isfinite(nominal), nominal,
                                          np.where(np.isfinite(reconstructed) & (reconstructed > 0),
                                                   reconstructed, np.nan))
        # Break analytical windows containing an unresolved event.
        bars["Analysis Close"] = np.where(unresolved, np.nan, analysis)
        bars["Estimated Volume"] = estimated_volume
        bars["Turnover Proxy"] = (
            bars["Execution Close"] * bars["Estimated Volume"]
        ).mask(bars["Volume"].eq(0), 0.)
        self._bars = bars
        self._ticker_slices = {
            code: slice(indices[0], indices[-1] + 1)
            for code, indices in bars.groupby("Ticker", sort=False).indices.items()
        }

    def bars(self, *, tickers=None, start=None, end=None):
        bars = self._bars
        mask = np.ones(len(bars), dtype=bool)
        if tickers is not None:
            mask &= bars["Ticker"].isin(tickers)
        if start is not None:
            mask &= bars["Date"].ge(pd.Timestamp(start))
        if end is not None:
            mask &= bars["Date"].le(pd.Timestamp(end))
        return bars.loc[mask].copy()

    def position_factor(self, code, after, through, *, quote_units=False):
        factor = Fraction(1)
        for action in self.actions.get(code, ()):
            if after < action.day <= through:
                if action.kind == "rights":
                    continue
                if action.unresolved:
                    label = "Saham bonus" if action.kind == "bonus" else "Aksi korporasi"
                    raise HistoricalPriceError(f"{label} {code} pada {action.day} belum dapat direkonsiliasi.")
                factor *= action.quote_share_factor if quote_units else (action.split_ratio or 1)
        return factor

    def uncertain_between(self, code, after, through):
        return any(after < action.day <= through and action.unresolved
                   for action in self.actions.get(code, ()))

    def rights_issues_between(self, code, after, through):
        return tuple(action for action in self.actions.get(code, ())
                     if action.kind == "rights" and after < action.day <= through)

    def bonus_entitlements(self, snapshots, through):
        """Capture owed lots from the last position before the regular ex-date."""
        result = []
        if not snapshots:
            return result
        for code, events in self.actions.items():
            for event in events:
                if event.bonus_ratio is None or not snapshots[0]["date"] < event.day <= through:
                    continue
                prior = next(s for s in reversed(snapshots) if s["date"] < event.day)
                lots = prior["positions"].get(code, {}).get("lots", 0)
                try:
                    factor = self.position_factor(code, prior["date"], event.day - timedelta(days=1))
                    shares = Decimal(lots) * 100 * factor.numerator / factor.denominator
                    for previous in result:
                        if previous.ticker == code and prior["date"] < previous.distribution_day < event.day:
                            shares += self.delivered_bonus_lots(previous, event.day - timedelta(days=1)) * 100
                except HistoricalPriceError:
                    continue  # The original unresolved holding still invalidates its NAV.
                bonus_shares = int(shares * event.bonus_ratio.numerator / event.bonus_ratio.denominator)
                if bonus_shares:
                    result.append(BonusEntitlement(code, event.day, event.distribution_day, Decimal(bonus_shares) / 100))
        return result

    def delivered_bonus_lots(self, entitlement, through):
        factor = self.position_factor(entitlement.ticker, entitlement.distribution_day, through)
        return entitlement.lots * factor.numerator / factor.denominator

    def dividend_position_factor(self, code, after, ex_date):
        through = ex_date
        if (code, ex_date) in CASH_DIVIDENDS_ON_PRE_BONUS_SHARES:
            through -= timedelta(days=1)
        return self.position_factor(code, after, through)

    def nominal_dividend_amount(self, code, ex_date, amount, close=None, prior_close=None):
        verified = VERIFIED_DIVIDENDS.get(code, {}).get(ex_date)
        if verified is not None:
            return verified
        factor = self._dividend_amount_factor(code, ex_date, close, prior_close)
        return Decimal(str(amount)) * factor if factor is not None else None

    def _dividend_amount_factor(self, code, ex_date, close, prior_close):
        """Convert a split-adjusted dividend quote to its historical share unit."""
        actions = [action for action in self.actions.get(code, ())
                   if action.day > ex_date and action.price_adjusted]
        if not actions:
            return Decimal(1)
        if code not in self._ticker_slices:
            return None
        bars = self._bars.iloc[self._ticker_slices[code]]
        day = pd.Timestamp(ex_date)
        for quote, matches in ((close, bars["Date"].eq(day)), (prior_close, bars["Date"].lt(day))):
            if quote is None or not np.isfinite(quote) or quote <= 0:
                continue
            rows = bars.loc[matches & bars["Volume"].gt(0)]
            if rows.empty:
                continue
            bar = rows.iloc[-1]
            if math.isclose(quote, bar["Execution Close"], rel_tol=1e-5):
                return Decimal(1)
            if math.isclose(quote, bar["Close"], rel_tol=1e-5):
                factor = math.prod((event.quote_share_factor for event in actions), start=Fraction(1))
                return Decimal(factor.numerator) / factor.denominator
        return None

    def trade_marks(self, tickers, as_of):
        bars = self.bars(tickers=tickers, end=as_of)
        priced = bars["Close"].gt(0) | bars["Execution Close"].notna()
        trades = bars.loc[bars["Volume"].gt(0) & np.isfinite(bars["Volume"]) & priced]
        latest = trades.drop_duplicates("Ticker", keep="last")
        marks = {}
        for day, code, close in latest[["Date", "Ticker", "Execution Close"]].itertuples(index=False, name=None):
            if (pd.isna(close) or self.uncertain_between(code, day.date(), as_of)
                    or self.rights_issues_between(code, day.date(), as_of)):
                continue
            marks[code] = (close / float(self.position_factor(code, day.date(), as_of, quote_units=True)), day.date())
        return marks

    def valuation_marks(self, actual_prices, invalid_prices):
        """Carry the last traded mark in current share units across suspensions."""
        marks = actual_prices.copy()
        for code in marks.columns:
            multiplier = pd.Series(1., index=marks.index)
            reset = invalid_prices[code].copy()
            for action in self.actions.get(code, ()):
                index = marks.index.searchsorted(pd.Timestamp(action.day))
                if index == 0 or index == len(marks):
                    continue
                if action.quote_share_factor is None:
                    reset.iloc[index] = True
                else:
                    multiplier.iloc[index] *= float(action.quote_share_factor)
            scale = multiplier.cumprod()
            # An invalid trade or unresolved action invalidates a stale mark;
            # a valid trade on that session still supplies a new observation.
            marks[code] = (actual_prices[code] * scale).groupby(reset.cumsum()).ffill() / scale
        return marks


def _load_action_evidence(split_file):
    columns = ["ticker", "regular_start_date", "old_shares", "new_shares",
               "verification_status", "yahoo_archive_dates"]
    splits = pd.read_parquet(split_file, columns=columns)
    rows = splits.loc[splits["verification_status"].eq("official_date_and_ratio"), columns]
    if rows.empty or rows.duplicated(["ticker", "regular_start_date"]).any():
        raise HistoricalPriceError("Referensi stock split kosong atau memiliki tanggal/ticker duplikat.")
    actions = {ticker: by_day.copy() for ticker, by_day in CORROBORATED_ACTIONS.items()}
    aliases = []
    for ticker, day, old, new, _, archive_days in rows.itertuples(index=False, name=None):
        if not isinstance(ticker, str) or not ticker or pd.isna(day) or pd.isna(old) or pd.isna(new):
            raise HistoricalPriceError("Referensi stock split memiliki ticker, tanggal, atau rasio kosong.")
        if old <= 0 or new <= 0 or old == new or int(old) != old or int(new) != new:
            raise HistoricalPriceError(f"Rasio stock split tidak valid untuk {ticker} pada {day}.")
        by_day = actions.setdefault(ticker, {})
        day = pd.Timestamp(day).date()
        existing = by_day.get(day)
        if existing and existing.kind not in {"split", "duplicate"}:
            raise HistoricalPriceError(f"Stock split {ticker} pada {day} bertentangan dengan bukti aksi korporasi.")
        by_day[day] = ActionEvidence("split", Fraction(int(new), int(old)))
        if archive_days is not None:
            for alias in archive_days:
                alias = pd.Timestamp(alias).date()
                if alias != day:
                    aliases.append((ticker, alias))
    official_days = {(ticker, pd.Timestamp(day).date())
                     for ticker, day in rows[["ticker", "regular_start_date"]].itertuples(index=False, name=None)}
    for ticker, day in aliases:
        by_day = actions[ticker]
        existing = by_day.get(day)
        if (ticker, day) not in official_days and (existing is None or existing.kind == "split"):
            by_day[day] = ActionEvidence("duplicate")
    return actions


def _merge_legacy_actions(actions, legacy_file):
    merged = {ticker: by_day.copy() for ticker, by_day in actions.items()}
    rows = pd.read_parquet(legacy_file, dtype_backend="pyarrow", columns=[
        "ticker", "kind", "regular_start_date", "ex_date", "old_shares", "new_shares",
    ])
    seen = set()
    for ticker, kind, day, ex_date, old, new in rows.itertuples(index=False, name=None):
        if kind == "split":
            if (not isinstance(ticker, str) or not ticker or pd.isna(day) or
                    type(old) is not int or type(new) is not int or
                    old <= 0 or new <= 0 or old == new or (ticker, day) in seen):
                raise HistoricalPriceError(f"Referensi stock split lama tidak valid untuk {ticker} pada {day}.")
            seen.add((ticker, day))
            evidence = ActionEvidence("split", Fraction(new, old))
            by_day = merged.setdefault(ticker, {})
            if day in by_day and by_day[day] != evidence:
                raise HistoricalPriceError(f"Bukti stock split bertentangan untuk {ticker} pada {day}.")
            by_day[day] = evidence
        elif pd.notna(ex_date):
            # A known distribution with no verified price basis must remain unresolved.
            by_day = merged.setdefault(ticker, {})
            if ex_date in by_day:
                raise HistoricalPriceError(f"Bukti aksi korporasi bertentangan untuk {ticker} pada {ex_date}.")
            by_day[ex_date] = ActionEvidence("unknown")
    return merged


def _read_archive(path, split_file, tickers=None, *, legacy_file=None):
    actions = _load_action_evidence(split_file) if split_file else CORROBORATED_ACTIONS
    if legacy_file is not None:
        actions = _merge_legacy_actions(actions, legacy_file)
    filters = None
    if tickers is not None:
        # Keep the entire price history for each selected ticker. Later
        # corporate actions can explain the units used in earlier quotes.
        filters = [("Ticker", "in", [*tickers, *(f"{code}.JK" for code in tickers)])]
    source = pd.read_parquet(path, columns=SOURCE_COLUMNS, filters=filters)
    if tickers is not None and source.empty:
        raise HistoricalPriceError("Belum ada data harga untuk saham portofolio ini.")
    return HistoricalPrices(source, corroborated_actions=actions, verified_quotes=VERIFIED_QUOTES)


@lru_cache(maxsize=1)
def _load(path, size, modified_ns, split_file, split_size, split_modified_ns, legacy_file, legacy_mtime):
    return _read_archive(path, split_file, legacy_file=legacy_file)


@lru_cache(maxsize=2)
def _load_tickers(path, size, modified_ns, split_file, split_size, split_modified_ns,
                  legacy_file, legacy_mtime, tickers):
    return _read_archive(path, split_file, tickers, legacy_file=legacy_file)


def historical_prices(path=None, *, tickers=None):
    path = Path(path or PRICE_FILE).resolve()
    stat = path.stat()
    split_file = path.with_name(SPLIT_FILE.name)
    try:
        split_stat = split_file.stat()
    except FileNotFoundError:
        if path == PRICE_FILE.resolve():
            raise HistoricalPriceError(f"Arsip stock split historis tidak ditemukan: {split_file}") from None
        split_identity = (None, None, None)
    else:
        split_identity = (split_file, split_stat.st_size, split_stat.st_mtime_ns)
    legacy_file = path.with_name(LEGACY_SPLIT_FILENAME)
    try:
        legacy_identity = (legacy_file, legacy_file.stat().st_mtime_ns)
    except FileNotFoundError:
        legacy_identity = (None, None)
    identity = (path, stat.st_size, stat.st_mtime_ns, *split_identity, *legacy_identity)
    if tickers is None:
        return _load(*identity)
    return _load_tickers(*identity, tuple(sorted(set(tickers))))


def credit_bonus_lots(positions, basis, ticker, lots):
    old_lots = positions.get(ticker, 0)
    old_basis = basis.get(ticker)
    positions[ticker] = old_lots + lots
    if not old_lots:
        basis[ticker] = Decimal(0)
    elif old_basis is not None:
        fraction = Decimal(old_lots) / positions[ticker]
        basis[ticker] = (old_basis * fraction if isinstance(old_basis, Decimal)
                         else old_basis * float(fraction))


def adjust_positions(archive, positions, basis, after, through, *, whole_lots=False, bonuses=()):
    adjusted = {}
    updated_basis = dict(basis)
    for code, lots in positions.items():
        factor = archive.position_factor(code, after, through)
        quantity = Decimal(str(lots)) * factor.numerator / factor.denominator
        adjusted[code] = quantity
        if updated_basis.get(code) is not None:
            updated_basis[code] = (updated_basis[code] * factor.denominator / factor.numerator
                                   if isinstance(updated_basis[code], Decimal)
                                   else updated_basis[code] / float(factor))
    for bonus in bonuses:
        if after < bonus.distribution_day <= through:
            credit_bonus_lots(adjusted, updated_basis, bonus.ticker,
                              archive.delivered_bonus_lots(bonus, through))
    if whole_lots:
        for code, quantity in adjusted.items():
            if quantity != quantity.to_integral_value():
                raise HistoricalPriceError(
                    f"Aksi korporasi {code} menyisakan {(quantity * 100).normalize():f} lembar hingga {through}; "
                    "rebalance pasar reguler memerlukan posisi dalam lot utuh."
                )
        adjusted = {code: int(quantity) for code, quantity in adjusted.items()}
    return adjusted, updated_basis
