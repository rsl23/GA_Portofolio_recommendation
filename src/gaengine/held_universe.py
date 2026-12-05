"""Retain screened-out holdings using as-of prices, without granting BUY rights."""
from dataclasses import replace
import logging
import numpy as np
import pandas as pd

from .market_data import MarketData
from .profile_policy import ProfileFeatures
from src.preprocessing.historical_prices import historical_prices

logger = logging.getLogger(__name__)


class HeldHistoryUnavailableError(ValueError):
    def __init__(self, ticker, message):
        super().__init__(message)
        self.ticker = ticker


def extend_with_holdings(data,old_lots,history,sectors=None,*,allow_untraded_signal=False,trade_marks=None):
    """history: analytical closes indexed by sessions, columns = ticker, <= price_date.

    No price before the start of the return window means insufficient history.
    In delayed-execution mode, known trade marks can carry through suspensions.
    """
    outside=sorted(set(old_lots)-set(data.stock_codes))
    if not outside:
        eligible = np.ones(data.n_stocks,dtype=bool) if data.buy_eligible is None else np.asarray(data.buy_eligible,dtype=bool).copy()
        return replace(data,buy_eligible=eligible)
    if data.return_dates is None:
        raise ValueError('Tanggal return diperlukan untuk mempertahankan saham di luar filter.')
    days=pd.DatetimeIndex(data.return_dates)
    if days.max().date()!=data.price_date:
        raise ValueError('Tanggal riwayat holdings tidak sesuai data sinyal.')
    history=history.loc[history.index<=pd.Timestamp(data.price_date)].sort_index()
    returns=[];prices=[]
    for c in outside:
        if c not in history:
            raise HeldHistoryUnavailableError(c, f'Riwayat holdings {c} tidak tersedia; penjualan tidak dipaksakan.')
        raw=history[c].reindex(history.index.union(days)).sort_index()
        raw=raw.where(pd.to_numeric(raw,errors='coerce')>0)
        seen=pd.Series(raw.index,index=raw.index).where(raw.notna()).ffill()
        filled = raw.ffill()
        if not allow_untraded_signal:
            filled = filled.where(raw.index.to_series()-seen<=pd.Timedelta(days=7))
        filled = filled.reindex(days)
        if filled.isna().any() or not np.isfinite(filled).all():
            raise HeldHistoryUnavailableError(c, f'Riwayat holdings {c} tidak lengkap/stale; tidak dianggap aman.')
        # Do not forward-fill a decision-session execution mark.
        if not allow_untraded_signal and (pd.Timestamp(data.price_date) not in history.index or pd.isna(history.at[pd.Timestamp(data.price_date),c])):
            raise HeldHistoryUnavailableError(c, f'Harga sinyal holdings {c} tidak tersedia.')
        returns.append(filled.pct_change(fill_method=None).fillna(0).to_numpy())
        prices.append((float(filled.iloc[-1]) if trade_marks is None else trade_marks[c][0]) * 100)
    codes=data.stock_codes+outside
    R=np.vstack([data.returns,*returns])
    features=None
    if data.profile_features is not None:
        old=data.profile_features
        features=ProfileFeatures(codes,old.sectors+[(sectors or {}).get(c) for c in outside],
            np.r_[old.core_mask,np.zeros(len(outside),dtype=bool)],old.benchmark_returns,old.as_of,old.core_definition)
    # Stress archive is not the guarded utility model. Do not reuse a stress
    # matrix whose stock order/universe no longer matches.
    with np.errstate(divide='ignore',invalid='ignore'):
        correlation=np.nan_to_num(np.corrcoef(R))
    return MarketData(codes,np.r_[data.prices_per_lot,prices],R,correlation,
        np.r_[data.fundamental_scores,np.zeros(len(outside))],
        np.vstack([data.fundamental_metrics,np.full((len(outside),5),np.nan)]),data.risk_free_rate,
        price_date=data.price_date,return_dates=list(days),profile_features=features,
        benchmark_returns=data.benchmark_returns,
        held_history_diagnostics=data.held_history_diagnostics,
        eps_by_ticker=data.eps_by_ticker,
        buy_eligible=np.r_[np.ones(data.n_stocks,dtype=bool) if data.buy_eligible is None else data.buy_eligible,
                           np.zeros(len(outside),dtype=bool)],
        dividend_yields=(np.r_[data.dividend_yields,np.zeros(len(outside))] if data.dividend_yields is not None else None))


def _held_signal_evidence(rows, signal_date, ticker, allow_untraded_signal):
    """Distinguish a historical valuation mark from a tradable signal session."""
    signal_date = pd.Timestamp(signal_date)
    signal = rows.loc[rows.Date == signal_date]
    closes = pd.to_numeric(signal.Close, errors='coerce')
    volumes = pd.to_numeric(signal.Volume, errors='coerce')
    valid = closes.gt(0) & np.isfinite(closes)
    if not valid.any() and not allow_untraded_signal:
        raise HeldHistoryUnavailableError(ticker, f'Harga sinyal holdings {ticker} tidak tersedia pada {signal_date.date()}.')
    if (volumes[valid] > 0).any():
        return {'signal_traded': True, 'signal_last_trade_date': signal_date.date().isoformat()}
    if not allow_untraded_signal:
        raise HeldHistoryUnavailableError(ticker, f'Harga sinyal holdings {ticker} tidak tersedia dari transaksi pada {signal_date.date()}.')
    traded = rows.loc[(rows.Date <= signal_date) &
                      (pd.to_numeric(rows.Volume, errors='coerce') > 0) &
                      (pd.to_numeric(rows.Close, errors='coerce') > 0)].sort_values('Date')
    if traded.empty:
        raise HeldHistoryUnavailableError(
            ticker, f'Harga sinyal holdings {ticker} stale pada {signal_date.date()}; '
                    'tidak ada transaksi historis untuk penilaian.')
    return {'signal_traded': False,
            'signal_last_trade_date': traded.iloc[-1].Date.date().isoformat(),
            'valuation_age_days': (signal_date - traded.iloc[-1].Date).days}


def load_held_universe(data,old_lots,data_dir,sector_map=None,*,allow_untraded_signal=False):
    outside=sorted(set(old_lots)-set(data.stock_codes))
    if not outside:return extend_with_holdings(data,old_lots,pd.DataFrame())
    if data.return_dates is None:raise ValueError('Cache MarketData tidak memuat tanggal return; muat ulang.')
    archive = historical_prices(data_dir / 'Master_OHLCV_15Tahun.parquet')
    bars = archive.bars(tickers=outside, end=data.price_date)
    marks = archive.trade_marks(outside, data.price_date)
    start = min(pd.DatetimeIndex(data.return_dates)).date()
    # In delayed-execution mode carry past trades for valuation, independently
    # of today's volume. Future prices must never enter the signal history.
    notes = dict(data.held_history_diagnostics or {})
    for c in outside:
        if c not in marks or archive.uncertain_between(c, start, data.price_date):
            raise HeldHistoryUnavailableError(c, f'Basis harga historis {c} belum pasti pada {data.price_date}.')
        rows = bars.loc[bars.Ticker == c].sort_values('Date')
        signal_evidence = _held_signal_evidence(
            rows, data.price_date, c, allow_untraded_signal)
        window = rows.loc[rows.Date.isin(pd.DatetimeIndex(data.return_dates))]
        notes[c] = dict(valuation_source='last_traded_close' if allow_untraded_signal else 'reported_close',
            zero_volume_sessions=int((pd.to_numeric(window.Volume,errors='coerce') == 0).sum()),
            missing_volume_sessions=int(pd.to_numeric(window.Volume,errors='coerce').isna().sum()),
            execution_liquidity_assumed=False, **signal_evidence)
    if allow_untraded_signal:
        bars = bars.loc[pd.to_numeric(bars.Volume, errors='coerce').gt(0)
                        & pd.to_numeric(bars.Close, errors='coerce').gt(0)
                        & np.isfinite(pd.to_numeric(bars.Close, errors='coerce'))]
    history=bars.pivot_table(index='Date',columns='Ticker',values='Analysis Close',aggfunc='last')
    extended = extend_with_holdings(data,old_lots,history,sector_map,
                                    allow_untraded_signal=allow_untraded_signal, trade_marks=marks)
    extended = _load_historical_held_fundamentals(extended, data, outside, data_dir, archive)
    for code in outside:
        index = extended.stock_codes.index(code)
        notes[code].update(
            fundamental_as_of=data.price_date.isoformat(),
            fundamental_metrics_available=int(np.isfinite(extended.fundamental_metrics[index]).sum()),
        )
    return replace(extended, held_history_diagnostics=notes)


def _load_historical_held_fundamentals(extended, reference, outside, data_dir, archive):
    """Hydrate HOLD/REDUCE positions independently of the BUY universe.

    Preserve candidate scores and BUY eligibility. New scores use the same
    candidate min/max reference; missing metrics follow its neutral policy.
    No current fundamentals, future reports or future dividends are substituted.
    """
    from src.preprocessing.historical_fundamentals import fundamental_snapshot
    from src.preprocessing.stock_filtering import get_fiscal_period
    from .data_loader import _load_dividend_yields, _normalize_metrics, _positive_or_nan

    year, quarter = get_fiscal_period(extended.price_date)
    try:
        raw = pd.read_parquet(data_dir / 'fundamental_quarterly.parquet',
                              filters=[('Ticker', 'in', outside)])
        snapshot = fundamental_snapshot(raw, outside, year, quarter, as_of=extended.price_date)
    except (OSError, ValueError, KeyError) as exc:
        logger.warning('Fundamental historis posisi lama tidak tersedia pada %s: %s', extended.price_date, exc)
        snapshot = pd.DataFrame(np.nan, index=outside, columns=['PER', 'PBV', 'ROE', 'DER', 'EPS'])
    snapshot['PER'] = _positive_or_nan(snapshot['PER'])
    snapshot['PBV'] = _positive_or_nan(snapshot['PBV'])
    positions = [extended.stock_codes.index(code) for code in outside]
    prices = pd.Series(extended.prices_per_lot[positions] / 100, index=outside)
    try:
        dividends = _load_dividend_yields(outside, extended.price_date, prices, archive=archive,
                                          dividend_file=data_dir / 'dividend_events_20_tahun.xlsx')
    except (OSError, ValueError, KeyError) as exc:
        logger.warning('Dividen historis posisi lama tidak tersedia pada %s: %s', extended.price_date, exc)
        dividends = {}
    added_yields = np.array([dividends.get(code, np.nan) for code in outside], dtype=float)
    added = np.column_stack([snapshot.loc[outside, ['PER', 'PBV', 'ROE', 'DER']].to_numpy(dtype=float), added_yields])
    metrics = extended.fundamental_metrics.copy()
    metrics[positions] = added
    reference_metrics = reference.fundamental_metrics
    if reference.buy_eligible is not None:
        reference_metrics = reference_metrics[np.asarray(reference.buy_eligible, dtype=bool)]
    scores = extended.fundamental_scores.copy()
    scores[positions] = _normalize_metrics(added, reference_metrics=reference_metrics)
    eps = dict(extended.eps_by_ticker or {})
    eps.update({code: float(snapshot.at[code, 'EPS']) for code in outside})
    yields = None if extended.dividend_yields is None else extended.dividend_yields.copy()
    if yields is not None:
        yields[positions] = added_yields
    return replace(extended, fundamental_metrics=metrics, fundamental_scores=scores,
                   eps_by_ticker=eps, dividend_yields=yields)
