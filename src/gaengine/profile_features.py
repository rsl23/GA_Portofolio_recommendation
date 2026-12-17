"""As-of inputs for composition_v1; historical sector labels remain a caveat."""
import numpy as np
import pandas as pd

from .profile_policy import ProfileConstraintError, ProfileFeatures


def build_profile_features(data, closes, liquidity, data_dir, sectors,
                           live_benchmark=False):
    codes = data.stock_codes
    days = pd.DatetimeIndex(closes.sort_index().index)
    asof = data.price_date
    if live_benchmark:
        import yfinance as yf

        frame = yf.download('^JKSE',
            start=(days[0]-pd.Timedelta(days=14)).date().isoformat(),
            end=(pd.Timestamp(asof)+pd.Timedelta(days=1)).date().isoformat(),
            interval='1d', auto_adjust=False, progress=False)
        close = frame['Close'] if frame is not None and 'Close' in frame else pd.Series(dtype=float)
        close = close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close
        marks = pd.Series(pd.to_numeric(close, errors='coerce').to_numpy(),
                          index=pd.DatetimeIndex(close.index).tz_localize(None)).sort_index()
        marks = marks[marks.gt(0) & np.isfinite(marks)]
    else:
        context = pd.read_parquet(data_dir/'Master_Market_Context_15Tahun.parquet',
            filters=[('Ticker','==','^JKSE'),('Date','>=',pd.Timestamp(days[0])-pd.Timedelta(days=14)),
                     ('Date','<=',pd.Timestamp(asof))],columns=['Date','Close'])
        marks = context.assign(Date=pd.to_datetime(context.Date)).groupby('Date').Close.last().sort_index()
        supplement_path = data_dir / 'IHSG-verified-closes.parquet'
        if supplement_path.is_file():
            rows = pd.read_parquet(supplement_path, columns=['date', 'close'],
                filters=[('ticker', '==', '^JKSE'), ('date', '>=', days[0].date()),
                         ('date', '<=', pd.Timestamp(asof).date())])
            for day, close in rows.itertuples(index=False, name=None):
                day = pd.Timestamp(day)
                if day not in marks.index:
                    if not np.isfinite(close) or close <= 0:
                        raise ProfileConstraintError(f'Penutupan IHSG tidak valid pada {day.date()}.')
                    marks.loc[day] = close
            marks = marks.sort_index()
    if marks.empty:
        raise ProfileConstraintError('Riwayat IHSG untuk profil kosong.')
    calendar = marks.index.union(days).sort_values()
    aligned = marks.reindex(calendar).ffill().reindex(days)
    seen = pd.Series(marks.index,index=marks.index).reindex(calendar).ffill().reindex(days)
    stale = aligned.isna() | ((days.to_series()-seen)>pd.Timedelta(days=7))
    if stale.any():
        failed = days[np.asarray(stale)].strftime('%Y-%m-%d').tolist()
        last = marks.index.max().date().isoformat()
        raise ProfileConstraintError(
            f'IHSG tidak lengkap/stale pada window saham; sesi pertama {failed[0]}, '
            f'IHSG terakhir {last}, sumber {"live" if live_benchmark else "arsip"}.')
    benchmark = aligned.pct_change(fill_method=None).fillna(0).to_numpy()

    events = pd.read_excel(data_dir/'dividend_events_20_tahun.xlsx')
    events['Ex_Dividend_Date'] = pd.to_datetime(events.Ex_Dividend_Date,errors='coerce')
    amounts = pd.to_numeric(events.Dividend_Per_Saham,errors='coerce')
    paid_each_window = np.ones(len(codes),dtype=bool)
    end = pd.Timestamp(asof)
    # Three completed trailing 12-month windows; no future payment is visible.
    for years in range(3):
        high, low = end-pd.DateOffset(years=years), end-pd.DateOffset(years=years+1)
        paid = set(events.loc[(events.Ex_Dividend_Date>low)&(events.Ex_Dividend_Date<=high)&(amounts>0),'Ticker'])
        paid_each_window &= np.array([c in paid for c in codes])
    roe = data.fundamental_metrics[:,2]
    vols = data.returns.std(axis=1)*np.sqrt(252)
    liq = liquidity.reindex(codes)
    # Existing preprocessing already screens age, size, liquidity, EPS and ROE.
    # Additional proxy: positive current ROE, three payout windows, upper half
    # of candidate liquidity, and volatility in the lower half of candidates.
    # Individual-stock volatility is not comparable to an already diversified
    # index ceiling; the index-relative constraint is applied to the basket.
    core = (paid_each_window & np.isfinite(roe) & (roe>0)
            & np.asarray(liq.ge(liq.median())) & (vols<=np.median(vols)))
    return ProfileFeatures(codes,[sectors.get(c) for c in codes],core,benchmark,str(asof))
