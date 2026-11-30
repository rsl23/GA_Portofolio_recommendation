"""Read historical fundamentals independently of BUY screening or price history."""
import numpy as np
import pandas as pd


def fundamental_snapshot(frame, tickers, fiscal_year, fiscal_quarter, *, as_of=None):
    """One row per requested ticker, using the established fiscal-period policy.

    EPS follows the screening pipeline's four-quarter/annual-only convention.
    ROE is a percentage, DER a ratio. Unknown data remains NaN. A known report
    publication after the decision date is excluded; missing publication dates
    continue to use the pipeline's conservative fiscal-period cutoff.
    """
    index = pd.Index(list(tickers), name="Ticker")
    target = (fiscal_year, fiscal_quarter)
    rows = frame.loc[frame["Ticker"].isin(index)].copy()
    if as_of is not None and "Report_Date" in rows:
        published = pd.to_datetime(rows["Report_Date"], errors="coerce")
        rows = rows.loc[published.isna() | published.le(pd.Timestamp(as_of))].copy()
    rows["_key"] = rows["Fiscal_Period"].map(lambda value: (int(value.split()[1]), int(value.split()[0][1:])))
    past = rows.loc[rows["_key"].map(lambda key: key <= target).astype(bool)]
    period = f"Q{fiscal_quarter} {fiscal_year}"
    current = past.loc[past["Fiscal_Period"].eq(period)]
    pivot = current.pivot_table(index="Ticker", columns="Metric", values="Value", aggfunc="last")

    def column(name):
        return pd.to_numeric(pivot.get(name, pd.Series(dtype=float)), errors="coerce").reindex(index)

    eps_by_ticker = {}
    eps_rows = past.loc[past["Metric"].eq("EPS (Quarter)")]
    for ticker, group in eps_rows.groupby("Ticker"):
        values = dict(zip(group["_key"], group["Value"]))
        annual_years = {year for year, quarter in values if quarter == 4
                        and not any((year, candidate) in values for candidate in (1, 2, 3))}
        total, covered, observed, key = 0., 0, False, target
        while covered < 4:
            year, quarter = key
            if key in values:
                total += float(values[key])
                observed = True
                if quarter == 4 and year in annual_years:
                    covered += 4
                    key = (year - 1, 4)
                    continue
            covered += 1
            key = (year, quarter - 1) if quarter > 1 else (year - 1, 4)
        eps_by_ticker[ticker] = total if observed else np.nan

    equity = column("Total Equity (Quarter)").combine_first(column("Total Equity"))
    shares = column("Share Outstanding")
    earlier_shares = past.loc[past["Metric"].eq("Share Outstanding")]
    latest_shares = (earlier_shares.dropna(subset=["Value"]).sort_values("_key")
                     .drop_duplicates("Ticker", keep="last").set_index("Ticker"))
    shares = shares.fillna(pd.to_numeric(latest_shares["Value"], errors="coerce"))
    share_dates = latest_shares["_key"].map(
        lambda key: pd.Period(year=key[0], quarter=key[1], freq="Q").end_time.normalize()
    )
    return pd.DataFrame({
        "PER": column("PE Ratio (Quarter)"),
        "PBV": column("Price to Book Value (Quarter)"),
        "EPS": pd.Series(eps_by_ticker, dtype=float).reindex(index),
        "ROE": column("Return on Equity (Quarter)"),
        "DER": column("Total Debt (Quarter)") / equity,
        "ListedShares": shares,
        "ListedSharesDate": share_dates,
    }, index=index).replace([np.inf, -np.inf], np.nan)
