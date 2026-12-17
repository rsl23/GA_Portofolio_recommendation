"""
Data Loader Terpadu - LIVE & BACKTEST
=====================================

Satu modul untuk merakit :class:`MarketData` yang dikonsumsi GA engine, baik
untuk mode LIVE (data hari ini) maupun BACKTEST (data historis lokal).

Yang berbeda hanyalah SUMBER DATA-nya; perakitan matriks (returns, korelasi,
skor fundamental) memakai SATU kode yang sama sehingga hasil live & backtest
apple-to-apple.

    mode LIVE      -> filtered_stock_cache (TradingView + dividen Pluang) + yfinance 1y
                      + BI rate API (fallback tabel resmi Bank Indonesia)
    mode BACKTEST  -> run_live_preprocessing(backtest=True, date=date_ref)
                      + Master_OHLCV_15Tahun.parquet
                      + fundamental_quarterly.parquet
                      + dividend_events_20_tahun.xlsx
                      + BI-Rate-legacy.parquet / BI-7Day-RR.xlsx (baris terakhir <= date_ref)

Penggunaan:
    build_market_data()                                     # live
    build_market_data(backtest=True, date_ref=date(2024,6,28))   # backtest
"""

from __future__ import annotations

import logging
import csv
import io
import os
import time
import zipfile
from io import StringIO
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

from src.backend.models.database import SessionLocal
from src.backend.models.filtered_stocks_cache import FilteredStockCache
from src.backend.services.api_bi import fetch_bi_rate
from src.backend.services.cached_close_prices import cached_close_for_session
from src.gaengine.market_data import MarketData
from src.gaengine.progress import report_progress
from src.gaengine.market_stress import load_market_stress
from src.preprocessing.stock_filtering import get_fiscal_period, run_live_preprocessing
from src.preprocessing.historical_fundamentals import fundamental_snapshot
from src.preprocessing.historical_prices import PRICE_FILE, historical_prices

env_path = Path('.') / '.env'
load_dotenv(dotenv_path=env_path)

BASE_URL = os.getenv("BASE_URL")

# ----------------------------------------------------------------------
# Path dataset lokal (untuk mode backtest)
# ----------------------------------------------------------------------
ROOT     = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT / "data"

FUND_FILE        = DATA_DIR / "fundamental_quarterly.parquet"
DIVIDEND_FILE    = DATA_DIR / "dividend_events_20_tahun.xlsx"
RISKFREE_FILE    = DATA_DIR / "BI-7Day-RR.xlsx"
LEGACY_BI_RATE_FILE = DATA_DIR / "BI-Rate-legacy.parquet"
FIRST_BI7DRR_POLICY_DATE = date(2016, 8, 19)
BI_RATE_PAGE_URL = "https://www.bi.go.id/id/statistik/indikator/bi-rate.aspx"
BIS_CBPOL_URL = "https://data.bis.org/static/bulk/WS_CBPOL_csv_flat.zip"

# Window return default: 1 tahun (paritas dengan period="1y" yfinance di LIVE).
DEFAULT_LOOKBACK_DAYS = 365

# Panjang window likuiditas: ADTV 60 hari bursa terakhir.
# Nilai ETV harian = Close x Volume; rata-ratanya dipakai untuk memilih
# N kandidat paling likuid (sama seperti metrik ADTV_60 di stock_filtering).
LIQUIDITY_WINDOW_DAYS = 60
LIVE_MAX_PRICE_AGE_DAYS = 10

# Fundamental metric columns: PER, PBV, ROE, DER, Dividend-Yield.
# ``+1`` berarti "lower is better", ``-1`` berarti "higher is better".
_METRIC_DIRECTION = [+1, +1, -1, +1, -1]

# Nama bulan (Indonesia) untuk parsing tanggal di BI-7Day-RR.xlsx
_NAMA_BULAN_ID = {
    'januari': 1, 'februari': 2, 'maret': 3, 'april': 4, 'mei': 5, 'juni': 6,
    'juli': 7, 'agustus': 8, 'september': 9, 'oktober': 10, 'november': 11,
    'desember': 12,
}


# ======================================================================
# LOGGING (observability saja — TIDAK mengubah alur / hasil perhitungan)
# ======================================================================
# Semua log memakai prefix "[DataLoader]" + nama fungsi, sehingga mudah
# dicari di terminal. Nilai yang dicetak adalah nilai yang benar-benar
# dipakai oleh fungsi tsb (parameter masuk, nilai antara, dan nilai balik).
logger = logging.getLogger(__name__)

TRACE_SAMPLE = 5          # jumlah contoh item yang ditampilkan di ringkasan
METRIC_NAMES = ["PER", "PBV", "ROE", "DER", "DivYld"]


def _ensure_logging_visible() -> None:
    """
    Pastikan log modul ini SELALU tampil di terminal, apa pun konfigurasi
    logging global (basicConfig root, uvicorn, dll.):
      - Pasang StreamHandler langsung di logger modul ini (bukan bergantung
        pada root logger yang level-nya mungkin WARNING / sudah dikonfigurasi
        pihak lain).
      - propagate=False agar pesan tidak dobel lewat handler root.
      - idempotent: bila handler sudah pernah dipasang, jangan tambah lagi.
    """
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in logger.handlers
    ):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
        logger.addHandler(handler)


_ensure_logging_visible()


def _probe_series(s, n: int = TRACE_SAMPLE) -> str:
    """Ringkasan Series untuk log: jumlah valid, min/max, dan contoh nilai."""
    if s is None:
        return "None"
    if not isinstance(s, pd.Series) or s.empty:
        return "kosong"
    num = pd.to_numeric(s, errors="coerce")
    valid = num.dropna()
    if valid.empty:
        return f"n={len(s)}, semua NaN"
    contoh = ", ".join(f"{k}={valid[k]:,.4g}" for k in valid.index[:n])
    return (f"n={len(s)}, valid={len(valid)}, "
            f"min={valid.min():,.6g}, max={valid.max():,.6g} | {contoh}")


def _probe_frame(df, n: int = TRACE_SAMPLE) -> str:
    """Ringkasan DataFrame untuk log: bentuk + rentang tanggal + contoh kolom."""
    if df is None:
        return "None"
    if not isinstance(df, pd.DataFrame) or df.empty:
        return "kosong"
    dim = f"{df.shape[0]} baris x {df.shape[1]} kolom"
    kolom = ", ".join(str(c) for c in list(df.columns)[:n])
    if isinstance(df.index, pd.DatetimeIndex) and len(df.index):
        return (f"{dim}, rentang {df.index.min().date()}..{df.index.max().date()}, "
                f"kolom[:{n}]={kolom}")
    return f"{dim}, kolom[:{n}]={kolom}"


def _probe_metrics_map(metrics_map: Dict[str, List[float]],
                       n: int = TRACE_SAMPLE) -> str:
    """Ringkasan metrics_map: jumlah emiten, contoh baris, dan NaN per metrik."""
    if not metrics_map:
        return "kosong"
    arr = np.asarray(list(metrics_map.values()), dtype=float)
    nan_per_metrik = np.isnan(arr).sum(axis=0) if arr.ndim == 2 else []
    detail = ", ".join(f"{METRIC_NAMES[j]}={int(nan_per_metrik[j])}"
                       for j in range(len(nan_per_metrik)))
    contoh = "; ".join(
        f"{k}=[{', '.join(f'{v:,.4g}' for v in vals)}]"
        for k, vals in list(metrics_map.items())[:n]
    )
    return (f"n_emiten={len(metrics_map)} | NaN per metrik: {detail} | "
            f"contoh (urut {METRIC_NAMES}): {contoh}")


def _fmt_rf(rf: Optional[float]) -> str:
    """Format risk-free rate untuk log (fraksi + persen)."""
    if rf is None:
        return "None"
    try:
        return f"{float(rf):.6f} ({float(rf) * 100:.4f}%)"
    except (TypeError, ValueError):
        return str(rf)


# ======================================================================
# HELPER MODE LIVE
# ======================================================================
def process_single_fundamental(kode):
    """Optional manual refresh fetches only Pluang dividend yield."""
    from src.backend.services.api_pluang import fetch_api_pluang_fundamentals, parse_pluang_fundamentals
    parsed = parse_pluang_fundamentals(fetch_api_pluang_fundamentals(kode))
    return {"kode": kode, "dividend_yield": parsed["dividend_yield"]} if parsed is not None else None


def take_ohlcv_data(as_of: Optional[date] = None):
    """
    LIVE: Ambil daftar saham lolos preprocessing dari DB (filtered_stock_cache),
    lalu tarik OHLCV 1 tahun terakhir dari yfinance.
    """
    db = SessionLocal()
    try:
        records = db.query(FilteredStockCache.kode).all()
        daftar_kode = [r[0] for r in records]

        if not daftar_kode:
            print("⚠️ Peringatan: Tabel filtered_stock_cache kosong! Anda belum menjalankan preprocessing.")
            return None

        print(f"Mempersiapkan unduhan OHLCV 1 tahun untuk {len(daftar_kode)} saham dari yfinance...")

        yf_tickers = [f"{kode}.JK" for kode in daftar_kode]
        # Execution and valuation use raw Close, not a dividend/split-adjusted
        # series whose price cannot represent a simulated trade.
        window = ({"start": (as_of - timedelta(days=DEFAULT_LOOKBACK_DAYS)).isoformat(),
                   "end": (as_of + timedelta(days=1)).isoformat()}
                  if as_of is not None else {"period": "1y"})
        df_ohlcv = yf.download(
            yf_tickers, **window, interval="1d",
            auto_adjust=False, progress=False,
        )
        # Older yfinance versions return flat OHLCV columns for one ticker.
        if not isinstance(df_ohlcv.columns, pd.MultiIndex) and len(yf_tickers) == 1:
            df_ohlcv.columns = pd.MultiIndex.from_product([df_ohlcv.columns, yf_tickers])

        print("Data OHLCV berhasil diunduh!")
        return df_ohlcv

    except Exception as e:
        print(f"Terjadi kesalahan saat menarik data OHLCV: {e}")
        return None
    finally:
        db.close()


def take_fundamental_data():
    """
    LIVE: Penyegaran manual hanya untuk dividend_yield Pluang pada cache.
    EPS/PER/PBV/ROE/DER dari TradingView tidak ditimpa.

    CATATAN: Multithreading (10 workers) sengaja dinonaktifkan; fetch berjalan
    SEQUENTIAL agar tidak membebani server API ZAPI.
    """
    db = SessionLocal()
    try:
        records = db.query(FilteredStockCache).all()
        if not records:
            print("Peringatan: Tabel filtered_stock_cache kosong!")
            return None

        print(f"Mulai mengambil data fundamental Pluang untuk {len(records)} saham...")

        results = []
        for i, record in enumerate(records, 1):
            print(f"[{i}/{len(records)}] Menarik data {record.kode}...")
            res = process_single_fundamental(record.kode)
            if res:
                results.append(res)

        print(f"Mengupdate data {len(results)} saham ke dalam database...")
        for res_dict in results:
            db_item = (
                db.query(FilteredStockCache)
                .filter(FilteredStockCache.kode == res_dict["kode"])
                .first()
            )
            if db_item:
                db_item.dividend_yield = res_dict["dividend_yield"]

        db.commit()
        print("Proses update fundamental ZAPI Pluang selesai!")
        return results

    except Exception as e:
        print(f"Terjadi kesalahan saat take_fundamental_data: {e}")
        db.rollback()
        return None
    finally:
        db.close()


def take_bi_rate():
    """LIVE: Take the latest BI rate data (fraksi desimal, mis. 0.0575)."""
    try:
        rf = fetch_bi_rate()
    except Exception as e:
        logger.warning("take_bi_rate: API ZAPI gagal (%s); mencoba situs BI", e)
        rf = None
    if rf is not None and np.isfinite(rf) and 0 < rf < 1:
        logger.info("take_bi_rate: API ZAPI -> risk_free=%s", _fmt_rf(rf))
        return float(rf)
    logger.warning("take_bi_rate: API ZAPI tidak menyediakan BI rate valid; mencoba situs BI")
    try:
        response = requests.get(BIS_CBPOL_URL, timeout=120)
        response.raise_for_status()
        latest = None
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            for name in archive.namelist():
                if not name.lower().endswith(".csv"):
                    continue
                with archive.open(name) as raw_file:
                    reader = csv.DictReader(io.TextIOWrapper(raw_file, encoding="utf-8-sig"))
                    columns = {column.split(":", 1)[0].strip(): column
                               for column in (reader.fieldnames or [])}
                    if not {"FREQ", "REF_AREA", "TIME_PERIOD", "OBS_VALUE"}.issubset(columns):
                        continue
                    for row in reader:
                        if (row[columns["FREQ"]] or "").split(":", 1)[0].strip() != "D":
                            continue
                        if (row[columns["REF_AREA"]] or "").split(":", 1)[0].strip() != "ID":
                            continue
                        try:
                            published = date.fromisoformat((row[columns["TIME_PERIOD"]] or "").strip())
                            percent = float((row[columns["OBS_VALUE"]] or "").strip())
                        except ValueError:
                            continue
                        if published <= date.today() and np.isfinite(percent) and 0 < percent < 100:
                            if latest is None or published > latest[0]:
                                latest = (published, percent)
        if latest is not None:
            published, percent = latest
            rf = percent / 100.0
            logger.info("take_bi_rate: BIS tanggal=%s -> risk_free=%s", published, _fmt_rf(rf))
            return rf
        logger.warning("take_bi_rate: BIS tidak menyediakan BI rate harian Indonesia yang valid")
    except Exception as e:
        logger.warning("take_bi_rate: BIS gagal (%s)", e)
    return None


# ======================================================================
# HELPER MODE BACKTEST
# ======================================================================
def _parse_number(val) -> Optional[float]:
    """Parse angka seperti 1234.5, '1,180.67 B' atau '2.50 %' menjadi float/None."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        try:
            return float(val)
        except (TypeError, ValueError):
            return None
    if not isinstance(val, str):
        return None
    s = val.strip().replace(",", "").replace(" ", "")
    if s == "":
        return None
    mult = 1.0
    if s.endswith("B"):
        mult, s = 1e9, s[:-1]
    elif s.endswith("M"):
        mult, s = 1e6, s[:-1]
    elif s.endswith("T"):
        mult, s = 1e12, s[:-1]
    if s.endswith("%"):
        s = s[:-1]
    try:
        return float(s) * mult
    except ValueError:
        return None


def _parse_tanggal_id(text) -> Optional[date]:
    """Parse tanggal Indonesia seperti '22 Juli 2026' -> datetime.date."""
    if text is None:
        return None
    s = str(text).strip().lower()
    if not s or s == "nan":
        return None
    parts = s.split()
    if len(parts) != 3:
        return None
    try:
        hari = int(parts[0])
        bulan = _NAMA_BULAN_ID.get(parts[1])
        tahun = int(parts[2])
    except (ValueError, TypeError):
        return None
    if bulan is None:
        return None
    try:
        return date(tahun, bulan, hari)
    except ValueError:
        return None


def _load_bi_rate_history(date_ref: date) -> Optional[float]:
    """
    BACKTEST: suku bunga kebijakan yang berlaku pada `date_ref`, sebagai fraksi tahunan.
    Mengembalikan None bila file tidak ada / tidak ada baris yang cocok.
    """
    logger.info("_load_bi_rate_history: date_ref=%s (ambil baris TERAKHIR <= date_ref)", date_ref)
    if date_ref < FIRST_BI7DRR_POLICY_DATE:
        try:
            rates = pd.read_parquet(LEGACY_BI_RATE_FILE,
                                    columns=["effective_date", "annual_percent", "coverage_through"],
                                    filters=[("effective_date", "<=", date_ref),
                                             ("coverage_through", ">=", date_ref)])
            if rates.empty:
                return None
            latest = rates.sort_values("effective_date").iloc[-1]
            annual_percent = float(latest["annual_percent"])
            logger.info("_load_bi_rate_history: BI Rate lama | tanggal=%s | rate=%.2f%%",
                        latest["effective_date"], annual_percent)
            return annual_percent / 100.0
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("_load_bi_rate_history: Gagal membaca %s (%s)", LEGACY_BI_RATE_FILE.name, exc)
            return None
    try:
        df = pd.read_excel(RISKFREE_FILE, header=None)
    except Exception as e:
        logger.warning("_load_bi_rate_history: Gagal membaca %s (%s) -> None", RISKFREE_FILE.name, e)
        return None

    try:
        dates = df.iloc[:, 1].map(_parse_tanggal_id)
        values = df.iloc[:, 2].astype(str).str.replace("%", "", regex=False) \
            .str.replace(",", ".", regex=False).str.strip()
        values = pd.to_numeric(values, errors="coerce")

        # Susun pasangan (tanggal, rate) lalu ambil baris terbaru <= date_ref.
        # Urutan file tidak diandalkan (bisa menurun) -> selalu sort ascending.
        data = (
            pd.DataFrame({"tanggal": dates, "rate": values})
            .dropna()
            .sort_values("tanggal")
        )
        # The workbook also contains quotes from before BI7DRR became the policy rate.
        data = data[data["tanggal"].between(FIRST_BI7DRR_POLICY_DATE, date_ref)]
        if data.empty:
            logger.warning("_load_bi_rate_history: tidak ada baris BI rate <= %s -> None", date_ref)
            return None
        tanggal_dipakai = data["tanggal"].iloc[-1]
        hasil = float(data["rate"].iloc[-1]) / 100.0
        logger.info("_load_bi_rate_history: baris terakhir <= date_ref -> tanggal=%s, "
                    "rate_raw=%.2f%%, risk_free=%s",
                    tanggal_dipakai, float(data["rate"].iloc[-1]), _fmt_rf(hasil))
        return hasil
    except Exception as e:
        logger.warning("_load_bi_rate_history: Gagal parsing BI rate historis (%s) -> None", e)
        return None


# def _load_dividend_yields(codes: List[str], date_ref: date) -> Dict[str, float]:
#     """
#     BACKTEST: dividend yield (fraksi) dari event ex-dividend TERAKHIR
#     pada/atau sebelum `date_ref` (anti look-ahead). Default 0.0.
#     """
#     try:
#         df = pd.read_excel(DIVIDEND_FILE)
#     except Exception as e:
#         print(f"   [!] Gagal membaca {DIVIDEND_FILE.name} ({e}) -> dividend yield dianggap 0.")
#         return {}

#     df["Ex_Dividend_Date"] = pd.to_datetime(df["Ex_Dividend_Date"], errors="coerce")
#     df = df[df["Ticker"].isin(codes) & (df["Ex_Dividend_Date"].dt.date <= date_ref)]
#     if df.empty:
#         return {}

#     df = df.assign(Dy=pd.to_numeric(df["Dividend_Yield_ExDate_%"], errors="coerce") / 100.0)
#     last = df.groupby("Ticker")["Ex_Dividend_Date"].transform("max")
#     df = df[df["Ex_Dividend_Date"] == last]
#     mean = df.groupby("Ticker")["Dy"].mean()
#     return {t: float(mean[t]) if t in mean.index else 0.0 for t in codes}

def _load_dividend_yields(
    codes: List[str],
    date_ref: date,
    prices: pd.Series,
    *, dividend_file=None, archive=None,
) -> Dict[str, float]:

    logger.info("_load_dividend_yields: n_codes=%d, window 1 tahun (%s .. %s), "
                "contoh prices=%s",
                len(codes), date_ref - timedelta(days=365), date_ref,
                _probe_series(prices))
    df = pd.read_excel(DIVIDEND_FILE if dividend_file is None else dividend_file)

    df["Ex_Dividend_Date"] = pd.to_datetime(
        df["Ex_Dividend_Date"],
        errors="coerce"
    )

    start_date = pd.Timestamp(date_ref) - pd.DateOffset(years=1)
    end_date = pd.Timestamp(date_ref)

    df = df[
        df["Ticker"].isin(codes)
        & (df["Ex_Dividend_Date"] > start_date)
        & (df["Ex_Dividend_Date"] <= end_date)
    ]
    if archive is not None:
        df = df.copy()
        amounts = df.reindex(columns=["Ticker", "Ex_Dividend_Date", "Dividend_Per_Saham",
                                     "Close", "Close_Sebelum_ExDate"])
        df["Dividend_Per_Saham"] = [
            float(nominal) / float(archive.position_factor(code, day.date(), date_ref, quote_units=True))
            if nominal is not None and not archive.uncertain_between(code, day.date(), date_ref) else np.nan
            for code, day, amount, close, prior in amounts.itertuples(index=False, name=None)
            for nominal in [archive.nominal_dividend_amount(code, day.date(), amount, close, prior)]
        ]

    dividends = df.groupby("Ticker")["Dividend_Per_Saham"]
    dividend_ttm = dividends.sum().where(dividends.count() == dividends.size())

    n_nonzero = int((dividend_ttm > 0).sum())
    logger.info("_load_dividend_yields: %d emiten punya dividen > 0 dalam window | contoh TTM: %s",
                n_nonzero, _probe_series(dividend_ttm))

    result = {}

    for ticker in codes:
        dividend = float(dividend_ttm.get(ticker, 0.0))
        price = prices.get(ticker, np.nan)

        if pd.isna(price) or price <= 0:
            result[ticker] = np.nan
        else:
            result[ticker] = dividend / price

    valid = {t: v for t, v in result.items() if pd.notna(v)}
    contoh = ", ".join(f"{t}={valid[t]:.4%}" for t in list(valid)[:TRACE_SAMPLE])
    logger.info("_load_dividend_yields: hasil -> n=%d, valid(non-NaN)=%d | contoh DivYld: %s",
                len(result), len(valid), contoh or "-")
    return result


def _to_float(value) -> float:
    """Konversi nilai kolom DB ke float (None/NaN -> NaN)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return np.nan
    return np.nan if np.isnan(v) else v


def _safe_value(series: Optional[pd.Series], key: str, default: float = np.nan) -> float:
    """Ambil nilai float dari Series dengan aman (None/abs/en -> default)."""
    if series is None or key not in series.index:
        return default
    return _to_float(series.get(key))


def _positive_or_nan(series: Optional[pd.Series]) -> Optional[pd.Series]:
    """Rasio 0 / negatif dari sumber data dianggap TIDAK TERSEDIA (NaN),
    supaya tidak terbaca sebagai 'saham termurah' saat min-max normalisasi."""
    if series is None:
        return None
    s = pd.to_numeric(series, errors="coerce")
    return s.where(s > 0)


# ----------------------------------------------------------------------
# Provider BACKTEST
# ----------------------------------------------------------------------
def _provide_backtest_data(date_ref: date, lookback_days: int):
    """
    Sumber penilaian BACKTEST (dibatasi `date_ref`):
      - universe + ROE/DER  : run_live_preprocessing(backtest=True, date=date_ref)
      - OHLCV harian        : Master_OHLCV_15Tahun.parquet (window <= date_ref)
      - PER & PBV           : fundamental_quarterly.parquet (periode fiskal date_ref)
      - Dividend yield      : dividend_events_20_tahun.xlsx (ex-date <= date_ref)
      - Risk-free rate      : arsip BI Rate / BI7DRR sesuai tanggal sinyal

    Kandidat dan seluruh data penilaian dibatasi sampai tanggal keputusan.
    Volume/harga pada sesi eksekusi diperiksa controller setelah keputusan GA,
    bukan untuk menyaring kandidat sebelum optimasi.

    Returns: (df_close, metrics_map, risk_free, liquidity)
    """
    if date_ref is None:
        raise ValueError("Mode backtest memerlukan parameter 'date_ref' yang valid.")

    _t0 = time.perf_counter()
    logger.info("[BACKTEST] _provide_backtest_data: mulai | date_ref=%s, lookback_days=%d "
                "(window return %s .. %s)",
                date_ref, lookback_days, date_ref - timedelta(days=lookback_days), date_ref)

    print(f"[DataLoader] Mode BACKTEST - merakit data per {date_ref}...")

    # 1. Universe + fundamental dasar (EPS/ROE/DER/ADTV) dari pipeline backtest
    report_progress("market", "Membaca fundamental historis",
                    "Menyaring kondisi keuangan perusahaan sesuai tanggal simulasi Anda.")
    _, df_lolos = run_live_preprocessing(backtest=True, date=date_ref)
    if df_lolos is None or df_lolos.empty:
        raise ValueError(f"Tidak ada saham yang lolos preprocessing pada {date_ref}.")
    codes = list(df_lolos.index)
    print(f"[DataLoader] Universe backtest: {len(codes)} saham lolos filter.")
    logger.info("[BACKTEST] preprocessing selesai -> %d saham lolos | ROE: %s | DER: %s",
                len(codes), _probe_series(df_lolos["ROE"]), _probe_series(df_lolos["DER"]))

    # 2. OHLCV historis (window `lookback_days` hari ke belakang dari date_ref)
    report_progress("market", "Membaca riwayat harga saham",
                    "Mengumpulkan pergerakan harga dan aktivitas perdagangan pada periode simulasi.")
    archive = historical_prices(PRICE_FILE)
    ts_ref = pd.Timestamp(date_ref)
    df_price = archive.bars(start=date_ref - timedelta(days=lookback_days), end=date_ref)
    # Some source files include carried-forward OHLCV bars on exchange holidays.
    # A session exists only if at least one stock actually traded that day.
    volume = pd.to_numeric(df_price["Volume"], errors="coerce")
    traded_days = set(df_price.loc[
        (df_price["Date"] <= ts_ref) &
        (df_price["Date"] > ts_ref - pd.Timedelta(days=lookback_days)) &
        (volume > 0),
        "Date",
    ])
    if not traded_days:
        raise ValueError(f"Tidak ada hari dengan volume perdagangan hingga {date_ref}.")
    last_session = max(traded_days)
    marks = archive.trade_marks(codes, last_session.date())
    rejected = {
        code for code in codes if code not in marks or
        archive.uncertain_between(code, date_ref - timedelta(days=lookback_days), date_ref)
    }
    if rejected:
        logger.warning("Backtest %s: harga nominal atau riwayat aksi belum pasti untuk %s.",
                       date_ref, ", ".join(sorted(rejected)))
        codes = [code for code in codes if code not in rejected]
    window = df_price[
        (df_price["Date"] <= ts_ref) &
        (df_price["Date"] > ts_ref - pd.Timedelta(days=lookback_days)) &
        (df_price["Date"].isin(traded_days)) &
        (df_price["Ticker"].isin(codes))
    ]
    if window.empty:
        raise ValueError(f"Tidak ada data OHLCV untuk window {lookback_days} hari sebelum {date_ref}.")

    # Signal valuation uses only trades already observed by the cutoff. A
    # suspension carries the last trade as a mark, never as an executable price.
    past_trades = archive.bars(tickers=codes, end=date_ref)
    past_trades = past_trades.loc[
        past_trades["Volume"].gt(0) & past_trades["Analysis Close"].gt(0)
        & np.isfinite(past_trades["Analysis Close"])
    ]
    df_close = past_trades.pivot_table(
        index="Date", columns="Ticker", values="Analysis Close", aggfunc="last",
    ).sort_index()
    sessions = pd.DatetimeIndex(sorted(traded_days))
    df_close = df_close.reindex(df_close.index.union(sessions)).ffill().reindex(sessions)
    traded_codes = set(past_trades.loc[past_trades.Date == last_session, "Ticker"])
    df_close.attrs['untraded_tickers'] = sorted(set(codes) - traded_codes)
    df_close.attrs["execution_closes"] = {code: marks[code][0] for code in codes}

    # Likuiditas = ADTV 60 HARI BURSA TERAKHIR (ETV = Close x Volume), bukan
    # rata-rata seluruh window. Urutkan kronologis per ticker dulu agar
    # tail(60) benar-benar 60 hari terakhir sebelum date_ref.
    etv = (
        pd.DataFrame({
            "Ticker": window["Ticker"],
            "Date": window["Date"],
            "ETV": window["Turnover Proxy"].mask(window["Volume"].eq(0), 0.),
        })
        .sort_values(["Ticker", "Date"])
    )
    liquidity = etv.groupby("Ticker")["ETV"].apply(
        lambda s: s.tail(LIQUIDITY_WINDOW_DAYS).mean()
    )
    logger.info("[BACKTEST] df_close=%s", _probe_frame(df_close))
    top_liq = liquidity.sort_values(ascending=False).head(TRACE_SAMPLE)
    logger.info("[BACKTEST] liquidity (ADTV %d hari terakhir, IDR) -> n=%d | Top-%d: %s",
                LIQUIDITY_WINDOW_DAYS, len(liquidity), TRACE_SAMPLE,
                ", ".join(f"{t}={v:,.0f}" for t, v in top_liq.items()))

    # 3. PER & PBV dari fundamental kuartalan (periode fiskal relevan)
    try:
        df_fq = pd.read_parquet(FUND_FILE)
        fy, fq = get_fiscal_period(date_ref)
        period_str = f"Q{fq} {fy}"
        snapshot = fundamental_snapshot(df_fq, codes, fy, fq, as_of=date_ref)
        per = _positive_or_nan(snapshot["PER"])
        pbv = _positive_or_nan(snapshot["PBV"])
        print(f"[DataLoader] Fundamental backtest: periode fiskal {period_str}.")
        logger.info("[BACKTEST] fundamental periode %s | PER: %s | PBV: %s",
                    period_str, _probe_series(per), _probe_series(pbv))
    except Exception as e:
        print(f"   [!] Gagal membaca {FUND_FILE.name} ({e}) -> PER/PBV dianggap tidak tersedia.")
        logger.warning("[BACKTEST] Gagal membaca %s (%s) -> PER/PBV = None", FUND_FILE.name, e)
        per = pbv = None

    # 4. Dividend yield & risk-free yang bebas look-ahead
    #    `prices` = harga terakhir per ticker (<= date_ref) dipakai sebagai
    #    penyebut dividend yield TTM: yield = sigma(dividen 1 tahun) / harga.
    last_prices = pd.Series(df_close.attrs["execution_closes"], dtype=float)
    logger.info("[BACKTEST] last_prices (penyebut DivYld)=%s", _probe_series(last_prices))
    div_map = _load_dividend_yields(codes, date_ref, last_prices, archive=archive)
    report_progress("market", "Membaca suku bunga Bank Indonesia",
                    "Menggunakan BI Rate historis sebagai acuan perbandingan dalam analisis.")
    risk_free = _load_bi_rate_history(date_ref)
    logger.info("[BACKTEST] risk_free yang akan dipakai (dari suku bunga kebijakan BI <= %s): %s",
                date_ref, _fmt_rf(risk_free))

    # 5. Rakit metrics_map: [PER, PBV, ROE, DER, DivYld]
    #    DER backtest dari pipeline berbentuk PERSEN -> dijadikan RASIO (÷100)
    #    agar setara dengan DER live (Pluang 'de' = rasio, mis. 0.53x).
    metrics_map: Dict[str, List[float]] = {}
    for t in codes:
        roe = _safe_value(df_lolos["ROE"], t)
        der_pct = _safe_value(df_lolos["DER"], t)
        der_ratio = der_pct if not np.isnan(der_pct) else np.nan
        metrics_map[t] = [
            _safe_value(per, t),
            _safe_value(pbv, t),
            roe,
            der_ratio,
            div_map.get(t, 0.0),
        ]

    df_close.attrs["eps_by_ticker"] = {t: _safe_value(df_lolos.get("EPS"), t) for t in codes}
    logger.info("[BACKTEST] metrics_map selesai: %s", _probe_metrics_map(metrics_map))
    logger.info("[BACKTEST] _provide_backtest_data selesai dalam %.2fs -> "
                "df_close=%s, metrics_map(%d), risk_free=%s, liquidity(n=%d)",
                time.perf_counter() - _t0, _probe_frame(df_close), len(metrics_map),
                _fmt_rf(risk_free), len(liquidity))
    return df_close, metrics_map, risk_free, liquidity


# ----------------------------------------------------------------------
# Provider LIVE
# ----------------------------------------------------------------------
def _fill_database_live_closes(df_close, df_ohlcv, cutoff):
    """Use stored raw Close AND volume for a missing quote on the exact session."""
    if df_close.empty:
        return []
    session = df_close.index[-1]
    if pd.Timestamp(session).date() > cutoff:
        return []
    missing = [code for code in df_close if pd.isna(df_close.at[session, code])
               and df_close[code].iloc[:-1].notna().any()]
    if not missing:
        return []
    from src.backend.models.market_data import MarketData as StoredPrice
    from src.backend.models.stock_universe import StockUniverse
    db = SessionLocal()
    try:
        rows = db.query(StockUniverse.ticker, StoredPrice.close, StoredPrice.volume).join(
            StoredPrice, StoredPrice.stock_id == StockUniverse.id_stock,
        ).filter(StoredPrice.date == pd.Timestamp(session).date(), StockUniverse.ticker.in_(missing)).all()
    finally:
        db.close()
    filled = []
    for code, close, volume in rows:
        if (close is None or volume is None or not np.isfinite([close, volume]).all()
                or close <= 0 or volume <= 0):
            continue
        df_close.at[session, code] = float(close)
        df_ohlcv.at[session, ('Close', f'{code}.JK')] = float(close)
        df_ohlcv.at[session, ('Volume', f'{code}.JK')] = float(volume)
        filled.append(code)
    return filled


def _fill_cached_live_closes(df_close: pd.DataFrame, df_ohlcv: pd.DataFrame,
                             records, last_completed: date) -> list[str]:
    """Fill only missing latest-session raw Close using dated IDX cache quotes.

    Cache ingestion time is not a price date. Require source-session equality
    and actual traded volume in Yahoo's bar; never overwrite a valid Yahoo
    quote, fill a historical gap, or fabricate a missing year of OHLCV.
    """
    if df_close.empty or 'Volume' not in df_ohlcv:
        return []
    session = pd.Timestamp(df_close.index[-1])
    if session.date() > last_completed:
        return []
    filled = []
    for row in records:
        code = row.kode
        if code not in df_close.columns or pd.notna(df_close.at[session, code]):
            continue
        if not df_close[code].iloc[:-1].notna().any():
            continue  # A single cached quote cannot replace price history.
        try:
            volume = df_ohlcv['Volume'].at[session, f'{code}.JK']
        except KeyError:
            continue
        price = cached_close_for_session(row, session.date(), volume)
        if price is None:
            continue
        df_close.at[session, code] = price
        filled.append(code)
    if filled:
        logger.warning('[LIVE] Close fallback filtered_stock_cache pada %s: %d saham (%s).',
                       session.date(), len(filled), ', '.join(sorted(filled)[:TRACE_SAMPLE]))
    return filled


def _provide_live_data(as_of: Optional[date] = None):
    """
    Sumber data LIVE:
      - OHLCV 1 tahun  : yfinance (daftar dari filtered_stock_cache)
      - Fundamental    : filtered_stock_cache (TradingView + dividen Pluang)
      - Risk-free rate : API BI (policy-rate terbaru)

    Returns: (df_close, metrics_map, risk_free, liquidity)
    """
    print("[DataLoader] Mode LIVE - menarik data OHLCV & fundamental...")
    report_progress("market", "Mengumpulkan riwayat harga saham",
                    "Menyiapkan harga dan aktivitas perdagangan dari sesi pasar yang sudah selesai.")
    df_ohlcv = take_ohlcv_data(as_of=as_of) if as_of is not None else take_ohlcv_data()
    # Fundamental is refreshed by preprocessing; do not fetch again for every GA run.
    # take_fundamental_data()

    if df_ohlcv is None or df_ohlcv.empty:
        return None, {}, None, pd.Series(dtype=float)

    # Yahoo may expose an incomplete current-day bar before the IDX session
    # and its data feed have settled. Execute only from a completed WIB session.
    now_wib = datetime.now(timezone(timedelta(hours=7)))
    last_completed = now_wib.date() if now_wib.hour >= 17 else now_wib.date() - timedelta(days=1)
    if as_of is not None and as_of > last_completed:
        raise ValueError("Sesi harga live yang diminta belum selesai.")
    price_cutoff = min(last_completed, as_of) if as_of is not None else last_completed
    df_ohlcv = df_ohlcv.loc[pd.to_datetime(df_ohlcv.index).date <= price_cutoff].sort_index()
    if df_ohlcv.empty:
        return None, {}, None, pd.Series(dtype=float)

    report_progress("market", "Membaca data fundamental perusahaan",
                    "Meninjau valuasi, profitabilitas, utang, dan dividen dari data yang tersedia.")
    # Read fundamentals and dated prices in one cache snapshot.
    db = SessionLocal()
    try:
        records = db.query(FilteredStockCache).all()
        metrics_map: Dict[str, List[float]] = {
            s.kode: [_to_float(s.per), _to_float(s.pbv), _to_float(s.roe),
                     _to_float(s.der), _to_float(s.dividend_yield)] for s in records
        }
    finally:
        db.close()

    # Keep the final Close raw. A ticker missing on the execution session must
    # not become a tradable candidate via forward-fill; returns are filled later.
    df_close = df_ohlcv["Close"]
    df_close = df_close.apply(pd.to_numeric, errors="coerce")
    df_close = df_close.where(np.isfinite(df_close) & (df_close > 0))
    df_close.columns = [str(c).replace(".JK", "") for c in df_close.columns]
    database_codes = _fill_database_live_closes(df_close, df_ohlcv, price_cutoff)
    fallback_codes = _fill_cached_live_closes(df_close, df_ohlcv, records, price_cutoff)

    # Yahoo can append a wholly empty session, even after the WIB cut-off.
    # It is not a price observation. Drop it for ALL aligned inputs and retain
    # the actual last price_date; never forward-fill a missing execution quote.
    valid_rows = df_close.notna().any(axis=1)
    if not valid_rows.all():
        logger.warning("[LIVE] Melewati %d baris tanpa Close valid; tanggal terakhir yang dilewati=%s",
                       int((~valid_rows).sum()), df_close.index[~valid_rows][-1])
    df_close = df_close.loc[valid_rows]
    df_ohlcv = df_ohlcv.loc[df_close.index]
    if df_close.empty:
        logger.error("[LIVE] OHLCV tersedia tetapi seluruh harga Close kosong/tidak valid.")
        return None, {}, None, pd.Series(dtype=float)
    last_price_day = pd.Timestamp(df_close.index[-1]).date()
    if (last_completed - last_price_day).days > LIVE_MAX_PRICE_AGE_DAYS:
        raise ValueError(
            f"Harga Close live terakhir pada {last_price_day} terlalu lama "
            f"(batas {LIVE_MAX_PRICE_AGE_DAYS} hari kalender). Perbarui sumber OHLCV."
        )
    df_close.attrs['price_sources'] = {
        code: ('market_data_db' if code in database_codes else
               'filtered_stock_cache' if code in fallback_codes else 'yfinance')
        for code in df_close.columns if pd.notna(df_close[code].iloc[-1])
    }
    session_volume = df_ohlcv['Volume'].iloc[-1]
    df_close.attrs['untraded_tickers'] = [
        str(code).removesuffix('.JK') for code, volume in session_volume.items()
        if pd.isna(volume) or not np.isfinite(volume) or volume <= 0
    ]

    # Likuiditas = ADTV 60 HARI BURSA TERAKHIR (ETV = Close x Volume).
    # df_ohlcv sudah terurut berdasarkan tanggal (index=Date), sehingga
    # tail(60) mengambil 60 hari bursa terakhir per ticker.
    try:
        volume = df_ohlcv["Volume"].copy()
        volume.columns = [str(c).replace(".JK", "") for c in volume.columns]
        tv = df_close * volume
        liquidity = tv.tail(LIQUIDITY_WINDOW_DAYS).mean()
    except Exception:
        liquidity = pd.Series(dtype=float)

    report_progress("market", "Mengambil suku bunga Bank Indonesia",
                    "Menyiapkan BI Rate sebagai acuan perbandingan dalam analisis.")
    risk_free = take_bi_rate()
    logger.info("[LIVE] df_close=%s", _probe_frame(df_close))
    logger.info("[LIVE] liquidity (ADTV %d hari, IDR)=%s",
                LIQUIDITY_WINDOW_DAYS, _probe_series(liquidity))
    df_close.attrs["eps_by_ticker"] = {s.kode: _to_float(getattr(s, "eps", None)) for s in records}
    logger.info("[LIVE] metrics_map: %s", _probe_metrics_map(metrics_map))
    logger.info("[LIVE] risk_free dari API BI: %s", _fmt_rf(risk_free))
    return df_close, metrics_map, risk_free, liquidity


# ======================================================================
# PERAKITAN BERSAMA (SATU KODE UNTUK LIVE & BACKTEST)
# ======================================================================
def _normalize_metrics(metrics: np.ndarray, *, reference_metrics=None) -> np.ndarray:
    """Min-Max normalise each metric to 0-1 respecting its direction, then
    average per stock into a single composite fundamental score 0-1.

    Retained holdings can use the original BUY candidates as the reference;
    adding them does not rescale or change the candidates' existing scores.
    """
    n, m = metrics.shape
    reference = metrics if reference_metrics is None else np.asarray(reference_metrics, dtype=float)
    if reference.ndim != 2 or reference.shape[1] != m:
        raise ValueError("Referensi normalisasi fundamental memiliki kolom yang berbeda.")
    composite = np.zeros(n)
    for j in range(m):
        col = metrics[:, j]
        reference_col = reference[:, j]
        valid = reference_col[np.isfinite(reference_col)]
        if valid.size == 0:
            sub = np.full(n, 0.5)
        else:
            lo, hi = float(valid.min()), float(valid.max())
            span = hi - lo
            if span <= 1e-12:
                sub = np.full(n, 1.0)
            else:
                norm = (np.clip(col, lo, hi) - lo) / span
                if _METRIC_DIRECTION[j] > 0:   # lower is better
                    sub = 1.0 - norm
                else:                          # higher is better
                    sub = norm
            sub[np.isnan(col)] = 0.5
        composite += sub
    return composite / m


def _assemble_market_data(
    df_close: pd.DataFrame,
    metrics_map: Dict[str, List[float]],
    risk_free: Optional[float],
    liquidity: pd.Series,
    min_price: float,
    max_stocks: Optional[int],
) -> Optional[MarketData]:
    """
    Rakit MarketData dari bahan mentah yang SUDAH dinormalkan bentuknya oleh
    provider (live maupun backtest):
        df_close    : index=Date, kolom=ticker (tanpa '.JK')
        metrics_map : {ticker: [PER, PBV, ROE, DER, DivYld]}
        risk_free   : fraksi tahunan (mis. 0.0575)
        liquidity   : ADTV 60 hari terakhir per ticker (IDR/hari), dipakai
                      untuk memilih `max_stocks` kandidat paling likuid
    """
    if df_close is None or df_close.empty or not metrics_map:
        print("Error: Data OHLCV / fundamental kosong. Perakitan dibatalkan.")
        return None
    df_close = df_close.sort_index()
    decision_closes = df_close.attrs.get("execution_closes", df_close.iloc[-1])

    # Tradability belongs to execution, not candidate selection. Retain the
    # provider's untraded diagnostics for the order-filling stage.
    # 1. Kandidat: ada di OHLCV & fundamental, harga terakhir >= min_price
    candidates = [
        c for c in df_close.columns
        if c in metrics_map
        and pd.notna(df_close[c].iloc[-1]) and decision_closes.get(c, 0) >= min_price
    ]
    candidates = sorted(candidates)

    if not candidates:
        print("Error: Tidak ada kandidat saham yang valid tersisa.")
        return None

    # 2. Batasi jumlah kandidat berdasarkan likuiditas (bila diminta)
    if max_stocks is not None and len(candidates) > max_stocks:
        liq = liquidity.reindex(candidates).fillna(0.0)
        candidates = liq.sort_values(ascending=False).head(max_stocks).index.tolist()
        candidates = sorted(candidates)

    # 3. Harga per lot (baris terakhir x 100 saham)
    prices_per_lot = np.asarray([decision_closes[c] * 100.0 for c in candidates], dtype=float)

    # 4. Returns matrix (N saham x T hari)
    df_close_ret = df_close[candidates].ffill()

    df_ret = (
        df_close_ret
        .pct_change(fill_method=None)
        .fillna(0.0)
    )
    returns = df_ret.to_numpy(dtype=float).T

    # 5. Correlation matrix
    correlation = np.corrcoef(returns)
    correlation = np.nan_to_num(correlation, nan=0.0)

    # 6. Fundamental metrics & skor komposit 0-1
    fundamental_metrics = np.asarray([metrics_map[c] for c in candidates], dtype=float)
    fundamental_scores = _normalize_metrics(fundamental_metrics)

    # 7. Risk-free: do not silently invent a rate if both live sources (or
    # the historical backtest source) are unavailable.
    rf = risk_free
    if risk_free is None:
        raise ValueError("Risk-free rate tidak tersedia dari sumber BI untuk market data ini.")
    logger.info("_assemble_market_data: n_candidates=%d, min_price=%.0f, max_stocks=%s, "
                "n_final=%d, rf=%s",
                len(candidates), min_price, max_stocks, len(candidates), _fmt_rf(rf))
    logger.info("_assemble_market_data: kandidat final: %s", candidates[:TRACE_SAMPLE])

    return MarketData(
        stock_codes=candidates,
        prices_per_lot=prices_per_lot,
        returns=returns,
        correlation=correlation,
        fundamental_scores=fundamental_scores,
        fundamental_metrics=fundamental_metrics,
        risk_free_rate=rf,
        price_date=pd.Timestamp(df_close.index[-1]).date(),
        return_dates=list(df_close.index),
        price_sources=({c: df_close.attrs['price_sources'][c] for c in candidates}
                       if 'price_sources' in df_close.attrs else None),
        untraded_tickers=df_close.attrs.get('untraded_tickers'),
        eps_by_ticker={c: value for c, value in df_close.attrs.get("eps_by_ticker", {}).items()
                       if c in candidates},
    )


# ======================================================================
# PUBLIC API
# ======================================================================
def build_market_data(
    min_price: float = 50.0,
    max_stocks: Optional[int] = None,
    backtest: bool = False,
    date_ref: Optional[date] = None,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    include_market_stress: bool = True,
    include_profile_features: bool = False,
    live_as_of: Optional[date] = None,
    profile_benchmark_live: bool = False,
) -> Optional[MarketData]:
    """
    Rakit MarketData untuk GA engine.

    Args:
        min_price     : harga minimum (IDR) saham kandidat.
        max_stocks    : batasi jumlah kandidat (None = semua).
        backtest      : False = data LIVE, True = data historis lokal.
        date_ref      : WAJIB untuk backtest; tanggal acuan backtest.
        lookback_days : panjang window return (default 365 hari = 1 tahun).
        include_market_stress : tambahkan bukti beberapa krisis dari arsip lokal,
                               selalu dipotong sampai sesi keputusan.
        include_profile_features : bukti as-of untuk mode composition_v1;
                                   saham inti adalah proxy, bukan daftar blue chip.
        live_as_of : batas sesi harga live untuk menyelaraskan pratinjau pasar;
                     semua return/likuiditas/dividen/stress dirakit ulang sesudah pemotongan.

    Returns:
        MarketData, atau None bila data live tidak tersedia (mis. cache DB
        kosong / yfinance gagal). Mode backtest akan melempar ValueError bila
        tanggal acuan tidak ada isinya.
    """
    if backtest:
        df_close, metrics_map, risk_free, liquidity = _provide_backtest_data(
            date_ref, lookback_days)
    else:
        df_close, metrics_map, risk_free, liquidity = (
            _provide_live_data(as_of=live_as_of) if live_as_of is not None else _provide_live_data()
        )

    logger.info("build_market_data: parameter -> min_price=%.0f, max_stocks=%s, "
                "backtest=%s, date_ref=%s, lookback_days=%d",
                min_price, max_stocks, backtest, date_ref, lookback_days)
    logger.info("build_market_data: provider mengembalikan -> df_close=%s, "
                "metrics_map: %s, risk_free=%s, liquidity: %s",
                _probe_frame(df_close), _probe_metrics_map(metrics_map),
                _fmt_rf(risk_free), _probe_series(liquidity))

    market_data = _assemble_market_data(
        df_close, metrics_map, risk_free, liquidity, min_price, max_stocks
    )

    if market_data is not None:
        if include_profile_features:
            from .profile_features import build_profile_features
            from src.backend.models.stock_universe import StockUniverse
            with SessionLocal() as session:
                sector_map = {ticker: sector for ticker, sector in session.query(
                    StockUniverse.ticker, StockUniverse.sektor).all()}
            market_data.profile_features = build_profile_features(
                market_data, df_close, liquidity, DATA_DIR, sector_map,
                live_benchmark=profile_benchmark_live,
            )
        if backtest:
            # Historical decisions use dividend events available as of that date.
            dividend_date = market_data.price_date
            if date_ref is not None:
                dividend_date = min(dividend_date, pd.Timestamp(date_ref).date())
            try:
                div_yields = _load_dividend_yields(
                    market_data.stock_codes, dividend_date,
                    pd.Series(market_data.prices_per_lot / 100, index=market_data.stock_codes),
                    archive=historical_prices(PRICE_FILE),
                )
                market_data.dividend_yields = np.array([div_yields.get(c, np.nan) for c in market_data.stock_codes])
            except (OSError, ValueError, ImportError, KeyError) as exc:
                logger.warning("Bonus dividen tidak tersedia; tidak diberi reward: %s", exc)
                market_data.dividend_yields = np.full(market_data.n_stocks, np.nan)
        else:
            # Live screening already stored Pluang yield in the cache.
            market_data.dividend_yields = market_data.fundamental_metrics[:, 4].copy()
        if include_market_stress:
            decision_date = market_data.price_date
            if backtest and date_ref is not None:
                decision_date = min(decision_date, pd.Timestamp(date_ref).date())
            market_data.market_stress = load_market_stress(
                market_data.stock_codes, decision_date, DATA_DIR,
            )
            evidence = market_data.market_stress
            logger.info("[STRESS] as_of=%s lookback=%dy window_start=%s archive_end=%s events=%d status=%s | %s",
                        evidence.as_of, evidence.lookback_years,
                        evidence.window_start, evidence.history_end, len(evidence.events),
                        evidence.status, evidence.reason or "historical evidence ready")
        mode = f"BACKTEST {date_ref}" if backtest else "LIVE"
        print(f"[DataLoader] MarketData {mode} siap: {market_data.n_stocks} saham, "
              f"returns {market_data.returns.shape[0]}x{market_data.returns.shape[1]}, "
              f"rf={market_data.risk_free_rate:.4f}.")
    return market_data
