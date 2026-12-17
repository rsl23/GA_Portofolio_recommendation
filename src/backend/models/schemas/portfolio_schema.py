from pydantic import BaseModel, Field, field_validator, model_validator
from uuid import UUID
from typing import List, Optional, Generic, TypeVar, Literal, Annotated
from datetime import date, datetime

# Tipe generik untuk payload di dalam envelope ApiResponse
T = TypeVar("T")


# Envelope respons seragam untuk seluruh endpoint API.
# Dipakai dengan mengisi T, contoh: ApiResponse[PortfolioResponse]
class ApiResponse(BaseModel, Generic[T]):
    status: str = "success"          # Termasuk "no_recommendation" untuk hasil analisis tanpa portofolio.
    message: str = ""                # deskripsi singkat hasil operasi
    data: Optional[T] = None         # payload utama (None jika error)

# Schema untuk Validasi Input (Request)
class PortfolioGenerateRequest(BaseModel):
    charge_transaction_fees: bool = True
    fitness_policy: Literal["legacy", "legacy_cvar_v1"] = "legacy_cvar_v1"
    fitness_horizon_days: int = Field(63, ge=1, le=252)
    fitness_cvar_tail_fraction: float = Field(.1, gt=0, le=1, allow_inf_nan=False)
    fitness_lambda_cvar: float = Field(.5, ge=0, allow_inf_nan=False)
    budget: float = Field(..., gt=0, description="Total modal investasi dalam IDR")
    risk_profile: str = Field(..., description="Konservatif, Moderat, atau Agresif")
    profile_policy: Literal["legacy", "composition_v1", "composition_v2"] = Field(
        "composition_v2", description="Kebijakan batas komposisi sesuai profil risiko.")
    rebalance_model: Literal["legacy", "guarded_v1"] = "legacy"
    rebalance_buy_fee_rate: float = Field(.0015,ge=0,le=.05,allow_inf_nan=False)
    rebalance_sell_fee_rate: float = Field(.0025,ge=0,le=.05,allow_inf_nan=False)
    name_portofolio: Optional[str] = Field(None, max_length=80, description="Nama portofolio agar mudah dikenali")
    description: Optional[str] = Field(None, max_length=500, description="Catatan pribadi mengenai tujuan portofolio")
    backtest: bool = Field(False, description="Jika True, lakukan backtest portofolio terhadap data historis")
    date_ref: Optional[date] = Field(
        None,
        description="Tanggal acuan untuk backtest (format: YYYY-MM-DD). "
                    "Pydantic mengubah string ISO ini menjadi objek date, sehingga "
                    "langsung bisa dipakai oleh run_live_preprocessing/build_market_data.",
    )
    rebalance: bool = Field(False, description="Jika True, lakukan rebalancing dari portofolio aktif saat ini")
    generate_llm_narrative: bool = Field(True, description="Aktifkan narasi LLM saat rebalance.")
    rebalance_portfolio_id: Optional[UUID] = None
    contribution_amount: float = Field(0, ge=0, description="Setoran tambahan pada rebalance backtest (IDR)")
    bear_management: bool = False
    bear_choice: Optional[Literal["recommended", "full"]] = None
    bear_preview_as_of: Optional[date] = None
    bear_preview_fingerprint: Optional[str] = None

    @model_validator(mode='after')
    def validate_rebalance_target(self):
        if self.rebalance_portfolio_id is not None and not self.rebalance:
            raise ValueError('Portofolio tujuan hanya berlaku untuk rebalance.')
        if self.rebalance and self.rebalance_model == "guarded_v1" and "profile_policy" not in self.model_fields_set:
            self.profile_policy = "legacy"
        return self

    @field_validator("name_portofolio")
    @classmethod
    def validate_name(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not value.strip():
            raise ValueError("Nama portofolio tidak boleh kosong.")
        return value.strip() if value is not None else None

    @field_validator("description")
    @classmethod
    def clean_description(cls, value: Optional[str]) -> Optional[str]:
        return value.strip() or None if value is not None else None


class AddCapitalRequest(BaseModel):
    amount: float = Field(..., gt=0, description="Setoran modal live dalam IDR; tersedia pada rebalance berikutnya")
    portfolio_id: Optional[UUID] = None



# Satu baris alokasi saham di dalam portofolio hasil GA
class PortfolioItem(BaseModel):
    item_id: str                   # ID item di portofolio_items (untuk PATCH harga_beli)
    ticker: str                    # kode saham, misal BBCA
    lots: int                      # jumlah lot (1 lot = 100 lembar)
    price_per_lot: float           # harga 1 lot saat ini (100 lembar)
    harga_beli: Optional[float] = None  # average beli per lembar; None bila riwayat tidak cukup
    allocation: float              # alokasi dana = lots * price_per_lot
    weight: float                  # bobot alokasi terhadap total terpakai (0-1)


# Request ubah harga beli milik user pada satu item portofolio
class UpdateHargaBeliRequest(BaseModel):
    harga_beli: float = Field(..., gt=0, allow_inf_nan=False, description="Harga beli aktual per lembar (IDR)")


class UpdateHoldingRequest(UpdateHargaBeliRequest):
    jumlah_lot: int = Field(..., ge=0, le=2147483647, strict=True)
    expected_lots: int = Field(..., ge=0, le=2147483647, strict=True)
    correct_initial_trade: bool = False


# Baris riwayat portofolio (ringkasan, tanpa alokasi detail)
class PortfolioHistoryItem(BaseModel):
    id: str
    name_portofolio: Optional[str] = None
    description: Optional[str] = None
    budget: float
    total_terpakai: Optional[float]
    sisa_budget: Optional[float]
    fitness_score: float
    sharpe_ratio: Optional[float]
    max_drawdown: Optional[float]
    risk_profile: str
    status_portofolio: str
    created_at: Optional[datetime] = None

# Schema untuk Standar Output (Response)
# Dipakai BERSAMA oleh generate (POST /generate), ambil aktif (GET /my-portofolio),
# dan ambil by id. Field yang tidak tersimpan di DB (expected_return, n_active,
# allocated_budget_ok) bersifat Optional — None saat dibaca dari database.
# Baris detail perubahan (delta) saat rebalancing
class RebalanceDeltaItem(BaseModel):
    kode: str
    action: str
    old_lot: int
    new_lot: int
    delta_lot: int
    reason: str
    action_detail: Optional[str] = None
    unrealized_return_pct_before: Optional[float] = None
    realized_pnl: Optional[float] = None
    realization_type: Optional[str] = None


class DeferredRebalanceSignal(BaseModel):
    ticker: str
    action: Literal["BUY", "SELL"]
    held_lots: int
    target_lots: int
    reason: str


class PortfolioResponse(BaseModel):
    price_date: Optional[date] = None
    holdings_edited: bool = False
    execution_prices: Optional[dict[str, float]] = None
    is_list_active: Optional[bool] = None
    fitness_policy: str = "legacy"  # Historical snapshots retain their original policy label.
    fitness_diagnostics: Optional[dict] = None
    turnover_rate: Optional[float] = None
    turnover_penalty_beta: Optional[float] = None
    transaction_costs: float = 0
    rebalance_diagnostics: Optional[dict] = None
    profile_composition: Optional[dict] = None  # diagnostics at generation; not persisted
    id: str
    parent_portofolio_id: Optional[str] = None
    execution_date: Optional[date] = None
    name_portofolio: Optional[str] = None
    description: Optional[str] = None
    user_id: Optional[str] = None                 # pemilik portofolio (dari DB)
    fitness_score: float
    sharpe_ratio: Optional[float]
    expected_return: Optional[float]              # hanya ada saat hasil GA (tidak disimpan)
    max_drawdown: Optional[float]
    avg_correlation: Optional[float]
    skor_fundamental: Optional[float]
    total_terpakai: Optional[float]
    sisa_budget: Optional[float]
    n_active: Optional[int]                       # jumlah saham aktif
    allocated_budget_ok: Optional[bool]           # apakah alokasi muat dalam budget
    risk_profile: str
    status_portofolio: Optional[str] = None       # active / replaced / dst (dari DB)
    created_at: Optional[datetime] = None         # dari DB (None saat hasil GA sebelum refresh)
    date_ref: Optional[datetime] = None           # acuan tanggal portofolio (dari DB):
                                                  # backtest = tanggal simulasi, live = waktu generate
    budget: float
    pending_deposit: float = 0
    capital_contribution: float = 0
    allocations: List[PortfolioItem] = []
    narasi_llm: Optional[str]
    rebalance_deltas: Optional[List[RebalanceDeltaItem]] = None
    deferred_signals: List[DeferredRebalanceSignal] = []

    class Config:
        from_attributes = True # Mengizinkan Pydantic membaca dari SQLAlchemy Model


class PortfolioListAllocation(BaseModel):
    ticker: str
    lots: int
    weight: float


class PortfolioListSnapshot(BaseModel):
    id: str
    parent_portofolio_id: str | None
    execution_date: date | None
    date_ref: datetime | None
    created_at: datetime | None
    status_portofolio: str
    is_list_active: bool | None
    name_portofolio: str | None
    description: str | None
    risk_profile: str
    budget: float
    rebalance_diagnostics: dict[str, bool]
    allocations: list[PortfolioListAllocation] = Field(default_factory=list)


# ----------------------------------------------------------------------
# Rebalance series (banyak rebalance berantai pada rentang tanggal)
# ----------------------------------------------------------------------
# Request untuk POST /generate-rebalance-series: generate portofolio awal pada
# start_date, lalu rebalance berantai tiap interval_months sampai end_date.
# Jumlah portofolio yang dihasilkan TIDAK angka pasti -- melainkan berapa kali
# tanggal dalam rentang [start_date, end_date] kelipatan interval (mis. tiap 2
# bulan pada 2022-2026 -> lebih dari 10 portofolio).
class RebalanceSeriesGenerateRequest(BaseModel):
    generate_llm_narrative: bool = Field(True, description="Aktifkan narasi LLM untuk setiap langkah rebalance.")
    charge_transaction_fees: bool = True
    fitness_policy: Literal["legacy", "legacy_cvar_v1"] = "legacy_cvar_v1"
    fitness_horizon_days: int = Field(63, ge=1, le=252)
    fitness_cvar_tail_fraction: float = Field(.1, gt=0, le=1, allow_inf_nan=False)
    fitness_lambda_cvar: float = Field(.5, ge=0, allow_inf_nan=False)
    rebalance_model: Literal["legacy", "guarded_v1"] = "legacy"
    rebalance_buy_fee_rate: float = Field(.0015,ge=0,le=.05,allow_inf_nan=False)
    rebalance_sell_fee_rate: float = Field(.0025,ge=0,le=.05,allow_inf_nan=False)
    profile_policy: Literal["legacy", "composition_v1", "composition_v2"] = "composition_v2"
    budget: float = Field(..., gt=0, description="Modal awal portofolio pada start_date (IDR)")
    risk_profile: str = Field(..., description="Konservatif, Moderat, atau Agresif")
    base_portfolio_id: UUID = Field(..., description="Snapshot backtest terbaru yang akan dilanjutkan")
    name_portofolio: Optional[str] = Field(None, max_length=80)
    description: Optional[str] = Field(None, max_length=500)
    start_date: date = Field(
        ..., description="Tanggal generate portofolio awal (YYYY-MM-DD), mis. 2022-01-03"
    )
    end_date: date = Field(
        ..., description="Tanggal terakhir series (YYYY-MM-DD, inklusif), mis. 2026-12-31"
    )
    interval_months: int = Field(
        2, ge=1, le=12,
        description="Jeda antar rebalance dalam bulan (2 = tiap 2 bulan).",
    )
    contribution_amount: float = Field(0, ge=0, description="Nominal setoran berkala (IDR)")
    contribution_interval_months: Optional[int] = Field(None, ge=1, le=12, description="Setor tiap N bulan sejak start_date, dimulai bulan berikutnya")
    bear_management: bool = False
    bear_choices: Optional[dict[date, Literal["recommended", "full"]]] = None
    bear_preview_dates: Optional[dict[date, date]] = None
    bear_preview_fingerprints: Optional[dict[date, str]] = None

    @model_validator(mode="after")
    def apply_guarded_profile_default(self):
        if self.rebalance_model == "guarded_v1" and "profile_policy" not in self.model_fields_set:
            self.profile_policy = "legacy"
        return self

    @field_validator("name_portofolio")
    @classmethod
    def validate_name(cls, value: Optional[str]) -> Optional[str]:
        return PortfolioGenerateRequest.validate_name(value)

    @field_validator("description")
    @classmethod
    def clean_description(cls, value: Optional[str]) -> Optional[str]:
        return PortfolioGenerateRequest.clean_description(value)


class SkippedRebalanceStep(BaseModel):
    """Tanggal dilewati karena data atau komposisi v2 yang tidak patuh."""
    date: date
    reason: str


class RebalanceSeriesResponse(BaseModel):
    """Hasil series rebalance berantai: SEMUA portofolio urut kronologis."""
    start_date: date
    end_date: date
    interval_months: int
    scheduled_dates: List[date]              # seluruh tanggal terjadwal
    portfolios: List[PortfolioResponse]      # yang berhasil, urut dari start_date
    skipped: List[SkippedRebalanceStep] = [] # tanggal yang dilewati + alasan
    evaluation_mode: str = "legacy"  # automatic_strategy / what_if / legacy
