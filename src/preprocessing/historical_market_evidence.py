"""Corroborated regular-board events and daily prices for the backtest.

See HISTORICAL_MARKET_DATA.md for sources and coverage.
"""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from fractions import Fraction


@dataclass(frozen=True)
class ActionEvidence:
    kind: str
    split_ratio: Fraction | None = None
    cum_close: int | None = None
    price_adjustment: float | None = None
    calibration_days: tuple[date, ...] = ()
    bonus_ratio: Fraction | None = None
    distribution_day: date | None = None
    rights_ratio: Fraction | None = None
    last_exercise_day: date | None = None


def _rights_factor(cum_close, old_shares, rights, subscription):
    return cum_close * (old_shares + rights) / (cum_close * old_shares + rights * subscription)


CORROBORATED_ACTIONS = {
    "BBCA": {date(2021, 10, 13): ActionEvidence("split", Fraction(5))},
    "BBRI": {
        date(2017, 11, 10): ActionEvidence("split", Fraction(5)),
        # Infer the archive's factor from nominal IDX closes. The issuer's HMETD
        # ratio and subscription price do not explain the adjustment embedded here.
        date(2021, 9, 8): ActionEvidence(
            "rights", calibration_days=(date(2021, 9, 7), date(2021, 9, 6)),
            rights_ratio=Fraction(230_128_553, 1_000_000_000),
        ),
    },
    "BRPT": {
        date(2018, 5, 31): ActionEvidence("rights", rights_ratio=Fraction(20, 63)),
        date(2022, 12, 20): ActionEvidence(
            "bonus", cum_close=755, price_adjustment=477 / 475,
            bonus_ratio=Fraction(2, 475), distribution_day=date(2023, 1, 12),
        ),
        date(2024, 6, 27): ActionEvidence(
            "bonus", cum_close=960, price_adjustment=626 / 625,
            bonus_ratio=Fraction(1, 625), distribution_day=date(2024, 7, 19),
        ),
    },
    "CLEO": {date(2025, 6, 10): ActionEvidence(
        "bonus", cum_close=1470, price_adjustment=2,
        bonus_ratio=Fraction(1), distribution_day=date(2025, 6, 26),
    )},
    "HMSP": {date(2016, 6, 14): ActionEvidence("split", Fraction(25))},
    "ICBP": {date(2016, 7, 27): ActionEvidence("split", Fraction(2))},
    "MDKA": {
        date(2018, 8, 15): ActionEvidence(
            "rights", cum_close=3150, price_adjustment=_rights_factor(3150, 6, 1, 2250),
            rights_ratio=Fraction(1, 6),
        ),
        date(2022, 4, 14): ActionEvidence(
            "rights", cum_close=5525, price_adjustment=_rights_factor(5525, 9401, 495, 2830),
            rights_ratio=Fraction(495, 9401),
        ),
    },
    "MSIN": {
        date(2020, 12, 29): ActionEvidence("split", Fraction(2)),
        date(2021, 1, 4): ActionEvidence("duplicate"),
        date(2024, 10, 7): ActionEvidence("split", Fraction(5)),
    },
    "PADI": {date(2026, 7, 9): ActionEvidence(
        "rights", rights_ratio=Fraction(1, 5), last_exercise_day=date(2026, 7, 27),
    )},
    "PTBA": {date(2017, 12, 14): ActionEvidence("split", Fraction(5))},
}

# Nominal per-share cash amounts from KSEI and BRI, keyed by regular ex-date.
# Use these for the matching dividend archive entries only.
VERIFIED_DIVIDENDS = {
    "BBRI": {
        date(2011, 5, 30): Decimal("70.04"),
        date(2012, 4, 27): Decimal("122.281732"),
        date(2013, 3, 27): Decimal("225.232"),
        date(2014, 4, 29): Decimal("257.3271"),
        date(2015, 3, 27): Decimal("294.801"),
        date(2016, 4, 1): Decimal("311.6613"),
        date(2017, 3, 23): Decimal("428.605497"),
        date(2018, 4, 2): Decimal("106.746871"),
        date(2019, 5, 24): Decimal("132.174233"),
        date(2020, 2, 27): Decimal("168.11"),
        date(2021, 4, 6): Decimal("98.905659443"),
    },
    "CLEO": {
        date(2021, 5, 31): Decimal("2.5"),
        date(2021, 12, 3): Decimal("2.5"),
        date(2022, 6, 10): Decimal("1"),
        date(2023, 6, 13): Decimal("1.65"),
        date(2024, 6, 10): Decimal("5.05"),
        date(2025, 6, 10): Decimal("5"),
    },
}

# CLEO's cash and bonus entitlements used the same record date. Cash is
# due on the existing shares; the bonus shares were distributed later.
CASH_DIVIDENDS_ON_PRE_BONUS_SHARES = {("BRPT", date(2024, 6, 27)), ("CLEO", date(2025, 6, 10))}

# Daily IDX close in rupiah and volume in shares. BBCA's Q1 2019 close
# comes from the annual report, which does not give that day's volume.
VERIFIED_QUOTES = {
    "PADI": {
        date(2026, 5, 18): (111, 340154600),
        date(2026, 5, 19): (99, 443432700),
        date(2026, 5, 20): (94, 638705000),
        date(2026, 6, 29): (65, 38267900),
        date(2026, 6, 30): (60, 89353700),
        date(2026, 7, 1): (77, 597134000),
        date(2026, 7, 2): (79, 806348300),
        date(2026, 7, 3): (89, 782533300),
        date(2026, 7, 6): (91, 842092700),
        date(2026, 7, 7): (87, 320563600),
        date(2026, 7, 8): (88, 503804400),
        date(2026, 7, 9): (76, 581393000),
    },
    "BBCA": {
        date(2019, 3, 29): (27750, None),
        date(2021, 10, 11): (36275, 9440200),
        date(2021, 10, 12): (36600, 18213400),
        date(2021, 10, 13): (7525, 210893300),
        date(2021, 10, 14): (7750, 138811900),
    },
    "BBRI": {
        date(2021, 9, 6): (3850, 171751300),
        date(2021, 9, 7): (3910, 127616300),
        date(2021, 9, 8): (3730, 228087900),
        date(2021, 9, 9): (3730, 306319600),
        date(2021, 9, 10): (3780, 177033000),
    },
    "CLEO": {
        date(2025, 6, 5): (1470, 10224800),
        date(2025, 6, 10): (760, 76563900),
        date(2025, 6, 11): (740, 15478600),
    },
    "MSIN": {
        date(2020, 12, 28): (378, 2855900),
        date(2020, 12, 29): (182, 4666500),
        date(2020, 12, 30): (179, 2068300),
        date(2021, 1, 4): (174, 1186600),
        date(2021, 1, 5): (174, 1422700),
        date(2021, 1, 6): (174, 920400),
        date(2024, 10, 2): (7000, 1050500),
        date(2024, 10, 3): (7350, 2177100),
        date(2024, 10, 4): (7500, 1930000),
        date(2024, 10, 7): (1500, 8784000),
        date(2024, 10, 8): (1475, 5599900),
    },
}
