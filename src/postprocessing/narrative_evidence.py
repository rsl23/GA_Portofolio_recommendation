"""Deterministic facts about the evaluated portfolio and its fitness."""
import math

import numpy as np


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


COMPONENT_LABELS = {
    "sharpe_ratio": "Sharpe penilaian",
    "sortino_ratio": "Sortino penilaian",
    "penalti_max_drawdown": "penalti risiko historis",
    "penalti_bukti_hilang": "penalti kekurangan bukti stress",
    "penalti_korelasi": "penalti korelasi absolut antar saham",
    "bonus_fundamental": "bonus fundamental",
    "bonus_dividen": "bonus dividen",
    "bonus_momentum": "bonus momentum",
    "penalti_turnover": "penalti turnover",
    "utility_rebalance": "penyesuaian sinyal rebalance",
    "reward_return_nav": "kontribusi return modal",
    "penalti_cvar": "penalti CVaR",
    "kontribusi_upside": "kontribusi upside terhadap volatilitas IHSG",
    "penalti_volatilitas": "penalti volatilitas relatif terhadap IHSG",
    "penalti_budget": "penalti budget",
    "penalti_diversifikasi": "penalti jumlah saham",
}


def fitness_breakdown(candidate, config):
    """Expose additive terms only when they reproduce the actual objective."""
    total = _finite(getattr(candidate, "fitness", None))
    result = {"fitness_dilaporkan": total, "komponen": {}, "koefisien": {}}
    if (config is None or total is None or getattr(candidate, "risk_component", None) is None
            or config.fitness_mode == "decision_aware"
            or (config.is_rebalance and config.rebalance_model == "guarded_v1"
                and config.fitness_policy != "legacy_cvar_v1")):
        return result

    terms = {
        f"{config.fitness_ratio}_ratio": config.sharpe_weight * candidate.risk_adjusted_fitness_value,
        "penalti_max_drawdown": -config.lambda_mdd * candidate.risk_component,
        "penalti_bukti_hilang": -candidate.market_stress_missing_penalty,
        "penalti_korelasi": -config.correlation_penalty * candidate.avg_correlation,
        "bonus_fundamental": config.fundamental_bonus * candidate.skor_fundamental,
        "bonus_dividen": candidate.dividend_bonus,
        "bonus_momentum": config.momentum_bonus * candidate.momentum_score,
        "penalti_turnover": -config.turnover_penalty_beta * candidate.turnover_rate,
        "utility_rebalance": config.rebalance_utility_weight * candidate.rebalance_utility,
        "reward_return_nav": (config.cash_return_weight * candidate.roi_annual
                              if config.allow_cash and config.fitness_mode != "baseline" else 0.0),
        "penalti_cvar": -(candidate.fitness_diagnostics or {}).get("cvar_penalty", 0.0),
        "penalti_budget": 0.0 if candidate.budget_ok else -config.death_penalty,
        "penalti_diversifikasi": 0.0 if candidate.diversification_ok else -config.death_penalty,
    }
    if hasattr(candidate, "upside_signal") and candidate.profile_metrics:
        from src.gaengine.composition_v2_experiment import ADAPTIVE_VOLATILITY_PENALTY, uses_adaptive_conservative

        metrics = candidate.profile_metrics
        terms["kontribusi_upside"] = metrics["limits"]["upside_coefficient"] * candidate.upside_signal
        if uses_adaptive_conservative(config):
            terms["penalti_volatilitas"] = -ADAPTIVE_VOLATILITY_PENALTY * metrics["volatility_ratio"]
    terms = {key: _finite(value) for key, value in terms.items()}
    if any(value is None for value in terms.values()):
        return result
    reconstructed = math.fsum(terms.values())
    if math.isclose(reconstructed, total, rel_tol=1e-9, abs_tol=1e-9):
        result.update(komponen=terms, jumlah_komponen=reconstructed, koefisien={
            "lambda_mdd": config.lambda_mdd,
            "gamma_korelasi": config.correlation_penalty,
            "alpha_fundamental": config.fundamental_bonus,
            "bobot_sharpe": config.sharpe_weight,
        })
    return result


def _score_sharpe(candidate, config, allocations):
    """Use the same daily series and risk-free hurdle as the search score."""
    active = allocations > 0
    if not active.any() or config.budget <= 0 or not hasattr(candidate, "score_sharpe"):
        return {}
    invested = float(allocations.sum())
    baseline = config.fitness_mode == "baseline"
    cash_adjusted = config.allow_cash and not baseline
    basket = baseline or (cash_adjusted and config.lookthrough_stock_risk)
    weights = allocations[active] / (invested if basket else config.budget)
    daily = (config.data.returns[active] * weights[:, None]).sum(axis=0)
    daily = daily[np.isfinite(daily)]
    if not daily.size:
        return {}
    hurdle = config.risk_free_rate * (invested / config.budget if cash_adjusted and not basket else 1.0)
    annual_return = float(daily.mean() * 252.0)
    volatility = float(daily.std() * math.sqrt(252.0))
    return {
        "nilai": _finite(candidate.score_sharpe),
        "nilai_untuk_fitness": (_finite(candidate.sharpe_fitness_value)
                                if config.fitness_ratio == "sharpe" else None),
        "rasio_fitness": config.fitness_ratio,
        "sortino_penilaian": _finite(getattr(candidate, "score_sortino", None)),
        "skala_sortino_atan": config.sortino_atan_scale,
        "skala_sortino_clip": config.sortino_clip_scale,
        "skala_tanh": config.sharpe_tanh_scale,
        "skala_atan": config.sharpe_atan_scale,
        "skala_clip": config.sharpe_clip_scale,
        "basis": ("keranjang saham" if basket else
                  "seluruh modal dengan ambang bebas risiko disesuaikan ke dana saham" if cash_adjusted else
                  "seluruh modal dengan ambang bebas risiko penuh"),
        "return_tahunan": annual_return,
        "ambang_bebas_risiko": hurdle,
        "excess_return": annual_return - hurdle,
        "volatilitas_tahunan": volatility,
    }


def _stress_details(candidate, config, allocations):
    evidence = config.data.market_stress
    if evidence is None or candidate.market_stress_coverage is None:
        return {}
    scored = evidence.evaluate(allocations / config.budget, include_details=True)
    events = [{
        "start": str(event.get("start") or "tidak tersedia"),
        "end": str(event.get("end") or "tidak tersedia"),
        "return_ihsg": float(event["market_return"]), "return_model": simulated,
        "kerugian_absolut": absolute, "ketertinggalan_ihsg": relative,
        "memakai_asumsi_ihsg": missing > 0,
    } for event, simulated, absolute, relative, missing in zip(
        evidence.events, scored["event_returns_for_scoring"], scored.get("absolute_losses", ()),
        scored.get("relative_losses", ()), scored.get("missing_exposure_by_event", ()),
    )]
    # Signed averages describe relative performance, including episodes where the portfolio outperformed.
    portfolio_return = float(np.mean([event["return_model"] for event in events])) if events else None
    ihsg_return = float(np.mean([event["return_ihsg"] for event in events])) if events else None
    return {
        "risiko": scored["risk"],
        "cakupan": scored["evidence_coverage"],
        "penalti_bukti_hilang": candidate.market_stress_missing_penalty,
        "mdd_untuk_skor": candidate.mdd_risk_score,
        "bobot_mdd": config.mdd_residual_weight if events else 1.0,
        "arsip_terakhir": str(evidence.history_end) if evidence.history_end is not None else None,
        "event": events,
        "rata_rata_return_portofolio": portfolio_return,
        "rata_rata_return_ihsg": ihsg_return,
        "rata_rata_kerugian_absolut": float(np.mean(scored["absolute_losses"])) if events else None,
        "rata_rata_ketertinggalan_ihsg": float(np.mean(scored["relative_losses"])) if events else None,
    }


def _metrics(candidate, config):
    allocations = candidate.lots * config.data.prices_per_lot
    weights = allocations / config.budget
    daily = weights @ config.data.returns
    daily = daily[np.isfinite(daily)]
    return {
        "fitness": _finite(candidate.fitness),
        "sharpe_portofolio": _finite(candidate.sharpe_ratio),
        "volatilitas_modal_tahunan": _finite(np.std(daily) * np.sqrt(252)) if daily.size else None,
        "return_aritmetika_modal_tahunan": _finite(np.mean(daily) * 252) if daily.size else None,
        "mdd_modal": _finite(candidate.max_drawdown),
        "jumlah_saham": int(candidate.n_active),
        "nilai_saham_harga_keputusan": _finite(candidate.cost),
        "sharpe_penilaian": _score_sharpe(candidate, config, allocations),
        "komponen": fitness_breakdown(candidate, config)["komponen"],
        "stress": _stress_details(candidate, config, allocations),
        "cvar_downside": _finite((candidate.fitness_diagnostics or {}).get("downside_cvar")),
        "risiko_historis": _finite(candidate.risk_component),
        "mdd_untuk_skor": _finite(getattr(candidate, "mdd_risk_score", None)),
        "korelasi_absolut": _finite(candidate.avg_correlation),
        "skor_fundamental": _finite(candidate.skor_fundamental),
        "turnover_rate": _finite(candidate.turnover_rate),
        "momentum_score": _finite(getattr(candidate, "momentum_score", None)),
        "rebalance_signal": _finite(candidate.rebalance_utility),
        "volatility_ratio": _finite((candidate.profile_metrics or {}).get("volatility_ratio")),
    }


def describe_selection(solution, config):
    if (config is None or getattr(config, "data", None) is None
            or getattr(solution, "lots", None) is None or config.budget <= 0):
        return {}
    return _metrics(solution, config)


def risk_notes(solution, config):
    """Short investor-facing limitations, also usable with the template fallback."""
    notes = []
    diagnostics = getattr(solution, "fitness_diagnostics", None) or {}
    if diagnostics.get("policy") == "legacy_cvar_v1":
        count = diagnostics.get("scenario_count")
        horizon = diagnostics.get("horizon_days", getattr(config, "forecast_horizon_days", None))
        if count is not None:
            notes.append(f"Pengujian kerugian memakai {count} skenario historis masing-masing {horizon} sesi.")
        if diagnostics.get("downside_cvar") == 0:
            notes.append("Rata-rata kerugian pada ekor skenario bernilai nol pada sampel historis; ini tidak berarti peluang rugi nol.")
    evidence = getattr(getattr(config, "data", None), "market_stress", None)
    if evidence is not None:
        if evidence.history_end is not None and evidence.history_end < evidence.as_of:
            notes.append(f"Arsip pengujian tekanan pasar tersedia hingga {evidence.history_end}, "
                         f"lebih awal dari tanggal penilaian {evidence.as_of}.")
        coverage = getattr(solution, "market_stress_coverage", None)
        if coverage is not None and coverage < 1:
            notes.append(f"Cakupan bukti historis saham {coverage:.1%}; bagian yang belum terbukti tetap memiliki ketidakpastian.")
    return notes
