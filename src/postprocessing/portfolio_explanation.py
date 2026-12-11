"""Portfolio-level explanations with computed metrics and descriptive stock notes.

Model output supplies prose only. Numeric values, units, tickers and material
data limitations come from the evaluated portfolio, never from the model.
"""
from __future__ import annotations

import json
import math
import re
from .explanation_language import METRIC_GUIDE, metric_example

EXPLANATION_VERSION = "portfolio_explanation_v2"
DISCLAIMER = "Kinerja historis bukan jaminan hasil mendatang atau batas kerugian."
OUTPUT_INSTRUCTIONS = """
Kembalikan hanya JSON dengan struktur ini:
{
  "summary": "Gambaran utama",
  "reasons": [{"topic": "id topik", "title": "Temuan", "explanation": "Makna hasil", "metric_ids": ["id metrik"]}],
  "risks": ["Risiko spesifik"],
  "stocks": [{"ticker": "kode saham", "description": "Karakter saham", "metric_explanations": [{"metric_id": "id metrik", "explanation": "Makna nilai"}]}],
  "conclusion": "Kesimpulan"
}
Gunakan setiap topik wajib, saham, dan metrik per saham tepat sekali. Isi metric_ids dengan 1–2 metrik
yang sesuai, atau tiga untuk perbandingan IHSG lengkap. Tiap alasan berisi satu temuan dalam 1–2 kalimat
(maksimal 40 kata). Jelaskan makna angka bagi pembaca. Aplikasi sudah menampilkan ilustrasi dan peringatan umum.
"""


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _metric(key, label, value, unit, meaning):
    value = _number(value)
    if value is None:
        return None
    guide = METRIC_GUIDE.get(key)
    return dict(id=key, label=guide[0] if guide else label, value=value, unit=unit,
                meaning=(guide[2] or meaning) if guide else meaning,
                full_name=guide[1] if guide else "", example=metric_example(key, value))


def explanation_metrics(context):
    """The percent unit always contains a fraction, including stock ROE/yield."""
    kin = context.get("kinerja_portofolio") or {}
    evaluation = context.get("penilaian_ga") or {}
    capital = context.get("modal") or {}
    stress = evaluation.get("stress") or {}
    portfolio_return = _number(stress.get("rata_rata_return_portofolio"))
    ihsg_return = _number(stress.get("rata_rata_return_ihsg"))
    has_stress_comparison = portfolio_return is not None and ihsg_return is not None
    stress_lag = _number(stress.get("rata_rata_ketertinggalan_ihsg"))
    correlation = kin.get("rata_korelasi")
    if correlation is None:
        correlation = evaluation.get("korelasi_absolut")
    return [metric for metric in (
        _metric("max_drawdown", "Penurunan terbesar · MDD", kin.get("max_drawdown"), "percent",
                "Besarnya penurunan nilai dari puncak ke titik terendah berikutnya dalam periode simulasi."),
        _metric("correlation", "Keterkaitan gerak · Korelasi absolut", correlation, "ratio",
                "Skala 0–1. Mendekati nol berarti hubungan linear pergerakan antarsaham secara historis lebih lemah."),
        _metric("sharpe", "Hasil dibandingkan fluktuasi · Sharpe", kin.get("sharpe_ratio"), "ratio",
                "Membandingkan selisih hasil terhadap tingkat bebas risiko dengan besarnya fluktuasi historis."),
        _metric("stock_exposure", "Porsi modal dalam saham", capital.get("persen_terpakai"), "percent",
                "Bagian dari modal acuan yang ditempatkan pada saham. Porsi yang besar membuat modal lebih terpapar perubahan harga saham."),
        _metric("volatility", "Fluktuasi tahunan · Volatilitas", kin.get("volatilitas_tahunan"), "percent",
                "Menggambarkan besarnya perubahan return historis; berbeda dari kerugian maksimum."),
        _metric("annual_return", "Return aritmetika tahunan historis", kin.get("return_tahunan_historis"), "percent",
                "Rata-rata return harian dikalikan 252 berdasarkan simulasi komposisi saat ini terhadap modal acuan."),
        _metric("fundamental", "Fundamental gabungan · Skor relatif", kin.get("skor_fundamental_0_1"), "ratio",
                "Skor gabungan valuasi, profitabilitas, utang, dan dividen yang dinormalisasi relatif terhadap kandidat pada analisis ini."),
        _metric("stress_portfolio_return", "Rata-rata return portofolio", portfolio_return if has_stress_comparison else None, "percent",
                "Rata-rata return simulasi portofolio pada periode penurunan IHSG yang diuji."),
        _metric("stress_ihsg_return", "Rata-rata return IHSG", ihsg_return if has_stress_comparison else None, "percent",
                "Rata-rata return Indeks Harga Saham Gabungan pada periode uji yang sama."),
        _metric("stress_return_gap", "Selisih return portofolio terhadap IHSG", (portfolio_return - ihsg_return) * 100 if has_stress_comparison else None, "percentage_point",
                "Selisih rata-rata return pada periode uji yang sama. Nilai negatif berarti portofolio tertinggal dari IHSG."),
        _metric("stress_loss", "Rata-rata kerugian saat pasar turun", stress.get("rata_rata_kerugian_absolut") if not has_stress_comparison else None, "percent",
                "Rata-rata kerugian komposisi pada periode penurunan IHSG yang diuji."),
        _metric("stress_lag", "Rata-rata ketertinggalan dari IHSG", stress_lag * 100 if not has_stress_comparison and stress_lag is not None else None, "percentage_point",
                "Besarnya ketertinggalan return terhadap IHSG pada periode penurunan pasar yang diuji, dihitung dalam poin persentase."),
        _metric("cvar", "Kerugian ekor skenario · CVaR", (context.get("uji_cvar") or {}).get("downside_cvar"), "percent",
                "Rata-rata kerugian pada bagian skenario historis dengan hasil paling buruk."),
        _metric("turnover", "Perubahan posisi · Turnover penilaian", evaluation.get("turnover_rate") if context.get("jenis_keputusan") == "rebalance" else None, "percent",
                "Besar perubahan posisi relatif terhadap modal pada penilaian GA."),
        _metric("transaction_costs", "Biaya transaksi eksekusi", capital.get("biaya_transaksi") if context.get("jenis_keputusan") == "rebalance" else None, "rupiah",
                "Biaya transaksi untuk perubahan posisi yang benar-benar dieksekusi pada snapshot ini."),
        _metric("dividend_yield", "Dividend yield tertimbang dana saham", _weighted_dividend(context), "percent",
                "Rata-rata dividend yield historis tiap saham, ditimbang menurut porsi dana saham yang tercakup."),
        _metric("momentum", "Momentum gabungan", evaluation.get("momentum_score") if (evaluation.get("komponen") or {}).get("bonus_momentum") else None, "ratio",
                "Sinyal tren historis saham yang ditimbang menurut alokasinya pada penilaian."),
    ) if metric is not None]


def _weighted_dividend(context):
    rows = context.get("emiten_terpilih") or []
    if not rows:
        return None
    values = [(_number(row.get("bobot")), _number((row.get("fundamental") or {}).get("dividend_yield_persen"))) for row in rows]
    if any(weight is None or value is None for weight, value in values):
        return None
    return sum(weight * value / 100 for weight, value in values)


def _formatted(value, digits=2):
    return f"{value:,.{digits}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def largest_stock_weights(rows):
    weights = [(row["ticker"], weight) for row in rows
               if (weight := _number(row.get("bobot_modal"))) is not None and weight > 0]
    return sorted(weights, key=lambda item: -item[1])[:2]


def stock_metric_reading(key, value, ticker="Saham ini"):
    """Value-specific readings when no model is available; no future disclaimer."""
    number = _formatted(value * 100 if key in {"roe", "dividend_yield"} else value)
    if key == "per":
        if value > 0:
            return f"Pada {ticker}, harga satu lembar saham setara {number} kali laba untuk satu lembar. Ini membantu membaca harga yang dibayar dibandingkan laba perusahaan."
        return f"Perbandingan harga dengan laba {ticker} tercatat {number} kali. Angka nol atau minus dibaca bersama kondisi laba perusahaan, berbeda dari perbandingan dengan laba positif."
    if key == "roe":
        return f"Angka {number}% membandingkan laba {ticker} dengan modal bersih perusahaan, yaitu harta setelah dikurangi seluruh kewajibannya. Ini membantu melihat kemampuan perusahaan menghasilkan laba."
    if key == "der":
        if value == 0:
            return f"Pada data {ticker}, utang yang diukur dalam perbandingan ini tercatat nol. Angka ini menjelaskan utang tersebut dibandingkan modal bersih perusahaan."
        if value > 0:
            relation = "lebih kecil" if value < 1 else "setara" if value == 1 else "lebih besar"
            return f"Angka {number} kali berarti utang {ticker} yang diukur {relation} daripada modal bersih perusahaan. Ini menunjukkan besarnya pendanaan dari utang dibandingkan modal perusahaan."
        return f"Perbandingan utang dan modal {ticker} tercatat {number} kali. Angka minus perlu dibaca bersama nilai utang dan modal bersihnya untuk memahami penyebabnya."
    if key == "dividend_yield":
        return (f"Dividen {ticker} yang tercatat setara {number}% dari harga saham acuan. Dividen adalah bagian laba yang dibagikan perusahaan kepada pemegang saham."
                if value > 0 else f"Pada data {ticker}, dividen dibandingkan harga saham tercatat {number}%. Tidak ada hasil dividen positif yang tercatat dalam angka ini.")
    if key == "eps":
        state = "laba" if value > 0 else "rugi" if value < 0 else "laba bersih nol"
        amount = _formatted(abs(value))
        return f"Setiap lembar saham {ticker} mewakili {state} perusahaan sebesar Rp{amount} pada periode data. Angka ini dipakai saat membandingkan harga saham dengan labanya."
    return f"Pada {ticker}, harga saham setara {number} kali nilai buku per lembar. Nilai buku adalah bagian modal bersih perusahaan untuk setiap lembar saham."


def stock_metrics(row):
    fundamental = row.get("fundamental") or {}
    metrics = []
    specifications = (
        ("per", "PER · Harga dibandingkan laba", "per_x", "multiple", 1),
        ("roe", "ROE · Laba terhadap modal", "roe_persen", "percent", .01),
        ("dividend_yield", "Dividend yield · Pendapatan dividen", "dividend_yield_persen", "percent", .01),
        ("der", "DER · Utang terhadap modal", "der_rasio", "multiple", 1),
        ("eps", "EPS · Laba per lembar", "eps_rupiah", "rupiah", 1),
        ("pbv", "PBV · Harga dibandingkan nilai buku", "pbv_x", "multiple", 1),
    )
    for key, label, field, unit, scale in specifications:
        value = _number(fundamental.get(field))
        if value is not None:
            reading = stock_metric_reading(key, value * scale, row.get("ticker", "Saham ini"))
            metric = _metric(key, label, value * scale, unit, reading)
            metric["meaning"] = reading
            metrics.append(metric)
    return metrics


def _limitations(context):
    notes = list(context.get("batasan_risiko") or [])
    if context.get("posisi_belum_tercakup"):
        notes.append("Sebagian posisi belum tercakup dalam perhitungan risiko; metrik belum mewakili seluruh kepemilikan.")
    if context.get("basis_keputusan_berbeda"):
        notes.append("Komposisi atau harga eksekusi berbeda dari keputusan awal; metrik menggambarkan komposisi akhir yang tercakup.")
    stress = (context.get("penilaian_ga") or {}).get("stress") or {}
    coverage = _number(stress.get("cakupan"))
    if coverage is not None and coverage < 1:
        notes.append("Data saat pasar turun belum lengkap untuk semua saham; bagian yang belum tercakup mengikuti asumsi gerak Indeks Harga Saham Gabungan (IHSG).")
    cvar = context.get("uji_cvar") or {}
    if _number(cvar.get("downside_cvar")) == 0 and not any("nol" in note and "ekor" in note for note in notes):
        notes.append("Rata-rata kerugian pada bagian simulasi terburuk tercatat nol; ini tidak berarti risiko kerugian tidak ada.")
    return list(dict.fromkeys(str(note) for note in notes if note))


def _portfolio_reason_reading(topic, metrics):
    """Read actual portfolio results when the provider is unavailable."""
    values = {metric["id"]: metric["value"] for metric in metrics}

    def number(key):
        return _formatted(values[key], 3).rstrip("0").rstrip(",")

    def percent(key):
        return _formatted(values[key] * 100) + "%"

    parts = []
    if topic == "performance":
        if "annual_return" in values:
            direction = "positif" if values["annual_return"] > 0 else "negatif" if values["annual_return"] < 0 else "nol"
            parts.append(f"Return aritmetika tahunan {percent('annual_return')} merangkum rata-rata hasil harian yang {direction} pada simulasi kombinasi ini.")
        if "sharpe" in values:
            value = values["sharpe"]
            if value > 0:
                parts.append(f"Sharpe Ratio {number('sharpe')} berarti tambahan hasil di atas tingkat bebas risiko setara {number('sharpe')} kali volatilitas pada skala tahunan yang sama.")
                parts.append("Tambahan hasil historisnya lebih besar daripada besarnya fluktuasi tahunan." if value > 1 else
                             "Tambahan hasil historisnya setara besarnya fluktuasi tahunan." if value == 1 else
                             "Tambahan hasil historisnya positif, tetapi lebih kecil daripada besarnya fluktuasi tahunan.")
            elif value < 0:
                parts.append(f"Sharpe Ratio {number('sharpe')} menunjukkan hasil kombinasi ini berada di bawah tingkat bebas risiko yang dipakai sebagai pembanding, meskipun return nominalnya perlu dilihat terpisah.")
            else:
                parts.append("Sharpe Ratio 0 menunjukkan tidak ada tambahan hasil di atas tingkat bebas risiko pada perhitungan ini.")
    elif topic == "price_risk":
        if "volatility" in values:
            parts.append(f"Volatilitas tahunan {percent('volatility')} mengukur sebaran return harian pada skala tahunan, termasuk saat nilai naik maupun turun.")
        if "max_drawdown" in values:
            parts.append(f"MDD (Maximum Drawdown) {percent('max_drawdown')} mengukur penurunan terbesar dari puncak ke titik terendah berikutnya.")
    elif topic == "diversification":
        value = values["correlation"]
        relation = ("berada di bawah 0,5, sehingga hubungan linear gerak harganya relatif lemah" if value < .5 else
                    "berada di atas 0,5, sehingga hubungan linear gerak harganya relatif kuat" if value > .5 else
                    "berada di tengah skala 0–1")
        parts.append(f"Korelasi absolut antarsaham {number('correlation')} {relation}. " +
                     ("Gerak saham dalam kombinasi ini lebih beragam, sehingga sumber perubahan nilainya lebih tersebar." if value < .5 else
                      "Gerak saham masih cukup berkaitan, sehingga menambah jumlah saham saja tidak otomatis banyak memperluas keragaman pergerakannya."))
    elif topic == "fundamentals":
        value = values["fundamental"]
        position = "lebih dekat ke ujung atas" if value > .5 else "lebih dekat ke ujung bawah" if value < .5 else "di tengah"
        parts.append(f"Skor fundamental gabungan {number('fundamental')} berada {position} skala 0–1 pada kelompok kandidat analisis ini. Harga, laba, utang, dan dividen tiap perusahaan masuk ke penilaian sesuai porsi sahamnya; saham dengan alokasi besar lebih memengaruhi karakter gabungan.")
    elif topic == "allocation":
        value = values["stock_exposure"]
        parts.append(f"Sebesar {percent('stock_exposure')} modal ditempatkan pada saham. " +
                     ("Sebagian besar modal ikut merasakan perubahan harga saham, sehingga alokasi saham menjadi sumber utama perubahan nilainya." if value > .5 else
                      "Setengah modal mengikuti perubahan harga saham, sementara sisanya berada di luar saham termasuk biaya." if value == .5 else
                      "Bagian modal di luar saham lebih besar daripada bagian dalam saham, termasuk biaya yang diperhitungkan. Pengaruh perubahan harga saham terhadap seluruh modal menjadi lebih terbatas."))
    elif topic == "market_stress":
        if "stress_return_gap" in values:
            def describe_return(key):
                value = values[key]
                if value == 0:
                    return "tidak berubah"
                direction = "turun" if value < 0 else "naik"
                return f"{direction} {_formatted(abs(value) * 100)}%"

            gap = round(values["stress_return_gap"], 2)
            comparison = "hasil keduanya setara pada pembulatan ini"
            if gap:
                direction = "tertinggal" if gap < 0 else "unggul"
                comparison = f"portofolio {direction} {_formatted(abs(gap))} poin persentase"
            return (f"Pada periode penurunan yang diuji, portofolio rata-rata {describe_return('stress_portfolio_return')}, "
                    f"sementara Indeks Harga Saham Gabungan (IHSG) {describe_return('stress_ihsg_return')}. "
                    f"Secara rata-rata, {comparison}.")
        if "stress_loss" in values:
            parts.append(f"Pada periode pasar turun yang diuji, rata-rata kerugian kombinasi ini {percent('stress_loss')}. Angka ini menunjukkan tekanan yang dialami gabungan saham saat kondisi pasar melemah.")
        if "stress_lag" in values:
            value = values["stress_lag"]
            if value > 0:
                parts.append(f"Hasilnya tertinggal {number('stress_lag')} poin persentase dari Indeks Harga Saham Gabungan (IHSG), sehingga penurunan relatif terhadap pasar ikut menjadi pertimbangan.")
            elif value < 0:
                parts.append(f"Selisih ketertinggalan terhadap Indeks Harga Saham Gabungan (IHSG) {number('stress_lag')} poin persentase berarti hasilnya justru berada di atas pembanding tersebut pada periode yang diuji.")
            else:
                parts.append("Ketertinggalan dari Indeks Harga Saham Gabungan (IHSG) tercatat 0 poin persentase pada perhitungan ini.")
    elif topic == "tail_risk":
        value = values["cvar"]
        parts.append(f"CVaR (Conditional Value at Risk) {percent('cvar')} berarti rata-rata kerugian bagian skenario terburuk terbaca sebesar itu dalam perhitungan ini. " +
                     ("Ukuran ini menambah gambaran tekanan pada hasil simulasi yang paling lemah, di samping return rata-ratanya." if value > 0 else
                      "Pada sampel yang diuji, ukuran rata-rata kerugian tersebut berada di nol."))
    elif topic == "dividend_income":
        value = values["dividend_yield"]
        parts.append(f"Dividend yield gabungan {percent('dividend_yield')} memperhitungkan porsi dana tiap saham. " +
                     ("Dividen yang tercatat memberi sumber hasil tambahan di luar perubahan harga; pengaruhnya pada gabungan lebih besar jika alokasi saham pembagi dividen juga besar." if value > 0 else
                      "Pada data ini belum ada hasil dividen positif yang tercatat dalam gabungan, sehingga sumber hasil yang terlihat terutama berasal dari perubahan harga."))
    elif topic == "rebalance":
        if "turnover" in values:
            parts.append(f"Turnover {percent('turnover')} menunjukkan nilai perubahan posisi relatif terhadap modal pada penilaian. " +
                         ("Penyesuaian ini melibatkan perubahan isi portofolio yang perlu dibaca bersama biaya transaksinya." if values["turnover"] > 0 else
                          "Tidak ada perubahan posisi yang terukur pada komponen penilaian ini."))
        if "transaction_costs" in values:
            parts.append(f"Biaya transaksi aktual Rp{_formatted(values['transaction_costs'])} " +
                         ("mengurangi dana yang tersisa setelah perubahan posisi dieksekusi." if values["transaction_costs"] > 0 else
                          "berarti tidak ada pengurangan dana dari biaya yang tercatat pada hasil ini."))
    elif topic == "momentum":
        value = values["momentum"]
        direction = "positif" if value > 0 else "negatif" if value < 0 else "netral"
        parts.append(f"Momentum gabungan {number('momentum')} menunjukkan arah sinyal {direction} pada periode penilaian. Pengaruh tren tiap saham sudah digabungkan sesuai alokasinya, sehingga saham dengan porsi besar lebih membentuk arah sinyal portofolio.")
    return " ".join(parts)


def required_reason_topics(context, metrics=None):
    """Cover available dimensions and interpret their actual results in fallback."""
    metrics = explanation_metrics(context) if metrics is None else metrics
    available = {metric["id"] for metric in metrics}
    components = (context.get("penilaian_ga") or {}).get("komponen") or {}
    definitions = (
        ("performance", "Return dan Sharpe Ratio", ["annual_return", "sharpe"], ["sharpe_ratio", "reward_return_nav", "kontribusi_upside"]),
        ("price_risk", "Fluktuasi dan penurunan terbesar", ["volatility", "max_drawdown"], ["penalti_max_drawdown", "penalti_volatilitas"]),
        ("diversification", "Hubungan pergerakan antarsaham", ["correlation"], ["penalti_korelasi"]),
        ("fundamentals", "Fundamental gabungan portofolio", ["fundamental"], ["bonus_fundamental"]),
        ("allocation", "Pembagian modal dan ruang kas", ["stock_exposure"], []),
        ("market_stress", "Respons pada pasar yang turun", ["stress_portfolio_return", "stress_ihsg_return", "stress_return_gap", "stress_loss", "stress_lag"], ["penalti_max_drawdown"]),
        ("tail_risk", "Hasil skenario paling lemah", ["cvar"], ["penalti_cvar"]),
        ("dividend_income", "Pendapatan dividen gabungan", ["dividend_yield"], ["bonus_dividen"]),
        ("rebalance", "Perubahan posisi dan biaya", ["turnover", "transaction_costs"], ["penalti_turnover", "utility_rebalance"]),
        ("momentum", "Arah harga saham belakangan", ["momentum"], ["bonus_momentum"]),
    )
    topics = []
    for key, title, keys, terms in definitions:
        references = [key for key in keys if key in available]
        if references:
            topics.append(dict(topic=key, title=title, explanation=_portfolio_reason_reading(key, metrics), metric_ids=references,
                               role="scored" if any(components.get(term) for term in terms) else "descriptive"))
    return topics

def build_portfolio_explanation(context):
    """Deterministic fallback and the authoritative numeric envelope for LLM prose."""
    metrics = explanation_metrics(context)
    topics = required_reason_topics(context, metrics)
    reasons = [{key: topic[key] for key in ("topic", "title", "explanation", "metric_ids")} for topic in topics]
    stocks = []
    for row in context.get("emiten_terpilih") or []:
        stocks.append(dict(
            ticker=row["ticker"], weight=_number(row.get("bobot_modal")),
            description="Bagian modal menunjukkan berapa banyak dana yang berada pada saham ini. Angka di bawah membantu mengenali harga, laba, dan kondisi perusahaan sesuai data yang tersedia.",
            watchout="",
            metrics=stock_metrics(row),
        ))
    risks = ["Harga beberapa saham dapat turun bersama ketika pasar melemah, sehingga membagi dana ke beberapa saham tetap memiliki risiko kerugian."]
    capital = context.get("modal") or {}
    exposure = _number(capital.get("persen_terpakai"))
    if exposure is not None and exposure >= .95:
        risks.append("Hampir seluruh modal acuan ditempatkan pada saham, sehingga ruang kas untuk meredam perubahan nilainya terbatas.")
    weights = largest_stock_weights(context.get("emiten_terpilih") or [])
    if weights and weights[0][1] >= .25 and not context.get("posisi_belum_tercakup"):
        ticker, weight = weights[0]
        if len(weights) == 2:
            other, other_weight = weights[1]
            gap = round((weight - other_weight) * 100, 2)
            comparison = ("Bobot keduanya hampir sama dengan selisih" if 0 < gap <= 2 else "Selisih bobotnya")
            risks.append(f"Bobot saham {ticker} {_formatted(weight * 100)}% dari modal acuan dan saham {other} "
                         f"{_formatted(other_weight * 100)}%. {comparison} {_formatted(gap)} poin persentase.")
        else:
            risks.append(f"Bobot saham {ticker} {_formatted(weight * 100)}% dari modal acuan, sehingga perubahan harganya dapat memengaruhi nilai portofolio.")
    if not stocks:
        risks = ["Tidak ada alokasi saham yang tercakup pada hasil ini; metrik saham tidak dapat menjelaskan risiko seluruh kepemilikan."]
    profile = context.get("profil_risiko")
    profile_label = getattr(profile, "value", profile) or "yang digunakan"
    return dict(
        version=EXPLANATION_VERSION,
        summary=f"Gabungan saham dan pembagian dana ini dihitung untuk profil risiko {profile_label}. Poin di bawah membantu Anda memahami hasil simulasi, naik-turun nilainya, dan kondisi perusahaan di dalamnya.",
        reasons=reasons, risks=risks, limitations=_limitations(context),
        portfolio_metrics=metrics, stocks=stocks,
        conclusion="Lihat hasil simulasi bersama besar penurunannya dan pembagian dana ke setiap saham. Kemampuan perusahaan menghasilkan laba, utang, serta dividen membantu melengkapi gambaran isi portofolio ini.",
        disclaimer=DISCLAIMER, period=context.get("periode_metrik_historis"),
        as_of=context.get("tanggal_harga_keputusan") or context.get("tanggal_acuan"),
        basis=context.get("basis_metrik"),
    )


def parse_portfolio_explanation(text, context):
    """Validate data references and attach numbers without policing prose length."""
    if not isinstance(text, str) or not text.strip():
        return None, ["Respons penjelasan kosong; kembalikan objek JSON sesuai format."]
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    try:
        data = json.loads(cleaned)
    except (TypeError, ValueError):
        return None, ["Respons harus berupa objek JSON yang valid, tanpa teks di luar objek."]
    base = build_portfolio_explanation(context)
    try:
        if not isinstance(data, dict) or set(data) != {"summary", "reasons", "risks", "stocks", "conclusion"}:
            raise ValueError("Gunakan tepat field summary, reasons, risks, stocks, conclusion.")

        def prose(value):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Setiap teks penjelasan harus berupa string yang terisi.")
            if re.search(r"\[\[.*?\]\]", value):
                raise ValueError("Jangan tampilkan penanda internal.")
            return value.strip()

        base["summary"] = prose(data["summary"])
        base["conclusion"] = prose(data["conclusion"])
        topics = required_reason_topics(context, base["portfolio_metrics"])
        by_topic = {topic["topic"]: topic for topic in topics}
        if not isinstance(data["reasons"], list) or len(data["reasons"]) != len(topics):
            raise ValueError(f"reasons harus membahas seluruh {len(topics)} required_reason_topics tepat sekali.")
        reasons = []
        seen_topics = set()
        for reason in data["reasons"]:
            if not isinstance(reason, dict) or set(reason) != {"topic", "title", "explanation", "metric_ids"}:
                raise ValueError("Setiap reason berisi topic, title, explanation, metric_ids.")
            topic = reason["topic"]
            if not isinstance(topic, str) or topic not in by_topic or topic in seen_topics:
                raise ValueError("Gunakan setiap required_reason_topics tepat satu kali.")
            references = reason["metric_ids"]
            expected_ids = by_topic[topic]["metric_ids"]
            limit = 3 if topic == "market_stress" else 2
            if (not isinstance(references, list) or len(references) > limit
                    or not references
                    or any(not isinstance(key, str) or key not in expected_ids for key in references)):
                raise ValueError(f"metric_ids harus merujuk 1–{limit} metrik pada topiknya.")
            if topic == "market_stress":
                references = expected_ids
            reasons.append(dict(topic=topic, title=prose(reason["title"]), explanation=prose(reason["explanation"]), metric_ids=list(dict.fromkeys(references))))
            seen_topics.add(topic)
        if not isinstance(data["risks"], list):
            raise ValueError("risks harus berupa daftar catatan risiko.")
        risks = [prose(risk) for risk in data["risks"]]
        if not isinstance(data["stocks"], list):
            raise ValueError("stocks harus berupa daftar saham dari data.")
        by_ticker = {row["ticker"]: row for row in base["stocks"]}
        seen = set()
        for stock in data["stocks"]:
            if not isinstance(stock, dict) or set(stock) != {"ticker", "description", "metric_explanations"}:
                raise ValueError("Setiap stock berisi ticker, description, metric_explanations.")
            ticker = stock["ticker"]
            if not isinstance(ticker, str) or ticker not in by_ticker or ticker in seen:
                raise ValueError("Gunakan setiap kode saham dari data tepat satu kali.")
            description = prose(stock["description"])
            readings = stock["metric_explanations"]
            authoritative = {metric["id"]: metric for metric in by_ticker[ticker]["metrics"]}
            if not isinstance(readings, list) or len(readings) != len(authoritative):
                raise ValueError(f"Jelaskan seluruh {len(authoritative)} metrik yang tersedia untuk {ticker}.")
            seen_metrics = set()
            for reading in readings:
                if not isinstance(reading, dict) or set(reading) != {"metric_id", "explanation"}:
                    raise ValueError("Setiap metric_explanations berisi metric_id dan explanation.")
                key = reading["metric_id"]
                if not isinstance(key, str) or key not in authoritative or key in seen_metrics:
                    raise ValueError("Gunakan setiap id metrik saham yang tersedia tepat satu kali.")
                interpretation = prose(reading["explanation"])
                authoritative[key]["meaning"] = interpretation
                seen_metrics.add(key)
            by_ticker[ticker].update(description=description)
            seen.add(ticker)
        if seen != set(by_ticker):
            raise ValueError("Sertakan catatan untuk seluruh saham pada data.")
        order = {topic["topic"]: index for index, topic in enumerate(topics)}
        reasons.sort(key=lambda reason: order[reason["topic"]])
        base.update(reasons=reasons, risks=risks)
    except ValueError as exc:
        return None, [str(exc)]
    return base, []


def recover_portfolio_explanation(text, context):
    """Keep usable LLM prose after schema repair fails; never insert template prose."""
    try:
        data = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I))
    except (TypeError, ValueError, AttributeError):
        return None
    if not isinstance(data, dict):
        return None

    def prose(value):
        return value.strip() if isinstance(value, str) else ""

    base = build_portfolio_explanation(context)
    base.update(summary=prose(data.get("summary")), conclusion=prose(data.get("conclusion")), reasons=[], risks=[])
    topics = {topic["topic"]: topic for topic in required_reason_topics(context, base["portfolio_metrics"])}
    metric_ids = {metric["id"] for metric in base["portfolio_metrics"]}
    for reason in data.get("reasons", []) if isinstance(data.get("reasons"), list) else []:
        if not isinstance(reason, dict):
            continue
        body = prose(reason.get("explanation"))
        if not body:
            continue
        topic = reason.get("topic") if isinstance(reason.get("topic"), str) else ""
        known = topics.get(topic)
        references = reason.get("metric_ids")
        references = [key for key in references if isinstance(key, str) and key in metric_ids] if isinstance(references, list) else []
        if topic == "market_stress" and known:
            references = known["metric_ids"]
        base["reasons"].append(dict(topic=topic, title=prose(reason.get("title")) or (known["title"] if known else "Pertimbangan portofolio"),
                                    explanation=body, metric_ids=list(dict.fromkeys(references))))
    risks = data.get("risks")
    if isinstance(risks, list):
        base["risks"] = list(dict.fromkeys(cleaned for risk in risks if (cleaned := prose(risk))))

    by_ticker = {stock["ticker"]: stock for stock in base["stocks"]}
    for stock in base["stocks"]:
        stock.update(description="", watchout="")
        for metric in stock["metrics"]:
            metric["meaning"] = ""
    for stock in data.get("stocks", []) if isinstance(data.get("stocks"), list) else []:
        if not isinstance(stock, dict) or not isinstance(stock.get("ticker"), str):
            continue
        ticker = stock["ticker"].strip().upper()
        if ticker not in by_ticker:
            continue
        target = by_ticker[ticker]
        target["description"] = prose(stock.get("description"))
        readings = stock.get("metric_explanations")
        if isinstance(readings, list):
            authoritative = {metric["id"]: metric for metric in target["metrics"]}
            for reading in readings:
                if not isinstance(reading, dict) or not isinstance(reading.get("metric_id"), str):
                    continue
                key = reading["metric_id"]
                if key in authoritative:
                    authoritative[key]["meaning"] = prose(reading.get("explanation"))
    has_prose = (base["summary"] or base["conclusion"] or base["reasons"] or base["risks"]
                 or any(stock["description"] or any(metric["meaning"] for metric in stock["metrics"]) for stock in base["stocks"]))
    return base if has_prose else None


def unstructured_llm_prose(text):
    """Display provider prose when it did not follow the requested JSON shape."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    try:
        data = json.loads(cleaned)
    except (TypeError, ValueError):
        return cleaned
    parts = []
    prose_keys = {"summary", "title", "explanation", "description", "conclusion", "text", "content", "narrative", "message", "risks"}

    def collect(value, include_text=False):
        if isinstance(value, str) and include_text:
            body = value.strip()
            if body:
                parts.append(body)
        elif isinstance(value, dict):
            for key, item in value.items():
                collect(item, key in prose_keys)
        elif isinstance(value, list):
            for item in value:
                collect(item, include_text)

    collect(data, isinstance(data, (str, list)))
    return "\n\n".join(dict.fromkeys(parts))


def render_explanation_text(explanation):
    """Keep the existing text API/database field useful for older clients."""
    sections = [explanation["summary"], "Pertimbangan kombinasi portofolio"]
    by_id = {metric["id"]: metric for metric in explanation["portfolio_metrics"]}
    for reason in explanation["reasons"]:
        values = []
        for key in reason["metric_ids"]:
            metric = by_id[key]
            value = metric["value"] * 100 if metric["unit"] == "percent" else metric["value"]
            suffix = "%" if metric["unit"] == "percent" else " poin persentase" if metric["unit"] == "percentage_point" else ""
            values.append(f"{metric['label']} {value:.3f}{suffix}".replace(".", ","))
        evidence = " (" + "; ".join(values) + ")" if values else ""
        sections.append(f"- {reason['title']}{evidence}: {reason['explanation']}")
        if reason.get("topic") == "performance" and (example := by_id.get("sharpe", {}).get("example")):
            sections.append(example)
    sections.extend(["Kesimpulan", explanation["conclusion"], "Catatan dan batasan", *[f"- {risk}" for risk in explanation["risks"]]])
    if explanation["limitations"]:
        sections.extend(["Cakupan data", *[f"- {note}" for note in explanation["limitations"]]])
    sections.append(explanation["disclaimer"])
    return "\n\n".join(sections)
