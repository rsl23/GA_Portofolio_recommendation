"""Portfolio-level explanations with computed metrics and descriptive stock notes.

Model output supplies prose only. Numeric values, units, tickers and material
data limitations come from the evaluated portfolio, never from the model.
"""
from __future__ import annotations

import json
import math
import re

EXPLANATION_VERSION = "portfolio_explanation_v2"
DISCLAIMER = "Kinerja historis bukan jaminan hasil mendatang atau batas kerugian."
OUTPUT_INSTRUCTIONS = """
Kembalikan hanya objek JSON, tanpa Markdown, dengan bentuk berikut:
{
  "summary": "Ringkasan kombinasi dan kompromi utamanya, maksimal 45 kata",
  "reasons": [
    {"topic": "id dari required_reason_topics", "title": "Judul maksimal 7 kata", "explanation": "Arti nilai aktual dan kaitannya dengan kombinasi ini, maksimal 45 kata", "metric_ids": ["id metrik portofolio pada topik ini"]}
  ],
  "risks": ["Risiko utama yang spesifik terhadap kombinasi ini, maksimal 30 kata per poin"],
  "stocks": [
    {"ticker": "kode saham dari data", "description": "Hubungkan karakter finansial aktual saham ini, maksimal 35 kata", "metric_explanations": [{"metric_id": "id metrik saham ini", "explanation": "Interpretasi khusus nilai aktualnya dan hubungannya dengan data perusahaan, maksimal 35 kata"}]}
  ],
  "conclusion": "Kesimpulan tentang manfaat dan kompromi kombinasi, maksimal 40 kata"
}
Bahas SETIAP required_reason_topics tepat satu kali dalam reasons, sesuai urutan data.
Jumlah poin mengikuti topik yang tersedia (biasanya 5–8, maksimal 10), jangan hanya membahas Sharpe dan korelasi.
Setiap reason merujuk 1–2 metric_ids pada topiknya; jangan membuat id atau topik baru.
Role scored berarti ada bukti komponen penilaian aktif; role descriptive hanya menjelaskan hasil atau alokasi.
Jangan menyebut metrik descriptive sebagai penyebab kenaikan fitness.
Isi risks dengan 1–3 risiko spesifik, tanpa mengulang sangkalan umum. Seluruh risks hanya ditampilkan di bagian akhir.
Isi stocks untuk setiap saham pada data; isi metric_explanations untuk SETIAP metrik pada saham tersebut tepat sekali.
Interpretasi metrik harus membaca NILAI aktual dan menghubungkannya dengan laba, ekuitas, harga, atau metrik lain yang tersedia.
Contoh: PER besar bersama EPS kecil menjelaskan harga yang besar relatif terhadap laba per lembar saat ini;
ROE menjelaskan laba relatif terhadap ekuitas; DER nol menjelaskan rasio utang tercatat nol pada data, tanpa mengklaim semua kewajiban tidak ada.
Hindari definisi generik yang sama untuk semua emiten dan kalimat yang hanya mengulang angka tanpa arti.
Jangan memasukkan disclaimer, nasihat kehati-hatian umum, atau kalimat 'bukan jaminan hasil' di summary, reasons, stocks, atau conclusion.
Satu disclaimer umum dan batasan data ditambahkan aplikasi di bagian paling bawah.
Angka dan satuan tetap ditambahkan backend. Boleh merujuk angka yang diberikan; jangan menghitung angka baru atau membuat proyeksi.
Jangan menambah field. Bila tidak ada saham atau topik, gunakan daftar kosong yang sesuai.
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
    return dict(id=key, label=label, value=value, unit=unit, meaning=meaning)


def explanation_metrics(context):
    """The percent unit always contains a fraction, including stock ROE/yield."""
    kin = context.get("kinerja_portofolio") or {}
    evaluation = context.get("penilaian_ga") or {}
    capital = context.get("modal") or {}
    stress_lag = _number((evaluation.get("stress") or {}).get("rata_rata_ketertinggalan_ihsg"))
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
        _metric("stress_loss", "Rata-rata kerugian saat pasar turun", (evaluation.get("stress") or {}).get("rata_rata_kerugian_absolut"), "percent",
                "Rata-rata kerugian komposisi pada periode penurunan IHSG yang diuji."),
        _metric("stress_lag", "Rata-rata ketertinggalan dari IHSG", stress_lag * 100 if stress_lag is not None else None, "percentage_point",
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


def stock_metric_reading(key, value, ticker="Saham ini"):
    """Value-specific readings when no model is available; no future disclaimer."""
    number = _formatted(value * 100 if key in {"roe", "dividend_yield"} else value)
    if key == "per":
        if value > 0:
            return f"Pada {ticker}, harga per lembar setara {number} kali laba per lembar saat ini. Rasio ini menghubungkan harga yang dibayar dengan kemampuan perusahaan menghasilkan laba."
        return f"PER {ticker} tercatat {number} kali. Nilai nol atau negatif membuat perbandingan harga terhadap laba positif tidak dapat digunakan dengan cara biasa."
    if key == "roe":
        return f"ROE {ticker} sebesar {number}% menyatakan rasio laba terhadap ekuitas perusahaan. Besarnya rasio ini menjelaskan laba yang dihasilkan relatif terhadap modal pemegang saham pada periode data."
    if key == "der":
        if value == 0:
            return f"DER {ticker} tercatat nol pada data ini: komponen utang yang diukur dalam rasio tersebut bernilai nol relatif terhadap ekuitas."
        if value > 0:
            relation = "lebih kecil" if value < 1 else "setara" if value == 1 else "lebih besar"
            return f"DER {ticker} {number} kali berarti utang yang diukur {relation} daripada ekuitas. Rasio ini memperlihatkan besarnya pendanaan utang dibandingkan modal pemegang saham."
        return f"DER {ticker} tercatat {number} kali. Rasio negatif membutuhkan pembacaan komponen utang dan ekuitas secara terpisah karena tidak mengikuti skala perbandingan positif."
    if key == "dividend_yield":
        return (f"Dividend yield {ticker} {number}% menunjukkan dividen historis sebesar {number}% dari harga saham acuan. Ini menjelaskan sumber pendapatan dividen di luar perubahan harga saham."
                if value > 0 else f"Dividend yield {ticker} tercatat {number}% pada data yang digunakan, sehingga tidak ada hasil dividen positif yang tercatat dalam rasio ini.")
    if key == "eps":
        state = "laba" if value > 0 else "rugi" if value < 0 else "laba bersih nol"
        return f"EPS {ticker} Rp{number} menunjukkan {state} per lembar saham pada periode data. Angka per lembar ini menjadi dasar pembacaan rasio harga terhadap laba (PER)."
    return f"PBV {ticker} {number} kali membandingkan harga saham dengan nilai buku per lembar. Rasio ini memperlihatkan harga yang dibayar relatif terhadap ekuitas akuntansi perusahaan."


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
            metrics.append(_metric(key, label, value * scale, unit,
                                   stock_metric_reading(key, value * scale, row.get("ticker", "Saham ini"))))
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
        notes.append("Data saat pasar turun belum lengkap untuk semua saham; bagian yang tidak tercakup memakai asumsi pergerakan IHSG.")
    cvar = context.get("uji_cvar") or {}
    if _number(cvar.get("downside_cvar")) == 0 and not any("nol" in note and "ekor" in note for note in notes):
        notes.append("Kerugian ekor skenario tercatat nol pada sampel historis; ini tidak berarti risiko kerugian tidak ada.")
    return list(dict.fromkeys(str(note) for note in notes if note))


def required_reason_topics(context, metrics=None):
    """Cover distinct available dimensions, without pretending they all score fitness."""
    metrics = explanation_metrics(context) if metrics is None else metrics
    available = {metric["id"] for metric in metrics}
    components = (context.get("penilaian_ga") or {}).get("komponen") or {}
    definitions = (
        ("performance", "Hasil dan efisiensi historis", ["annual_return", "sharpe"], ["sharpe_ratio", "reward_return_nav", "kontribusi_upside"],
         "Baca hasil gabungan bersama pergerakan nilainya. Return menggambarkan hasil simulasi, sedangkan Sharpe menghubungkannya dengan fluktuasi dan tingkat bebas risiko."),
        ("price_risk", "Besarnya perubahan nilai", ["volatility", "max_drawdown"], ["penalti_max_drawdown", "penalti_volatilitas"],
         "Volatilitas menggambarkan besar fluktuasi, sedangkan MDD menunjukkan penurunan yang pernah dialami dari puncak. Keduanya menjelaskan sisi berbeda dari perjalanan nilai kombinasi."),
        ("diversification", "Hubungan pergerakan antarsaham", ["correlation"], ["penalti_korelasi"],
         "Korelasi menunjukkan keterkaitan gerak saham di dalam kombinasi. Angka mendekati nol menggambarkan pola historis yang relatif berbeda, sehingga sumber pergerakan tidak seluruhnya seragam."),
        ("fundamentals", "Karakter fundamental gabungan", ["fundamental"], ["bonus_fundamental"],
         "Skor ini merangkum valuasi, profitabilitas, utang, dan dividen relatif terhadap kandidat analisis. Pembacaannya dilakukan bersama hasil dan risiko kombinasi, bukan sebagai penilaian satu saham secara terpisah."),
        ("allocation", "Pembagian modal dan ruang kas", ["stock_exposure"], [],
         "Porsi saham menunjukkan seberapa besar modal mengikuti perubahan harga saham. Sisanya, setelah memperhitungkan biaya, menjelaskan ruang dana yang tidak ditempatkan pada saham."),
        ("market_stress", "Respons pada pasar yang turun", ["stress_loss", "stress_lag"], ["penalti_max_drawdown"],
         "Uji periode penurunan pasar memperlihatkan respons gabungan saat IHSG melemah. Kerugian absolut dan ketertinggalan dari IHSG menjelaskan dua sisi respons tersebut."),
        ("tail_risk", "Hasil skenario paling lemah", ["cvar"], ["penalti_cvar"],
         "CVaR merangkum rata-rata kerugian pada bagian skenario historis dengan hasil paling buruk. Nilainya membantu membaca hasil ekor skenario yang digunakan dalam penilaian."),
        ("dividend_income", "Pendapatan dividen gabungan", ["dividend_yield"], ["bonus_dividen"],
         "Yield tertimbang merangkum pendapatan dividen historis tiap saham sesuai porsinya dalam dana saham. Ini melengkapi pembacaan hasil dari perubahan harga."),
        ("rebalance", "Perubahan posisi dan biaya", ["turnover", "transaction_costs"], ["penalti_turnover", "utility_rebalance"],
         "Turnover memperlihatkan besarnya penyesuaian posisi pada penilaian. Biaya eksekusi menunjukkan dana yang digunakan untuk transaksi yang benar-benar terjadi."),
        ("momentum", "Arah tren historis gabungan", ["momentum"], ["bonus_momentum"],
         "Sinyal momentum merangkum arah tren historis saham menurut porsinya. Sinyal positif dan negatif menunjukkan arah yang berbeda pada periode penilaian."),
    )
    topics = []
    for key, title, keys, terms, explanation in definitions:
        references = [key for key in keys if key in available]
        if references:
            topics.append(dict(topic=key, title=title, explanation=explanation, metric_ids=references,
                               role="scored" if any(components.get(term) for term in terms) else "descriptive"))
    return topics


def _generic_disclaimer(text):
    return bool(re.search(r"\b(?:bukan|tidak|belum tentu)\b[^.!?;]{0,55}\b(?:jaminan|menjamin|prediksi|nasihat keuangan)\b", text, re.I))


def _selection_claim(text):
    for clause in re.split(r"(?<=[.!?;])\s+", text):
        claim = re.search(r"\b(?:GA|algoritma)\s+(?:memilih|memasukkan)|\b(?:dipilih|terpilih)\s+karena", clause, re.I)
        if claim and not re.search(r"\b(?:bukan|tidak|belum|jangan|tanpa)\b", clause[:claim.start()], re.I):
            return True
    return False


def build_portfolio_explanation(context):
    """Deterministic fallback and the authoritative numeric envelope for LLM prose."""
    metrics = explanation_metrics(context)
    topics = required_reason_topics(context, metrics)
    reasons = [{key: topic[key] for key in ("topic", "title", "explanation", "metric_ids")} for topic in topics]
    stocks = []
    for row in context.get("emiten_terpilih") or []:
        stocks.append(dict(
            ticker=row["ticker"], weight=_number(row.get("bobot_modal")),
            description="Porsi alokasi menunjukkan seberapa besar bagian modal berada pada saham ini. Metrik di bawah menjelaskan karakter perusahaan pada periode data.",
            watchout="",
            metrics=stock_metrics(row),
        ))
    risks = ["Nilai saham dapat turun bersama saat pasar tertekan; diversifikasi tidak menghapus risiko kerugian."]
    capital = context.get("modal") or {}
    exposure = _number(capital.get("persen_terpakai"))
    if exposure is not None and exposure >= .95:
        risks.append("Hampir seluruh modal acuan ditempatkan pada saham, sehingga ruang kas untuk meredam perubahan nilainya terbatas.")
    if stocks:
        largest = max(stocks, key=lambda row: row["weight"] if row["weight"] is not None else -1)
        if largest["weight"] is not None and largest["weight"] >= .25:
            risks.append(f"Porsi {largest['ticker']} cukup besar; perubahan harganya dapat banyak memengaruhi nilai portofolio.")
    else:
        risks = ["Tidak ada alokasi saham yang tercakup pada hasil ini; metrik saham tidak dapat menjelaskan risiko seluruh kepemilikan."]
    profile = context.get("profil_risiko")
    profile_label = getattr(profile, "value", profile) or "yang digunakan"
    return dict(
        version=EXPLANATION_VERSION,
        summary=f"Portofolio dengan profil risiko {profile_label} ini menilai kombinasi saham beserta pembagian dananya secara bersama. Hasilnya perlu dibaca melalui keseimbangan hasil historis, risiko, dan karakter gabungan.",
        reasons=reasons, risks=risks, limitations=_limitations(context),
        portfolio_metrics=metrics, stocks=stocks,
        conclusion="Kombinasi ini dibaca melalui hasil historis, pola perubahan nilai, keterkaitan antarsaham, dan pembagian modalnya. Fundamental dan dividen melengkapi gambaran karakter saham di dalamnya sesuai data yang tersedia.",
        disclaimer=DISCLAIMER, period=context.get("periode_metrik_historis"),
        as_of=context.get("tanggal_harga_keputusan") or context.get("tanggal_acuan"),
        basis=context.get("basis_metrik"),
    )


def parse_portfolio_explanation(text, context):
    """Validate bounded model prose and attach only backend-computed numbers."""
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

        def prose(value, limit, *, explanation_only=False):
            if not isinstance(value, str) or not value.strip() or len(value.split()) > limit:
                raise ValueError(f"Setiap teks harus terisi dan tidak melebihi {limit} kata.")
            if re.search(r"\[\[.*?\]\]", value):
                raise ValueError("Jangan tampilkan penanda internal.")
            if explanation_only and _generic_disclaimer(value):
                raise ValueError("Tempatkan sangkalan umum hanya di bagian akhir aplikasi; isi penjelasan dengan makna nilai aktual.")
            return value.strip()

        base["summary"] = prose(data["summary"], 45, explanation_only=True)
        base["conclusion"] = prose(data["conclusion"], 40, explanation_only=True)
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
            if (not isinstance(references, list) or len(references) > 2
                    or not references
                    or any(not isinstance(key, str) or key not in by_topic[topic]["metric_ids"] for key in references)):
                raise ValueError("metric_ids harus merujuk 1–2 metrik pada topiknya.")
            reasons.append(dict(topic=topic, title=prose(reason["title"], 7), explanation=prose(reason["explanation"], 45, explanation_only=True), metric_ids=list(dict.fromkeys(references))))
            seen_topics.add(topic)
        if not isinstance(data["risks"], list) or not 1 <= len(data["risks"]) <= 3:
            raise ValueError("risks harus berisi 1–3 risiko.")
        risks = [prose(risk, 30) for risk in data["risks"] if not _generic_disclaimer(str(risk))]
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
            description = prose(stock["description"], 35, explanation_only=True)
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
                interpretation = prose(reading["explanation"], 35, explanation_only=True)
                if _selection_claim(interpretation):
                    raise ValueError("Catatan per saham hanya menjelaskan karakter dan risiko, bukan alasan pemilihan oleh GA.")
                authoritative[key]["meaning"] = interpretation
                seen_metrics.add(key)
            if _selection_claim(description):
                raise ValueError("Catatan per saham hanya menjelaskan karakter dan risiko, bukan alasan pemilihan oleh GA.")
            by_ticker[ticker].update(description=description)
            seen.add(ticker)
        if seen != set(by_ticker):
            raise ValueError("Sertakan catatan untuk seluruh saham pada data.")
        order = {topic["topic"]: index for index, topic in enumerate(topics)}
        reasons.sort(key=lambda reason: order[reason["topic"]])
        unique_risks, risk_keys = [], set()
        for risk in risks + base["risks"][1:]:
            normalized = risk.casefold()
            key = normalized
            if "kas" in normalized or ("hampir seluruh" in normalized and "modal" in normalized):
                key = "stock_exposure"
            else:
                for ticker in by_ticker:
                    if re.search(rf"\b{re.escape(ticker)}\b", normalized, re.I) and re.search(r"porsi|konsentrasi|sensitif", normalized):
                        key = "concentration:" + ticker
                        break
            if key not in risk_keys:
                unique_risks.append(risk)
                risk_keys.add(key)
        base.update(reasons=reasons, risks=unique_risks or base["risks"])
    except ValueError as exc:
        return None, [str(exc)]
    return base, []


def render_explanation_text(explanation):
    """Keep the existing text API/database field useful for older clients."""
    sections = [explanation["summary"], "Pertimbangan kombinasi portofolio"]
    by_id = {metric["id"]: metric for metric in explanation["portfolio_metrics"]}
    for reason in explanation["reasons"]:
        values = []
        for key in reason["metric_ids"]:
            metric = by_id[key]
            value = metric["value"] * 100 if metric["unit"] == "percent" else metric["value"]
            suffix = "%" if metric["unit"] == "percent" else " pp" if metric["unit"] == "percentage_point" else ""
            values.append(f"{metric['label']} {value:.3f}{suffix}".replace(".", ","))
        evidence = " (" + "; ".join(values) + ")" if values else ""
        sections.append(f"- {reason['title']}{evidence}: {reason['explanation']}")
    sections.extend(["Kesimpulan", explanation["conclusion"], "Catatan dan batasan", *[f"- {risk}" for risk in explanation["risks"]]])
    if explanation["limitations"]:
        sections.extend(["Cakupan data", *[f"- {note}" for note in explanation["limitations"]]])
    sections.append(explanation["disclaimer"])
    return "\n\n".join(sections)
