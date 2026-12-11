"""Financial terms with accessible explanations and computed illustrations."""
import math


# Metric label, expanded technical name, accessible meaning (stock prose is contextual).
METRIC_GUIDE = {
    "max_drawdown": ("MDD · Penurunan terbesar", "Maximum Drawdown (MDD)", "Menunjukkan penurunan terbesar dari nilai tertinggi ke titik terendah berikutnya dalam simulasi."),
    "correlation": ("Korelasi absolut antarsaham", "", "Mengukur kekuatan hubungan gerak harga antarsaham pada skala 0–1. Angka mendekati 0 berarti hubungan lebih lemah. Angka mendekati 1 berarti lebih kuat, baik searah maupun berlawanan."),
    "sharpe": ("Sharpe Ratio", "Sharpe Ratio", "Membandingkan hasil di atas tingkat bebas risiko dengan fluktuasi nilai investasi. Ini membantu menilai hasil tambahan yang diperoleh dibandingkan besar perubahan nilainya selama simulasi."),
    "stock_exposure": ("Alokasi modal pada saham", "", "Menunjukkan berapa bagian modal yang dipakai membeli saham."),
    "volatility": ("Volatilitas tahunan", "Volatilitas", "Mengukur seberapa lebar fluktuasi return harian, dinyatakan pada skala tahunan. Naik dan turun sama-sama masuk hitungan. MDD mengukur penurunan terbesar dari puncak ke titik terendah berikutnya, sehingga volatilitas bisa lebih besar daripada MDD."),
    "annual_return": ("Return aritmetika tahunan historis", "Return aritmetika tahunan", "Rata-rata return harian dikalikan jumlah hari bursa dalam setahun. Angka ini merangkum hasil simulasi dalam ukuran tahunan."),
    "fundamental": ("Skor fundamental gabungan", "Skor fundamental", "Menggabungkan penilaian harga saham, laba, utang, dan dividen. Nilainya dibandingkan dengan saham lain yang diperiksa saat analisis."),
    "stress_loss": ("Rata-rata kerugian saat pasar turun", "", "Menunjukkan rata-rata penurunan kombinasi ini pada beberapa periode ketika pasar saham sedang turun."),
    "stress_lag": ("Ketertinggalan dari IHSG saat pasar turun", "Indeks Harga Saham Gabungan (IHSG)", "Menunjukkan seberapa jauh hasil kombinasi ini tertinggal dari pasar saham Indonesia pada periode penurunan yang diuji."),
    "cvar": ("CVaR · Kerugian skenario terburuk", "Conditional Value at Risk (CVaR)", "Mengambil bagian hasil simulasi yang paling buruk, lalu menghitung rata-rata kerugiannya."),
    "turnover": ("Turnover · Perubahan posisi", "Turnover", "Menunjukkan besarnya perubahan posisi saham dibandingkan modal saat portofolio disesuaikan."),
    "transaction_costs": ("Biaya transaksi", "", "Biaya untuk transaksi pembelian dan penjualan saham yang benar-benar dilakukan."),
    "dividend_yield": ("Dividend Yield · Hasil dividen", "Dividend Yield", "Dividen adalah bagian laba yang dibagikan perusahaan kepada pemegang saham. Angka ini membandingkan dividen yang tercatat dengan harga saham acuan."),
    "momentum": ("Momentum gabungan", "Momentum", "Merangkum kecenderungan harga saham belakangan ini dengan memperhitungkan alokasi dana di setiap saham."),
    "per": ("PER · Harga terhadap laba", "Price to Earnings Ratio (PER)", ""),
    "roe": ("ROE · Laba terhadap ekuitas", "Return on Equity (ROE)", ""),
    "der": ("DER · Utang terhadap ekuitas", "Debt to Equity Ratio (DER)", ""),
    "eps": ("EPS · Laba per lembar saham", "Earnings per Share (EPS)", ""),
    "pbv": ("PBV · Harga terhadap nilai buku", "Price to Book Value (PBV)", ""),
}


def _rupiah(value):
    return "Rp" + f"{value:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".").removesuffix(",00")


def metric_example(key, value):
    """Currency illustrations are hypothetical scales, never account returns."""
    if not math.isfinite(value):
        return None
    if key == "max_drawdown" and 0 <= value <= 1:
        return f"Ilustrasi: jika nilai pernah mencapai Rp1.000.000, penurunan ini setara {_rupiah(value * 1_000_000)}, sehingga tersisa {_rupiah((1 - value) * 1_000_000)}."
    if key == "stock_exposure" and 0 <= value <= 1:
        return f"Ilustrasi dengan modal Rp1.000.000: bagian yang masuk saham setara {_rupiah(value * 1_000_000)}."
    if key == "per" and value > 0:
        return f"Ilustrasi: jika laba per lembar Rp100, harga yang sesuai perbandingan ini adalah {_rupiah(value * 100)} per lembar."
    if key == "roe" and value >= 0:
        return f"Ilustrasi dengan modal bersih perusahaan Rp100: perbandingan ini setara laba {_rupiah(value * 100)} pada periode data."
    if key == "der" and value >= 0:
        return f"Ilustrasi dengan modal bersih perusahaan Rp100: utang yang diukur dalam perbandingan ini setara {_rupiah(value * 100)}."
    if key == "pbv" and value > 0:
        return f"Ilustrasi: jika bagian modal bersih perusahaan untuk setiap lembar saham Rp100, harga pada perbandingan ini adalah {_rupiah(value * 100)} per lembar."
    if key == "dividend_yield" and value >= 0:
        return f"Ilustrasi: untuk nilai saham Rp1.000.000 pada harga acuan, dividen yang tercatat setara {_rupiah(value * 1_000_000)}."
    if key == "sharpe":
        return "Ilustrasi: jika return tahunan 12%, tingkat bebas risiko 4%, dan volatilitas tahunan 20%, hasil tambahannya 8 poin persentase. Sharpe Ratio = (12% − 4%) ÷ 20% = 0,40."
    if key == "correlation" and 0 <= value <= 1:
        if value < .5:
            return "Nilai di bawah 0,5 menunjukkan hubungan pergerakan yang relatif lemah. Ketika satu saham turun, saham lain bisa bergerak dengan pola berbeda."
        if value > .5:
            return "Nilai di atas 0,5 menunjukkan hubungan pergerakan yang relatif kuat. Harga saham bisa cenderung bergerak searah atau berlawanan arah."
        return "Nilai 0,5 berada di tengah skala kekuatan hubungan pergerakan antarsaham (0–1)."
    if key == "volatility" and value >= 0:
        daily = f"{value * 100 / math.sqrt(252):.2f}".replace(".", ",")
        return f"Pada data ini, angka tersebut setara dengan simpangan baku return harian sekitar {daily}% sebelum disetarakan ke skala tahunan (252 hari bursa)."
    return None
