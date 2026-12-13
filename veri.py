"""Veri yükleme, coğrafi mesafe hesabı ve KDD veri ön işleme adımları.

Bu modül ham deprem kataloğunu okur, hatalı/tekrarlı kayıtları temizler,
tamamlanmışlık eşiği (Mc) altındaki eksik küçük depremleri ayıklar ve
algoritmaların kullanacağı kategorik öznitelikleri (ayrıklaştırma) üretir.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ Dosya yolları ve sabitler
KOK_DIZIN = Path(__file__).resolve().parent
VERI_DOSYASI = KOK_DIZIN / "data" / "katalog_1990_2026.parquet"

# Türkiye ve yakın çevresi çalışma alanı kutusu (enlem / boylam)
LAT_MIN, LAT_MAX = 35.0, 43.0
LON_MIN, LON_MAX = 25.0, 45.5

# Veri temizleme eşikleri
MAX_DERINLIK_KM = 200.0   # Türkiye çevresinde 200 km'den derin kayıtlar ölçüm hatasıdır
TEKRAR_SURE_SN = 10.0     # Farklı kurumların aynı depremi kaydetme zaman farkı sınırı
TEKRAR_MESAFE_KM = 15.0   # ... mesafe farkı sınırı
TEKRAR_BUYUKLUK = 0.5     # ... büyüklük farkı sınırı

DUNYA_YARICAP_KM = 6371.0088

# Ayrıklaştırma (sürekli sayıları kategorilere ayırma) tanımları
DERINLIK_SINIRLARI = [0, 10, 20, 40, np.inf]
DERINLIK_ETIKETLERI = ["Çok sığ (0-10 km)", "Sığ (10-20 km)", "Orta (20-40 km)", "Derin (>40 km)"]

# Sismoloji kurumları derinliği çözemediğinde otomatik olarak 0, 5, 10 veya 33 km yazar.
# Yanlış birliktelik kuralları üretmemesi için bu kayıtları ayrı bir sınıfta tutuyoruz.
SABIT_DERINLIKLER = [0.0, 5.0, 10.0, 33.0]
SABIT_DERINLIK_ETIKETI = "Belirsiz (sabit derinlik)"

BUYUKLUK_SINIRLARI = [0, 4.0, 5.0, 6.0, 10.0]
BUYUKLUK_ETIKETLERI = ["M<4", "M4-4.9", "M5-5.9", "M6+"]

GUN_DILIMI_ETIKETLERI = ["Gece (00-06)", "Sabah (06-12)", "Öğleden sonra (12-18)", "Akşam (18-24)"]
DONEM_ETIKETLERI = ["1990-1999", "2000-2009", "2010-2019", "2020+"]

MEVSIMLER = {
    12: "Kış", 1: "Kış", 2: "Kış",
    3: "İlkbahar", 4: "İlkbahar", 5: "İlkbahar",
    6: "Yaz", 7: "Yaz", 8: "Yaz",
    9: "Sonbahar", 10: "Sonbahar", 11: "Sonbahar",
}

# Bulunan deprem kümelerini otomatik isimlendirmek için referans şehir ve bölgeler
REFERANS_YERLER = {
    "İstanbul": (41.01, 28.98), "İzmit": (40.77, 29.92), "Bursa": (40.19, 29.06),
    "Balıkesir": (39.65, 27.88), "Çanakkale": (40.15, 26.41), "Tekirdağ": (40.98, 27.51),
    "Düzce": (40.84, 31.16), "Bolu": (40.74, 31.61), "Sakarya": (40.78, 30.40),
    "Zonguldak": (41.45, 31.79), "İzmir": (38.42, 27.14), "Manisa": (38.61, 27.43),
    "Aydın": (37.85, 27.84), "Muğla": (37.22, 28.36), "Denizli": (37.78, 29.09),
    "Uşak": (38.68, 29.41), "Kütahya": (39.42, 29.98), "Afyon": (38.76, 30.54),
    "Eskişehir": (39.78, 30.52), "Isparta": (37.76, 30.55), "Burdur": (37.72, 30.29),
    "Antalya": (36.90, 30.70), "Konya": (37.87, 32.48), "Ankara": (39.93, 32.86),
    "Çankırı": (40.60, 33.62), "Çorum": (40.55, 34.95), "Tokat": (40.31, 36.55),
    "Amasya": (40.65, 35.83), "Kayseri": (38.73, 35.48), "Sivas": (39.75, 37.02),
    "Adana": (37.00, 35.32), "Osmaniye": (37.07, 36.25), "Hatay": (36.20, 36.16),
    "Kahramanmaraş": (37.58, 36.94), "Gaziantep": (37.07, 37.38), "Adıyaman": (37.76, 38.28),
    "Malatya": (38.36, 38.31), "Elazığ": (38.68, 39.22), "Tunceli": (39.11, 39.55),
    "Bingöl": (38.88, 40.50), "Erzincan": (39.75, 39.49), "Erzurum": (39.90, 41.27),
    "Muş": (38.74, 41.49), "Bitlis": (38.40, 42.11), "Van": (38.49, 43.38),
    "Ağrı": (39.72, 43.05), "Kars": (40.60, 43.10), "Hakkari": (37.58, 43.74),
    "Diyarbakır": (37.91, 40.24), "Batman": (37.88, 41.13), "Siirt": (37.93, 41.94),
    "Şanlıurfa": (37.16, 38.79), "Mersin": (36.80, 34.64), "Samsun": (41.29, 36.33),
    "Trabzon": (41.00, 39.72), "Sinop": (42.03, 35.15),
    # Deniz ve komşu yay bölgeleri
    "Ege Denizi (Midilli)": (39.10, 26.55), "Ege Denizi (Sakız)": (38.37, 26.14),
    "Ege Denizi (Sisam)": (37.75, 26.98), "Ege Denizi (İstanköy)": (36.85, 27.15),
    "Ege Denizi (Rodos)": (36.43, 28.22), "Girit": (35.24, 24.81),
    "Kuzey Ege": (40.10, 25.20), "Kıbrıs": (35.13, 33.43), "Doğu Akdeniz": (35.60, 31.00),
    "Gürcistan": (41.70, 44.80), "Ermenistan": (40.18, 44.51), "İran (Tebriz)": (38.08, 46.29),
    "Irak (Musul)": (36.34, 43.13), "Suriye (Halep)": (36.20, 37.16), "Karadeniz": (42.30, 33.00),
}

_YER_ADLARI = list(REFERANS_YERLER)
_YER_LAT = np.array([REFERANS_YERLER[y][0] for y in _YER_ADLARI])
_YER_LON = np.array([REFERANS_YERLER[y][1] for y in _YER_ADLARI])


# ------------------------------------------------------------------ Coğrafi yardımcılar
def haversine_km(lat1, lon1, lat2, lon2):
    """Küresel Dünya yüzeyinde iki koordinat (veya dizi) arasındaki gerçek mesafeyi (km) hesaplar."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * DUNYA_YARICAP_KM * np.arcsin(np.sqrt(a))


def en_yakin_yer(lat: float, lon: float) -> str:
    """Verilen enlem-boylama en yakın referans şehir veya deniz bölgesinin adını döndürür."""
    mesafeler = haversine_km(lat, lon, _YER_LAT, _YER_LON)
    return _YER_ADLARI[int(np.argmin(mesafeler))]


def duzleme_izdusum_km(lat, lon, referans_enlem: float = 39.0) -> np.ndarray:
    """K-Means ve Silhouette gibi Öklid uzaklığı kullanan yöntemler için koordinatları km düzlemine çevirir."""
    x = np.radians(lon) * DUNYA_YARICAP_KM * np.cos(np.radians(referans_enlem))
    y = np.radians(lat) * DUNYA_YARICAP_KM
    return np.column_stack([x, y])


def saniye_cinsinden_zaman(zaman_serisi: pd.Series) -> np.ndarray:
    """UTC zaman damgalarını saniye cinsinden sayı dizisine dönüştürür."""
    return (zaman_serisi - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()


# ------------------------------------------------------------------ Veri ön işleme (KDD)
def mc_hesapla(buyuklukler: np.ndarray, aralik: float = 0.1, duzeltme: float = 0.2) -> float:
    """Tamamlanmışlık Büyüklüğü (Mc): Maksimum eğrilik (histogram tepe noktası + 0,2 pay) yöntemi.

    Çok küçük depremler her yıl ve her bölgede eşit hassasiyetle kaydedilemez.
    Histogramın zirve yaptığı değerin altındaki depremler eksik kayıt içerdiği için elenir.
    """
    yuvarlanmis = np.round(np.asarray(buyuklukler) / aralik) * aralik
    degerler, sayilar = np.unique(np.round(yuvarlanmis, 1), return_counts=True)
    return float(np.round(degerler[np.argmax(sayilar)] + duzeltme, 1))


def _yakin_tekrarlari_bul(df: pd.DataFrame) -> np.ndarray:
    """Birleşik katalogda farklı kurumların (USGS, EMSC, ISC) aynı depremi çift kaydettiği satırları bulur."""
    t = saniye_cinsinden_zaman(df["time_utc"])
    lat = df["latitude"].to_numpy()
    lon = df["longitude"].to_numpy()
    mag = df["magnitude"].to_numpy()

    tekrar = np.zeros(len(df), dtype=bool)
    for k in range(1, 4):  # Zamana göre sıralı listede her kaydı kendisinden sonraki 3 kayıtla kıyasla
        dt = t[k:] - t[:-k]
        dd = haversine_km(lat[:-k], lon[:-k], lat[k:], lon[k:])
        dm = np.abs(mag[k:] - mag[:-k])
        eslesme = (dt <= TEKRAR_SURE_SN) & (dd <= TEKRAR_MESAFE_KM) & (dm <= TEKRAR_BUYUKLUK)
        tekrar[k:] |= eslesme
    return tekrar


def on_isleme(ham_df: pd.DataFrame) -> tuple[pd.DataFrame, dict, np.ndarray]:
    """Ham deprem tablosuna KDD ön işleme adımlarını uygular ve yeni öznitelikler türetir."""
    adimlar = []

    def adim_kaydet(ad: str, aciklama: str, once: int, sonra: int):
        adimlar.append({
            "Adım": ad,
            "Açıklama": aciklama,
            "Önce": once,
            "Sonra": sonra,
            "Silinen": once - sonra,
        })

    n_baslangic = len(ham_df)
    df = ham_df.dropna(subset=["time_utc", "latitude", "longitude", "magnitude"]).copy()
    df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True)
    adim_kaydet("1. Eksik değer", "Zaman, koordinat veya büyüklüğü boş olan kayıtlar silindi", n_baslangic, len(df))

    n = len(df)
    df = df.drop_duplicates(subset=["source_event_id"])
    adim_kaydet("2. Aynı kimlik", "Aynı olay kimliğiyle (ID) mükerrer gelen kayıtlar silindi", n, len(df))

    n = len(df)
    kutuda = df["latitude"].between(LAT_MIN, LAT_MAX) & df["longitude"].between(LON_MIN, LON_MAX)
    df = df[kutuda]
    adim_kaydet("3. Bölge filtresi", f"Çalışma alanı ({LAT_MIN}-{LAT_MAX}°K, {LON_MIN}-{LON_MAX}°D) dışı silindi", n, len(df))

    n = len(df)
    df["depth_km"] = df["depth_km"].clip(lower=0)
    df = df[df["depth_km"] <= MAX_DERINLIK_KM]
    adim_kaydet("4. Aykırı derinlik", f"{MAX_DERINLIK_KM:.0f} km'den derin hatalı ölçüm kayıtları silindi", n, len(df))

    n = len(df)
    df = df.sort_values("time_utc").reset_index(drop=True)
    df = df[~_yakin_tekrarlari_bul(df)].reset_index(drop=True)
    adim_kaydet(
        "5. Yakın tekrar",
        f"{TEKRAR_SURE_SN:.0f} sn, {TEKRAR_MESAFE_KM:.0f} km ve {TEKRAR_BUYUKLUK} büyüklük içindeki çift kayıtlar silindi",
        n, len(df),
    )

    # Mc hesapla ve kesim öncesi tüm büyüklükleri histogram çizimi için sakla
    mc_oncesi_buyuklukler = df["magnitude"].to_numpy().copy()
    mc = mc_hesapla(mc_oncesi_buyuklukler)
    n = len(df)
    df = df[df["magnitude"] >= mc - 1e-9].reset_index(drop=True)
    adim_kaydet("6. Tamamlanmışlık (Mc)", f"Mc = {mc:.1f} eşiğinin altındaki eksik küçük depremler çıkarıldı", n, len(df))

    # --- Öznitelik türetme ve ayrıklaştırma (Discretization) ---
    yerel = df["time_utc"].dt.tz_convert("Europe/Istanbul")
    df["yil"] = yerel.dt.year
    df["ay"] = yerel.dt.month
    df["saat"] = yerel.dt.hour
    df["mevsim"] = df["ay"].map(MEVSIMLER)
    df["gun_dilimi"] = pd.cut(df["saat"], [-1, 5, 11, 17, 23], labels=GUN_DILIMI_ETIKETLERI).astype(str)
    df["donem"] = pd.cut(df["yil"], [1989, 1999, 2009, 2019, 2100], labels=DONEM_ETIKETLERI).astype(str)

    df["sabit_derinlik"] = df["depth_km"].isin(SABIT_DERINLIKLER)
    df["derinlik_sinifi"] = pd.cut(df["depth_km"], DERINLIK_SINIRLARI, labels=DERINLIK_ETIKETLERI, right=False).astype(str)
    df.loc[df["sabit_derinlik"], "derinlik_sinifi"] = SABIT_DERINLIK_ETIKETI

    df["buyukluk_sinifi"] = pd.cut(df["magnitude"], BUYUKLUK_SINIRLARI, labels=BUYUKLUK_ETIKETLERI, right=False).astype(str)

    rapor = {
        "adimlar": adimlar,
        "mc": mc,
        "n_ham": n_baslangic,
        "n_temiz": len(df),
        "sabit_derinlik_orani": float(df["sabit_derinlik"].mean()),
    }
    return df, rapor, mc_oncesi_buyuklukler
