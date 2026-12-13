"""Projede kullanılan tüm veri madenciliği algoritmaları.

İçerik:
  1. Ana Şok / Artçı Ayrıştırma : Gardner-Knopoff (1974) uzay-zaman penceresi
  2. Mekânsal Kümeleme          : DBSCAN (yoğunluk tabanlı) ve K-Means (merkez tabanlı)
  3. Kümeleme Değerlendirme     : Silhouette Skoru
  4. Birliktelik Kuralları      : FP-Growth (Destek, Güven, Lift)
"""
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score

from veri import (
    DUNYA_YARICAP_KM,
    SABIT_DERINLIK_ETIKETI,
    duzleme_izdusum_km,
    en_yakin_yer,
    haversine_km,
    saniye_cinsinden_zaman,
)

# Varsayılan kümeleme parametreleri
VARSAYILAN_EPS_KM = 15.0
VARSAYILAN_MIN_SAMPLES = 20
GURULTU_ETIKETI = "Dağınık (gürültü)"

# Öncü deprem penceresi için üst sınır (gün):
# Geriye doğru yüzlerce gün gitmek yıllar önceki bağımsız depremleri yanlışlıkla öncü sayar.
ONCU_UST_SINIR_GUN = 30.0


# ==================================================================
# 1. ANA ŞOK VE ARTÇI AYRIŞTIRMA (Gardner-Knopoff, 1974)
# ==================================================================
def gk_penceresi(buyukluk):
    """Deprem büyüklüğüne (M) bağlı etki yarıçapı L(M) (km) ve etki süresi T(M) (gün)."""
    m = np.asarray(buyukluk, dtype=float)
    mesafe_km = 10 ** (0.1238 * m + 0.983)
    sure_gun = np.where(m >= 6.5, 10 ** (0.032 * m + 2.7389), 10 ** (0.5409 * m - 0.547))
    return mesafe_km, sure_gun


def gardner_knopoff(df: pd.DataFrame) -> pd.DataFrame:
    """Her depremi 'Ana şok', 'Artçı' veya 'Öncü' olarak etiketler.

    Çalışma mantığı:
      1. Depremler en büyükten en küçüğe doğru sırayla gezilir.
      2. Henüz hiçbir diziye atanmamış deprem 'Ana şok' ilan edilir.
      3. Bu ana şokun mesafe (L) ve süre (T) penceresine düşen daha küçük depremler,
         ana şoktan sonraysa 'Artçı', öncesindeyse 'Öncü' olarak işaretlenir.
    """
    df = df.sort_values("time_utc").reset_index(drop=True)
    gun = saniye_cinsinden_zaman(df["time_utc"]) / 86400.0
    lat = df["latitude"].to_numpy()
    lon = df["longitude"].to_numpy()
    mag = df["magnitude"].to_numpy()
    L, T = gk_penceresi(mag)

    n = len(df)
    dizi_id = np.full(n, -1)
    olay_turu = np.full(n, "", dtype=object)

    # Büyükten küçüğe sıralı indeksler üzerinde ilerle
    for i in np.argsort(-mag, kind="stable"):
        if dizi_id[i] != -1:
            continue
        dizi_id[i] = i
        olay_turu[i] = "Ana şok"

        baslangic = np.searchsorted(gun, gun[i] - min(T[i], ONCU_UST_SINIR_GUN), side="left")
        bitis = np.searchsorted(gun, gun[i] + T[i], side="right")
        adaylar = np.arange(baslangic, bitis)
        adaylar = adaylar[(dizi_id[adaylar] == -1) & (mag[adaylar] <= mag[i])]
        if len(adaylar) == 0:
            continue

        uzaklik = haversine_km(lat[i], lon[i], lat[adaylar], lon[adaylar])
        adaylar = adaylar[uzaklik <= L[i]]
        dizi_id[adaylar] = i
        olay_turu[adaylar] = np.where(gun[adaylar] >= gun[i], "Artçı", "Öncü")

    df["dizi_id"] = dizi_id
    df["olay_turu"] = olay_turu
    return df


def ana_sok_ozeti(df: pd.DataFrame) -> pd.DataFrame:
    """Bağımsız ana şoklar tablosunu oluşturur ve her ana şoka artçı istatistiklerini ekler."""
    sutunlar = [
        "dizi_id", "time_utc", "latitude", "longitude", "depth_km", "magnitude",
        "yil", "mevsim", "gun_dilimi", "donem", "derinlik_sinifi", "buyukluk_sinifi",
    ]
    ms = df[df["olay_turu"] == "Ana şok"][sutunlar].copy()
    artcilar = df[df["olay_turu"] == "Artçı"]

    ozet = artcilar.groupby("dizi_id").agg(
        artci_sayisi=("magnitude", "size"),
        en_buyuk_artci=("magnitude", "max"),
        son_artci=("time_utc", "max"),
    )
    ms = ms.join(ozet, on="dizi_id")
    ms["artci_sayisi"] = ms["artci_sayisi"].fillna(0).astype(int)
    ms["dizi_suresi_gun"] = ((ms["son_artci"] - ms["time_utc"]).dt.total_seconds() / 86400).fillna(0.0)
    ms["artci_sinifi"] = pd.cut(
        ms["artci_sayisi"],
        [-1, 0, 9, np.inf],
        labels=["Artçı yok", "Az artçı (1-9)", "Çok artçı (10+)"],
    ).astype(str)
    return ms.drop(columns=["son_artci"]).reset_index(drop=True)


# ==================================================================
# 2. MEKÂNSAL KÜMELEME (DBSCAN, K-Means ve Silhouette)
# ==================================================================
def dbscan_kumele(df: pd.DataFrame, eps_km: float = VARSAYILAN_EPS_KM,
                  min_samples: int = VARSAYILAN_MIN_SAMPLES) -> np.ndarray:
    """Yoğunluk tabanlı DBSCAN kümeleme (küresel Haversine mesafesi ile)."""
    koordinat_radyan = np.radians(df[["latitude", "longitude"]].to_numpy())
    model = DBSCAN(
        eps=eps_km / DUNYA_YARICAP_KM,
        min_samples=min_samples,
        metric="haversine",
        algorithm="ball_tree",
    )
    return model.fit_predict(koordinat_radyan)


def kmeans_kumele(df: pd.DataFrame, k: int, seed: int = 42) -> np.ndarray:
    """Merkez tabanlı K-Means kümeleme (km cinsinden düzlem koordinatları üzerinde)."""
    xy = duzleme_izdusum_km(df["latitude"].to_numpy(), df["longitude"].to_numpy())
    model = KMeans(n_clusters=k, n_init=10, random_state=seed)
    return model.fit_predict(xy)


def kumeleri_isimlendir(df: pd.DataFrame, etiketler: np.ndarray) -> dict[int, str]:
    """Her kümeye medyan merkezine en yakın şehir/bölge adını verir (-1 gürültü kümesidir)."""
    isimler, sayac = {}, {}
    gecici = df[["latitude", "longitude"]].copy()
    gecici["etiket"] = etiketler

    boyutlar = gecici[gecici["etiket"] >= 0].groupby("etiket").size().sort_values(ascending=False)
    for etiket in boyutlar.index:
        merkez = gecici[gecici["etiket"] == etiket][["latitude", "longitude"]].median()
        temel_ad = en_yakin_yer(merkez["latitude"], merkez["longitude"])
        sayac[temel_ad] = sayac.get(temel_ad, 0) + 1
        isimler[etiket] = temel_ad if sayac[temel_ad] == 1 else f"{temel_ad} {sayac[temel_ad]}"

    isimler[-1] = GURULTU_ETIKETI
    return isimler


def kume_ozet_tablosu(df: pd.DataFrame, kume_sutunu: str) -> pd.DataFrame:
    """Her kümedeki deprem sayısını, büyüklük ve derinlik ortalamalarını özetler."""
    ozet = df.groupby(kume_sutunu).agg(
        Deprem=("magnitude", "size"),
        Ort_Buyukluk=("magnitude", "mean"),
        En_Buyuk=("magnitude", "max"),
        Medyan_Derinlik_km=("depth_km", "median"),
        Merkez_Enlem=("latitude", "median"),
        Merkez_Boylam=("longitude", "median"),
    ).reset_index()
    return ozet.sort_values("Deprem", ascending=False).round(2)


def silhouette_hesapla(df: pd.DataFrame, etiketler: np.ndarray, orneklem: int = 6000) -> float:
    """Kümeleme kalitesini ölçen Silhouette skoru (-1 ile +1 arası; gürültü noktaları hariç tutulur)."""
    maske = etiketler >= 0
    if len(np.unique(etiketler[maske])) < 2:
        return float("nan")

    xy = duzleme_izdusum_km(df["latitude"].to_numpy(), df["longitude"].to_numpy())[maske]
    secili_etiketler = etiketler[maske]

    if len(secili_etiketler) > orneklem:
        rng = np.random.default_rng(0)
        indeks = rng.choice(len(secili_etiketler), orneklem, replace=False)
        xy, secili_etiketler = xy[indeks], secili_etiketler[indeks]

    return float(silhouette_score(xy, secili_etiketler))


# ==================================================================
# 3. BİRLİKTELİK KURALLARI MADENCİLİĞİ (FP-Growth)
# ==================================================================
KURAL_OZNITELIKLERI = {
    "bolge": "Bölge",
    "derinlik_sinifi": "Derinlik",
    "buyukluk_sinifi": "Büyüklük",
    "artci_sinifi": "Artçı",
    "donem": "Dönem",
    "mevsim": "Mevsim",
    "gun_dilimi": "Gün dilimi",
}


def sepet_tablosu_olustur(ms: pd.DataFrame, oznitelikler: list[str]) -> pd.DataFrame:
    """Her ana şoku bir alışveriş sepetine (True/False one-hot matrisine) dönüştürür."""
    parcalar = []
    for sutun in oznitelikler:
        kisa_ad = KURAL_OZNITELIKLERI[sutun]
        parcalar.append(pd.get_dummies(ms[sutun].astype(str), prefix=kisa_ad, prefix_sep="=").astype(bool))

    sepet = pd.concat(parcalar, axis=1)
    # Kurumların atadığı varsayılan sabit derinlik gerçek bir ölçüm olmadığı için kurala sokulmaz
    belirsiz_sutun = f"{KURAL_OZNITELIKLERI['derinlik_sinifi']}={SABIT_DERINLIK_ETIKETI}"
    return sepet.drop(columns=[belirsiz_sutun], errors="ignore")


def fpgrowth_kurallari(
    ms: pd.DataFrame,
    oznitelikler: list[str],
    min_support: float = 0.005,
    min_confidence: float = 0.40,
    min_lift: float = 1.3,
    max_len: int = 3,
    gereksizleri_gizle: bool = True,
) -> tuple[pd.DataFrame, int]:
    """FP-Growth algoritmasıyla sık öğe kümelerini bulur ve 'Eğer -> İse' kuralları üretir."""
    sepet = sepet_tablosu_olustur(ms, oznitelikler)
    sik_kumeler = fpgrowth(sepet, min_support=min_support, use_colnames=True, max_len=max_len)
    if sik_kumeler.empty:
        return pd.DataFrame(), 0

    try:
        kurallar = association_rules(
            sik_kumeler, metric="confidence", min_threshold=min_confidence, num_itemsets=len(sepet)
        )
    except TypeError:
        kurallar = association_rules(sik_kumeler, metric="confidence", min_threshold=min_confidence)

    kurallar = kurallar[kurallar["lift"] >= min_lift].copy()
    if kurallar.empty:
        return pd.DataFrame(), len(sik_kumeler)

    # Uzun bir kural daha kısa alt kuralına göre lift'i en az %5 artırmıyorsa kalabalık yapmasın diye elenir
    if gereksizleri_gizle:
        tut = []
        for _, satir in kurallar.iterrows():
            alt_kurallar = kurallar[
                (kurallar["consequents"] == satir["consequents"])
                & (kurallar["antecedents"].apply(lambda a: a < satir["antecedents"]))
            ]
            tut.append(alt_kurallar.empty or satir["lift"] > alt_kurallar["lift"].max() * 1.05)
        kurallar = kurallar[tut].copy()

    if kurallar.empty:
        return pd.DataFrame(), len(sik_kumeler)

    kurallar["Eğer"] = kurallar["antecedents"].apply(lambda s: " VE ".join(sorted(s)))
    kurallar["İse"] = kurallar["consequents"].apply(lambda s: " VE ".join(sorted(s)))
    kurallar["Olay"] = (kurallar["support"] * len(sepet)).round().astype(int)

    sonuc = kurallar[["Eğer", "İse", "support", "confidence", "lift", "Olay", "consequents"]].rename(
        columns={"support": "Destek", "confidence": "Güven", "lift": "Lift"}
    )
    return sonuc.sort_values(["Lift", "Güven"], ascending=False).reset_index(drop=True), len(sik_kumeler)
