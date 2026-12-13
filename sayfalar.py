"""Uygulamanın tüm analiz ve görselleştirme sayfaları.

Sayfalar:
  1. Genel Bakış              : Katalog özeti, M ≥ 4 haritası ve yıllık deprem dağılımı
  2. Veri ve Ön İşleme        : KDD temizleme adımları, Mc eşiği, derinlik kalitesi ve ayrıklaştırma
  3. 1 · Deprem Bölgeleri     : DBSCAN ve K-Means mekânsal kümeleme, Silhouette karşılaştırması
  4. 2 · Artçı Analizi        : Gardner-Knopoff ile ana şok/artçı ayrımı ve günlük artçı azalışı
  5. 3 · Birliktelik Kuralları: FP-Growth (Destek, Güven, Lift) ve mevsim/saat inanış kontrolü
  6. Bulgular ve Sonuç        : Tekniklerin özeti ve veriden elde edilen 3 temel bulgu
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from algoritmalar import (
    GURULTU_ETIKETI,
    KURAL_OZNITELIKLERI,
    dbscan_kumele,
    fpgrowth_kurallari,
    gk_penceresi,
    kmeans_kumele,
    kume_ozet_tablosu,
    kumeleri_isimlendir,
    silhouette_hesapla,
)
from arayuz import (
    MAVI_SKALA,
    OLAY_RENKLERI,
    OLAY_SIRASI,
    PALET,
    grafik_duzeni,
    grafik_goster,
    harita_duzeni,
    kume_renkleri,
    sayfa_basligi,
    sayi,
    tablo_goster,
    tam,
    veriyi_yukle,
    yontem_notu,
    yuzde,
)
from veri import (
    BUYUKLUK_ETIKETLERI,
    GUN_DILIMI_ETIKETLERI,
    SABIT_DERINLIK_ETIKETI,
    en_yakin_yer,
)


# ==================================================================
# SAYFA 1: GENEL BAKIŞ
# ==================================================================
def sayfa_genel_bakis():
    df, ms, meta, _ = veriyi_yukle()
    sayfa_basligi("Türkiye Deprem Verisinden Örüntü Madenciliği", "Veri Madenciliği Projesi", meta)

    st.markdown(
        "1990–2026 yılları arasında Türkiye ve yakın çevresinde kaydedilen depremler üzerinde "
        "**üç temel veri madenciliği sorusuna** yanıt arıyoruz:\n"
        "1. **Mekânda Kümeleme:** Depremler nerede yoğunlaşıyor? (**DBSCAN** ve **K-Means** karşılaştırması)\n"
        "2. **Zamanda Artçı Ayrıştırma:** Hangi depremler bağımsız ana şok, hangileri artçı? (**Gardner-Knopoff**)\n"
        "3. **Birliktelik Kuralları:** Hangi deprem özellikleri birlikte görülüyor? (**FP-Growth**: Destek, Güven, Lift)"
    )

    sayilar = meta["olay_turu_sayilari"]
    n_ana = sayilar.get("Ana şok", 0)
    n_artci = sayilar.get("Artçı", 0)
    n_oncu = sayilar.get("Öncü", 0)
    bagimli_oran = (n_artci + n_oncu) / max(meta["n_temiz"], 1)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Analizdeki Deprem (M ≥ 3,2)", tam(meta["n_temiz"]), help=f"Ham katalog: {tam(meta['n_ham'])} kayıt")
    m2.metric("Bağımsız Ana Şok", tam(n_ana))
    m3.metric("Artçı ve Öncü Oranı", yuzde(bagimli_oran), help="Büyük bir depremin dizisine bağlı kayıtların oranı")
    m4.metric("Keşfedilen Deprem Bölgesi", str(meta["kume_sayisi"]), help="DBSCAN ile bulunan yoğun sismik bölgeler")

    st.subheader("M ≥ 4,0 Depremlerin Harita Dağılımı")
    harita_df = df[df["magnitude"] >= 4.0].sort_values("magnitude", ascending=False).copy()
    harita_df["tarih"] = harita_df["time_utc"].dt.tz_convert("Europe/Istanbul").dt.strftime("%d.%m.%Y")
    harita_df["boyut"] = 5 + (harita_df["magnitude"] - 4.0) * 3.2

    fig = go.Figure()
    for tur in OLAY_SIRASI:
        parca = harita_df[harita_df["olay_turu"] == tur]
        fig.add_scattermap(
            lat=parca["latitude"],
            lon=parca["longitude"],
            mode="markers",
            name=tur,
            marker=dict(size=parca["boyut"], color=OLAY_RENKLERI[tur], opacity=0.78),
            customdata=parca[["tarih", "magnitude", "depth_km"]],
            hovertemplate=(
                f"{tur} · %{{customdata[0]}} · M%{{customdata[1]:.1f}}"
                "<br>Derinlik: %{customdata[2]:.0f} km<extra></extra>"
            ),
        )

    en_buyuk = df.loc[df["magnitude"].idxmax()]
    en_buyuk_ts = en_buyuk["time_utc"].tz_convert("Europe/Istanbul")
    fig.add_scattermap(
        lat=[en_buyuk["latitude"]],
        lon=[en_buyuk["longitude"]],
        mode="markers",
        name=f"En Büyük Deprem (M{sayi(en_buyuk['magnitude'], 1)})",
        marker=dict(size=16, color="#191b22"),
        hovertext=(
            f"En büyük deprem: {en_buyuk_ts:%d.%m.%Y} · "
            f"M{sayi(en_buyuk['magnitude'], 1)} · {en_yakin_yer(en_buyuk['latitude'], en_buyuk['longitude'])}"
        ),
        hoverinfo="text",
    )
    grafik_goster(harita_duzeni(fig, yukseklik=480), key="genel_harita")

    st.subheader("Yıllara Göre Deprem Sayısı (1990–2026)")
    yillik = df.groupby(["yil", "olay_turu"]).size().reset_index(name="sayi")
    fig_yil = px.bar(
        yillik,
        x="yil",
        y="sayi",
        color="olay_turu",
        category_orders={"olay_turu": OLAY_SIRASI},
        color_discrete_map=OLAY_RENKLERI,
        labels={"yil": "Yıl", "sayi": "Deprem Sayısı", "olay_turu": "Olay Türü"},
    )
    grafik_goster(grafik_duzeni(fig_yil, yukseklik=320), key="genel_yillik")
    st.caption(
        "1999 (Gölcük/Düzce), 2011 (Van) ve 2023 (Kahramanmaraş) yıllarındaki büyük sıçramalar artçı depremlerden "
        "kaynaklanır. Bağımsız ana şok sayısı yıllar boyunca çok daha dengeli seyreder."
    )


# ==================================================================
# SAYFA 2: VERİ VE ÖN İŞLEME
# ==================================================================
def sayfa_on_isleme():
    df, _, meta, mc_oncesi = veriyi_yukle()
    sayfa_basligi("Veri ve Ön İşleme (KDD Süreci)", "Hazırlık Adımı", meta)

    st.markdown(
        "Ham deprem verisi doğrudan algoritmalara verilemez: farklı kurumların aynı depremi çift kaydetmesi, "
        "eksik ölçümler ve küçük depremlerin her bölgede yakalanamaması sonuçları bozar. "
        "Aşağıda ham veriden temiz analiz kataloğuna giden **6 ön işleme adımı** yer alıyor."
    )

    yontem_notu(
        "KDD Veri Ön İşleme Adımları ve Ayrıklaştırma",
        """
Veri madenciliğinde (**KDD — Knowledge Discovery in Databases**) ham veri modellemeden önce 3 temel aşamadan geçer:

1. **Veri Temizleme:** Eksik koordinat/büyüklük satırları, 200 km'den derin hatalı ölçümler ve aynı depremin
   farklı kurumlardan (USGS, EMSC, ISC) gelen kopyaları (*10 sn, 15 km ve 0,5 büyüklük farkı içindeki yakın tekrarlar*) silindi.
2. **Veri İndirgeme (Tamamlanmışlık Eşiği — $M_c$):** Çok küçük depremler eski yıllarda ve deniz açıklarında
   eksiksiz kaydedilemez. Büyüklük dağılımının tepe noktasından hesaplanan **$M_c = 3,2$** altındaki kayıtlar elendi.
3. **Veri Dönüştürme ve Ayrıklaştırma (Discretization):** FP-Growth gibi birliktelik kuralı algoritmaları sürekli
   sayılarla değil kategorik etiketlerle çalışır. Bu yüzden sayısal sütunlardan **Derinlik Sınıfı**, **Büyüklük Sınıfı**,
   **Mevsim**, **Gün Dilimi** ve **Dönem** kategorileri türetildi.
""",
    )

    adim_df = pd.DataFrame(meta["adimlar"])
    tablo_goster(adim_df)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Büyüklük Dağılımı ve Mc Eşiği")
        mc = meta["mc"]
        m_yuvarlak = np.round(mc_oncesi, 1)
        kutular = np.round(np.arange(m_yuvarlak.min(), m_yuvarlak.max() + 0.1, 0.1), 1)
        frekans = np.array([(m_yuvarlak == x).sum() for x in kutular])
        renkler = ["#cbd5e1" if x < mc - 1e-9 else PALET[0] for x in kutular]

        fig_mc = go.Figure()
        fig_mc.add_bar(x=kutular, y=frekans, marker_color=renkler, name="Deprem Sayısı")
        fig_mc.add_vline(
            x=mc,
            line_dash="dash",
            line_color="#e76624",
            line_width=2,
            annotation_text=f"Mc = {sayi(mc, 1)} (Kesim Eşiği)",
            annotation_position="top right",
        )
        fig_mc.update_xaxes(title="Deprem Büyüklüğü (M)")
        fig_mc.update_yaxes(title="Kayıt Sayısı")
        grafik_goster(grafik_duzeni(fig_mc, yukseklik=340, lejant=False))
        st.caption(
            f"Gri çubuklar (M < {sayi(mc, 1)}) sismometre ağının her yerde eksiksiz yakalayamadığı küçük depremlerdir; "
            "analizde yanlılık yaratmaması için çıkarılmıştır."
        )

    with c2:
        st.subheader("Derinlik Kalitesi (Sabit Derinlik Sorunu)")
        d60 = df[df["depth_km"] <= 60]
        kenarlar = np.arange(0, 61, 1.0)
        fig_derinlik = go.Figure()
        for sabit_mi, etiket, renk in [
            (True, "Varsayılan Sabit Derinlik (0/5/10/33 km)", PALET[1]),
            (False, "Gerçek Çözülmüş Derinlik", PALET[0]),
        ]:
            sayim, _ = np.histogram(d60.loc[d60["sabit_derinlik"] == sabit_mi, "depth_km"], bins=kenarlar)
            fig_derinlik.add_bar(x=kenarlar[:-1] + 0.5, y=sayim, name=etiket, marker_color=renk)
        fig_derinlik.update_layout(barmode="stack")
        fig_derinlik.update_xaxes(title="Derinlik (km)")
        fig_derinlik.update_yaxes(title="Deprem Sayısı")
        grafik_goster(grafik_duzeni(fig_derinlik, yukseklik=340))
        st.caption(
            f"Depremlerin {yuzde(meta['sabit_derinlik_orani'])} kadarında kurumlar derinliği ölçemediği için "
            "otomatik 0, 5, 10 veya 33 km atamıştır. Bunlar 'Belirsiz (sabit derinlik)' olarak ayrılmıştır."
        )

    st.subheader("Temizlenmiş ve Ayrıklaştırılmış Veri Örneği")
    ornek_sutunlar = {
        "time_utc": "Zaman (TSİ)",
        "latitude": "Enlem",
        "longitude": "Boylam",
        "depth_km": "Derinlik (km)",
        "magnitude": "Büyüklük",
        "mevsim": "Mevsim",
        "gun_dilimi": "Gün Dilimi",
        "derinlik_sinifi": "Derinlik Sınıfı",
        "buyukluk_sinifi": "Büyüklük Sınıfı",
        "olay_turu": "Olay Türü",
    }

    def turkce_onizleme(tablo_df: pd.DataFrame) -> pd.DataFrame:
        cikti = tablo_df[list(ornek_sutunlar)].rename(columns=ornek_sutunlar).copy()
        cikti["Zaman (TSİ)"] = cikti["Zaman (TSİ)"].dt.tz_convert("Europe/Istanbul").dt.strftime("%d.%m.%Y %H:%M")
        return cikti

    tablo_goster(turkce_onizleme(df.tail(10)), {"Enlem": 2, "Boylam": 2, "Derinlik (km)": 1, "Büyüklük": 1})
    csv_verisi = turkce_onizleme(df).to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")
    st.download_button(
        "Temizlenmiş Veri Setini İndir (CSV)",
        data=csv_verisi,
        file_name="temiz_deprem_katalogu.csv",
        mime="text/csv",
        icon=":material/download:",
    )


# ==================================================================
# SAYFA 3: MEKÂNSAL KÜMELEME (DBSCAN & K-MEANS)
# ==================================================================
@st.cache_data(show_spinner="DBSCAN çalıştırılıyor...")
def _dbscan_hesapla(veri_df: pd.DataFrame, eps: float, min_samples: int):
    etiketler = dbscan_kumele(veri_df, eps, min_samples)
    return etiketler, kumeleri_isimlendir(veri_df, etiketler), silhouette_hesapla(veri_df, etiketler)


@st.cache_data(show_spinner="K-Means çalıştırılıyor...")
def _kmeans_hesapla(veri_df: pd.DataFrame, k: int):
    etiketler = kmeans_kumele(veri_df, k)
    return etiketler, kumeleri_isimlendir(veri_df, etiketler), silhouette_hesapla(veri_df, etiketler)


def _kume_haritasi_ciz(veri_df: pd.DataFrame, etiketler: np.ndarray, isimler: dict,
                       tumunu_renklendir: bool, yukseklik: int = 520, hafif: bool = False):
    d = veri_df.copy()
    d["Bölge"] = [isimler[e] for e in etiketler]
    sira = d["Bölge"].value_counts().index.tolist()
    sira = [ad for ad in sira if ad != GURULTU_ETIKETI] + ([GURULTU_ETIKETI] if GURULTU_ETIKETI in sira else [])
    renk_haritasi = kume_renkleri(sira, GURULTU_ETIKETI, tumunu_renklendir=tumunu_renklendir)

    d["_sira"] = (d["Bölge"] != GURULTU_ETIKETI).astype(int)
    d = d.sort_values("_sira")

    if hafif:
        fig = px.scatter_map(
            d, lat="latitude", lon="longitude", color="Bölge",
            category_orders={"Bölge": sira}, color_discrete_map=renk_haritasi, opacity=0.8,
        )
        fig.update_traces(marker=dict(size=4), hoverinfo="skip", hovertemplate=None)
        return harita_duzeni(fig, yukseklik=yukseklik, zoom=3.9).update_layout(showlegend=False), d

    d["Tarih"] = d["time_utc"].dt.tz_convert("Europe/Istanbul").dt.strftime("%d.%m.%Y")
    fig = px.scatter_map(
        d, lat="latitude", lon="longitude", color="Bölge",
        category_orders={"Bölge": sira}, color_discrete_map=renk_haritasi, opacity=0.82,
        hover_data={"Tarih": True, "magnitude": ":.1f", "depth_km": ":.0f", "latitude": False, "longitude": False},
        labels={"magnitude": "Büyüklük", "depth_km": "Derinlik (km)"},
    )
    fig.update_traces(marker=dict(size=5))
    gosterilenler = set(sira[:8]) | {GURULTU_ETIKETI}
    for iz in fig.data:
        if iz.name not in gosterilenler:
            iz.showlegend = False
    return harita_duzeni(fig, yukseklik=yukseklik, zoom=4.5), d


def sayfa_kumeleme():
    df, ms, meta, _ = veriyi_yukle()
    sayfa_basligi("1 · Deprem Bölgeleri: Mekânsal Kümeleme", "Analiz 1 · Kümeleme", meta)

    st.markdown(
        "Depremler fay hatları boyunca **uzun, ince ve kıvrımlı** kuşaklar halinde dizilir. "
        "Bu sayfada yoğunluk tabanlı **DBSCAN** ile merkez tabanlı **K-Means** algoritmalarını aynı deprem verisi "
        "üzerinde çalıştırıp **Silhouette skoru** ve harita dağılımlarıyla karşılaştırıyoruz."
    )

    c1, c2, c3, c4 = st.columns(4)
    veri_secimi = c1.radio(
        "Kümelenecek Veri",
        ["Ana şoklar", "Tüm depremler"],
        horizontal=True,
        help="Artçılar dahil edilirse tek bir büyük depremin artçı bulutu kümeleri domine eder.",
    )
    min_mag = c2.slider("En Küçük Büyüklük", float(meta["mc"]), 5.0, float(meta["mc"]), 0.1, format="%.1f")
    eps = c3.slider("DBSCAN eps (km)", 5, 50, int(meta["varsayilan_eps_km"]), 1)
    min_samples = c4.slider("DBSCAN min_samples", 5, 60, int(meta["varsayilan_min_samples"]), 1)

    kaynak_df = ms if veri_secimi == "Ana şoklar" else df
    veri = kaynak_df[kaynak_df["magnitude"] >= min_mag - 1e-9][
        ["time_utc", "latitude", "longitude", "depth_km", "magnitude"]
    ].reset_index(drop=True)

    etiket_db, isim_db, sil_db = _dbscan_hesapla(veri, eps, min_samples)
    kume_sayisi_db = int(etiket_db.max() + 1)
    if kume_sayisi_db < 2:
        st.warning("Bu parametrelerle 2'den az küme oluştu. `eps` değerini büyütmeyi veya `min_samples` değerini küçültmeyi deneyin.")
        st.stop()

    k1, k2 = st.columns([2, 2])
    esit_k = k1.checkbox("K-Means küme sayısı (k) DBSCAN ile aynı olsun", value=True)
    k_degeri = kume_sayisi_db if esit_k else k2.slider("K-Means küme sayısı (k)", 2, 80, min(kume_sayisi_db, 80))
    etiket_km, isim_km, sil_km = _kmeans_hesapla(veri, k_degeri)

    sekme1, sekme2, sekme3 = st.tabs(["DBSCAN Sonuçları", "K-Means Sonuçları", "Yöntem Karşılaştırması"])

    with sekme1:
        yontem_notu(
            "DBSCAN Nasıl Çalışır?",
            """
**DBSCAN** (*Density-Based Spatial Clustering of Applications with Noise*) kümeleri yoğun bölgeler olarak tanımlar:
- **`eps` (komşuluk yarıçapı):** İki depremin komşu sayılması için aralarındaki en fazla mesafe (km).
- **`min_samples`:** Bir bölgenin yoğun küme çekirdeği sayılması için `eps` yarıçapında bulunması gereken en az deprem sayısı.

**Avantajları:** Küme sayısını (`k`) önceden istemez, fay hatları gibi uzun ve düzensiz şekilleri yakalar ve hiçbir
fay zonuna girmeyen tekil depremleri **Dağınık (gürültü)** olarak ayırır. Dünya'nın küreselliği nedeniyle uzaklıklar
**Haversine** formülüyle hesaplanmıştır.
""",
        )
        gurultu_orani = float((etiket_db == -1).mean())
        m1, m2, m3 = st.columns(3)
        m1.metric("Bulunan Deprem Bölgesi", str(kume_sayisi_db))
        m2.metric("Dağınık (Gürültü) Oranı", yuzde(gurultu_orani))
        m3.metric("Silhouette Skoru", sayi(sil_db, 2))

        fig_db, harita_db_df = _kume_haritasi_ciz(veri, etiket_db, isim_db, tumunu_renklendir=False)
        grafik_goster(fig_db, key="harita_dbscan")
        st.caption("En çok deprem içeren ilk 8 bölge ayrı renkle, diğer bölgeler koyu griyle, dağınık depremler açık griyle gösterilmiştir.")

        st.subheader("Bölge Özet Tablosu")
        ozet_tablo = kume_ozet_tablosu(harita_db_df, "Bölge").rename(columns={
            "Ort_Buyukluk": "Ort. Büyüklük",
            "En_Buyuk": "En Büyük",
            "Medyan_Derinlik_km": "Medyan Derinlik (km)",
            "Merkez_Enlem": "Merkez Enlem",
            "Merkez_Boylam": "Merkez Boylam",
        })
        tablo_goster(ozet_tablo, {"Ort. Büyüklük": 2, "En Büyük": 1, "Medyan Derinlik (km)": 1}, yukseklik=300)

    with sekme2:
        yontem_notu(
            "K-Means Nasıl Çalışır?",
            """
**K-Means**, veriyi önceden belirlenen **`k`** adet merkeze göre böler:
1. Başlangıçta `k` merkez seçilir ve her deprem en yakın merkeze atanır.
2. Her kümenin merkezi, içindeki depremlerin ortalamasına kaydırılır ve merkezler sabitlenene kadar işlem tekrarlanır.

**Sınırlılığı:** K-Means her kümeyi merkez etrafında **yuvarlak (küresel)** varsayar ve gürültü kavramı yoktur;
denizdeki en uzak tekil depremi bile zorla bir kümeye dahil eder, uzun fay hatlarını ise parçalara böler.
""",
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Küme Sayısı (k)", str(k_degeri))
        m2.metric("Dağınık (Gürültü) Oranı", "%0", help="K-Means her noktayı mutlaka bir kümeye atar.")
        m3.metric("Silhouette Skoru", sayi(sil_km, 2))

        fig_km, _ = _kume_haritasi_ciz(veri, etiket_km, isim_km, tumunu_renklendir=True)
        grafik_goster(fig_km, key="harita_kmeans")

    with sekme3:
        yontem_notu(
            "Silhouette Skoru Nedir ve Neden Tek Başına Yeterli Değildir?",
            r"""
**Silhouette Skoru**, bir noktanın kendi kümesine ne kadar yakın ($a$), en yakın komşu kümeye ne kadar uzak ($b$) olduğunu ölçer:

$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$

Skor **$-1$ ile $+1$** arasındadır ($+1$'e yaklaştıkça kümeler kendi içinde sıkı ve birbirinden ayrıktır).
Ancak bu formül **yuvarlak kümeleri ödüllendirir**: uzun bir fay hattının iki ucundaki depremler birbirine uzak olduğu için
DBSCAN'in Silhouette skoru doğal olarak daha düşük çıkar. Bu durum, veri madenciliğinde **alan bilgisinin (jeolojik gerçekliğin)**
tek bir sayısal skordan daha kritik olduğunu gösterir.
""",
        )
        karsilastirma_df = pd.DataFrame({
            "Karşılaştırma Ölçütü": [
                "Küme / Bölge Sayısı",
                "Dağınık (Gürültü) Ayırma",
                "Silhouette Skoru (-1 ile +1 arası)",
                "Küme Şekli Varsayımı",
                "Küme Sayısı (k) Önceden Gerekli mi?",
            ],
            "DBSCAN": [
                str(kume_sayisi_db),
                f"Evet ({yuzde(gurultu_orani)} gürültü ayrıldı)",
                sayi(sil_db, 2),
                "Serbest şekilli (uzun fay hatlarına uygun)",
                "Hayır (veriden kendi bulur)",
            ],
            "K-Means": [
                str(k_degeri),
                "Hayır (%0 — tüm noktaları zorla atar)",
                sayi(sil_km, 2),
                "Yuvarlak / dışbükey (Voronoi hücreleri)",
                "Evet (kullanıcı verir)",
            ],
        })
        tablo_goster(karsilastirma_df)

        st.info(
            f"**Yorum:** K-Means daha yüksek Silhouette skoru ({sayi(sil_km, 2)} vs {sayi(sil_db, 2)}) üretse de "
            "haritayı yapay yuvarlak bölgelere böler. **DBSCAN** ise Kuzey Anadolu Fayı, Doğu Anadolu Fayı, Ege grabenleri "
            "ve Helen-Kıbrıs yaylarını hiçbir jeoloji bilgisi verilmeden doğal şekliyle yakalar.",
            icon=":material/lightbulb:",
        )

        sol, sag = st.columns(2)
        with sol:
            st.markdown("**DBSCAN (Yoğunluk Tabanlı)**")
            grafik_goster(_kume_haritasi_ciz(veri, etiket_db, isim_db, False, yukseklik=370, hafif=True)[0], key="kmp_db")
        with sag:
            st.markdown("**K-Means (Merkez Tabanlı)**")
            grafik_goster(_kume_haritasi_ciz(veri, etiket_km, isim_km, True, yukseklik=370, hafif=True)[0], key="kmp_km")


# ==================================================================
# SAYFA 4: ARTÇI DEPREM ANALİZİ
# ==================================================================
def sayfa_artci():
    df, ms, meta, _ = veriyi_yukle()
    sayfa_basligi("2 · Artçı Analizi: Zamandaki Örüntüler", "Analiz 2 · Artçı Ayrıştırma", meta)

    st.markdown(
        "Büyük bir depremden sonra aynı kırık hattında yüzlerce **artçı deprem** meydana gelir. "
        "Veri madenciliğinde kümeleme ve birliktelik kurallarının tek bir büyük olayın binlerce artçısından "
        "etkilenmemesi için **Gardner-Knopoff (1974)** algoritmasıyla ana şoklar ve artçılar ayrıştırılmıştır."
    )

    with yontem_notu("Gardner-Knopoff (1974) Uzay-Zaman Penceresi Nasıl Çalışır?"):
        st.markdown(
            "1. Katalogdaki tüm depremler **en büyükten en küçüğe** doğru sıralanır.\n"
            "2. En büyük deprem **Ana şok** seçilir. Büyüklüğüne ($M$) göre bir etki yarıçapı $L(M)$ ve süre penceresi $T(M)$ hesaplanır.\n"
            "3. Bu mesafe ve süre penceresi içine düşen daha küçük depremler ana şoktan sonraysa **Artçı**, "
            "öncesindeyse (en fazla 30 gün içinde) **Öncü** olarak işaretlenir.\n"
            "4. İşaretlenmemiş bir sonraki en büyük depreme geçilerek tüm katalog taranır.\n\n"
            "**Örnek Pencere Boyutları:**"
        )
        ornek_m = np.array([4.0, 5.0, 6.0, 7.0, 7.8])
        ornek_l, ornek_t = gk_penceresi(ornek_m)
        tablo_goster(
            pd.DataFrame({
                "Ana Şok Büyüklüğü (M)": ornek_m,
                "Mesafe Penceresi L (km)": ornek_l.round(0),
                "Süre Penceresi T (gün)": ornek_t.round(0),
            }),
            {"Ana Şok Büyüklüğü (M)": 1, "Mesafe Penceresi L (km)": 0, "Süre Penceresi T (gün)": 0},
        )

    st.subheader("Artçıları Ayırmak Kataloğu Nasıl Değiştiriyor?")
    yillik_karsilastirma = pd.DataFrame({
        "Yıl": sorted(df["yil"].unique()),
    })
    yillik_karsilastirma["Tüm Depremler"] = yillik_karsilastirma["Yıl"].map(df.groupby("yil").size()).fillna(0)
    yillik_karsilastirma["Sadece Ana Şoklar"] = yillik_karsilastirma["Yıl"].map(ms.groupby("yil").size()).fillna(0)
    uzun_df = yillik_karsilastirma.melt(id_vars="Yıl", var_name="Katalog", value_name="Deprem Sayısı")

    fig_cizgi = px.line(
        uzun_df, x="Yıl", y="Deprem Sayısı", color="Katalog", markers=True,
        color_discrete_sequence=[PALET[2], PALET[0]],
    )
    grafik_goster(grafik_duzeni(fig_cizgi, yukseklik=320), key="artci_yillik_cizgi")

    st.divider()
    st.subheader("Büyük Bir Depremin Artçı Dizisini İncele")
    adaylar = ms[ms["magnitude"] >= 5.5].sort_values("magnitude", ascending=False).copy()
    adaylar["etiket"] = adaylar.apply(
        lambda r: (
            f"{r.time_utc.tz_convert('Europe/Istanbul'):%d.%m.%Y} · "
            f"M{sayi(r.magnitude, 1)} · {en_yakin_yer(r.latitude, r.longitude)} yakını"
        ),
        axis=1,
    )
    secim = st.selectbox("İncelenecek Ana Şoku Seçin (M ≥ 5,5)", adaylar["etiket"].tolist())
    ana = adaylar[adaylar["etiket"] == secim].iloc[0]

    dizi = df[(df["dizi_id"] == ana.dizi_id) & (df["olay_turu"] == "Artçı")].copy()
    dizi["gun"] = (dizi["time_utc"] - ana.time_utc).dt.total_seconds() / 86400.0
    n_artci = len(dizi)
    max_artci = dizi["magnitude"].max() if n_artci else np.nan

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Ana Şok Büyüklüğü", f"M{sayi(ana.magnitude, 1)}")
    k2.metric("Kaydedilen Artçı (M ≥ 3,2)", tam(n_artci))
    k3.metric("En Büyük Artçı", f"M{sayi(max_artci, 1)}" if n_artci else "–")
    k4.metric("Artçı Dizisi Süresi", f"{sayi(dizi['gun'].max(), 0)} gün" if n_artci else "0 gün")

    sol, sag = st.columns([1.4, 1])
    with sol:
        if n_artci:
            dizi["Tarih"] = dizi["time_utc"].dt.tz_convert("Europe/Istanbul").dt.strftime("%d.%m.%Y %H:%M")
            fig_dizi = px.scatter_map(
                dizi,
                lat="latitude",
                lon="longitude",
                color="gun",
                size="magnitude",
                size_max=11,
                color_continuous_scale=MAVI_SKALA[::-1],
                hover_data={"Tarih": True, "magnitude": ":.1f", "gun": ":.1f", "latitude": False, "longitude": False},
                labels={"magnitude": "Büyüklük", "gun": "Geçen Gün"},
            )
            fig_dizi.add_scattermap(
                lat=[ana.latitude],
                lon=[ana.longitude],
                mode="markers",
                name=f"Ana Şok (M{sayi(ana.magnitude, 1)})",
                marker=dict(size=17, color="#e76624"),
            )
            grafik_goster(
                harita_duzeni(fig_dizi, yukseklik=430, zoom=6.2, merkez={"lat": ana.latitude, "lon": ana.longitude}),
                key="artci_dizi_harita",
            )
        else:
            st.info("Bu ana şok için M ≥ 3,2 eşiğinin üzerinde artçı kaydı bulunmuyor.")

    with sag:
        if n_artci:
            ilk60 = dizi[dizi["gun"] <= 60]
            gunluk = ilk60.groupby(np.floor(ilk60["gun"]).astype(int)).size().reindex(range(0, 61), fill_value=0)
            fig_gunluk = px.bar(
                x=gunluk.index,
                y=gunluk.values,
                labels={"x": "Ana Şoktan Sonra Geçen Gün", "y": "Günlük Artçı Sayısı"},
                title="İlk 60 Günde Artçıların Azalma Düzeni",
                color_discrete_sequence=[PALET[0]],
            )
            grafik_goster(grafik_duzeni(fig_gunluk, yukseklik=210, lejant=False), key="artci_gunluk")

        sinif_ort = (
            ms.groupby("buyukluk_sinifi", observed=False)["artci_sayisi"]
            .mean()
            .reindex(BUYUKLUK_ETIKETLERI)
            .reset_index()
        )
        sinif_ort.columns = ["Ana Şok Büyüklük Sınıfı", "Ortalama Artçı Sayısı"]
        fig_ort = px.bar(
            sinif_ort,
            x="Ana Şok Büyüklük Sınıfı",
            y="Ortalama Artçı Sayısı",
            text_auto=".1f",
            title="Ana Şok Büyüdükçe Ortalama Artçı Sayısı",
            color_discrete_sequence=[PALET[1]],
        )
        grafik_goster(grafik_duzeni(fig_ort, yukseklik=210, lejant=False), key="artci_sinif_ort")


# ==================================================================
# SAYFA 5: BİRLİKTELİK KURALLARI (FP-GROWTH)
# ==================================================================
@st.cache_data(show_spinner="FP-Growth kuralları çıkarılıyor...")
def _kurallari_getir(ms: pd.DataFrame, oznitelikler: tuple, min_sup: float, min_conf: float,
                     min_lift: float, max_len: int, gizle: bool):
    return fpgrowth_kurallari(ms, list(oznitelikler), min_sup, min_conf, min_lift, max_len, gizle)


def sayfa_kurallar():
    _, ms, meta, _ = veriyi_yukle()
    sayfa_basligi("3 · Birliktelik Kuralları Madenciliği", "Analiz 3 · FP-Growth", meta)

    st.markdown(
        "Market sepeti analizinde olduğu gibi her **bağımsız ana şok** bir sepet, depremin özellikleri ise "
        "sepetteki ürünler olarak modellendi (`Bölge=Kıbrıs`, `Derinlik=Derin (>40 km)`, `Büyüklük=M5-5.9` vb.). "
        "**FP-Growth** algoritmasıyla özellikler arasındaki güçlü **`Eğer → İse`** kuralları keşfedildi."
    )

    yontem_notu(
        "FP-Growth ve Destek (Support), Güven (Confidence), Lift Kavramları",
        r"""
Bir **$X \rightarrow Y$** (*"Eğer $X$ varsa $Y$ de vardır"*) kuralının gücünü ölçen 3 temel metrik vardır ($N$: toplam ana şok sayısı):

1. **Destek (Support) $= \frac{\text{Sayı}(X \cup Y)}{N}$:** Kuralın tüm veri setinde ne kadar yaygın görüldüğüdür.
2. **Güven (Confidence) $= \frac{\text{Sayı}(X \cup Y)}{\text{Sayı}(X)} = P(Y \mid X)$:** $X$ gerçekleştiğinde $Y$'nin gerçekleşme olasılığıdır.
3. **Lift $= \frac{\text{Güven}(X \rightarrow Y)}{\text{Destek}(Y)}$:** $X$'in varlığı $Y$ olasılığını normal ortalamaya göre **kaç kat** artırıyor?
   - **Lift $= 1$:** İki özellik birbirinden bağımsızdır (tesadüfi birliktelik).
   - **Lift $> 1$:** Pozitif ve anlamlı birliktelik vardır (kurallar **Lift** değerine göre sıralanır).

**Neden Apriori yerine FP-Growth?** Her iki algoritma da birebir aynı kuralları bulur; ancak Apriori her adımda binlerce aday küme üretip veriyi defalarca tararken, **FP-Growth** veriyi tek bir **FP-Ağacına** sıkıştırıp yalnızca 2 taramayla çok daha hızlı sonuç üretir.
""",
    )

    ust1, ust2 = st.columns([3, 1.5])
    varsayilan_ozn = [k for k in KURAL_OZNITELIKLERI if k not in ("mevsim", "gun_dilimi")]
    secili_ozn = ust1.multiselect(
        "Sepete Dahil Edilecek Öznitelikler",
        list(KURAL_OZNITELIKLERI),
        default=varsayilan_ozn,
        format_func=lambda k: KURAL_OZNITELIKLERI[k],
        help=f"'{SABIT_DERINLIK_ETIKETI}' olan kayıtlarda derinlik ölçümü belirsiz olduğu için sepete eklenmez.",
    )
    hedef = ust2.selectbox(
        "Sağ Taraf (İse) Filtresi",
        ["Hepsi"] + [KURAL_OZNITELIKLERI[k] for k in secili_ozn],
    )

    p1, p2, p3, p4, p5 = st.columns(5)
    min_sup = p1.number_input("En Az Destek", 0.001, 0.50, 0.005, 0.001, format="%.3f")
    min_conf = p2.slider("En Az Güven", 0.10, 1.00, 0.40, 0.05, format="%.2f")
    min_lift = p3.slider("En Az Lift", 1.0, 10.0, 1.3, 0.1, format="%.1f")
    max_len = p4.slider("En Fazla Öğe", 2, 4, 3)
    gizle = p5.checkbox("Alt kuralları sadeleştir", value=True)

    if len(secili_ozn) < 2:
        st.warning("Kural çıkarımı için en az 2 öznitelik seçmelisiniz.")
    else:
        kurallar, sik_kume_sayisi = _kurallari_getir(
            ms, tuple(secili_ozn), min_sup, min_conf, min_lift, max_len, gizle
        )
        if hedef != "Hepsi" and not kurallar.empty:
            kurallar = kurallar[kurallar["consequents"].apply(lambda s: all(x.startswith(hedef + "=") for x in s))]

        m1, m2, m3 = st.columns(3)
        m1.metric("Toplam Sepet (Ana Şok)", tam(len(ms)))
        m2.metric("Sık Öğe Kümesi", tam(sik_kume_sayisi))
        m3.metric("Bulunan Kural Sayısı", str(len(kurallar)))

        if kurallar.empty:
            st.info("Seçilen eşiklerle kural bulunamadı. Destek, güven veya lift eşiğini düşürmeyi deneyin.")
        else:
            gosterim = kurallar[["Eğer", "İse", "Destek", "Güven", "Lift", "Olay"]]
            tablo_goster(gosterim, {"Destek": 3, "Güven": 2, "Lift": 2, "Olay": 0}, yukseklik=380)
            st.download_button(
                "Bulunan Kuralları İndir (CSV)",
                data=gosterim.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                file_name="birliktelik_kurallari.csv",
                mime="text/csv",
                icon=":material/download:",
            )

            fig_kural = px.scatter(
                gosterim,
                x="Destek",
                y="Güven",
                color="Lift",
                color_continuous_scale=MAVI_SKALA[2:],
                hover_data={"Eğer": True, "İse": True, "Lift": ":.2f", "Destek": ":.3f", "Güven": ":.2f"},
                title="Kuralların Destek – Güven – Lift Dağılımı",
            )
            fig_kural.update_traces(marker=dict(size=10, line=dict(color="#ffffff", width=1.5)))
            grafik_goster(grafik_duzeni(fig_kural, yukseklik=360, lejant=False), key="kural_scatter")

    # --- Yaygın inanış kontrolü (Görsel oran karşılaştırması) ---
    st.divider()
    st.subheader('Yaygın İnanış Kontrolü: "Depremler Gece veya Yazın Daha Büyük Olur mu?"')
    st.markdown(
        "Halk arasında büyük depremlerin gece saatlerinde veya sıcak yaz aylarında daha sık yaşandığına dair "
        "yaygın bir inanış vardır. Veri madenciliği perspektifiyle her mevsimde ve her gün diliminde **ana şokların "
        "yüzde kaçının M ≥ 4,0 olduğuna** baktığımızda oranların neredeyse birebir aynı olduğu görülür:"
    )

    ms_oran = ms.assign(m4_ustu=(ms["magnitude"] >= 4.0) * 100.0)
    g1, g2 = st.columns(2)
    with g1:
        mevsim_sira = ["İlkbahar", "Yaz", "Sonbahar", "Kış"]
        mevsim_df = ms_oran.groupby("mevsim")["m4_ustu"].mean().reindex(mevsim_sira).reset_index()
        mevsim_df.columns = ["Mevsim", "M ≥ 4 Ana Şok Oranı (%)"]
        fig_m = px.bar(
            mevsim_df, x="Mevsim", y="M ≥ 4 Ana Şok Oranı (%)", text_auto=".1f",
            color_discrete_sequence=[PALET[0]], title="Mevsimlere Göre M ≥ 4 Deprem Oranı",
        )
        fig_m.update_yaxes(range=[0, 30])
        grafik_goster(grafik_duzeni(fig_m, yukseklik=300, lejant=False), key="inanis_mevsim")

    with g2:
        saat_df = ms_oran.groupby("gun_dilimi")["m4_ustu"].mean().reindex(GUN_DILIMI_ETIKETLERI).reset_index()
        saat_df.columns = ["Gün Dilimi", "M ≥ 4 Ana Şok Oranı (%)"]
        fig_s = px.bar(
            saat_df, x="Gün Dilimi", y="M ≥ 4 Ana Şok Oranı (%)", text_auto=".1f",
            color_discrete_sequence=[PALET[2]], title="Gün Dilimine Göre M ≥ 4 Deprem Oranı",
        )
        fig_s.update_yaxes(range=[0, 30])
        grafik_goster(grafik_duzeni(fig_s, yukseklik=300, lejant=False), key="inanis_saat")

    st.caption(
        "Sonuç: Tüm mevsimlerde ve tüm saat dilimlerinde M ≥ 4 deprem oranı %15–%18 bandında sabittir "
        "(Lift ≈ 1,0). Veri bu yaygın inanışı desteklememektedir."
    )


# ==================================================================
# SAYFA 6: BULGULAR VE SONUÇ
# ==================================================================
def sayfa_bulgular():
    df, ms, meta, _ = veriyi_yukle()
    sayfa_basligi("Bulgular ve Sonuç", "Proje Özeti", meta)

    st.subheader("Kullanılan Veri Madenciliği Yöntemleri")
    st.markdown(
        """
| Aşama | Kullanılan Yöntem | Öğrenme Türü | Projedeki Amacı |
|---|---|---|---|
| **1. Veri Ön İşleme** | Temizleme, Yakın Tekrar Ayıklama, $M_c$ Kesimi, Ayrıklaştırma | KDD Ön İşleme | Hatalı/mükerrer kayıtları elemek ve kategorik özellikler üretmek |
| **2. Artçı Ayrıştırma** | **Gardner-Knopoff (1974)** Uzay-Zaman Penceresi | Kural Tabanlı | Bağımlı artçıları ayırıp bağımsız ana şok kataloğu elde etmek |
| **3. Mekânsal Kümeleme** | **DBSCAN** (Haversine) ve **K-Means** | Denetimsiz Öğrenme | Türkiye'nin aktif sismik bölgelerini ve fay kuşaklarını keşfetmek |
| **4. Küme Değerlendirme** | **Silhouette Skoru** + Alan Bilgisi | İç Değerlendirme | Yoğunluk ve merkez tabanlı kümelemeyi karşılaştırmak |
| **5. Birliktelik Kuralları** | **FP-Growth** (Destek, Güven, Lift) | Denetimsiz Öğrenme | Deprem özellikleri arasındaki `Eğer → İse` ilişkilerini çıkarmak |
"""
    )

    # Canlı özet hesaplamaları
    etiket_db = ms["kume"].to_numpy()
    gurultu_orani = float((etiket_db == -1).mean())
    sil_db = silhouette_hesapla(ms, etiket_db)
    sil_km = silhouette_hesapla(ms, kmeans_kumele(ms, meta["kume_sayisi"]))
    en_yogun = ", ".join(
        f"**{bolge}** ({tam(adet)})"
        for bolge, adet in ms[ms["bolge"] != GURULTU_ETIKETI]["bolge"].value_counts().head(5).items()
    )

    oranlar = df["olay_turu"].value_counts(normalize=True)
    bagimli_oran = float(oranlar.get("Artçı", 0) + oranlar.get("Öncü", 0))

    derin_genel = float((ms["derinlik_sinifi"] == "Derin (>40 km)").mean())
    derin_ornekler = []
    for bolge in ["Kıbrıs", "Antalya", "Doğu Akdeniz"]:
        b_mask = ms["bolge"] == bolge
        if b_mask.sum() >= 20:
            guven = float((b_mask & (ms["derinlik_sinifi"] == "Derin (>40 km)")).sum() / b_mask.sum())
            lift = guven / max(derin_genel, 1e-9)
            derin_ornekler.append(f"**Bölge={bolge} → Derin (>40 km)** (Güven: {sayi(guven, 2)}, Lift: {sayi(lift, 1)})")

    st.subheader("1 · Mekânsal Kümeleme Bulguları")
    st.markdown(
        f"- **DBSCAN** (`eps = {sayi(meta['varsayilan_eps_km'], 0)} km`, `min_samples = {meta['varsayilan_min_samples']}`), "
        f"küme sayısı önceden verilmeden Türkiye çevresinde **{meta['kume_sayisi']} deprem bölgesi** keşfetti; "
        f"ana şokların **{yuzde(gurultu_orani)}** kadarı dağınık (gürültü) deprem olarak ayrıldı.\n"
        f"- En yoğun ana şok bölgeleri: {en_yogun}.\n"
        f"- **K-Means vs DBSCAN:** Silhouette skoru K-Means'te **{sayi(sil_km, 2)}**, DBSCAN'de **{sayi(sil_db, 2)}** "
        "çıkmıştır. Silhouette yuvarlak kümeleri ödüllendirdiği için K-Means sayısal olarak yüksek görünse de, "
        "uzun ve ince fay hatlarını gerçeğe uygun yakalayan yöntem **DBSCAN** olmuştur."
    )

    st.subheader("2 · Zamansal Artçı Bulguları")
    st.markdown(
        f"- Analiz eşiği (M ≥ {sayi(meta['mc'], 1)}) üzerindeki depremlerin **{yuzde(bagimli_oran)}** kadarı "
        "bağımsız bir olay değil, büyük bir depremin **artçısı veya öncüsüdür**.\n"
        "- Artçılar ayıklandığında 1999, 2011 ve 2023 yıllarındaki aşırı deprem zirveleri ortadan kalkmakta; "
        "böylece kümeleme ve kural madenciliği tek bir büyük depremin tekrarlarından korunmaktadır."
    )

    st.subheader("3 · Birliktelik Kuralları Bulguları")
    st.markdown(
        f"- Tüm ana şoklar içinde 40 km'den derin deprem oranı yalnızca **{yuzde(derin_genel)}** iken; "
        + ", ".join(derin_ornekler)
        + " kuralları öne çıkmıştır. Algoritma, Afrika levhasının Anadolu altına daldığı **Helen ve Kıbrıs dalma-batma yaylarını** "
        "hiçbir jeoloji bilgisi verilmeden veriden kendi keşfetmiştir.\n"
        "- Mevsim ve gün dilimi incelemesinde M ≥ 4 deprem oranının her mevsim ve saatte **%15–%18** aralığında "
        "sabit kaldığı, yani deprem büyüklüğünün gece/gündüz veya mevsimle ilişkisi olmadığı doğrulanmıştır."
    )

    st.subheader("Sınırlılıklar ve Kaynakça")
    st.markdown(
        f"- **Veri Sınırlılıkları:** Birleşik katalog farklı büyüklük ölçeklerini ($M_d, M_L, m_b, M_w$) bir arada "
        f"içermektedir ve kayıtların {yuzde(meta['sabit_derinlik_orani'])} kadarında derinlik kurumlarca sabit "
        "(0/5/10/33 km) atanmıştır (bu kayıtlar kural madenciliğinde derinlik öğesi dışına alınmıştır).\n"
        "- **Temel Kaynaklar:** Ester vd. (1996) *DBSCAN (KDD-96)* · Han, Pei & Yin (2000) *FP-Growth (SIGMOD)* · "
        "Gardner & Knopoff (1974) *Aftershock Declustering (BSSA)*."
    )
