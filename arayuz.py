"""Ortak veri yükleme (önbellekli), grafik/harita düzeni ve arayüz yardımcıları."""
import html
import inspect
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from algoritmalar import (
    VARSAYILAN_EPS_KM,
    VARSAYILAN_MIN_SAMPLES,
    ana_sok_ozeti,
    dbscan_kumele,
    gardner_knopoff,
    kumeleri_isimlendir,
)
from veri import KOK_DIZIN, REFERANS_YERLER, VERI_DOSYASI, on_isleme

# Renk paleti (sunum slaytlarıyla birebir uyumlu)
PALET = ["#0e9fae", "#e76624", "#9887ef", "#d28e05", "#e5489c", "#0aac23", "#2f6fd6", "#eb6263"]
OLAY_RENKLERI = {"Ana şok": "#0e9fae", "Artçı": "#9887ef", "Öncü": "#d28e05"}
OLAY_SIRASI = ["Ana şok", "Artçı", "Öncü"]
MAVI_SKALA = ["#e3f6f8", "#bfe9ed", "#8fd8df", "#5dc3cd", "#2fa9b5", "#0e8f9c", "#0b6f79"]
DIGER_KUME_RENGI = "#9aa4b2"
GURULTU_RENGI = "#d5d9df"

HARITA_MERKEZI = {"lat": 39.0, "lon": 35.25}
HARITA_SEHIRLERI = [
    "İstanbul", "Ankara", "İzmir", "Bursa", "Antalya", "Adana", "Konya", "Kayseri",
    "Samsun", "Trabzon", "Erzurum", "Van", "Diyarbakır", "Malatya", "Kahramanmaraş", "Hatay",
]

_PLOTLY_GENISLIK = {"width": "stretch"} if "width" in inspect.signature(st.plotly_chart).parameters else {"use_container_width": True}
_TABLO_GENISLIK = {"width": "stretch"} if "width" in inspect.signature(st.dataframe).parameters else {"use_container_width": True}


# ------------------------------------------------------------------ Veri yükleme ve önbellek
@st.cache_data(show_spinner="Deprem kataloğu okunuyor ve veri madenciliği adımları hazırlanıyor...")
def veriyi_yukle():
    """Ham kataloğu bir kez okur; ön işleme, artçı ayrıştırma ve varsayılan DBSCAN kümelemesini yapar."""
    dosya = VERI_DOSYASI if VERI_DOSYASI.exists() else (KOK_DIZIN / "data" / "raw" / "katalog_1990_2026.parquet")
    if not dosya.exists():
        st.error(f"Veri dosyası bulunamadı: `{VERI_DOSYASI}`")
        st.stop()

    ham_df = pd.read_parquet(dosya)
    df, rapor, mc_oncesi = on_isleme(ham_df)
    df = gardner_knopoff(df)
    ms = ana_sok_ozeti(df)

    etiketler = dbscan_kumele(ms, VARSAYILAN_EPS_KM, VARSAYILAN_MIN_SAMPLES)
    isimler = kumeleri_isimlendir(ms, etiketler)
    ms["kume"] = etiketler
    ms["bolge"] = [isimler[e] for e in etiketler]

    meta = {
        "kaynak": "USGS + EMSC + ISC Birleşik Türkiye Kataloğu",
        "ilk_olay": str(df["time_utc"].min()),
        "son_olay": str(df["time_utc"].max()),
        "mc": rapor["mc"],
        "n_ham": rapor["n_ham"],
        "n_temiz": rapor["n_temiz"],
        "sabit_derinlik_orani": rapor["sabit_derinlik_orani"],
        "adimlar": rapor["adimlar"],
        "varsayilan_eps_km": VARSAYILAN_EPS_KM,
        "varsayilan_min_samples": VARSAYILAN_MIN_SAMPLES,
        "olay_turu_sayilari": {k: int(v) for k, v in df["olay_turu"].value_counts().items()},
        "kume_sayisi": int(etiketler.max() + 1),
    }
    return df, ms, meta, mc_oncesi


# ------------------------------------------------------------------ Türkçe sayı biçimlendirme
def sayi(deger, basamak: int = 2) -> str:
    """Sayıyı Türkçe ondalık biçimine çevirir: 1234.5 -> '1.234,50'."""
    if deger is None or pd.isna(deger):
        return "–"
    metin = f"{float(deger):,.{basamak}f}"
    return metin.replace(",", "\0").replace(".", ",").replace("\0", ".")


def tam(deger) -> str:
    """Binlik ayraçlı tam sayı: 49751 -> '49.751'."""
    return sayi(deger, 0)


def yuzde(oran, basamak: int = 0) -> str:
    """Oranı yüzdeye çevirir: 0.66 -> '%66'."""
    return "%" + sayi(oran * 100, basamak)


def tablo_goster(df: pd.DataFrame, basamak: int | dict = 2, yukseklik: int | None = None):
    """DataFrame'i Türkçe sayı biçimiyle ve tam genişlikte ekrana çizer."""
    sayisal = df.select_dtypes("number").columns
    if isinstance(basamak, dict):
        fmt = {
            c: (lambda v, k=basamak.get(c, 0 if pd.api.types.is_integer_dtype(df[c]) else 2): sayi(v, k))
            for c in sayisal
        }
    else:
        fmt = {
            c: (lambda v, k=(0 if pd.api.types.is_integer_dtype(df[c]) else basamak): sayi(v, k))
            for c in sayisal
        }
    ek_arg = {"height": yukseklik} if yukseklik else {}
    st.dataframe(df.style.format(fmt), hide_index=True, **_TABLO_GENISLIK, **ek_arg)


# ------------------------------------------------------------------ Arayüz ve grafik bileşenleri
def stil_yukle():
    """CSS dosyasını sayfaya uygular."""
    css_yolu = KOK_DIZIN / "assets" / "style.css"
    if css_yolu.exists():
        st.html(f"<style>{css_yolu.read_text(encoding='utf-8')}</style>")


def sayfa_basligi(baslik: str, ust_etiket: str, meta: dict | None = None):
    """Sayfa başlığını ve varsa veri seti özet etiketlerini gösterir."""
    etiket_html = ""
    if meta:
        t1 = pd.Timestamp(meta["ilk_olay"][:10]).strftime("%Y")
        t2 = pd.Timestamp(meta["son_olay"][:10]).strftime("%Y")
        ogeler = [
            ("Veri", meta["kaynak"]),
            ("Dönem", f"{t1}–{t2}"),
            ("Eşik", f"M ≥ {sayi(meta['mc'], 1)}"),
            ("Kayıt", f"{tam(meta['n_temiz'])} deprem"),
        ]
        cipler = "".join(
            f'<span class="dz-chip">{k}: <b>{html.escape(str(v))}</b></span>' for k, v in ogeler
        )
        etiket_html = f'<div class="dz-chips">{cipler}</div>'
    st.html(
        f'<p class="dz-eyebrow">{html.escape(ust_etiket)}</p>'
        f'<h1 class="dz-title">{html.escape(baslik)}</h1>{etiket_html}'
    )


def yontem_notu(baslik: str, metin: str | None = None, acik: bool = False):
    """Sunumda ve çalışırken yöntemin mantığını adım adım anlatan açılır kutu."""
    kutu = st.expander(f":material/menu_book: Yöntem Notu: {baslik}", expanded=acik)
    if metin:
        kutu.markdown(metin)
    return kutu


def kume_renkleri(kume_adlari: list[str], gurultu_adi: str, tumunu_renklendir: bool = False) -> dict:
    """En büyük 8 kümeye ayrı renk, kalanlara gri ve gürültüye açık gri atar."""
    renkler = {}
    gercek = [ad for ad in kume_adlari if ad != gurultu_adi]
    for i, ad in enumerate(gercek):
        if tumunu_renklendir:
            renkler[ad] = PALET[i % len(PALET)]
        else:
            renkler[ad] = PALET[i] if i < 8 else DIGER_KUME_RENGI
    renkler[gurultu_adi] = GURULTU_RENGI
    return renkler


def grafik_duzeni(fig: go.Figure, yukseklik: int = 360, lejant: bool = True) -> go.Figure:
    """Tüm Plotly grafiklerine sade ve okunaklı ortak görünüm kazandırır."""
    fig.update_layout(
        height=yukseklik,
        margin=dict(l=10, r=10, t=45 if fig.layout.title.text else 25, b=10),
        font=dict(family="Inter, Segoe UI, sans-serif", size=13, color="#2d3340"),
        plot_bgcolor="#ffffff",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=lejant,
        colorway=PALET,
        separators=",.",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None) if lejant else None,
    )
    fig.update_xaxes(showgrid=False, linecolor="#d5dae3")
    fig.update_yaxes(gridcolor="#eef1f6", zeroline=False, linecolor="#d5dae3")
    return fig


def harita_duzeni(fig: go.Figure, yukseklik: int = 500, zoom: float = 4.4, merkez: dict | None = None) -> go.Figure:
    """Haritalara Türkçe şehir adları ve ortak yakınlaştırma düzeni ekler."""
    sehirler = [(ad, REFERANS_YERLER[ad]) for ad in HARITA_SEHIRLERI]
    fig.add_trace(
        go.Scattermap(
            lat=[s[1][0] for s in sehirler],
            lon=[s[1][1] for s in sehirler],
            text=[s[0] for s in sehirler],
            mode="text",
            textfont=dict(size=11, color="#3f4550"),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.update_layout(
        map=dict(style="carto-positron-nolabels", center=merkez or HARITA_MERKEZI, zoom=zoom),
        height=yukseklik,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="#ffffff",
        legend=dict(
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#dfe3ec",
            borderwidth=1,
            x=0.01,
            y=0.99,
            title=None,
        ),
    )
    return fig


def grafik_goster(fig: go.Figure, key: str | None = None):
    """Plotly grafiğini temiz araç çubuğuyla gösterir."""
    st.plotly_chart(fig, config={"displaylogo": False}, key=key, **_PLOTLY_GENISLIK)
