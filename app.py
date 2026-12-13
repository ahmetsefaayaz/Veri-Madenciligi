"""Türkiye Deprem Verisinden Örüntü Madenciliği — Streamlit Uygulaması.

Çalıştırma:
    streamlit run app.py
"""
import streamlit as st

from arayuz import stil_yukle, tam, veriyi_yukle
from sayfalar import (
    sayfa_artci,
    sayfa_bulgular,
    sayfa_genel_bakis,
    sayfa_kumeleme,
    sayfa_kurallar,
    sayfa_on_isleme,
)
from veri import KOK_DIZIN

st.set_page_config(
    page_title="Deprem Örüntü Madenciliği",
    page_icon="🌍",
    layout="wide",
)

stil_yukle()
st.logo(str(KOK_DIZIN / "assets" / "logo-light.svg"), size="large")

sayfalar = {
    "Genel": [
        st.Page(sayfa_genel_bakis, title="Genel Bakış", icon=":material/public:", default=True),
    ],
    "Veri Madenciliği Adımları": [
        st.Page(sayfa_on_isleme, title="Veri ve Ön İşleme", icon=":material/cleaning_services:", url_path="on-isleme"),
        st.Page(sayfa_kumeleme, title="1 · Deprem Bölgeleri", icon=":material/scatter_plot:", url_path="kumeleme"),
        st.Page(sayfa_artci, title="2 · Artçı Analizi", icon=":material/timeline:", url_path="artci"),
        st.Page(sayfa_kurallar, title="3 · Birliktelik Kuralları", icon=":material/account_tree:", url_path="kurallar"),
    ],
    "Özet": [
        st.Page(sayfa_bulgular, title="Bulgular ve Sonuç", icon=":material/lightbulb:", url_path="bulgular"),
    ],
}

nav = st.navigation(sayfalar)
_, _, meta, _ = veriyi_yukle()

with st.sidebar:
    st.divider()
    st.caption(
        f"**Veri Seti:** 1990–2026 Türkiye Kataloğu\n\n"
        f"**Ham / Temiz Kayıt:** {tam(meta['n_ham'])} → {tam(meta['n_temiz'])}\n\n"
        "Sayfalardaki **Yöntem Notu** kutuları kullanılan veri madenciliği algoritmalarını adım adım açıklar."
    )

nav.run()
