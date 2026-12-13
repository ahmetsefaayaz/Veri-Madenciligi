# Türkiye Deprem Verisinden Örüntü Madenciliği

Türkiye ve yakın çevresinde **1990–2026** yılları arasında kaydedilen **~84.000 deprem kaydı** üzerinde veri madenciliği (KDD) adımlarını uygulayan etkileşimli bir **Streamlit** uygulaması.

## Projenin Cevapladığı 3 Temel Soru

1. **Mekânsal Kümeleme (Depremler nerede yoğunlaşıyor?):** Yoğunluk tabanlı **DBSCAN** (Haversine mesafesi) ve merkez tabanlı **K-Means** algoritmalarının **Silhouette skoru** ve fay hatları üzerinden karşılaştırılması.
2. **Artçı Ayrıştırma (Hangi depremler bağımsız?):** **Gardner-Knopoff (1974)** uzay-zaman penceresi ile ana şok ve artçıların ayrıştırılması, artçıların zamanla azalma düzeninin incelenmesi.
3. **Birliktelik Kuralları (Hangi özellikler birlikte görülüyor?):** **FP-Growth** algoritması (Destek, Güven, Lift) ile deprem özelliklerinden `Eğer → İse` kurallarının çıkarılması ve *"gece/yazın daha büyük deprem olur"* inanışının veriden sınanması.

---

## Kurulum ve Çalıştırma

Python 3.10 veya üzeri bir sürüm yeterlidir:

```bash
cd deprem-oruntu
python -m venv .venv

# Windows:
.venv\Scripts\activate
# Mac / Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Komut çalıştırıldığında uygulama tarayıcıda `http://localhost:8501` adresinde açılır.

---

## Sadeleştirilmiş Proje Yapısı (5 Ana Dosya)

Proje, kodun kolay okunabilmesi ve derste rahatça anlatılabilmesi için görevlerine göre ayrılmış **5 temel Python dosyasından** oluşur:

```text
deprem-oruntu/
├── app.py                         # 1. Uygulama giriş noktası ve sol menü
├── veri.py                        # 2. Veri okuma, temizleme (KDD), Mc eşiği ve ayrıklaştırma
├── algoritmalar.py                # 3. Tüm algoritmalar: Gardner-Knopoff, DBSCAN, K-Means, Silhouette, FP-Growth
├── arayuz.py                      # 4. Önbellekli veri yükleme, ortak grafik ve harita şablonları
├── sayfalar.py                    # 5. Uygulamanın 6 sayfasının görsel arayüz ve grafik kodları
├── data/
│   └── katalog_1990_2026.parquet  # Birleşik Türkiye deprem kataloğu (USGS + EMSC + ISC, 1990–2026)
├── assets/
│   ├── logo-light.svg             # Uygulama logosu
│   └── style.css                  # Sade arayüz stilleri
├── requirements.txt               # Gerekli Python paketleri
└── SUNUM_REHBERI.md               # Öğrenciler için ders içi anlatım ve soru-cevap rehberi
```

> Sunum hazırlığı, görev paylaşımı ve hocanın sorabileceği sorular için **[SUNUM_REHBERI.md](SUNUM_REHBERI.md)** dosyasına bakabilirsiniz.

---

## İnternette Canlı Link (`...streamlit.app`) Olarak Yayınlama (Ücretsiz)

Projeyi bilgisayar kurulumu olmadan doğrudan bir web linki üzerinden açmak isterseniz:

1. Bu klasörü (`data/katalog_1990_2026.parquet` dahil) kendi **GitHub** hesabınızda bir depoya (repository) yükleyin.
2. [https://share.streamlit.io](https://share.streamlit.io) adresine GitHub hesabınızla giriş yapın.
3. **"Create app"** butonuna tıklayın → deponuzu seçin → **Main file path** kısmına `app.py` yazıp **Deploy** butonuna basın. Birkaç dakika içinde herkese açık `https://...streamlit.app` linkiniz hazır olur.

---

## Veri ve Yöntem Kaynakları

- **Veri Seti:** USGS + EMSC + ISC birleşik Türkiye deprem kataloğu (`1990–2026`, kaynak: `Ayberkrk/turkiye-deprem-verisi`).
- **DBSCAN:** Ester, M., Kriegel, H. P., Sander, J., & Xu, X. (1996). *A density-based algorithm for discovering clusters in large spatial databases with noise.* KDD-96.
- **FP-Growth:** Han, J., Pei, J., & Yin, Y. (2000). *Mining frequent patterns without candidate generation.* ACM SIGMOD.
- **Artçı Ayrıştırma:** Gardner, J. K., & Knopoff, L. (1974). *Is the sequence of earthquakes in Southern California, with aftershocks removed, Poissonian?* BSSA.
