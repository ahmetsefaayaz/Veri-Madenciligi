# Veri Madenciliği Dersi — Öğrenci Sunum ve Anlatım Rehberi

Bu rehber, gruptaki herkesin projeyi, kullanılan algoritmaları ve kod yapısını **ezberlemeden, mantığıyla ve özgüvenle** anlatabilmesi için hazırlanmıştır.

---

## 1. Projenin 30 Saniyelik Özeti (Sunum Girişi)

> *"Deprem katalogları bize her gün tarih, enlem, boylam, derinlik ve büyüklükten oluşan binlerce satırlık ham bir liste verir. Ancak bu ham liste tek başına hangi depremlerin aynı fay kuşağında kümelendiğini, hangisinin bağımsız ana şok hangisinin artçı olduğunu veya hangi özelliklerin bir arada görüldüğünü söylemez. Biz 1990–2026 yılları arasındaki yaklaşık **84 bin** depremi veri madenciliği sürecinden (KDD) geçirerek temizledik, **Gardner-Knopoff** ile artçıları ayırdık, **DBSCAN ve K-Means** ile Türkiye'nin deprem bölgelerini keşfettik ve **FP-Growth** ile deprem özellikleri arasındaki gizli birliktelik kurallarını çıkardık."*

---

## 2. Hoca "Kodu Açıp Gösterin" Derse Hangi Dosyada Ne Var?

Eski halindeki 21 dosya yerine projede artık sadece **5 net Python dosyası** var:

| Dosya | Satır Sayısı | İçinde Ne Var? |
|---|---|---|
| **`app.py`** | ~55 satır | Uygulamayı başlatır ve sol menüdeki 6 sayfayı bağlar. |
| **`veri.py`** | ~210 satır | **KDD Ön İşleme:** Eksik/hatalı veri temizliği, farklı kurumların çift kayıtlarını (yakın tekrar) silme, $M_c = 3,2$ kesimi ve sayısal verileri kategorilere ayırma (**ayrıklaştırma**). |
| **`algoritmalar.py`** | ~260 satır | **Projenin kalbi!** Tüm veri madenciliği algoritmaları tek dosyada:<br>• `gardner_knopoff()` → Ana şok / artçı ayrımı<br>• `dbscan_kumele()` & `kmeans_kumele()` → Mekânsal kümeleme<br>• `silhouette_hesapla()` → Küme kalitesi skoru<br>• `fpgrowth_kurallari()` → Birliktelik kuralları (Destek, Güven, Lift) |
| **`arayuz.py`** | ~210 satır | Veriyi tek seferde belleğe yükleyen `@st.cache_data` fonksiyonu ve ortak grafik/harita şablonları. |
| **`sayfalar.py`** | ~780 satır | Streamlit ekranındaki 6 sayfanın grafik, tablo ve kaydırıcı (slider) çizimleri. |

---

## 3. Grup Üyeleri İçin Görev Paylaşımı Önerisi

- **3 Kişilik Grup İçin:**
  1. **1. Öğrenci (Giriş + Veri Ön İşleme + Artçı Ayrıştırma):** `Genel Bakış`, `Veri ve Ön İşleme` ve `2 · Artçı Analizi` sayfaları (`veri.py` + `gardner_knopoff`).
  2. **2. Öğrenci (Mekânsal Kümeleme):** `1 · Deprem Bölgeleri` sayfası — DBSCAN, K-Means ve Silhouette karşılaştırması (`algoritmalar.py` Bölüm 2).
  3. **3. Öğrenci (Birliktelik Kuralları + Sonuç):** `3 · Birliktelik Kuralları` ve `Bulgular ve Sonuç` sayfaları — FP-Growth, Destek/Güven/Lift, Kıbrıs dalma-batma keşfi ve gece/yaz inanış kontrolü (`algoritmalar.py` Bölüm 3).
- *(4 kişilik grupta 1. öğrencinin kısmı "Veri Ön İşleme" ve "Artçı Ayrıştırma" olarak ikiye bölünebilir.)*

---

## 4. Kullanılan 6 Yöntemin Sade Anlatımı

### ① Veri Ön İşleme ve $M_c = 3,2$ Tamamlanmışlık Eşiği (`veri.py`)
- **Ne yaptık?** ~84 bin ham kayıttan hatalı derinlikleri (>200 km), farklı kurumların (USGS, EMSC, ISC) aynı depremi 10 saniye ve 15 km farkla iki kez yazdığı **yakın tekrarları** ve $M < 3,2$ altındaki küçük depremleri temizledik; geriye **~49.700** güvenilir deprem kaldı.
- **Neden $M_c = 3,2$ kestik?** Çok küçük depremler (ör. M1,5 – M2,5) 1990'larda veya deniz açıklarında sismometreler tarafından eksiksiz yakalanamıyordu. Histogramın zirve yaptığı noktanın ($M_c = 3,2$) altını keserek veri setini tüm yıllar için adil hale getirdik.
- **Ayrıklaştırma (Discretization) neden yapıldı?** FP-Growth algoritması `37,4 km` gibi küsuratlı sayılarla çalışamaz; bu yüzden derinliği *Çok sığ / Sığ / Orta / Derin*, büyüklüğü *M<4 / M4-4.9 / M5-5.9 / M6+* gibi kategorilere çevirdik. Ayrıca kurumların derinliği ölçemediğinde otomatik yazdığı `0, 5, 10, 33 km` değerlerini sahte kural üretmesin diye `"Belirsiz (sabit derinlik)"` olarak ayırdık.

### ② Gardner-Knopoff ile Ana Şok / Artçı Ayrımı (`algoritmalar.py`)
- **Neden şart?** 6 Şubat 2023 gibi büyük bir depremden sonra aynı bölgede binlerce artçı olur (veri setinin **%66'sı** artçı veya öncü!). Artçıları ayırmazsak kümeleme algoritması fay hatlarını değil tek bir depremin artçı bulutunu küme sanır; kural madenciliği de aynı depremin binlerce kopyasından yanıltıcı kurallar üretir.
- **Nasıl çalışır?** Depremleri en büyükten en küçüğe sıralarız. En büyük depremi **Ana şok** seçeriz; büyüklüğüne bağlı mesafe $L(M)$ ve zaman $T(M)$ penceresine düşen daha küçük depremleri **Artçı** olarak etiketleriz.

### ③ DBSCAN Kümeleme (`algoritmalar.py`)
- **Nasıl çalışır?** İki parametre alır: komşuluk yarıçapı `eps = 15 km` ve minimum deprem sayısı `min_samples = 20`. Bir depremin 15 km çevresinde en az 20 deprem varsa orası yoğun bir çekirdektir ve komşularını zincirleme birleştirerek fay hattı boyunca uzanan kümeyi oluşturur.
- **Neden deprem verisi için ideal?** Küme sayısını (`k`) bizden istemez; veriden kendi **64 deprem bölgesi** bulur. Uzun ve kıvrımlı fay hatlarını yakalar, hiçbir yoğun bölgeye girmeyen tekil depremleri (%33) **Dağınık (gürültü)** olarak ayırır. Dünya yuvarlak olduğu için düz cetvel (Öklid) yerine **Haversine** küresel mesafe formülünü kullanır.

### ④ K-Means Kümeleme (`algoritmalar.py`)
- **Nasıl çalışır?** Bizden önceden `k` küme sayısı ister (`k = 64` verdik ki adil karşılaştıralım). Rastgele merkezler seçip her depremi en yakın merkeze atar ve merkezleri ortalamaya kaydırır.
- **Neden yetersiz kalıyor?** Her kümeyi yuvarlak varsayar ve gürültü kavramı yoktur; Karadeniz veya İç Anadolu'daki tek tük depremleri bile zorla bir kümeye katar, uzun Kuzey Anadolu Fayı'nı ise yapay yuvarlak parçalara böler.

### ⑤ Silhouette Skoru — Sunumun En Güzel Yorumu! (`algoritmalar.py`)
- **Dikkat:** Ekranda K-Means'in Silhouette skoru (~0,39), DBSCAN'den (~0,17) **daha yüksek** çıkar!
- **Bunu nasıl açıklayacaksınız?** *"Hocam, Silhouette skoru bir noktanın kendi küme merkezine yakınlığını ölçtüğü için matematiksel olarak yuvarlak kümeleri ödüllendirir. Fay hatları ise ince ve uzundur; aynı fayın iki ucundaki depremler birbirine uzak olduğu için DBSCAN'in Silhouette skoru düşük çıkar. Bu da bize veri madenciliğinde tek bir sayısal metriğe körü körüne güvenmemek gerektiğini, alan bilgisiyle (haritadaki gerçek fay hatlarıyla) doğrulama yapmanın şart olduğunu gösteriyor."* (Bu yorum tam puanlık bir veri madenciliği yorumudur!)

### ⑥ FP-Growth ile Birliktelik Kuralları (`algoritmalar.py`)
- **Market Sepeti Benzetmesi:** Her bağımsız ana şoku bir market sepeti, özelliklerini de sepetteki ürünler gibi düşündük (`Bölge=Kıbrıs`, `Derinlik=Derin (>40 km)`, `Büyüklük=M5-5.9`, `Artçı=Çok artçı (10+)`).
- **3 Temel Ölçüt:**
  - **Destek (Support):** Kural tüm depremlerin yüzde kaçında görülüyor?
  - **Güven (Confidence):** Sol taraf (`Eğer`) gerçekleştiğinde sağ taraf (`İse`) yüzde kaç ihtimalle oluyor?
  - **Lift:** Sol tarafın varlığı, sağ tarafın görülme ihtimalini normal ortalamaya göre **kaç kat** artırıyor? (`Lift = 1` ise ilişki yok/tesadüf; `Lift > 1` ise güçlü birliktelik var.)
- **En Çarpıcı Keşif:** Türkiye genelinde 40 km'den derin deprem oranı sadece **%8** iken, `Bölge=Kıbrıs → Derin (>40 km)` kuralında güven **%55**, Lift **~7,2 kat** çıkıyor (Antalya ve Doğu Akdeniz'de de ~6,6 kat). Çünkü orası Afrika levhasının Anadolu'nun altına daldığı **Helen-Kıbrıs dalma-batma kuşağı**! Algoritmaya hiçbir jeoloji haritası vermediğimiz halde bunu veriden kendi keşfetti.
- **İnanış Kontrolü:** *"Gece veya yazın daha büyük deprem olur"* inanışını test ettiğimizde her mevsimde ve her gün diliminde $M \ge 4$ oranının **%15–%18** arasında sabit kaldığını (`Lift ≈ 1`) gördük; yani veri bu inanışı çürütüyor.

---

## 5. Hocanın Sorabileceği Muhtemel Sorular ve Kısa Cevapları

1. **"Neden Apriori değil de FP-Growth kullandınız?"**
   > İkisi de birebir aynı kuralları bulur. Ancak Apriori her adımda aday kümeler üretip veri tabanını defalarca tarar ve yavaş çalışır. FP-Growth ise veriyi bellekte bir **FP-Ağacına** sıkıştırır ve sadece 2 taramayla aday üretmeden çok daha hızlı kural çıkarır.
2. **"Kümeleme ve kuralları neden 49 bin depremin tamamında değil de ~17 bin Ana Şok üzerinde yaptınız?"**
   > Çünkü kalan %66'lık kısım artçı depremlerdir. Artçıları dahil edersek 6 Şubat Kahramanmaraş depreminin binlerce artçısı hem kümeleri hem de birliktelik kurallarının destek/güven değerlerini tek başına domine edip yanıltıcı sonuç üretir. Uygulamada *"Kümelenecek Veri: Tüm depremler"* seçeneğine tıklayarak bu bozulmayı canlı gösterebiliyoruz.
3. **"DBSCAN'de `eps = 15 km` ve `min_samples = 20` değerlerini neye göre seçtiniz?"**
   > Çok küçük `eps` seçildiğinde aynı fay hattı kopuk noktalara bölünüyor, çok büyük (`40-50 km`) seçildiğinde ise birbirinden ayrı fay hatları tek dev kümede birleşiyor. `15 km` ve `20 komşu` Türkiye'deki ana fay zonlarını birbirine karıştırmadan en net ayıran denge noktasıdır; ayrıca arayüzdeki kaydırıcılarla değiştirilip etkisi anlık incelenebilir.
4. **"Derinlikte neden 'Belirsiz (sabit derinlik)' diye bir sınıf var?"**
   > Sismoloji kurumları bir depremin derinliğini tam hesaplayamadığında tabloya varsayılan olarak tam `10.0 km` veya `33.0 km` yazar (verinin yaklaşık %36'sı böyledir). Bunları gerçek sığ deprem saysaydık FP-Growth sahte kurallar üretirdi; veri temizliği aşamasında bunları ayırarak veri kalitesini koruduk.

---

## 6. Güncellenen 9 Sayfalık Sunum PDF'i İle Akış

Üst klasördeki **`Deprem Örüntü Madenciliği Sunum (son).pdf`** dosyası projenin yeni sadeleştirilmiş haline göre **9 sayfa** olarak baştan üretilmiştir *(eski 8 sayfalık hali `Deprem Örüntü Madenciliği Sunum (eski yedek).pdf` adıyla yedeklenmiştir)*:
- **Slayt 01–03:** Kapak, Problem Tanımı ve 4 Adımlı KDD Mimarisi *(1. Öğrenci)*
- **Slayt 04–05:** Veri Ön İşleme ($M_c = 3,2$, sabit derinlik ayrımı) ve Gardner-Knopoff Artçı Ayrıştırma *(1. Öğrenci)*
- **Slayt 06–07:** DBSCAN Deprem Bölgeleri Haritası ve K-Means / Silhouette Karşılaştırması *(2. Öğrenci)*
- **Slayt 08–09:** FP-Growth Birliktelik Kuralları (`Kıbrıs → Derin`), Gece/Yaz İnanış Kontrolü ve Sonuç *(3. Öğrenci)*
