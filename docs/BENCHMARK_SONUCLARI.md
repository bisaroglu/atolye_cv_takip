# Atölye CV Takip — Deneysel Benchmark ve Ablasyon Sonuçları

> **Ar-Ge Kalite Kapısı Notu:** Bu rapordaki tüm metrikler `scripts/run_benchmark.py` tarafından
> TÜBİTAK MTA atölye fotoğraflarından oluşturulan gerçek alet kesitli `data/demo/mta_demo_scenario.mp4`
> (260 kare, 1280×720 @ 10 FPS, 3.00 MB, 6 ROI = **1,560 ROI-kare** değerlendirmesi)
> ve kontrollü bozulma (perturbation) stres testleri üzerinde **doğrudan ölçülerek** üretilmiştir.

## 1. Test Ortamı ve Veri Özeti

- **Platform:** Windows 11 | Python `3.12.1` | OpenCV `4.9.0`
- **Test Videosu:** `data/demo/mta_demo_scenario.mp4` (1280×720, 10 FPS, 260 kare / 26.0 sn)
- **İzlenen MTA Aletleri (6 Adet):** İzeltaş Tornavida, Büyüteçli Tutucu, Multimetre, DeWalt Akülü Matkap, Kargaburun, İzeltaş Sac Makası
- **Fiziksel Gerçek Olaylar (Ground Truth — Toplam 4 Olay):**
  - `3.0 – 4.2 sn`: `izeltas_tornavida` üzerinden **1.2 sn el/kol geçişi** *(Yanlış alarm üretmemeli!)*
  - `5.0 sn`: `dewalt_matkap` alındı (`ALINDI`)
  - `6.0 sn`: `multimetre` alındı (`ALINDI`)
  - `10.0 – 15.0 sn`: Atölye aydınlatma dalgalanması (±%12 parlaklık değişimi)
  - `11.0 sn`: `kargaburun` alındı (`ALINDI`)
  - `16.0 sn`: `dewalt_matkap` yerine bırakıldı (`GERI_KONDU`)
  - `19.0 – 23.0 sn`: Hafif kamera sarsıntısı (2–3 px titreşim)

---

## 2. Ana Mimari Karşılaştırma (Ablasyon Tablosu)

Aşağıdaki tablo üç ardışık mimari katmanın katkısını aynı demo videosu üzerinde karşılaştırır:

| Yöntem / Konfigürasyon | Precision | Recall | F1-Skoru | Yanlış Alarm (Olay FP) | Kare Bazlı FP | Kare Doğruluğu | Ort. Gecikme (sn) | Hız (FPS) | Süre (ms/kare) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **(a) Naive AbsDiff (CLAHE Yok, Debounce Yok)** | 50.0% | 100.0% | **66.7%** | 4 | 6 / 1560 | 99.6% | 0.00 sn | 124.7 FPS | 8.02 ms |
| **(b) Multi-Cue ROI (SSIM+CLAHE+Canny+HSV, Debounce Yok)** | 18.2% | 100.0% | **30.8%** | 18 | 23 / 1560 | 98.5% | 0.00 sn | 30.4 FPS | 32.93 ms |
| **(c) Tam Boru Hattı (ArUco + Multi-Cue ROI + Oklüzyon + Debounce)** | 100.0% | 100.0% | **100.0%** | 0 | 0 / 1560 | 98.5% | 2.85 sn | 24.1 FPS | 41.48 ms |

### Görsel F1-Skoru ve Yanlış Alarm Karşılaştırması

```mermaid
xychart-beta
    title "Mimari Katmanlara Göre Olay Bazlı F1-Skoru (%)"
    x-axis ["Naive AbsDiff", "Multi-Cue ROI (Debounce Yok)", "Tam Boru Hattı (Önerilen)"]
    y-axis "F1-Skoru (%)" 0 --> 105
    bar [66.7, 30.8, 100.0]
```

```text
Olay Bazlı F1-Skoru (%) ve Yanlış Alarm (FP) Özeti:
  (a) Naive AbsDiff (Debounce Yok)   | ███████████████████░░░░░░░░░  66.7%  (FP: 4 olay, 6 kare)
  (b) Multi-Cue ROI (Debounce Yok)   | █████████░░░░░░░░░░░░░░░░░░░  30.8%  (FP: 18 olay, 23 kare)
  (c) Tam Boru Hattı (ArUco+Debounce)| ████████████████████████████ 100.0%  (FP: 0 olay, 0 kare)
```

---

## 3. Zorlu Ortam Stres Testleri (Perturbation Analizi)

Atölye sahasında karşılaşılacak **±%25 ani ışık değişimi**, **yoğun el geçişi (oklüzyon)** ve **±4 px / 0.45° kamera sarsıntısı** senaryolarında yöntemlerin dayanıklılığı:

| Stres Senaryosu | Yöntem | TP / GT | Yanlış Alarm (FP) | Precision | Recall | F1-Skoru | Kare Bazlı FP | Hız (FPS) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ±%25 Aydınlatma Kayması | **Naive AbsDiff (Debounce Yok)** | 0 / 4 | 10 | 0.0% | 0.0% | **0.0%** | 1054 | 123.5 |
| ±%25 Aydınlatma Kayması | **Tam Boru Hattı (LAB-CLAHE + Debounce)** | 4 / 4 | 0 | 100.0% | 100.0% | **100.0%** | 0 | 22.8 |
| Yoğun El Geçişi (4× Oklüzyon) | **Multi-Cue ROI (Debounce Yok)** | 4 / 4 | 8 | 33.3% | 100.0% | **50.0%** | 28 | 21.4 |
| Yoğun El Geçişi (4× Oklüzyon) | **Tam Boru Hattı (Oklüzyon Kilidi + 3sn Debounce)** | 4 / 4 | 0 | 100.0% | 100.0% | **100.0%** | 0 | 22.2 |
| ±4px / 0.45° Kamera Sarsıntısı | **Hizalamasız (BoardAligner Kapalı + Multi-Cue)** | 3 / 4 | 0 | 100.0% | 75.0% | **85.7%** | 80 | 28.8 |
| ±4px / 0.45° Kamera Sarsıntısı | **Tam Boru Hattı (ArUco BoardAligner Açık)** | 4 / 4 | 0 | 100.0% | 100.0% | **100.0%** | 0 | 25.1 |

---

## 4. Tam Boru Hattı — Alet Bazlı Olay Doğrulama Tablosu

Önerilen **Tam Boru Hattı** (`BoardAligner` + `ROIDetector` + `InventoryTracker`) için her fiziksel olayın algılanma zamanı ve onay gecikmesi:

| Alet Kimliği (`item_id`) | Alet Adı | Olay Türü | Fiziksel Başlangıç | Onay Zamanı | Onay Gecikmesi | Durum |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `dewalt_matkap` | DeWalt Akülü Matkap | `ALINDI` | 5.00 sn | 8.10 sn | 3.10 sn | **DOĞRULANDI** |
| `multimetre` | Multimetre | `ALINDI` | 6.00 sn | 9.10 sn | 3.10 sn | **DOĞRULANDI** |
| `kargaburun` | Kargaburun | `ALINDI` | 11.00 sn | 14.10 sn | 3.10 sn | **DOĞRULANDI** |
| `dewalt_matkap` | DeWalt Akülü Matkap | `GERI_KONDU` | 16.00 sn | 18.10 sn | 2.10 sn | **DOĞRULANDI** |

- **El Geçişi Testi (`izeltas_tornavida`, 3.0–4.2 sn):** `0` yanlış alarm (hareket tabanlı `OCCLUDED` bayrağı + `3.0 sn` debounce sayacı başarıyla korudu).
- **Dokunulmayan Kontrol Aletleri (`buyutecli_tutucu`, `izeltas_sac_makasi`):** `0` yanlış alarm, video boyunca kesintisiz `PRESENT`.

---

## 5. Mühendislik Değerlendirmesi ve Ar-Ge Çıkarımları

1. **Neden Naive AbsDiff Yetersiz?**
   Ham piksel farkı (`ablation_absdiff_only=True`) ±%25 aydınlatma dalgalanmasında mevcut aletlerin bile
   benzerlik skorunu düşürerek çok sayıda yanlış `ALINDI` / `GERI_KONDU` kırpışmasına (flicker) yol açmaktadır.
2. **LAB + CLAHE ve Çok İpuçlu (SSIM + Canny + HSV) Birleşimin Katkısı:**
   L kanalında yerel kontrast eşitleme (CLAHE) aydınlatma değişimini bastırırken, Canny kenar örtüşmesi ve
   HSV renk histogramı aletin gerçekten tezgahtan kalktığı durumları yüksek ayrım gücüyle yakalamaktadır.
   Ancak tek başına kare bazlı karar verildiğinde (Debounce Yok), 1.2 saniyelik el geçişi sırasında elin ROI'yi
   kapatması anlık yanlış alarma neden olmaktadır.
3. **Gecikme vs. Yanlış Alarm Ödünleşimi (Latency vs. False-Positive Trade-off):**
   `InventoryTracker` üzerindeki `3.0 sn` eksik onay (`missing_confirm_sec`) ve `2.0 sn` iade onay (`return_confirm_sec`)
   histerezisi ile hareket tabanlı `OCCLUDED` kilidi ortalama **2.85 sn** bilinçli doğrulama gecikmesi
   eklemekte; buna karşılık yanlış alarmları **4 -> 0** seviyesine indirerek **%100.0 F1-Skoru** sağlamaktadır.
   Atölye envanter takibinde 3 saniyelik onay süresi operasyonel olarak tamamen kabul edilebilirken, sıfır yanlış alarm kritik önem taşır.
4. **ArUco Hizalamanın Kamera Sarsıntısına Etkisi:**
   `BoardAligner` 4 köşedeki `DICT_4X4_50` işaretçileriyle homografi matrisini gerçek zamanlı hesaplayarak
   ±4 px / 0.45° sarsıntı altında bile **24.1 FPS** hızda ROI kaymasını telafi etmektedir.
