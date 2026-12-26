# Atölye CV Takip

Atölye düzenindeki malzemeleri kamera görüntüsü üzerinden takip eden, alınan/eksilen öğeleri zaman damgasıyla kaydeden ve kontrol anında eksik listesini ekrana yansıtan prototip depo.

Bu çalışma, **Ar-Ge dersi prototipi** kapsamında **TÜBİTAK MTA atölyesinde** çekilen gerçek el aleti ve ekipman görüntüleri (İzeltaş Tornavida, Büyüteçli Tutucu, Multimetre, DeWalt Akülü Matkap, Kargaburun, İzeltaş Sac Makası vb.) kullanılarak geliştirilmiş bir bilgisayarla görme (Computer Vision) sistemidir.

---

## Uygulama Ne Yapar?

Uygulamanın iki kullanım şekli vardır:

1. **Elimdeki alet (varsayılan):** Kameranın karşısına geçip bir ya da **aynı anda birkaç aleti** gösterirsiniz veya kameranın önüne koyarsınız. Uygulama her aleti ayrı ayrı çerçeveler, tanır ve **"Alındı"** kaydı düşer. Aynı alet tekrar gösterildiğinde **"Geri kondu"** kaydı düşer ve ne kadar dışarıda kaldığı yazılır. Pano, bölge ya da referans fotoğrafı gerekmez. Model, veri setindeki **46 çeşit malzemenin hepsini** tanımak için eğitilmiştir.
2. **Pano takibi:** Sabit bir kamera alet panosuna bakar, panodaki bölgelerden eksilen ve geri gelen aletler izlenir.

![Elimdeki alet ekranı](assets/ui_hand.png)

### "Elimdeki alet" nasıl karar verir?

- El, yüz ve eşya elenir: "alet değil" olasılığı %50'yi geçen bir kutu hiçbir zaman alet adayı olmaz.
- Tek kareye güvenmez: alet yaklaşık 1 saniye boyunca aynı ad ile ve yeterli güvenle görülürse kayıt düşer.
- İki alet arasında kalırsa tahmin yürütmez. "Emin değilim" der ve doğru aleti size sorar.
- İzleme başlarken görüntüde duran aletler arka plan sayılır, kendiliğinden kaydedilmez.
- Aynı alet yeniden kaydedilmeden önce en az 5 saniye kadrajdan çıkmış olmalıdır. Böylece bir gösterim iki kez yazılmaz. Aleti masaya bırakıp yeniden almak kadrajdan çıkmak sayılmaz.
- Yanlış kayıt **Kaydı sil** ya da **Yanlış alet** ile düzeltilir. Tanınmayan alet **Elle kaydet** ile seçilir.

### Ekranda birden fazla alet varken

- Her aletin kendi çerçevesi, kendi oylaması ve kendi kaydı vardır. Biri çıkıp dönerken diğerleri etkilenmez.
- Kart, en çok ilgi bekleyen aleti gösterir. Altındaki sırada görünen bütün aletler durumlarıyla listelenir. Birine tıklayınca kart ona geçer, **Kaydı sil** ve **Yanlış alet** o alete uygulanır.
- Stoku bir olan alet ekranda iki yerde görünüyorsa ikincisi kaydedilmez, "Makas zaten ekranda. Bu hangisi?" diye sorulur. Stokta birden çok varsa birlikte gösterilen adetler aynı yönde yazılır.
- İki alet üst üste duruyorsa zayıf görünen kendiliğinden yazılmaz, çünkü çoğu zaman öbür aletin parçasıdır. Uygulama sorar.
- İzleme başlarken duran aletler ince gri çerçeveyle ve adıyla gösterilir, ama kaydedilmez.

### Atölyede kullanım

| İhtiyaç | Nasıl? |
|---|---|
| Aynı aletten birkaç tane var | Listede alete tıklayıp adedini yazın (ya da `configs/inventory_stock.yaml`). Satırda `2 / 4 dışarıda` görünür |
| Alış mı, iade mi? | **İşlem yönü** seçicisi. **Otomatik** tek adetli alette sırayla alış ve iade yazar. Birden çok adedi olan ve bir kısmı dışarıda duran alette size sorar. **Alış** ve **İade** hep o yönde yazar |
| Kim aldı? | **Kişi / masa** kutusuna adı yazın, son adlar listeden seçilir. "Gün sonu özeti" ve rapor **Kimde ne var?** tablosunu gösterir |
| Geri gelmeyen alet | 120 dakikadan uzun dışarıda kalan alet kırmızı olur, süre **Ayarlar**'dan değişir |
| Ekrana bakmadan anlamak | Alındı, Geri kondu ve Emin değilim için üç ayrı kısa ses (yalnızca Windows, **Ayarlar**'dan kapanır) |
| Çıkıştaki monitör | **F11** tam ekran eksik panosunu açar, Esc kapatır |
| Elinizde yalnızca fotoğraf var | **Fotoğrafta dene**: bulunan aletler güven yüzdesiyle listelenir. Siz düğmeye basmadan kayıt düşmez |
| Telefondan bakmak | `python main.py web` ile açılan, aynı Wi-Fi'den görülen salt okunur sayfa |
| Küçük ekran, LED ve buzzer | ESP32 veya Arduino'ya `src/firmware/display_serial.ino` yüklenir, **Ayarlar**'da seri port yazılır |

![Tam ekran eksik panosu](assets/ui_kiosk.png)

### Uygulama düzeltmelerinizden öğrenir

"Yanlış alet", "Emin değilim" sorusunun cevabı ve "Elle kaydet" anında aletin yakın plan resmi `data/feedback_captures/` klasöründe saklanır. Resimler bilgisayarınızda kalır, git'e girmez, **Ayarlar**'dan kapatılabilir. Birkaç düzeltme birikince:

```powershell
python scripts/finetune_from_feedback.py
```

Yalnızca "hangi alet" modelinin son katmanını birkaç dakikada günceller, eski modeli `models/mta_classifier_old.pt` adıyla saklar ve yeni model atölye fotoğraflarında daha kötüyse hiç değiştirmez.

---

## Mimari Özeti

- **Kamera:** Telefon kamerası (HTTP/MJPEG, `/shot.jpg` veya RTSP akışı), USB webcam veya yerel video dosyası
- **Alet tanıma:** İki aşama. `models/mta_best.pt` görüntüde aletin nerede olduğunu bulur, `models/mta_classifier.pt` yakın plandan 46 aletten hangisi olduğunu (veya alet olmadığını) söyler
- **Pano takibi:** ArUco `DICT_4X4_50` + ORB homografi düzeltmesi, LAB CLAHE ışık normalizasyonu, SSIM + Canny kenar + HSV histogram ipuçları, el/engel örtülme koruması ve isteğe bağlı YOLO hibrit modu
- **Durum Takibi & Kayıt:** Histerezis + debounce durum makinesi (`PRESENT`, `SUSPECT_MISSING`, `MISSING`, `SUSPECT_RETURNED`, `OCCLUDED`), Excel uyumlu UTF-8-SIG CSV (`events_YYYY-MM-DD.csv`), SQLite (`inventory.db`) ve Markdown/JSON gün sonu raporu
- **Arayüz:** Koyu temalı masaüstü uygulaması (customtkinter). Canlı görüntü, tanınan alet kartı, dışarıdaki aletler, olay listesi, "Kontrol et" ve "Gün sonu özeti"

```mermaid
flowchart LR
    CAM["Kamera / Telefon / Video<br/>(src/camera.py)"] --> MODE{"Mod"}
    MODE -->|"Elimdeki alet"| SCAN["Alet nerede? Hangi alet?<br/>(src/detectors/yolo_detector.py)"]
    SCAN --> HAND["Oylama, arka plan, emin değilse sorma<br/>(src/handheld.py)"]
    MODE -->|"Pano"| ALIGN["ArUco + ORB hizalama<br/>(src/alignment.py)"]
    ALIGN --> DET["ROI / hibrit / YOLO algılayıcı<br/>(src/detectors/)"]
    DET --> TRK["Debounce + histerezis<br/>(src/tracker.py)"]
    HAND --> LOG["CSV + SQLite + gün sonu raporu<br/>(src/logger.py)"]
    TRK --> LOG
    HAND --> UI["Masaüstü uygulaması<br/>(src/ui_app.py)"]
    TRK --> UI
```

---

## Görsel Vitrin

### Pano Takibi
`python main.py demo` ile açılan hazır senaryo (gerçek MTA aletlerinden üretilmiş demo videosu):

![Pano takibi ekranı](assets/ui_board.png)

Penceresiz çalıştırmada (`python main.py demo --headless`) üretilen işaretli görüntü:

![Atölye CV Takip Demo HUD Önizlemesi](assets/demo_hud_preview.png)

### Gerçek TÜBİTAK MTA Atölye Ekipman Kataloğu
Saha çekimlerinden seçilen karelerin kataloğu:

![TÜBİTAK MTA Atölye Ekipman Kataloğu](assets/mta_tools_catalog.jpg)

---

## Hızlı Başlangıç (Quickstart)

### 1. Kurulum

Python **3.10+** (3.12 önerilir) ile sanal ortam oluşturup bağımlılıkları yükleyin:

```powershell
git clone https://github.com/bisaroglu/atolye_cv_takip.git
cd atolye_cv_takip
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> Alet tanıma modeli `ultralytics` (ve onunla gelen PyTorch) ile çalışır. İlk kurulum bu yüzden birkaç yüz MB indirir. İnternet yalnızca kurulumda gerekir.

### 2. Temel Komutlar (CLI ve Masaüstü Arayüzü)

| Amaç | Komut |
|---|---|
| Uygulamayı aç (webcam, "Elimdeki alet") | `python main.py` |
| Başka bir kamerayla aç | `python main.py gui --source 1` |
| Telefon kamerasıyla aç | `python main.py gui --source "http://192.168.1.42:8080/video"` |
| Hazır pano demosunu uygulamada aç | `python main.py demo` |
| Pano demosunu penceresiz çalıştır | `python main.py demo --headless` |
| Kayıtlı bir videodaki aletleri tanıt, penceresiz | `python main.py run --mode hand --source video.mp4 --no-display` |
| Kendi panonuzu izleyin (penceresiz) | `python main.py run --mode roi --source 0 --zones configs/custom_zones.json --reference data/reference_custom.png` |
| Kendi panonuzun bölgelerini çizin | `python main.py calibrate --source 0` |
| Yazdırılabilir ArUco işaretçi sayfası üret | `python main.py aruco-sheet` |
| Gün sonu özet raporunu yazdır/üret | `python main.py report` |
| Telefondan izlenen web panosunu aç | `python main.py web --port 8080` |
| Kamerayı 5 saniye dene, sorunu öğren | `python -m src.vision.stream_check 192.168.1.42:8080` |
| Küçük seri ekranı dene | `python -m src.hardware_bridge COM3` |
| Tanımayı hızlandır (ONNX) | `pip install onnx onnxruntime` ve ardından `python scripts/export_onnx.py` |
| Düzeltmelerden öğren | `python scripts/finetune_from_feedback.py` |
| Testleri çalıştır | `python -m unittest discover -s tests` |
| Benchmark raporunu üret | `python scripts/run_benchmark.py` |

Uygulamada yaptığınız seçimler `configs/local_config.yaml` dosyasına kaydedilir. Bu dosya, `configs/custom_zones.json` ve `data/reference_custom.png` yalnızca sizin bilgisayarınızda kalır, git'e girmez.

### 3. Veri Seti, Eğitim ve Demo Araçları

```powershell
# Yeni çekimlerden bulanık ve birbirine çok benzeyen kareleri ele, kataloğu üret
python scripts/prepare_mta_dataset.py --source-dir "D:\cekimler" --date 2026-12-24

# Modeli yeniden eğit (ayrıntılar: docs/VERI_SETI_VE_YOLO_EGITIMI.md)
python scripts/fetch_training_photos.py
python scripts/build_yolo_training_set.py
python scripts/train_yolo_local.py
python scripts/train_tool_classifier.py

# 1280x720 pano demo senaryosunu yeniden üret
python scripts/generate_demo_scenario.py
```

---

## Alet Tanıma Başarısı

Model kendi gördüğü fotoğraflarla ölçülürse sonuç yanıltıcı derecede iyi çıkar. Bu yüzden 91 fotoğrafın 25'i ve onlardan kesilen aletler ayrıldı, model kalan 66 fotoğrafla eğitildi ve **hiç görmediği** 25 fotoğrafla sınandı:

| Sınav | Sonuç |
| :--- | :--- |
| Aleti eline alma (104 gösterim, 35 alet) | **86 doğru kayıt (%83)**, 1 yanlış kayıt, 11 kez "Emin değilim" sorusu (9'unda doğru alet seçenekler arasında), 6 kez kayıt da soru da yok |
| Aynı anda 2-5 alet (52 sahne, 155 alet) | **113 doğru kayıt (%73)**, 3 yanlış kayıt, 14 alette soru, 28 alet kaydedilmedi. Tek alete bakan önceki sürüm aynı sahnelerde 90 aleti (%58) kaydediyordu |
| Eli boş gösterme (56 gösterim) | Hiç kayıt düşmedi, 5 kez gereksiz soru |
| Dağınık tezgah fotoğrafları (25 fotoğraf, 90 alet) | Aletlerin %69'u bulundu, bulunanların %98'i doğru adlandırıldı |

Tek alette kayıt düştüğünde 87 kaydın 86'sı doğruydu (%99). Uygulama emin olamadığında yanlış yazmak yerine sorar.

**Sınırlar:**

- Veri setinde elde tutulan alet fotoğrafı yoktur. "Eline alma" sahneleri, ayrılan fotoğraflardan kesilen aletlerin başka el ve oda fotoğraflarına yerleştirilmesiyle üretildi. Gerçek kameradaki sonuç farklı olabilir.
- Şu 11 alet yalnızca tek bir fotoğraftan temiz kesilebildi, bu yüzden "eline alma" sınavına giremediler: Düz Burun Pense, Makas, Maket Bıçağı, Çekiç, Bosch Sıcak Hava Tabancası, DeWalt Zımpara, Bosch Takım Kutusu, Baret, Lehim Pompası, Kesim Matı, Hassas Tornavida Seti. Modelde yer alırlar ama başarıları bilinmiyor.
- Çoklu sahnelerdeki 3 yanlış kaydın hepsi Yan Keski'nin Düz Burun Pense sanılmasıdır. Kaydedilmeyen ve sorulmayan 28 aletin 14'ü görüntüde hiç bulunamadı, 14'ü bulundu ama adı kesinleşmedi (6'sı Hantek Osiloskop). Böyle bir alet tek başına gösterilebilir ya da **Elle kaydet** ile yazılabilir.
- En çok karışanlar: Yan Keski (Düz Burun Pense ve Kargaburun ile), Hantek Osiloskop (güç kaynağı ile) ve Lehim Dumanı Emici (Parça Kutusu ile).

Depodaki model, aynı yöntemle bu sefer 91 fotoğrafın **tamamıyla** eğitildi. Bu fotoğraflardaki 315 aletin %96'sını buluyor ve bulduklarının %99'unu doğru adlandırıyor, 46 çeşidin hiçbiri dışarıda kalmıyor. Her çeşit birer kez "eline alma" sahnesinde gösterildiğinde 46 aletin 43'ü doğru kaydedildi, Düz Burun Pense için soru sordu, Yan Keski ve Kargaburun görülmedi, yanlış kayıt olmadı. Model bu fotoğrafları gördüğü için bu sayılar başarı ölçüsü değil, veri setinin tamamının öğrenildiğinin kontrolüdür. Yeni fotoğraf veya kısa video eklendikçe başarı artar, en değerlisi aletin elde tutulduğu 5-10 saniyelik çekimlerdir. Ayrıntılar: [docs/VERI_SETI_VE_YOLO_EGITIMI.md](docs/VERI_SETI_VE_YOLO_EGITIMI.md).

### Hız (ekran kartı olmadan)

4 çekirdekli bir bulut işlemcisinde `scripts/evaluate_recognition.py --video` ile ölçülen ortanca süreler. Sabit kamera, tezgahta 12 alet adayı:

| | Kare başına süre | Saniyede kare |
| :--- | ---: | ---: |
| PyTorch, her kutu her karede sınıflandırılırsa | 151 ms | 6,5 |
| PyTorch, değişmeyen yerler hatırlanınca (kurulumdan çıktığı hâl) | 88 ms | 11,4 |
| ONNX Runtime ile birlikte (isteğe bağlı) | **55 ms** | **18,0** |

Arka planda duran ve görünümü değişmeyen kutular önceki cevabını korur, böylece kare başına 12 yerine 2 yakın plan sınıflandırılır. Tanıma sonuçları aynıdır.

---

## Pano Takibi Benchmark Özeti

<!-- BENCHMARK_SUMMARY_START -->
`scripts/run_benchmark.py` ile `data/demo/mta_demo_scenario.mp4` (260 kare, 1280×720 @ 10 FPS, 6 ROI = **1.560 ROI-kare**) üzerinde doğrudan ölçülen sonuçlar (Windows 11, Python 3.12.1, OpenCV 4.9.0):

| Yöntem / Konfigürasyon | Precision | Recall | F1-Skoru | Yanlış Alarm (Olay FP) | Ort. Gecikme | Hız (FPS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **(a) Naive AbsDiff (CLAHE Yok, Debounce Yok)** | 50.0% | 100.0% | **66.7%** | 4 | 0.00 sn | 124.7 FPS |
| **(b) Multi-Cue ROI (SSIM+CLAHE+Canny+HSV, Debounce Yok)** | 18.2% | 100.0% | **30.8%** | 18 | 0.00 sn | 30.4 FPS |
| **(c) Tam Boru Hattı (ArUco + Multi-Cue ROI + Oklüzyon + Debounce)** | 100.0% | 100.0% | **100.0%** | **0** | 2.85 sn | **24.1 FPS** |

**Stres Testi Öne Çıkanları (Tam Boru Hattı):**
- **±%25 Aydınlatma Kayması:** Naive AbsDiff **%0.0 F1** (1.054 kare-FP) seviyesine düşerken, LAB-CLAHE + Debounce **%100.0 F1 / 0 FP** (22.8 FPS) korur.
- **Yoğun El Geçişi (4× Oklüzyon):** Debounce'suz ROI **%50.0 F1** (8 yanlış alarm) üretirken, oklüzyon kilidi + 3 sn debounce **%100.0 F1 / 0 FP** (22.2 FPS) sağlar.
- **±4 px / 0.45° Kamera Sarsıntısı:** Hizalamasız mod **%85.7 F1** (3/4 TP, 80 kare-FP) iken, ArUco `BoardAligner` **%100.0 F1 / 0 FP** (25.1 FPS) verir.
<!-- BENCHMARK_SUMMARY_END -->

Ayrıntılı metrikler ve deney kurgusu için: [`docs/BENCHMARK_SONUCLARI.md`](docs/BENCHMARK_SONUCLARI.md)

---

## Depo Yapısı

```text
atolye_cv_takip/
├── main.py                              # CLI ve uygulama giriş noktası
├── pyproject.toml                       # Proje meta verisi ve linter ayarları
├── requirements.txt                     # Python bağımlılıkları
├── configs/
│   ├── default_config.yaml              # Varsayılan uygulama ayarları
│   ├── inventory_stock.yaml             # Her aletten atölyede kaç tane var
│   ├── demo_zones.json                  # Pano demosunun 6 bölgesi
│   ├── mta_yolo_data.yaml               # Gerçek fotoğraflar (ölçüm için), 46 sınıf
│   ├── mta_yolo_train.yaml              # Üretilen eğitim seti, 46 sınıf
│   └── training_photos.json             # Eğitimde kullanılan arka plan ve el fotoğraflarının listesi
├── src/
│   ├── tool_catalog.py                  # 46 malzemenin kimliği, adı ve türü (tek kaynak)
│   ├── handheld.py                      # "Elimdeki alet" kuralları: Alındı / Geri kondu
│   ├── models.py                        # Veri modelleri ve durum enum'ları
│   ├── config.py                        # YAML/JSON yapılandırma ve bölge okuyucu/yazıcı
│   ├── paths.py                         # Depo içi yolların tek kaynağı
│   ├── alignment.py                     # ArUco DICT_4X4_50 + ORB homografi hizalama
│   ├── camera.py                        # Video / webcam / HTTP / RTSP akış yöneticisi
│   ├── tracker.py                       # Pano takipçisi: histerezis, debounce, engel koruması
│   ├── logger.py                        # UTF-8-SIG CSV + SQLite + Markdown raporlayıcı
│   ├── visualizer.py                    # Görüntü üzerindeki kutu ve etiketler
│   ├── ui_app.py                        # Masaüstü uygulaması
│   ├── hand_panel.py                    # Tanınan alet kartı ve alet seçme penceresi
│   ├── photo_panel.py                   # "Fotoğrafta dene" sonuç listesi
│   ├── stock_panel.py                   # İşlem yönü, kişi seçici ve adet penceresi
│   ├── settings_dialog.py               # "Ayarlar" penceresi
│   ├── kiosk.py                         # Tam ekran eksik panosu (F11)
│   ├── borrowers.py                     # Kişi adları, gecikme, "Kimde ne var?"
│   ├── feedback.py                      # Düzeltmelerin resmini saklar
│   ├── sound.py                         # Kısa sesler (Windows)
│   ├── web_panel.py, web_panel.html     # Telefondan izlenen salt okunur sayfa
│   ├── hardware_bridge.py               # Küçük ekrana seri porttan durum gönderir
│   ├── calibrator.py                    # Pano bölgelerini çizme penceresi
│   ├── theme.py, palette.py             # Arayüz bileşenleri, renkler ve yazılar
│   ├── vision/stream_check.py           # Kamera bağlantı testi
│   ├── firmware/display_serial.ino      # ESP32 / Arduino ekran, LED ve buzzer kodu
│   └── detectors/
│       ├── base.py                      # BaseDetector soyut sınıfı
│       ├── roi_detector.py              # LAB CLAHE + SSIM + Canny + HSV çoklu ipucu
│       ├── yolo_detector.py             # Aletin yerini bulur, bölgelerle eşleştirir
│       ├── tool_classifier.py           # Yakın plandan hangi alet olduğunu söyler
│       ├── onnx_models.py               # Aynı modeller ONNX Runtime ile (isteğe bağlı)
│       ├── reuse.py                     # Değişmeyen yerlerin cevabını hatırlar
│       └── hybrid_detector.py           # ROI + YOLO hibrit füzyon katmanı
├── models/
│   ├── mta_best.pt                      # "Alet nerede" modeli
│   └── mta_classifier.pt                # "Hangi alet" modeli (46 alet + alet değil)
├── scripts/
│   ├── prepare_mta_dataset.py           # Laplacian + dHash veri seti hazırlayıcı
│   ├── fetch_training_photos.py         # Arka plan ve el fotoğraflarını indirir
│   ├── build_yolo_training_set.py       # Aletleri ele ve odaya yerleştirerek eğitim seti üretir
│   ├── train_yolo_local.py              # "Alet nerede" modelini eğitir
│   ├── train_tool_classifier.py         # "Hangi alet" modelini eğitir
│   ├── finetune_from_feedback.py        # Modeli kullanıcının düzeltmeleriyle günceller
│   ├── export_onnx.py                   # Hızlı ONNX kopyalarını üretir
│   ├── evaluate_recognition.py          # Gerçek fotoğraflarda başarıyı ve hızı ölçer
│   ├── generate_demo_scenario.py        # Pano demo videosu ve yer gerçeği üretici
│   └── run_benchmark.py                 # Pano takibi benchmark aracı
├── data/
│   ├── demo/                            # Pano demosu: video, referans ve yer gerçeği
│   ├── mta_dataset_raw/                 # 91 atölye fotoğrafı ve etiketleri
│   └── mta_cutouts/                     # Fotoğraflardan kesilmiş 189 saydam alet görüntüsü
├── assets/                              # Ekran görüntüleri, katalog, ArUco sayfası, alet resimleri (tools/)
├── notebooks/
│   └── MTA_YOLOv8_Training_Colab.ipynb  # Google Colab eğitim defteri
├── tests/                               # stdlib unittest testleri (GitHub'da her PR'da koşar)
└── docs/                                # Teknik belgeler ve sunum notları
```

---

## Teknik Belgeler

- [Mimari ve Algoritma](docs/MIMARI_VE_ALGORITMA.md) — İşlem hattı, durum makinesi ve matematiksel formüller
- [Telefon Kamera Kurulumu](docs/TELEFON_KAMERA_KURULUMU.md) — Android IP Webcam, DroidCam/Camo ve iOS RTSP/HTTP rehberi
- [Veri Seti ve YOLO Eğitimi](docs/VERI_SETI_VE_YOLO_EGITIMI.md) — Yeni alet ekleme, etiketleme, eğitim ve saha testi
- [Sunum Notları ve Faz-2 Yol Haritası](docs/SUNUM_NOTLARI_VE_FAZ2.md) — Canlı demo kontrol listesi, Q&A ve gömülü donanım planı
- [Benchmark Sonuçları](docs/BENCHMARK_SONUCLARI.md) — Ablasyon ve gürbüzlük ölçümleri

---

## Ekip ve Branch Kuralları

- `main` dalı her zaman çalışır durumda tutulur; **doğrudan push yapılmaz**.
- Tüm geliştirmeler `feat/<konu>` dallarında açılır ve **Pull Request (PR)** ile `main`'e alınır.
- Demo öncesi kararlı sürümler `v0.x-demo` etiketiyle (tag) işaretlenir.

Bu sürümdeki özellik dalları: `feat/cv-engine`, `feat/stream-logger`, `feat/desktop-ui`, `feat/mta-dataset-demo`, `feat/docs-and-benchmarks` → entegrasyon dalı `feat/v0.1-demo` → etiket `v0.1-demo`.

---

## Bilinen Sınırlar (Sunum Notu)

- Görüntü işleme bilgisayarda yapılır; bilgisayarsız çalışan gömülü sürüm (220V / RTC / endüstriyel kutu) sonraki fazdır. `src/firmware/display_serial.ino` ESP32 ve Arduino Uno için derlendi, ekran çıktısı bilgisayarda sınandı, **gerçek kart üzerinde henüz denenmedi**.
- **Aynı türden iki alet birbirinden ayırt edilemez.** Dört özdeş tornavidanın kaçının dışarıda ve kimde olduğu sayılır, ama hangisinin geri geldiği bilinmez: iadede aynı kişinin, yoksa en uzun süredir dışarıda olanın kaydı kapanır. Tek tek izlemek için alete işaret (ArUco/QR etiketi) gerekir.
- Web panosunun şifresi yoktur, aynı ağdaki herkes alet ve kişi adlarını görebilir. Dışarıdaki aletler listesi "Elimdeki alet" modunun kayıtlarından gelir, pano modunun olayları yalnızca "Son olaylar"da görünür.
- Veri setinde aletlerin **elde tutulurken çekilmiş fotoğrafı yoktur**. Elde tutma görüntüleri yapay olarak üretilmiştir, canlı kamerada başarı bu yüzden daha düşük olabilir. En çok kazandıracak ek veri, her aletin elde çevrilerek çekilmiş 5-10 saniyelik videosudur.
- Pano takibi sabit kamera açısı ve tutarlı ışık altında en kararlı sonucu verir. ROI modu yalnızca *var/yok* bilgisini izler.
- Atölye fotoğrafları (`data/mta_dataset_raw/`) ve modeller (`models/`) depoya dahildir, yani depo herkese açıksa herkes tarafından görülebilir. Kayıtlar (`data/logs/`) `.gitignore` kapsamındadır.

---

## Lisans ve Teşekkür

Bu proje eğitim ve Ar-Ge prototipleme amaçlıdır (MIT Lisansı). Demo görselleri ve ekipman kataloğu, **TÜBİTAK MTA atölyesi** saha çekimleri kullanılarak hazırlanmıştır.
