# Atölye CV Takip

Atölye düzenindeki malzemeleri kamera görüntüsü üzerinden takip eden, alınan/eksilen öğeleri zaman damgasıyla kaydeden ve kontrol anında eksik listesini ekrana yansıtan prototip depo.

Bu çalışma, **Ar-Ge dersi prototipi** kapsamında **TÜBİTAK MTA atölyesinde** çekilen gerçek el aleti ve ekipman görüntüleri (İzeltaş Tornavida, Büyüteçli Tutucu, Multimetre, DeWalt Akülü Matkap, Kargaburun, İzeltaş Sac Makası vb.) kullanılarak geliştirilmiş, sıfırdan test edilebilir ve saha kamerasına doğrudan bağlanabilir bir bilgisayarla görme (Computer Vision) sistemidir.

---

## Mimari Özeti (Demo Sürümü)

- **Kamera:** Telefon kamerası (HTTP/MJPEG, `/shot.jpg` veya RTSP akışı), USB webcam veya yerel video dosyası
- **Görüntü İşleme & Hizalama:** Python + OpenCV (ArUco `DICT_4X4_50` + ORB homografi düzeltmesi, LAB CLAHE ışık normalizasyonu, SSIM + Canny kenar + HSV histogram çoklu ipucu algılaması, el/engel örtülme koruması ve opsiyonel YOLOv8/YOLO11 hibrit modu)
- **Durum Takibi & Kayıt:** Histerezis + debounce durum makinesi (`PRESENT`, `SUSPECT_MISSING`, `MISSING`, `SUSPECT_RETURNED`, `OCCLUDED`), Excel uyumlu UTF-8-SIG CSV (`events_YYYY-MM-DD.csv`), SQLite (`inventory.db`) ve Markdown/JSON gün sonu raporu
- **Arayüz / Gösterim:** Koyu endüstriyel temalı Tkinter masaüstü paneli (Türkçe HUD, anlık eksik listesi, canlı olay kaydı, tek tuş "Kontrol Et" ve "Gün Sonu Özeti")

```mermaid
flowchart LR
    CAM["Kamera / Telefon / Video<br/>(src/camera.py)"] --> ALIGN["ArUco + ORB Hizalama<br/>(src/alignment.py)"]
    ALIGN --> DET{"Algılayıcı<br/>(src/detectors/)"}
    DET -->|"roi / absdiff"| ROI["LAB CLAHE + SSIM<br/>Canny + HSV + Hareket"]
    DET -->|"yolo / hybrid"| YOLO["YOLOv8/YOLO11<br/>(opsiyonel ağırlık)"]
    ROI --> TRK["Durum Makinesi<br/>Debounce + Histerezis<br/>(src/tracker.py)"]
    YOLO --> TRK
    TRK --> VIS["Türkçe HUD Çizici<br/>(PIL ImageDraw)"]
    TRK --> LOG["UTF-8-SIG CSV + SQLite<br/>Gün Sonu Raporu"]
    VIS --> UI["Tkinter Masaüstü Paneli<br/>veya Headless Demo"]
```

---

## Görsel Vitrin

### Demo Çalışma Önizlemesi (Canlı Türkçe HUD)
Aşağıdaki ekran görüntüsü, `python main.py demo --headless` komutuyla gerçek MTA ekipmanlarından üretilen demo senaryosu üzerinde elde edilen anlık takip arayüzünü (yerinde, geçişte, eksik ve el/engel durumları ile) gösterir:

![Atölye CV Takip Demo HUD Önizlemesi](assets/demo_hud_preview.png)

### Gerçek TÜBİTAK MTA Atölye Ekipman Kataloğu
Saha çekimlerinden Laplacian keskinlik filtresi ve algısal dHash tekilleştirmesi ile seçilen araç kataloğu:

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

> Opsiyonel YOLO/hibrit modu kullanmak için ayrıca `pip install ultralytics>=8.3.0` çalıştırabilirsiniz.

### 2. Temel Komutlar (CLI ve Masaüstü Arayüzü)

| Amaç | Komut |
|---|---|
| Masaüstü arayüzünü (GUI) başlat | `python main.py` veya `python main.py gui` |
| Demo senaryosunu başsız (headless) çalıştır | `python main.py demo --headless` |
| Demo senaryosunu çıktı videosuyla kaydet | `python main.py demo --headless --output-video data/logs/demo_out.mp4` |
| Canlı telefon kamerası / RTSP / HTTP çalıştır | `python main.py run --source "http://192.168.1.42:8080/video" --mode roi` |
| USB webcam ile çalıştır (ekransız test) | `python main.py run --source 0 --no-display --max-frames 300` |
| Etkileşimli ROI bölge kalibrasyonu | `python main.py calibrate --source 0 --zones configs/atolye_zones.json --reference data/atolye_ref.png` |
| Yazdırılabilir ArUco işaretçi sayfası üret | `python main.py aruco-sheet` |
| Gün sonu özet raporunu yazdır/üret | `python main.py report` |
| Otomatik birim ve uçtan uca testleri çalıştır | `python -m unittest discover -s tests -v` |
| Karşılaştırmalı benchmark raporunu üret | `python scripts/run_benchmark.py` |

### 3. Veri Seti ve Demo Üretim Araçları

```powershell
# Ham MTA çekimlerinden bulanıklık + benzerlik filtreli eğitim seti ve katalog üret
python scripts/prepare_mta_dataset.py

# Sentetik ama gerçek MTA kırpmaları içeren 1280x720 demo senaryosunu yeniden üret
python scripts/generate_demo_scenario.py
```

---

## Performans ve Benchmark Özeti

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
- **Birim & Uçtan Uca Testler:** `python -m unittest discover -s tests -v` → **21/21 başarılı**.
<!-- BENCHMARK_SUMMARY_END -->

Ayrıntılı metrikler ve deney kurgusu için: [`docs/BENCHMARK_SONUCLARI.md`](docs/BENCHMARK_SONUCLARI.md)

---

## Depo Yapısı

```text
atolye_cv_takip/
├── main.py                              # CLI ve GUI giriş noktası
├── pyproject.toml                       # Proje meta verisi ve linter ayarları
├── requirements.txt                     # Python bağımlılıkları
├── configs/
│   ├── default_config.yaml              # Varsayılan uygulama ayarları
│   ├── demo_zones.json                  # 6 MTA ekipmanı için demo ROI tanımları
│   └── mta_yolo_data.yaml               # 10 sınıflı YOLO veri seti yapılandırması
├── src/
│   ├── models.py                        # Veri modelleri ve durum enum'ları
│   ├── config.py                        # YAML/JSON yapılandırma & zone okuyucu/yazıcı
│   ├── alignment.py                     # ArUco DICT_4X4_50 + ORB homografi hizalama
│   ├── camera.py                        # Video / Webcam / HTTP / RTSP akış yöneticisi
│   ├── tracker.py                       # Histerezis + debounce + engel korumalı takipçi
│   ├── logger.py                        # UTF-8-SIG CSV + SQLite + Markdown raporlayıcı
│   ├── visualizer.py                    # PIL TrueType Türkçe HUD çizici
│   ├── calibrator.py                    # Etkileşimli fare ile ROI kalibrasyon aracı
│   ├── ui_app.py                        # Koyu endüstriyel Tkinter masaüstü paneli
│   └── detectors/
│       ├── base.py                      # BaseDetector soyut sınıfı
│       ├── roi_detector.py              # LAB CLAHE + SSIM + Canny + HSV çoklu ipucu
│       ├── yolo_detector.py             # Opsiyonel YOLOv8/YOLO11 algılayıcı
│       └── hybrid_detector.py           # ROI + YOLO hibrit füzyon katmanı
├── scripts/
│   ├── prepare_mta_dataset.py           # Laplacian + dHash veri seti hazırlayıcı
│   ├── generate_demo_scenario.py        # Demo video ve yer gerçeği üretici
│   └── run_benchmark.py                 # Ablasyon ve gürbüzlük benchmark aracı
├── data/
│   └── demo/                            # Takip edilen demo video, referans ve ground truth
├── assets/                              # Önizleme HUD, katalog ve ArUco çıktıları
├── notebooks/
│   └── MTA_YOLOv8_Training_Colab.ipynb  # Google Colab YOLO eğitim defteri
├── tests/                               # stdlib unittest birim & uçtan uca testleri
└── docs/                                # Teknik belgeler ve sunum notları
```

---

## Teknik Belgeler

- [Mimari ve Algoritma](docs/MIMARI_VE_ALGORITMA.md) — İşlem hattı, durum makinesi ve matematiksel formüller
- [Telefon Kamera Kurulumu](docs/TELEFON_KAMERA_KURULUMU.md) — Android IP Webcam, DroidCam/Camo ve iOS RTSP/HTTP rehberi
- [Veri Seti ve YOLO Eğitimi](docs/VERI_SETI_VE_YOLO_EGITIMI.md) — Veri temizleme, Roboflow etiketleme, Colab eğitimi ve saha testi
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

- Mevcut demo sadece bilgisayar ve telefon kamerası üzerinden çalışır; bağımsız gömülü donanım (220V / RTC / küçük ekran / endüstriyel kutu) sürümü sonraki fazdır.
- Sabit kamera açısı ve tutarlı ışık altında en yüksek kararlılığı verir; sert gölge değişimleri veya ağır perspektif bozulmalarında ArUco işaretçilerin görünür olması önemlidir.
- ROI tabanlı mod aletin *var/yok* durumunu yüksek hızda takip eder; aynı bölgedeki benzer boyutlu farklı bir nesneyi ayırt etmek için özel eğitilmiş YOLO ağırlığı (`detector_mode: hybrid` veya `yolo`) kullanılmalıdır.
- `data/mta_dataset_raw/`, çalışma zamanı logları (`data/logs/*`) ve model ağırlıkları (`models/*.pt`) depo boyutunu ve gizliliği korumak için `.gitignore` kapsamındadır.

---

## Lisans ve Teşekkür

Bu proje eğitim ve Ar-Ge prototipleme amaçlıdır (MIT Lisansı). Demo görselleri ve ekipman kataloğu, **TÜBİTAK MTA atölyesi** saha çekimleri kullanılarak hazırlanmıştır.
