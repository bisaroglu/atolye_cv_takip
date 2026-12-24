# Veri Seti Hazırlama ve YOLO Eğitimi Rehberi

Saf OpenCV çoklu ipucu algılayıcısı (`detector_mode: roi`) etiketli eğitim verisi olmadan hemen çalışır. Aynı bölgedeki farklı nesneleri sınıf düzeyinde ayırt etmek ve **hibrit/YOLO doğrulaması** eklemek için TÜBİTAK MTA çekimleriyle özel YOLOv8/YOLO11 modeli eğitilebilir.

---

## 1. Otomatik Veri Seti Hazırlama (`scripts/prepare_mta_dataset.py`)

Betik ham saha fotoğraf ve videolarından yalnızca temiz, keskin ve birbirinden farklı kareleri seçer:

1. **Tarih / Kaynak Filtreleme:** Varsayılan olarak `C:\Users\Behzat\Downloads\Mobile Devices` klasörünü yalnızca belirtilen çekim tarihi (`--date 2026-12-24`) için filtreler; diğer kişisel dosyalara dokunmaz.
2. **Laplacian Bulanıklık Filtresi:** Her görüntünün gri tonlamalı Laplacian varyansı (`cv2.Laplacian(gray, cv2.CV_64F).var()`) hesaplanır; el titremesi veya hareket bulanıklığı olan kareler otomatik elenir.
3. **Algısal dHash Tekilleştirme:** Videodan alınan art arda benzer kareleri eleyerek etiketleme emeğini düşürmek için 64-bit fark özeti (dHash) Hamming mesafesi kullanılır.
4. **Otomatik 80/20 Bölme:** Seçilen görüntüler (en uzun kenar ≤ 1280 px) deterministik biçimde:
   - `data/mta_dataset_raw/images/train`
   - `data/mta_dataset_raw/images/val`
   - `data/mta_dataset_raw/labels/train` (etiketler için hazır boş klasör)
   - `data/mta_dataset_raw/labels/val`
   altına yazılır ve `dataset_manifest.json` özeti ile `assets/mta_tools_catalog.jpg` kataloğu üretilir.

```powershell
python scripts/prepare_mta_dataset.py
# Farklı kaynak klasör / tarih için:
python scripts/prepare_mta_dataset.py --source-dir "D:\mta_cekimi" --date 2026-12-24
```

> **Gizlilik ve Git:** `data/mta_dataset_raw/` klasörü `.gitignore` kapsamındadır; ham çekimler GitHub'a yüklenmez.

---

## 2. Roboflow ile Hızlı Etiketleme

1. [Roboflow](https://roboflow.com/) üzerinde **Object Detection** türünde yeni bir proje açın (örn. `tubitak-mta-atolye`).
2. `data/mta_dataset_raw/images/train` ve `val` klasörlerindeki görselleri yükleyin.
3. `configs/mta_yolo_data.yaml` dosyasındaki sınıf adlarıyla birebir tutarlı etiketler tanımlayın (ör. İzeltaş Tornavida, AiXun Havya İstasyonu, PCB Tutucu Mengene, Büyüteçli Tutucu, Multimetre / Quick 861DE, DeWalt Akülü Matkap, Kargaburun, Sarı Sıkma Pensesi, UNI-T DC Güç Kaynağı, İzeltaş Sac Makası).
4. **Bounding Box** araçlarını her ekipmanın dış sınırlarını sıkı saracak şekilde çizin.
5. **Dataset → Generate → Augmentations** önerileri:
   - Parlaklık / Pozlama: `±15%` (atölye ışık değişimi)
   - Hafif döndürme: `±5°` (kamera eğimi)
   - Bulanıklık: çok hafif (`<= 1 px`)
   - *Not:* Sabit pano yerleşimi için agresif kırpma/dikey çevirme kapatılmalıdır.
6. Dışa aktarım formatı olarak **YOLOv8** (veya YOLO11 uyumlu) seçip ZIP dosyasını indirin.

---

## 3. Google Colab'de Eğitim (`notebooks/MTA_YOLOv8_Training_Colab.ipynb`)

1. Depodaki [`notebooks/MTA_YOLOv8_Training_Colab.ipynb`](../notebooks/MTA_YOLOv8_Training_Colab.ipynb) dosyasını Google Colab'e yükleyin.
2. **Çalışma Zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçin.
3. Roboflow'dan indirdiğiniz ZIP arşivini Colab'e yükleyin (veya Google Drive üzerinden bağlayın).
4. Hücreleri sırasıyla çalıştırın:
   - `ultralytics` kurulumu ve GPU doğrulaması,
   - veri seti dosya sayısı ve `data.yaml` kontrolü,
   - `yolov8n.pt` / `yolo11n.pt` transfer öğrenme eğitimi (`imgsz=640`, başlangıç için `epochs=80–100`),
   - doğrulama metrikleri (`mAP@50`, `mAP@50-95`, confusion matrix),
   - en iyi ağırlığın (`best.pt`) `mta_best.pt` adıyla (ve opsiyonel `ONNX`) indirilmesi.

---

## 4. Ağırlığı Projeye Yerleştirme ve Mod Değiştirme

1. İndirdiğiniz ağırlık dosyasını aşağıdaki konuma kopyalayın (`.gitignore` tarafından korunur):
   ```text
   models/mta_best.pt
   ```
2. Opsiyonel bağımlılığı kurun:
   ```powershell
   pip install ultralytics>=8.3.0
   ```
3. `configs/default_config.yaml` içinde veya doğrudan CLI üzerinden modu değiştirin:
   ```powershell
   # Önerilen dengeli mod (ROI %60 + YOLO %40)
   python main.py run --source "http://192.168.1.42:8080/video" --mode hybrid

   # Yalnızca YOLO algılama modu
   python main.py run --source "http://192.168.1.42:8080/video" --mode yolo
   ```
4. `configs/atolye_zones.json` dosyasındaki her bölgede `yolo_class` ve `expected_count` alanlarının model sınıf adlarıyla eşleştiğini doğrulayın.

---

## 5. 60 Saniyelik Sabit Kamera Saha Test Videosu Hazırlama

Modeli veya ROI eşiklerini canlı atölyeye almadan önce tek seferlik 60 saniyelik bir doğrulama videosu kaydedin:

| Zaman Aralığı | Aksiyon | Beklenen Sistem Davranışı |
|---|---|---|
| `0–5 sn` | Tüm aletler yerinde, sabit görüntü | Tümü `PRESENT` |
| `5–7 sn` | Bir aletin önünden el/kol geçirin | `OCCLUDED` (sıfır yanlış `ALINDI`!) |
| `10–25 sn` | 1. aleti alın, kadraj dışına çıkarın | ~3 sn sonra `ALINDI` olayı |
| `25–35 sn` | 2. aleti alın; ortam ışığını hafif açıp kapatın | CLAHE sayesinde kararlı takip |
| `35–48 sn` | 1. aleti yerine bırakın | ~2 sn sonra `GERI_KONDU` (`duration_sec` dolu) |
| `48–55 sn` | Tripoda hafifçe dokunun (küçük sarsıntı) | ArUco/ORB ile hizalama korunur |
| `55–60 sn` | Kapanış, `Kontrol Et` ekran görüntüsü | Yalnızca 2. alet eksik listesinde |

Bu videoyu `python main.py run --source saha_test_60s.mp4 --zones configs/atolye_zones.json --reference data/atolye_ref.png --no-display` ile çalıştırarak CSV/SQLite çıktısını ve eşik değerlerini hızlıca inceleyebilirsiniz.
