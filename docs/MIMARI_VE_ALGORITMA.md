# Mimari ve Algoritma

Bu belge, **Atölye CV Takip** sisteminin uçtan uca görüntü işleme hattını, durum makinesini ve saf OpenCV / NumPy ile geliştirilen çoklu ipucu (multi-cue) algoritmalarının matematiksel temellerini açıklar.

---

Uygulamanın iki modu vardır. 1–5. bölümler sabit panoyu izleyen modları (`roi`, `hybrid`, `yolo`, `absdiff`), 6. bölüm kameraya gösterilen aleti tanıyan `hand` modunu anlatır.

---

## 1. Pano Modlarının İşlem Hattı

```mermaid
flowchart TD
    IN["Kare Girişi<br/>(Video / USB Webcam / HTTP MJPEG / /shot.jpg / RTSP)"] --> AL["BoardAligner<br/>1) ArUco DICT_4X4_50 (ID 0,1,2,3)<br/>2) ORB + RANSAC Homografi Yedeği"]
    AL --> PAD["ROI Çıkarımı<br/>(İç paylı, sınır kırpmalı)"]
    PAD --> MOT["Hareket / Örtülme Kontrolü<br/>(Ardışık gri kare mutlak farkı)"]
    PAD --> CLAHE["LAB Renk Uzayı + CLAHE<br/>(clipLimit=2.0, tileGridSize=8x8)"]
    CLAHE --> SSIM["SSIM Benzerliği<br/>(ağırlık: 0.50)"]
    CLAHE --> EDGE["Canny Kenar Örtüşmesi<br/>(ağırlık: 0.25)"]
    PAD --> HSV["HSV (H-S) Histogram Korelasyonu<br/>(ağırlık: 0.25)"]
    SSIM --> FUSE["ROI Birleşik Skor<br/>present_score ∈ [0, 1]"]
    EDGE --> FUSE
    HSV --> FUSE
    FUSE --> HYB{"Hibrit Mod?<br/>(YOLO mevcut mu?)"}
    HYB -->|"Evet"| YF["ROI + YOLO Füzyonu<br/>(w_roi=0.6, w_yolo=0.4)"]
    HYB -->|"Hayır"| TRK["InventoryTracker<br/>Histerezis + Debounce + Engel Duraklatma"]
    YF --> TRK
    MOT --> TRK
    TRK --> OUT1["Türkçe HUD Çizici (PIL)"]
    TRK --> OUT2["UTF-8-SIG CSV + SQLite + Markdown Rapor"]
```

---

## 2. Perspektif ve Sarsıntı Düzeltme (`src/alignment.py`)

Sabit kamera montajında bile tezgah titreşimi, telefon tripodu dokunuşları veya hafif kaymalar ROI kutularının kaymasına neden olabilir. `BoardAligner` iki kademeli koruma uygular:

1. **ArUco `DICT_4X4_50` İşaretçi Hizalaması:** Pano köşelerine yerleştirilen ID `0` (sol üst), `1` (sağ üst), `2` (sağ alt) ve `3` (sol alt) işaretçilerin merkezleri referans karedeki köşe konumlarıyla eşleştirilir. 4 işaretçi de algılandığında `cv2.getPerspectiveTransform` / `cv2.findHomography` ile homografi matrisi $H \in \mathbb{R}^{3\times3}$ hesaplanır ve gelen kare `cv2.warpPerspective` ile referans koordinat sistemine geri taşınır.
2. **ORB + RANSAC Yedek Hizalama:** Bir veya daha fazla işaretçi geçici olarak kapatılırsa, ORB anahtar noktaları `BFMatcher` (Hamming mesafesi) ve Lowe oran testi ile eşleştirilir; `RANSAC` ile aykırı değerler elenir. Aşırı ölçek/kesme (degenerate homography) bozulmalarını engellemek için determinant ve köşe projeksiyon kontrolleri yapılır; güvenlik kontrolü geçmezse ham kare bozulmadan bırakılır.

---

## 3. Çoklu İpucu ROI Algılama (`src/detectors/roi_detector.py`)

Yalnızca ham piksel farkı (`absdiff`) kullanmak ışık değişimlerinde yüksek yanlış alarm üretir. Sistem bunun yerine üç tamamlayıcı ipucu ve bir hareket koruması kullanır:

### 3.1 Aydınlatma Normalizasyonu (LAB + CLAHE)
Referans ($R$) ve anlık ($I$) ROI yamaları BGR'den CIE LAB uzayına dönüştürülür. Renk bilgisini ($a, b$) bozmadan yalnızca parlaklık kanalına ($L$) yerel kontrast eşitleme uygulanır:
- `clipLimit = 2.0`, `tileGridSize = (8, 8)`
- Bu adım ±%12–25 arası ortam ışığı dalgalanmalarının skor üzerindeki etkisini belirgin şekilde bastırır.

### 3.2 Yapısal Benzerlik Endeksi (SSIM — Saf OpenCV)
Harici `skimage` bağımlılığı olmadan `cv2.GaussianBlur` ile Gauss penceresi üzerinde yerel ortalama ($\mu$), varyans ($\sigma^2$) ve kovaryans ($\sigma_{xy}$) hesaplanır:

$$\mathrm{SSIM}(x, y) = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}$$

Burada $C_1 = (0.01 \cdot 255)^2$ ve $C_2 = (0.03 \cdot 255)^2$'dir. Çıktı $[0, 1]$ aralığına kırpılarak `ssim` alt skoru elde edilir.

### 3.3 Canny Kenar Yapısal Örtüşmesi (`edge`)
Delikli pano veya düz tezgah yüzeyinden bir alet alındığında yüksek frekanslı kenar geometrisi büyük ölçüde kaybolur. CLAHE uygulanmış gri ROI'ler üzerinde Canny kenar haritaları ($E_R, E_I$) çıkarılır; küçük kaymalara karşı hafif dilatasyon sonrasında yapısal örtüşme / Dice benzerliği ölçülür:

$$S_{\mathrm{edge}} = \frac{2 |E_R \cap E_I|}{|E_R| + |E_I| + \varepsilon}$$

### 3.4 HSV Renk Histogram Korelasyonu (`hsv`)
Aletlerin ayırt edici gövde/sap renklerini (ör. İzeltaş sarı-kırmızı, DeWalt sarı-siyah, multimetre turuncu) yakalamak için yalnızca ton ($H$) ve doygunluk ($S$) kanallarının 2B histogramı normalize edilir ve Pearson korelasyonu (`cv2.HISTCMP_CORREL`) $[0, 1]$ aralığına eşlenir:

$$S_{\mathrm{hsv}} = \mathrm{clip}\left(\frac{\mathrm{corr}(H_R, H_I) + 1}{2},\ 0,\ 1\right)$$

### 3.5 Ağırlıklı Füzyon Skoru
Varsayılan ağırlıklarla ($\mathbf{w} = (0.50, 0.25, 0.25)$):

$$\mathrm{present\_score} = 0.50 \cdot \mathrm{SSIM} + 0.25 \cdot S_{\mathrm{edge}} + 0.25 \cdot S_{\mathrm{hsv}}$$

Karşılaştırmalı ablasyon deneyleri için `ablation_absdiff_only=True` (`--mode absdiff`) bayrağı naive mutlak piksel farkı skorunu döndürür.

### 3.6 Hareket / El Örtülme Koruması (`occluded`)
Ardışık iki gri ROI karesi arasındaki ortalama mutlak fark:

$$m_t = \frac{1}{N} \sum_{p} |G_t(p) - G_{t-1}(p)|$$

Eğer $m_t > \mathrm{motion\_thresh}$ (varsayılan `26.0`) ise bölge geçici olarak `occluded=True` işaretlenir. Bu mekanizma aletin önünden hızlıca geçen el, kol veya gölge sırasında yanlış "alındı" alarmı verilmesini engeller.

---

## 4. YOLO ve Hibrit Füzyon (`yolo_detector.py`, `hybrid_detector.py`)

`detector_mode` değeri `yolo` veya `hybrid` seçildiğinde ve `models/mta_best.pt` mevcutsa:
- `YOLODetector`, `ultralytics` kütüphanesini içe aktarmadan önce `YOLO_CONFIG_DIR` değişkenini depo içi `.ultralytics/` klasörüne yönlendirir.
- `hybrid` ve `yolo` modlarında algılanan sınırlayıcı kutular IoU ve beklenen sınıf/adet (`yolo_class`, `expected_count`) kriterleriyle her `ZoneSpec` bölgesine eşlenir.
- `HybridDetector`, hem ROI hem YOLO skorunu birleştirir:

$$S_{\mathrm{hybrid}} = w_{\mathrm{roi}} \cdot S_{\mathrm{roi}} + (1 - w_{\mathrm{roi}}) \cdot S_{\mathrm{yolo}} \quad (w_{\mathrm{roi}} = 0.60)$$

- Ağırlık dosyası bulunmadığında veya `yolo_detector=None` verildiğinde sistem kesintiye uğramadan ROI moduna geri döner.

---

## 5. Durum Makinesi, Histerezis ve Debounce (`src/tracker.py`)

Anlık gürültü veya tek karelik parlamalar yerine kararlı olay kaydı üretmek için iki eşikli **histerezis** (`low_thresh=0.48`, `high_thresh=0.60`) ve zaman tabanlı **debounce** (`missing_confirm_sec=3.0s`, `return_confirm_sec=2.0s`) uygulanır.

```mermaid
stateDiagram-v2
    [*] --> PRESENT
    PRESENT --> SUSPECT_MISSING : score < low_thresh
    SUSPECT_MISSING --> PRESENT : score >= high_thresh (veya reset)
    SUSPECT_MISSING --> MISSING : sure >= missing_confirm_sec\n[Event: ALINDI]

    MISSING --> SUSPECT_RETURNED : score >= high_thresh
    SUSPECT_RETURNED --> MISSING : score < low_thresh
    SUSPECT_RETURNED --> PRESENT : sure >= return_confirm_sec\n[Event: GERI_KONDU]

    PRESENT --> OCCLUDED : occluded == True
    SUSPECT_MISSING --> OCCLUDED : occluded == True (sayac duraklar)
    MISSING --> OCCLUDED : occluded == True
    SUSPECT_RETURNED --> OCCLUDED : occluded == True (sayac duraklar)
    OCCLUDED --> PRESENT : occluded == False (onceki onayli durum)
    OCCLUDED --> MISSING : occluded == False (onceki onayli durum)
```

### Temel Tasarım İlkeleri
- **Ölü Bant (Histerezis):** `low_thresh <= score < high_thresh` bandında mevcut onaylı durum korunur; sınır etrafındaki titreşimler sürekli durum değiştirmez.
- **Örtülme Duraklatması:** `occluded=True` iken kullanıcı arayüzünde `OCCLUDED` ("EL/ENGEL") etiketi gösterilir ancak arkadaki onaylı durum ve kayıp sayacı yanlış `ALINDI` olayı üretmeyecek şekilde korunur.
- **Deterministik Video Zamanı:** `InventoryTracker.update(detections, now)` hem `datetime` hem de kayan nokta saniye (`frame_idx / fps`) kabul eder; böylece demo ve test çalıştırmaları CPU hızından bağımsız, tekrar üretilebilir sonuç verir.
- **Süre Muhasebesi:** Her `GERI_KONDU` olayında kapanan eksiklik aralığı `duration_sec` olarak kaydedilir ve `total_missing_sec` içine çift sayım olmadan eklenir.

---

## 6. "Elimdeki Alet" Modu (`src/handheld.py`)

Bu modda pano, bölge ve hizalama yoktur. `YOLODetector.scan()` her karede önce aletin yerini bulur (`mta_best.pt`, tek sınıf), sonra o bölgeyi tam çözünürlükten kesip hangi alet olduğunu olasılıklarıyla listeler (`mta_classifier.pt`, 46 alet + "alet değil"). "Alet değil" sütunu sırasıyla değil **adıyla** bulunur ve maskelenir. Bir kutu, `p(alet değil) ≥ none_veto_thresh` (0.50) ise ya da en güçlü alet "alet değil"den `min_margin_over_none` kadar önde değilse aday olmaz. Kararı `HandheldSession` verir:

Ekrandaki her alet ayrı izlenir (`_Track`). Her karede algılanan nesneler önce konum, sonra ad benzerliğiyle izlere dağıtılır, eşi olmayan nesne yeni iz açar. Aşağıdaki kurallar her iz için ayrı işler:

1. **Arka plan:** İlk 1.5 saniyede görünen aletler ve bir yerde 8 saniye kıpırdamadan duran aletler arka plandır, kayıt üretmez. Kaydedildikten sonra bırakılan alet durumunu korur, yerinden alınması yeni gösterim sayılmaz. Kamera kayarsa yerinde duran aletler yeni konumlarıyla yeniden öğrenilir.
2. **Kanıt toplama:** Son 1.5 saniyedeki algılamalar sınıf bazında güven puanlarıyla toplanır. Kayıt için süre ≥ 1 sn, ortalama güven ≥ 0.55, kazanan sınıfın payı ≥ %80 ve karelerin en az %60'ında görülme şartı aranır.
3. **Emin değilse sorma:** 2.5 saniyede bu şartlar sağlanmazsa en güçlü adaylar kullanıcıya sorulur, kendiliğinden kayıt düşülmez.
4. **Kayıt:** Dışarıdaki her adet bir `BorrowRecord`'dur (`record_id`, `class_id`, `taken_at`, `borrower`). İşlem yönü Otomatik iken hiç adet dışarıda değilse `ALINDI`, bütün adetler dışarıdaysa `GERI_KONDU` yazılır. Bir kısmı dışarıdaysa yön kullanıcıya sorulur, çünkü ikinci kişi aynı tip aleti alıyor olabilir. Alış ve İade seçiliyken hep o yönde yazılır. İadede önce aynı kişinin, yoksa en uzun süredir dışarıda olan adedin kaydı kapanır. Dışarıdaki aletler SQLite kaydından okunur, bu yüzden uygulama kapanıp açılınca da hatırlanır.
5. **Tekrar koruması:** Aynı alet 5 saniyeden kısa süre kaybolup dönerse aynı gösterim sayılır.
6. **İzler arası kurallar:** Stoku bir olan alet iki izde birden kaydedilmez, ikincisi sorulur. Birden çok adet birlikte gösterilirse hepsi ilk adedin yönünde yazılır. İç içe duran iki nesneden kanıtı zayıf olan kendiliğinden kaydedilmez, kesinleşse bile sorulur. Bir alet kaybolduğu anda beliren yeni nesne yanlış okuma olabileceği için iki kat kanıt ister.

`session.views` görünen her aletin durumunu, `session.view` kartta gösterilecek olanı verir (önce ekrandaki açık soru, sonra en son kaydedilen). Kullanıcı düzeltmeleri iz numarasıyla (`track_id`) doğru alete gider.

Eşikler `HandSettings` içindedir. Görüntü kamera hızında akar, tanıma ayrı bir iş parçacığında en yeni kare üzerinde çalışır.

**Hız:** `AnswerMemory` (`src/detectors/reuse.py`) arka planda duran ve pikselleri değişmeyen kutuların önceki cevabını korur, 2. aşamaya yalnızca yeni ve değişen kutular gider. `python scripts/export_onnx.py` ile üretilen `.onnx` dosyaları ve `onnxruntime` varsa modeller onunla çalışır (`runtime: auto`).

**Donmuş yayın:** Gerçek bir kamera iki kez tıpatıp aynı kareyi vermez. `CameraStream` 5 saniye boyunca aynı kare gelirse kullanıcıyı uyarır ve yeniden bağlanır. Windows'ta açılmayan veya görüntü vermeyen webcam DirectShow ile yeniden denenir.

---

## 7. Kayıt ve Raporlama (`src/logger.py`)

- **CSV:** `data/logs/events_YYYY-MM-DD.csv` dosyası **UTF-8-SIG** (BOM'lu) kodlamayla yazılır; Microsoft Excel Türkçe karakterleri (`ğ, ü, ş, ı, ö, ç, İ`) doğrudan doğru açar.
- **SQLite:** `data/logs/inventory.db` içinde parametreli sorgularla `events` ve `check_snapshots` tablolarına yazılır. `journal_mode=WAL` ve `synchronous=NORMAL` kullanılır. Eski veritabanlarına `borrower` ve `record_id` sütunları açılışta eklenir.
- **Atomik CSV:** Silinen bir kaydın CSV'si geçici dosyaya yazılıp `os.replace()` ile değiştirilir, elektrik kesilse de yarım dosya kalmaz. Dosya Excel'de açıksa değişiklik bekletilir ve kapanınca yazılır.
- **Gün Sonu Özeti:** `daily_summary_YYYY-MM-DD.md` ve eşlik eden JSON raporu toplam malzeme, anlık eksik, alınan/geri konan olay sayısı, ortalama eksik süresi ve en çok kullanılan ekipmanları özetler.
- **Kimde ne var?:** Rapor, dışarıdaki her adedi kişisi, süresi ve gecikme bilgisiyle listeler (`src/borrowers.py`).

---

## 8. Dışarıya Açılan Uçlar

- **Web panosu (`src/web_panel.py`):** `python main.py web` stdlib `http.server` ile tek sayfa ve `/api/state` JSON adresi sunar. Veritabanını `mode=ro` ile açar, yalnızca GET ve HEAD kabul eder.
- **Seri ekran (`src/hardware_bridge.py`, `src/firmware/display_serial.ino`):** 115200 baud, satır başına bir JSON: `{"out":2,"last":"DeWalt Matkap","event":"ALINDI"}`. Durum 5 saniyede bir boş `event` ile tekrarlanır. Böylece sonradan takılan ekran doğru sayıyı gösterir, 15 saniye satır gelmezse "Bağlantı yok" yazar. Köprü kendi iş parçacığında çalışır, kablo çıkınca yeniden bağlanır.
- **Kamera testi (`src/vision/stream_check.py`):** Çözünürlük, kare hızı, ağ gecikmesi, ilk kare süresi ve en uzun duraksamayı ölçer, sorunu ve çözümünü yazar. Çıkış kodu 0 hazır, 1 düzeltilecek şey var, 2 görüntü yok.
