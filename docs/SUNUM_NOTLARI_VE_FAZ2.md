# Sunum Notları ve Faz-2 Gömülü Donanım Yol Haritası

Bu belge, Ar-Ge dersi sunumu için akış önerisini, canlı demo kontrol listesini, olası soru-cevap başlıklarını ve bağımsız donanım (Faz-2) geçiş planını içerir.

---

## 1. Önerilen Sunum Akışı (8–10 Dakika)

1. **Problem Tanımı (1 dk):** Atölyelerde (özellikle TÜBİTAK MTA ve öğrenci laboratuvarlarında) ortak kullanılan el aletlerinin kaybolması, geç fark edilmesi ve gün sonu sayım yükü.
2. **Proje Hedefi ve Faz-1 Yaklaşımı (1 dk):** Donanım maliyeti ve geliştirme riskini düşürerek önce bilgisayar + telefon kamerası üzerinde çalışan, test edilebilir ve doğrulanmış bir yazılım çekirdeği oluşturmak.
3. **Mimari ve Algoritma (2 dk):** ArUco/ORB hizalama, LAB CLAHE + SSIM + Canny + HSV çoklu ipucu algılaması, el/engel örtülme koruması ve histerezis/debounce durum makinesi (`docs/MIMARI_VE_ALGORITMA.md`).
4. **Canlı Demo / Video Önizleme (2–3 dk):** Önce `python main.py` ile bir aleti kameraya gösterip "Alındı", tekrar gösterip "Geri kondu" kaydını gösterin. Ardından `python main.py demo` ile pano senaryosu: el geçişi (sıfır yanlış alarm), `dewalt_matkap` al-koy döngüsü, `multimetre` + `kargaburun` eksik tespiti, "Kontrol Et" uyarısı ve Excel uyumlu Türkçe CSV/Markdown raporu.
5. **Doğrulama ve Benchmark Bulguları (1.5 dk):** `docs/BENCHMARK_SONUCLARI.md` üzerindeki gerçek Precision/Recall/F1, yanlış pozitif azalması, gecikme ve FPS karşılaştırması.
6. **Bilinen Sınırlar ve Faz-2 Yol Haritası (1 dk):** Sabit kamera/ışık varsayımı ve gömülü üniteye geçiş planı.

---

## 2. Canlı Demo Kontrol Listesi

- [ ] Yedek olarak `assets/demo_hud_preview.png` ve `assets/mta_tools_catalog.jpg` dosyaları hazır.
- [ ] Sunum öncesi `python main.py demo --headless` test edilip `data/logs/` altında güncel CSV + Markdown rapor üretildiği doğrulandı.
- [ ] Canlı telefon kamerası gösterilecekse:
  - Telefon %80+ şarjlı,
  - Aynı Wi-Fi / hotspot aktif ve `python -m src.vision.stream_check <telefon adresi>` "Kamera hazır" diyor,
  - ArUco işaretçiler kadrajda net,
  - Yedek plan: ağ koparsa anında `python main.py` içinde demo videosuna (`data/demo/mta_demo_scenario.mp4`) geçilecek.
- [ ] `python -m unittest discover -s tests -v` çıktısı ekran görüntüsü veya canlı komut olarak gösterilmeye hazır.
- [ ] Terminal font boyutu ve uygulama penceresi projektör çözünürlüğünde okunaklı.

---

## 3. Bilinen Sınırlar ve Dürüst Değerlendirme

- Faz-1 yalnızca **bilgisayar ve telefon kamerası** (veya USB webcam) ile çalışır; bağımsız enerji/kutu/ekran donanımı sonraki fazdır.
- En yüksek kararlılık **sabit kamera açısı** ve **makul tutarlılıkta ışık** altında elde edilir.
- ROI modu yalnızca *var/yok* bilgisini izler; aynı yuvaya benzer renk ve boyutta başka bir nesne konduğunu ayırt etmekte zorlanabilir. `hybrid`/`yolo` modu sınıf bilgisini ekler.
- "Elimdeki alet" modu aynı türden iki aleti (ör. iki özdeş tornavida) birbirinden ayırt edemez. Kaç tanesinin dışarıda ve kimde olduğunu sayar, hangisinin geri geldiğini bilemez. Tek tek takip için alete işaret gerekir.
- Eğitim verisinde aletlerin elde çekilmiş gerçek fotoğrafı yoktur; elde tutma görüntüleri yapay üretilmiştir. Ölçülen başarı `README.md` içindedir.
- Yoğun ve uzun süreli örtülmelerde (örn. bir kişinin alet panosunun önünde 10+ saniye durması) sistem yanlış alarm üretmek yerine `OCCLUDED` modunda bekler; bu bilinçli bir tasarım tercihidir.

---

## 4. Jüri / Değerlendirici Soru-Cevap (Q&A) İpuçları

- **"Neden her yerde YOLO kullanmadınız?"**
  - *Cevap:* İkisini farklı işler için kullanıyoruz. Elde gösterilen aletin *hangisi* olduğunu bulmak için YOLO11s modeli kullanılır ve yeni alet eklendiğinde yeniden eğitim gerekir. Sabit panoda aletin *yerinde olup olmadığını* izlemek için ise saf OpenCV hattı yeterlidir: etiketleme istemez ve düşük donanımda hızlı çalışır.
- **"Işık değişince veya biri elini uzatınca yanlış alarm vermiyor mu?"**
  - *Cevap:* LAB + CLAHE parlaklık değişimini normalize eder; ardışık kare farkı hızlı el geçişinde `OCCLUDED` bayrağı açarak debounce sayacını duraklatır; 3 saniyelik `missing_confirm_sec` ve iki eşikli histerezis tek karelik gürültüyü tamamen eler.
- **"Kamera hafif kayarsa ne olur?"**
  - *Cevap:* Pano köşelerindeki 4 ArUco `DICT_4X4_50` işaretçisi her kareyi homografi ile referans koordinat sistemine geri hizalar; işaretçi kapandığında ORB + RANSAC yedek mekanizması devreye girer.
- **"Kayıtlar Excel'de Türkçe karakter sorunu yapıyor mu?"**
  - *Cevap:* Hayır. `EventLogger` dosyaları `UTF-8-SIG` (BOM) ile yazar; ayrıca SQLite (`inventory.db`) ve Markdown gün sonu özetleri üretir.

---

## 5. Faz-2 Gömülü Donanım Yol Haritası

Atölyeye kalıcı ve bilgisayarsız kurulacak bağımsız ürün prototipi için önerilen donanım mimarisi:

| Bileşen | Önerilen Parça / Özellik | Amaç |
|---|---|---|
| **Hesaplama Birimi** | Raspberry Pi 5 (8 GB) *(ROI modu için ideal)* veya **Jetson Orin Nano** *(YOLO/hibrit yüksek FPS için)* | Sürekli yerel görüntü işleme, sıfır bulut bağımlılığı |
| **Kamera Modülü** | Geniş açılı sabit odaklı CSI/USB kamera (1080p @ 30 FPS, manuel pozlama destekli) | Pano tamamını kapsayan, sabit ve titreşimsiz görüntü |
| **Güç Beslemesi** | **220V AC → 5V DC** endüstriyel ray/kutu tipi adaptör (Pi 5 için ≥ 5A, Jetson için uygun gerilim regülatörü) + sigorta | 7/24 atölye şebekesinden güvenli çalışma |
| **Gerçek Zaman Saati (RTC)** | **DS3231** I2C RTC modülü (pilli) | İnternet kesildiğinde bile doğru zaman damgası (`ALINDI` / `GERI_KONDU`) |
| **Yerel Gösterge Paneli** | Küçük **OLED (0.96"/1.3")** veya **5"–7" HDMI** dokunmatik panel | Eksik sayısını ve son durumu bilgisayarsız anlık gösterme |
| **Görsel / İşitsel Uyarı** | Yerel **buzzer + RGB LED** (veya GPIO röle çıkışı) | "Kontrol Et" anında veya uzun süreli eksikte fiziksel uyarı |
| **Muhafaza Kutusu** | **IP54** toz/sıçrama korumalı endüstriyel kutu, pasif soğutucu + filtreli fan | Atölye tozu, talaş ve lehim dumanına karşı dayanıklılık |

### Faz-2 İçin Hazır Olanlar
- Yerel gösterge ve buzzer: `src/firmware/display_serial.ino` ve `src/hardware_bridge.py` (ESP32 ve Arduino Uno için derlendi, gerçek kartta denenecek),
- Telefondan anlık eksik listesi: `python main.py web`,
- Kimin aldığını kaydetme: **Kişi / masa** seçici,
- ONNX Runtime ile CPU hızlandırma: `scripts/export_onnx.py`.

### Faz-2 Yazılım Genişlemeleri
- `systemd` servisi ile elektrik kesintisi sonrası otomatik açılış ve kurtarma,
- Opsiyonel QR/RFID kart okuyucu ile kişinin elle seçilmeden tanınması,
- Jetson üzerinde TensorRT hızlandırması.
