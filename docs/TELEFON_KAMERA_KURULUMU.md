# Telefon Kamera Kurulumu Rehberi

Atölye CV Takip sistemi, ayrı bir endüstriyel kamera satın almadan **Android veya iOS telefon kamerasını** Wi-Fi üzerinden canlı kaynak olarak kullanabilir.

---

> **Elimdeki alet modu:** `python main.py` açın, soldan **Telefon / IP kamera** seçeneğine tıklayıp telefondaki adresi yazın ve **Başlat**'a basın. Aşağıdaki `run` komutları penceresiz pano takibi içindir. `configs/custom_zones.json` ve `data/reference_custom.png` dosyaları, kendi panonuzu `python main.py calibrate` ile tanımladığınızda oluşur.

---

## 1. Android — IP Webcam (Önerilen, HTTP/MJPEG & `/shot.jpg`)

1. Google Play Store'dan **IP Webcam** (Pavel Khlebovich) uygulamasını kurun.
2. Telefon ve bilgisayarı **aynı Wi-Fi ağına** (veya telefonun mobil erişim noktasına) bağlayın.
3. Uygulama ayarlarından:
   - **Video çözünürlüğü:** `1280x720` (hız/detay dengesi için ideal)
   - **Kalite:** `%70–80`
   - **FPS limiti:** `15` (CPU yükünü düşük ve kararlı tutar)
   - **Pozlama / Odak kilidi:** Otomatik parlaklık sıçramalarını azaltmak için mümkünse kilitleyin.
4. En alttan **Start server** (Sunucuyu başlat) seçeneğine dokunun.
5. Ekranda görünen adresi not edin (örnek: `http://192.168.1.42:8080`).

### Kullanım Komutları

- **MJPEG canlı video akışı (birincil yöntem):**
  ```powershell
  python main.py run --source "http://192.168.1.42:8080/video" --zones configs/custom_zones.json --reference data/reference_custom.png
  ```
- **Tek kare polling yedeği (`/shot.jpg`):** MJPEG akışı ağda takılırsa `src/camera.py` doğrudan `/shot.jpg` adresini de destekler:
  ```powershell
  python main.py run --source "http://192.168.1.42:8080/shot.jpg" --zones configs/custom_zones.json --reference data/reference_custom.png
  ```
- **Uygulamadan:** `python main.py` açın, soldan **Telefon / IP kamera** seçeneğine tıklayıp aynı adresi girin.

---

## 2. Android Alternatifleri — DroidCam / Camo

Sanal USB webcam sürücüsü tercih ederseniz gecikme ve kablosuz kopma riski daha da düşer:
- **DroidCam** veya **Camo** masaüstü istemcisini ve telefon uygulamasını kurun.
- USB kablo ile bağlayın (USB hata ayıklama gerekebilir).
- Windows'ta yeni bir webcam indeksi oluşur (çoğunlukla `1` veya `2`):
  ```powershell
  python main.py run --source 1 --zones configs/custom_zones.json --reference data/reference_custom.png
  ```

---

## 3. iOS (iPhone / iPad) — HTTP / RTSP Uygulamaları

1. App Store'dan RTSP veya MJPEG yayınlayabilen bir uygulama kurun (ör. **IP Camera Lite**, **Larix Broadcaster** veya **Camo**).
2. Uygulamada `1280x720 @ 15 FPS` ve H.264/MJPEG çıktısını seçin.
3. Ekrandaki RTSP/HTTP adresini kullanın:
   ```powershell
   python main.py run --source "rtsp://192.168.1.42:8554/live" --zones configs/custom_zones.json --reference data/reference_custom.png
   ```
   > `src/camera.py`, RTSP bağlantılarında `CAP_PROP_BUFFERSIZE=1` ve düşük gecikmeli bağlantı kopma/yeniden bağlanma mantığını otomatik uygular.

---

## 4. Ağ, Hotspot ve Güvenlik Duvarı İpuçları

- **Kurumsal / Okul Wi-Fi (AP Isolation):** Bazı okul ağları cihazların birbirini görmesini engeller. Bağlantı zaman aşımına uğrarsa **telefondan Mobil Erişim Noktası (Hotspot)** açıp bilgisayarı doğrudan telefona bağlayın — en hızlı ve sorunsuz saha yöntemidir.
- **Hızlı bağlantı testi:** Aşağıdaki komut yayını 5 saniye izler, çözünürlük, kare hızı ve gecikmeyi yazar, sorun varsa çözümünü söyler:
  ```powershell
  python -m src.vision.stream_check 192.168.1.42:8080
  ```
- **Tarayıcıyla test:** Tarayıcıda `http://<TELEFON_IP>:8080/shot.jpg` adresini açın. Görüntü geliyorsa ağ hazırdır.
- **Windows Güvenlik Duvarı / Port kontrolü:**
  ```powershell
  Test-NetConnection -ComputerName 192.168.1.42 -Port 8080
  ```
  `TcpTestSucceeded : True` görünmelidir. `False` ise:
  - IP adresinin değişmediğini kontrol edin,
  - Bilgisayar Wi-Fi profilinin **Özel (Private)** ağda olduğunu doğrulayın,
  - VPN varsa geçici olarak kapatın.
- **Şarj & Ekran:** Uzun süreli demo/kayıtta telefonu güç adaptörüne bağlı tutun ve uygulama içi ekran karartma/pil tasarrufunu kapatın.

---

## 5. Tripod, ArUco ve Aydınlatma Kontrol Listesi

- [ ] Telefon tripodu tezgaha/panoya **tam karşıdan** bakıyor ve mümkünse titreşimsiz zeminde duruyor.
- [ ] Alet panosunun 4 köşesinde `python main.py aruco-sheet` ile basılmış **ArUco `DICT_4X4_50` (ID 0, 1, 2, 3)** işaretçileri yapıştırılı ve tamamı kadraj içinde net görünüyor.
- [ ] Pano üzerinde doğrudan pencere yansıması veya aşırı sert tek yönlü gölge yok; dağınık tepe ışığı açık.
- [ ] Otomatik beyaz dengesi/pozlama kararlı hâle geldikten sonra temiz referans kare (**Referans al** düğmesi veya `calibrate`) kaydedildi.
- [ ] Tüm el aletleri kendi ROI kutularında birbirine aşırı binmeden yerleşti.
- [ ] Canlı demo öncesi 5–10 saniyelik el gezdirme testi yapılarak yanlış `ALINDI` alarmı verilmediği doğrulandı.
