# Atölye CV Takip

Atölye düzenindeki malzemeleri kamera görüntüsü üzerinden takip eden, alınan/eksilen öğeleri zaman damgasıyla kaydeden ve kontrol anında eksik listesini ekrana yansıtan prototip depo.

## Mimari özeti (demo sürümü)

- **Kamera:** Telefon kamerası (HTTP/RTSP akışı ile bilgisayara bağlı)
- **Görüntü işleme ve kayıt:** Python + OpenCV (zaman damgalı CSV kaydı)
- **Arayüz:** Bilgisayar ekranı (canlı görüntü, anlık eksik listesi, gün sonu özeti)

## Çalıştırma

1. Python 3.12, 3.13 ya da 3.14 kurulu olmalı.
2. `BASLAT.bat` dosyasını aç. İlk açılışta gerekli paketler iner.
3. Menüden `1` ile örnek videoyu izle.
4. Kendi panon için: `isaretler.pdf` dosyasını yazdırıp panonun dört köşesine yapıştır, telefon adresini `ayarlar.json` dosyasındaki `kamera` satırına yaz, sonra menüden `2` (kurulum) ve `3` (takip).

## Dosyalar

| Dosya | Görevi |
| --- | --- |
| `pano.py` | Kamera, hizalama, "dolu mu, boş mu" kararı, olay mantığı |
| `kur.py` | Pano kurulumu penceresi |
| `takip.py` | Canlı ekran ve kayıt |
| `ozet.py` | Gün sonu özeti |
| `ayarlar.json` | Kamera adresi ve bekleme süreleri |
| `envanter.csv` | Atölyedeki malzeme listesi |
| `isaretler.pdf` | Panonun köşelerine yapıştırılacak işaretler |
| `ornek` | Örnek video ve kurulumu |

`kayitlar` (olaylar) ve `pano` (kendi kurulumun) klasörleri depoya yüklenmez.

## Ayarlar

| Ayar | Anlamı |
| --- | --- |
| `kamera` | Telefon adresi, `0` ya da `1` (USB kamera) veya video dosyası |
| `bekleme_sn` | Durum bu kadar saniye değişmezse olay sayılır |
| `uyari_sn` | Bir yer bu kadar saniye okunamazsa "Elle bakın" uyarısı çıkar |
| `en_cok_fark` | Büyütülürse daha kolay karar verir, küçültülürse daha sık "belirsiz" der |

## Ekip ve branch kuralları

- `main` dalı her zaman çalışır durumda tutulur; doğrudan push yapılmaz.
- Tüm geliştirmeler `feat/<konu>` dallarında açılır ve Pull Request (PR) ile `main`'e alınır.
- Demo öncesi kararlı sürümler `v0.x-demo` etiketiyle (tag) işaretlenir.

## Bilinen sınırlar

- Mevcut demo sadece bilgisayar ve telefon kamerası üzerinden çalışır; bağımsız gömülü donanım (220V / RTC / küçük ekran / endüstriyel kutu) sürümü sonraki fazdır.
- Sabit kamera açısı ve tutarlı ışık altında en yüksek kararlılığı verir.
- Sistem aleti kimin aldığını bilmez, yalnızca ne zaman alındığını kaydeder.
- Aynı kancaya benzer bir alet asılırsa bunu ayırt edemeyebilir.
- Örnek video, atölyede çekilen görüntüden bilgisayarda türetilmiştir; gerçek kullanım kaydı değildir.
