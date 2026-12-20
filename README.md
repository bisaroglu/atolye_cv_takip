# Atölye CV Takip

Atölye düzenindeki malzemeleri kamera görüntüsü üzerinden takip eden, alınan/eksilen öğeleri zaman damgasıyla kaydeden ve kontrol anında eksik listesini ekrana yansıtan prototip depo.

## Mimari Özeti (Demo Sürümü)
- **Kamera:** Telefon kamerası (HTTP/RTSP akışı ile bilgisayara bağlı)
- **Görüntü İşleme & Kayıt:** Python + OpenCV (zaman damgalı CSV/log kaydı)
- **Arayüz / Gösterim:** Bilgisayar ekranı (canlı görüntü + anlık eksik listesi ve gün sonu özeti)

## Ekip ve Branch Kuralları
- `main` dalı her zaman çalışır durumda tutulur; **doğrudan push yapılmaz**.
- Tüm geliştirmeler `feat/<konu>` dallarında açılır ve **Pull Request (PR)** ile `main`'e alınır.
- Demo öncesi kararlı sürümler `v0.x-demo` etiketiyle (tag) işaretlenir.

## Bilinen Sınırlar (Sunum Notu)
- Mevcut demo sadece bilgisayar ve telefon kamerası üzerinden çalışır; bağımsız gömülü donanım (220V / RTC / küçük ekran / endüstriyel kutu) sürümü sonraki fazdır.
- Sabit kamera açısı ve tutarlı ışık altında en yüksek kararlılığı verir.
