# Veri Seti ve YOLO Eğitimi Rehberi

Kameraya gösterilen alet iki aşamada tanınır:

1. `models/mta_best.pt` görüntüde alet olup olmadığını ve **nerede** olduğunu bulur. Tek sınıflıdır.
2. `models/mta_classifier.pt` bulunan yeri kameranın tam çözünürlüğünden keser ve **hangi alet** olduğunu söyler. 46 alet ve "alet değil" (el, yüz, eşya) olmak üzere 47 sınıfı vardır.

Tek bir modelin 46 benzer aleti küçültülmüş tam kareden ayırt etmesi denendi ve çok daha kötü sonuç verdi. Bu belge modellerin hangi verilerle eğitildiğini, nasıl ölçüldüğünü ve yeni alet ekleyince ne yapılacağını anlatır.

---

## 1. Veri Seti

| Klasör | İçerik |
|---|---|
| `data/mta_dataset_raw/images/` | 91 atölye fotoğrafı (`train` ve `val`) |
| `data/mta_dataset_raw/labels/` | Fotoğraflardaki 315 aletin kutuları (YOLO biçimi), 46 sınıf |
| `data/mta_cutouts/<sınıf>/` | Bu fotoğraflardan kesilmiş 189 saydam alet görüntüsü |
| `src/tool_catalog.py` | 46 aletin kimliği, Türkçe adı ve türü. Sınıf listesinin tek kaynağı |

Fotoğrafların hepsi tezgahta veya panoda duran aletleri gösterir, **elde tutulan alet fotoğrafı yoktur**. Yalnızca bu fotoğraflarla eğitilen bir model canlı kamerada elde tutulan aleti tanıyamaz. Bu yüzden eğitim seti kesilmiş aletlerden üretilir: alet rastgele bir odaya veya insan fotoğrafına, gerçek boyutuna uygun ölçekte yerleştirilir ve bir kısmı gerçek bir elle örtülür. Işık, açı, bulanıklık ve kamera gürültüsü de değiştirilir.

> **Gizlilik:** `data/mta_dataset_raw/` klasörü ve modeller git deposuna dahildir. Depo herkese açıksa bu fotoğrafları herkes görebilir.

---

## 2. Modelleri Yeniden Eğitme

```powershell
python scripts/fetch_training_photos.py     # bir kez: arka plan ve el fotoğrafları, yaklaşık 550 MB
python scripts/build_yolo_training_set.py   # 10.000 tam kare ve yaklaşık 30.000 yakın plan
python scripts/train_yolo_local.py          # "alet nerede": models/mta_best.pt
python scripts/train_tool_classifier.py     # "hangi alet": models/mta_classifier.pt
```

- Ekran kartı varsa kendiliğinden kullanılır. Ekran kartı olmayan bir bilgisayarda eğitim saatler sürer. Bu durumda [`notebooks/MTA_YOLOv8_Training_Colab.ipynb`](../notebooks/MTA_YOLOv8_Training_Colab.ipynb) defteri aynı adımları Google Colab'in ücretsiz GPU'sunda çalıştırır.
- Eski bulucu model `models/mta_best_old.pt` adıyla saklanır.
- Arka planlar COCO val2017, eller Ultralytics Hand Keypoints setinden gelir. Seçilen dosyaların listesi `configs/training_photos.json` içindedir. Bu fotoğraflar depoya eklenmez.

---

## 3. Başarıyı Dürüst Ölçme

Modeli kendi gördüğü fotoğraflarla ölçmek yanıltıcıdır, sonuç neredeyse hep mükemmel çıkar. Doğru yol bazı fotoğrafları ve **onlardan kesilen aletleri** eğitimden tamamen çıkarmaktır:

```powershell
python scripts/build_yolo_training_set.py --exclude img_89025 img_89042 vid_89057_f00630
python scripts/train_yolo_local.py
python scripts/train_tool_classifier.py
python scripts/evaluate_recognition.py --only img_89025 img_89042 vid_89057_f00630
```

Bu depodaki yöntem 25 fotoğraf ayrılarak ölçüldü. Sonuçlar ve sınırları [README](../README.md#alet-tanıma-başarısı) içindedir. Ayrılan fotoğraflar:

```text
img_89025 img_89027 img_89033 img_89036 img_89037 img_89040 img_89042 img_89045
vid_89057_f00070 vid_89057_f00490 vid_89057_f00560 vid_89057_f00630 vid_89057_f00980
vid_89057_f01260 vid_89057_f01540 vid_89057_f01680 vid_89057_f02030 vid_89057_f02450
vid_89057_f02800 vid_89057_f02870 vid_89057_f03150 vid_89058_f00048 vid_89058_f00144
vid_89059_f00072 vid_89059_f00144
```

"Eline alma" sınavında her gösterim 9 saniyelik bir sahnedir (saniyede 6 kare, 640×360): el, ayrılan fotoğraftan kesilen aletle kadraja girer, 5 saniye kalır ve çıkar. Tanıma ve kayıt kuralları uygulamadaki kodun aynısıdır. 104 gösterimin 52'si kayıt eşiklerini (`HandSettings`) seçerken görüldü, kalan 52'si seçimden sonra üretildi: ilk yarıda 44 doğru ve 0 yanlış, ikinci yarıda 42 doğru ve 1 yanlış kayıt.

**Çoklu alet sınavı** 11 saniyelik 52 sahneden oluşur (640×360, saniyede 6 kare). 26 sahnede iki alet iki ayrı elde tutulur, 26 sahnede 3-5 alet arka arkaya kadraja girip hareketsiz durur. Aletler yine modelin görmediği fotoğraflardan kesildi. Ölçülen sürümler:

| Sürüm | İki elde (52 alet) | Yan yana duran (103 alet) | Yanlış kayıt |
| :--- | ---: | ---: | ---: |
| Tek aleti izleyen önceki sürüm | 36 | 54 | 0 |
| Her aleti ayrı izleyen sürüm, 1. aşama 512 piksel | 38 | 67 | 3 |
| Her aleti ayrı izleyen sürüm, 1. aşama 640 piksel (kullanılan) | 38 | **75** | 3 |

Birinci aşama 512 pikselle eğitildi ama uygulamada 640 pikselle çalışır (`FINDER_SIZE`), çünkü yan yana duran aletler görüntüde daha küçük kalır. Ayrılan 25 tezgah fotoğrafında iki boyut arasında anlamlı fark yoktur (90 aletin 64'ü ve 62'si bulundu, ikisinde de 61'i doğru adlandırıldı).

Ölçümden sonra modeller 91 fotoğrafın tamamıyla eğitilmeye devam etti. Depodaki dosyalar bu son hâlidir:

```powershell
python scripts/build_yolo_training_set.py --seed 3
python scripts/train_yolo_local.py --base models/mta_best.pt --epochs 1 --lr 0.0002
python scripts/train_tool_classifier.py --base models/mta_classifier.pt --epochs 2 --lr 0.00025
```

---

## 4. Yeni Alet Ekleme

1. Aletin farklı açılardan 5-10 fotoğrafını çekin. En değerli veri, aletin **elde tutularak** çekilmiş görüntüleridir.
2. Fotoğrafları `data/mta_dataset_raw/images/train` klasörüne koyun. Uzun bir çekimden kare seçmek için `scripts/prepare_mta_dataset.py` bulanık ve birbirine çok benzeyen kareleri eler:
   ```powershell
   python scripts/prepare_mta_dataset.py --source-dir "D:\cekimler" --date 2026-12-24
   ```
3. `src/tool_catalog.py` içindeki listenin **sonuna** yeni aleti ekleyin (sıra modelle aynı kalmalıdır) ve `configs/mta_yolo_train.yaml` ile `configs/mta_yolo_data.yaml` sınıf listelerini buna göre güncelleyin.
4. Fotoğrafları etiketleyin. [Roboflow](https://roboflow.com/), CVAT veya LabelImg ile kutu çizip **YOLO** biçiminde dışa aktarın, `.txt` dosyalarını `data/mta_dataset_raw/labels/train` klasörüne koyun. Fotoğrafta görünen **bütün** aletler etiketlenmelidir, etiketsiz kalan alet modele "bu bir şey değil" diye öğretilir.
5. Aletin arka planı silinmiş (saydam) görüntülerini `data/mta_cutouts/<sınıf>/<fotoğraf>_0.webp` adıyla, listede kullanılacak 192 piksellik resmini `assets/tools/` klasörüne `<sınıf>.png` adıyla ekleyin.
6. Aletin en uzun kenarını santimetre olarak `scripts/build_yolo_training_set.py` içindeki `SIZE_CM` tablosuna yazın ve 2. bölümdeki adımları çalıştırın.

`python -m unittest tests.test_dataset_and_paths` eksik etiket, kesit, resim veya uyuşmayan sınıf listesi varsa söyler.

---

## 5. Uygulamadaki Düzeltmelerden Öğrenme

"Yanlış alet", "Emin değilim" sorusunun cevabı, "Elle kaydet" ve "Fotoğrafta dene" ekranındaki **Yanlış alet** düğmesi, doğru aletin adıyla `data/feedback_captures/<sınıf>/` altına en çok 4 yakın plan resim ve bir JSON (tarih, sebep, modelin tahmini) yazar. Bunlar gerçek elde çekilmiş görüntülerdir, yani veri setinde en çok eksik olan veridir.

```powershell
python scripts/finetune_from_feedback.py --dry-run   # yalnızca ne olacağını gösterir
python scripts/finetune_from_feedback.py
```

- Yalnızca `models/mta_classifier.pt` dosyasının **son katmanı** değişir, "alet nerede" modeli aynı kalır.
- Eski bilgiyi unutmaması için 91 atölye fotoğrafındaki aletler de eğitime katılır.
- Yeni model atölye fotoğraflarında daha kötüyse kaydedilmez. Eski dosya `models/mta_classifier_old.pt` olarak kalır.
- ONNX kullanıyorsanız ardından `python scripts/export_onnx.py` komutunu yeniden çalıştırın.

Ayrılmış modellerle yapılan denemede, düzeltilen ve önceden soru sorulan 7 gösterimin hepsi sonra doğru tanındı. Düzeltilmeyen yeni gösterimlerde doğru sayısı 41'de kaldı, yanlış kayıt 1'den 0'a indi. Görüntüler yapay üretildiği için gerçek elde sonuç farklı olabilir.

---

## 6. Sabit Kamera İçin 60 Saniyelik Saha Testi (Pano Modu)

Pano bölgelerini ve eşikleri canlı atölyeye almadan önce tek seferlik bir doğrulama videosu kaydedin:

| Zaman Aralığı | Aksiyon | Beklenen Sistem Davranışı |
|---|---|---|
| `0–5 sn` | Tüm aletler yerinde, sabit görüntü | Tümü `PRESENT` |
| `5–7 sn` | Bir aletin önünden el/kol geçirin | `OCCLUDED` (sıfır yanlış `ALINDI`!) |
| `10–25 sn` | 1. aleti alın, kadraj dışına çıkarın | ~3 sn sonra `ALINDI` olayı |
| `25–35 sn` | 2. aleti alın; ortam ışığını hafif açıp kapatın | CLAHE sayesinde kararlı takip |
| `35–48 sn` | 1. aleti yerine bırakın | ~2 sn sonra `GERI_KONDU` (`duration_sec` dolu) |
| `48–55 sn` | Tripoda hafifçe dokunun (küçük sarsıntı) | ArUco/ORB ile hizalama korunur |
| `55–60 sn` | Kapanış, "Kontrol et" ekran görüntüsü | Yalnızca 2. alet eksik listesinde |

```powershell
python main.py calibrate --source saha_test_60s.mp4
python main.py run --mode roi --source saha_test_60s.mp4 --zones configs/custom_zones.json --reference data/reference_custom.png --no-display
```

Bölgelerde `yolo_class` alanı `src/tool_catalog.py` içindeki sınıf kimliklerinden biri olursa aynı video `--mode hybrid` ile de denenebilir.
