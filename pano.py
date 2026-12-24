"""
pano.py - Sistemin çekirdeği: kamerayı okur, panoyu hizalar, her kancaya "dolu mu, boş mu" der.

Ana fikir:  Kurulumda panonun iki resmi alınır: bütün aletler ASILI ve bütün kancalar BOŞ.
Çalışırken her kancanın görüntüsü bu iki resme benzetilir. Hangisine yakınsa durum odur.
İkisine de benzemiyorsa (el, kol, yanlış alet) karar verilmez, beklenir.
"""
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parent
AYAR = json.loads((KOK / "ayarlar.json").read_text(encoding="utf-8"))
UZUN = 1280                     # bütün görüntüler önce bu boya getirilir (uzun kenar, piksel)
DOLU, BOS, BELIRSIZ = "MEVCUT", "EKSİK", "BELİRSİZ"
ISARET_TURU = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50)      # isaretler.pdf ile aynı olmalı
_ince = cv2.aruco.DetectorParameters()
_ince.minGroupDistance, _ince.minMarkerDistanceRate = 0.05, 0.02            # beyaz çerçeve işaretle karışmasın
_ince.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
_bulucu = cv2.aruco.ArucoDetector(ISARET_TURU, _ince)


# ---------------------------------------------------------------- dosya ve boyut
def oku(yol):
    """cv2.imread Türkçe klasör adlarında çalışmaz, bu çalışır."""
    r = cv2.imdecode(np.fromfile(str(yol), np.uint8), cv2.IMREAD_COLOR)
    if r is None:
        raise ValueError(f"Resim okunamadı: {yol}")
    return r


def yaz(yol, resim):
    cv2.imencode(Path(yol).suffix, resim)[1].tofile(str(yol))


def boyla(resim):
    o = UZUN / max(resim.shape[:2])
    return resim if abs(o - 1) < 0.002 else cv2.resize(resim, None, fx=o, fy=o, interpolation=cv2.INTER_AREA if o < 1 else cv2.INTER_LINEAR)


# ---------------------------------------------------------------- kamera
class Kamera:
    """Telefon akışı, USB kamera (0, 1) ya da video dosyası. Akışta hep EN SON kareyi verir, gecikme birikmez."""

    def __init__(self, kaynak):
        self.kaynak = int(kaynak) if str(kaynak).isdigit() else str(kaynak)
        self.dosya = isinstance(self.kaynak, str) and "://" not in self.kaynak
        if self.dosya and not Path(self.kaynak).is_absolute():
            self.kaynak = str(KOK / self.kaynak)
        self.c = cv2.VideoCapture(self.kaynak)
        if not self.c.isOpened():
            raise ValueError(f"Kameraya bağlanılamadı: {kaynak}\nTelefon ve bilgisayar aynı Wi-Fi ağında mı? Adres doğru mu?")
        self.fps, self.no, self.son, self.son_an, self.acik = self.c.get(cv2.CAP_PROP_FPS) or 25, 0, None, time.time(), True
        if not self.dosya:
            if isinstance(self.kaynak, int):
                self.c.set(cv2.CAP_PROP_FRAME_WIDTH, 1920), self.c.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            threading.Thread(target=self._surekli_oku, daemon=True).start()

    def _surekli_oku(self):
        while self.acik:
            tamam, kare = self.c.read()
            if tamam:
                self.son, self.son_an = kare, time.time()
            else:                                    # bağlantı koptu: iki saniyede bir yeniden dene
                time.sleep(2)
                self.c.release()
                self.c = cv2.VideoCapture(self.kaynak)

    def al(self):
        """Döner: (kare ya da None, zaman). Video dosyasında zaman, videonun kendi süresidir."""
        if self.dosya:
            tamam, kare = self.c.read()
            self.no += 1
            return (kare if tamam else None), self.no / self.fps
        return (self.son if time.time() - self.son_an < 5 else None), time.time()

    def kapat(self):
        self.acik = False
        self.c.release()


# ---------------------------------------------------------------- hizalama (köşe işaretleri)
def isaretler(resim):
    """Panonun köşelerine yapıştırılan kareli işaretleri bulur. Döner: {numara: 4 köşe noktası}"""
    kose, no, _ = _bulucu.detectMarkers(cv2.cvtColor(resim, cv2.COLOR_BGR2GRAY))
    return {} if no is None else {int(n): k.reshape(4, 2) for n, k in zip(no.ravel(), kose) if n < 4}


def hizalama_bul(resim, hedef_isaret):
    """Kamera biraz kaysa da panoyu kurulumdaki yerine oturtan dönüşüm. En az iki işaret görünmüyorsa None."""
    simdi = isaretler(resim)
    ortak = [n for n in hedef_isaret if n in simdi]
    if len(ortak) < 2:
        return None
    return cv2.findHomography(np.vstack([simdi[n] for n in ortak]).astype(np.float32),
                              np.float32(np.vstack([hedef_isaret[n] for n in ortak])), cv2.RANSAC, 4)[0]


def donustur(resim, H):
    return cv2.warpPerspective(resim, H, resim.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------- pano
class Pano:
    def __init__(self, klasor="pano"):
        k = KOK / klasor
        if not (k / "yerler.json").exists():
            raise ValueError("Pano kurulumu yapılmamış. Önce kur.py çalıştırılmalı.")
        self.tanim = json.loads((k / "yerler.json").read_text(encoding="utf-8"))
        self.dolu, self.bos = oku(k / "dolu.png"), oku(k / "bos.png")
        self.isaret = {int(n): np.float32(p) for n, p in self.tanim["isaretler"].items()}
        disari = np.ones(self.dolu.shape[:2], bool)  # aletlerin dışında kalan pano: ışık ölçüsü buradan alınır
        for y in self.tanim["yerler"]:
            x, u, g, b = y["kutu"]
            disari[u:u + b, x:x + g] = False
        self.disari, self.isik = disari[::4, ::4], self._isik_olc(self.dolu, disari[::4, ::4])
        self.dolu_f, self.bos_f = self._ozellik(self.dolu), self._ozellik(self.bos)
        self.yerler = [Yer(self, y) for y in self.tanim["yerler"]]
        self.onceki, self.H, self.gorunuyor = None, np.eye(3), True

    @staticmethod
    def _isik_olc(resim, nerede):
        return np.median(resim[::4, ::4][nerede], axis=0).astype(np.float32) + 1

    def _ozellik(self, resim):
        """Işığı eşitler, yumuşatır, Lab rengine çevirir ve dörtte bire küçültür."""
        kat = np.clip(self.isik / self._isik_olc(resim, self.disari), 0.4, 2.5)
        tablo = np.clip(np.arange(256)[:, None] * kat[None], 0, 255).astype(np.uint8)
        r = cv2.LUT(resim, tablo[:, None, :])
        r = cv2.resize(cv2.GaussianBlur(r, (0, 0), 3), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(r, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab[..., 0] *= 0.5                           # gölge parlaklığı değiştirir, rengi az değiştirir
        return lab

    def olc(self, kare):
        """Döner: (hizalanmış resim ya da None, her yer için okunan durum listesi)"""
        kare = boyla(kare)
        if kare.shape != self.dolu.shape:            # telefon yan çevrilmiş ya da çözünürlük değişmiş
            self.gorunuyor = False
            return None, [BELIRSIZ] * len(self.yerler)
        if self.isaret:                              # işaretsiz kurulumda kamera hiç oynamamalı
            H = hizalama_bul(kare, self.isaret)
            self.gorunuyor = H is not None           # işaretlerin önü kapandıysa son bilinen konum kullanılır
            self.H = self.H if H is None else H
        duz = donustur(kare, self.H)
        f = self._ozellik(duz)
        hareket = None if self.onceki is None else np.abs(f - self.onceki).max(2)
        self.onceki = f
        return duz, [y.olc(f, hareket) for y in self.yerler]


class Yer:
    """Panodaki bir kanca: adı, kutusu, dolu ve boş görüntüsü."""

    def __init__(self, pano, tanim):
        self.ad, (x, y, g, b) = tanim["ad"], tanim["kutu"]
        self.kutu = (x, y, g, b)
        self.dilim = np.s_[y // 4:(y + b) // 4, x // 4:(x + g) // 4]
        self.d, self.b = pano.dolu_f[self.dilim], pano.bos_f[self.dilim]
        fark = np.linalg.norm(self.d - self.b, axis=2)
        self.maske = fark > max(6, 0.25 * np.percentile(fark, 98))   # aletin kapladığı yer
        self.guc = float(np.sqrt((fark[self.maske] ** 2).mean())) if self.maske.sum() > 12 else 0.0
        # Alet geri asılırken birkaç milimetre kayık durabilir: dolu resmin kaydırılmış hâlleri de kabul edilir
        self.kaymis = [np.roll(self.d, (i, j), (0, 1)) for i in (-3, 0, 3) for j in (-3, 0, 3)]
        self.bosa = self.doluya = 0.0

    def olc(self, f, hareket):
        r = f[self.dilim]
        uzak = lambda a: float(np.sqrt((np.linalg.norm(r - a, axis=2)[self.maske] ** 2).mean())) / max(self.guc, 1e-3)
        self.bosa, self.doluya = uzak(self.b), min(uzak(a) for a in self.kaymis)
        if self.guc == 0 or (hareket is not None and (hareket[self.dilim] > 14).mean() > 0.10):
            return BELIRSIZ                          # görüntü şu an değişiyor: el ya da kol geçiyor
        if min(self.bosa, self.doluya) > AYAR["en_cok_fark"] or abs(self.bosa - self.doluya) < 0.12:
            return BELIRSIZ
        return DOLU if self.doluya < self.bosa else BOS


# ---------------------------------------------------------------- olaylar
class Takipci:
    """Okunan durum birkaç saniye değişmeden kalırsa kabul eder. Böylece önünden geçen kişi olay sayılmaz."""

    def __init__(self, adlar):
        self.durum = {a: None for a in adlar}        # kabul edilen durum
        self.aday = {a: (None, 0.0) for a in adlar}  # yeni okunan durum ve ilk görüldüğü an
        self.belirsiz = {a: None for a in adlar}     # ne zamandır belirsiz
        self.beri = {}                               # eksik alet: ne zamandır eksik

    def guncelle(self, okunan, an):
        """okunan: {ad: durum}. Döner: [(ad, "ALINDI" / "GERİ KONDU" / "BAŞLANGIÇTA EKSİK", an, eksik kaldığı saniye), ...]"""
        olaylar = []
        for ad, d in okunan.items():
            if d == BELIRSIZ:
                self.aday[ad] = (None, 0.0)
                self.belirsiz[ad] = self.belirsiz[ad] or an
                continue
            self.belirsiz[ad] = None
            if d == self.durum[ad]:
                self.aday[ad] = (None, 0.0)
            elif self.aday[ad][0] != d:
                self.aday[ad] = (d, an)
            elif an - self.aday[ad][1] >= AYAR["bekleme_sn"]:
                ilk, basla = self.durum[ad] is None, self.aday[ad][1]
                self.durum[ad], self.aday[ad] = d, (None, 0.0)
                if d == BOS:
                    self.beri[ad] = basla
                    olaylar.append((ad, "BAŞLANGIÇTA EKSİK" if ilk else "ALINDI", basla, None))
                elif not ilk:
                    olaylar.append((ad, "GERİ KONDU", basla, basla - self.beri.pop(ad, basla)))
        return olaylar

    def eksikler(self):
        return [a for a, d in self.durum.items() if d == BOS]

    def kontrol_gereken(self, an):
        """Uzun süredir ne dolu ne boş görünen yerler: yanlış alet asılmış ya da önü kapanmış olabilir."""
        return [a for a, t in self.belirsiz.items() if t is not None and an - t > AYAR["uyari_sn"]]
