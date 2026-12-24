"""
takip.py - Canlı takip ekranı.

    py takip.py                 ayarlar.json içindeki kamerayla çalışır
    py takip.py ornek           pakette gelen örnek video ile çalışır (kamera gerekmez)

Tuşlar:  K = kontrol anı (eksik listesini kaydet)   O = günün özeti   Q = çıkış
"""
import csv
import sys
import time
from datetime import datetime, timedelta

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import ozet
import pano as pn

KAYIT = pn.KOK / "kayitlar"
RENK = {pn.DOLU: (60, 170, 70), pn.BOS: (40, 40, 220), pn.BELIRSIZ: (0, 170, 240), None: (150, 150, 150)}   # mavi, yeşil, kırmızı


def yazi_tipi(boy, kalin=False):
    for ad in (("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf") if kalin else ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(ad, boy)
        except OSError:
            pass
    return ImageFont.load_default(boy)


YK, YN, YB = yazi_tipi(17), yazi_tipi(20), yazi_tipi(30, True)


def sure_yaz(sn):
    sn = int(sn)
    return f"{sn} sn" if sn < 60 else f"{sn // 60} dk" if sn < 3600 else f"{sn // 3600} sa {sn % 3600 // 60} dk"


def olay_yaz(olaylar):
    """Her olayı kayitlar/olaylar.csv dosyasına ekler. olaylar: [(tarih-saat, alet, olay, eksik kaldığı saniye), ...]"""
    yol = KAYIT / "olaylar.csv"
    yeni = not yol.exists()
    with open(yol, "a", encoding="utf-8-sig" if yeni else "utf-8", newline="") as d:
        y = csv.writer(d, delimiter=";")
        if yeni:
            y.writerow(["tarih", "saat", "alet", "olay", "eksik_kaldigi_sure_sn"])
        for t, alet, olay, sn in olaylar:
            y.writerow([t.strftime("%Y-%m-%d"), t.strftime("%H:%M:%S"), alet, olay, "" if sn is None else round(sn)])


def ekran(duz, pano, okunan, tk, saat, an, son, uyari):
    """Solda canlı pano, sağda sayaç, eksik listesi ve son olaylar."""
    r = duz.copy()
    for y, o in zip(pano.yerler, okunan):
        x, u, g, b = y.kutu
        cv2.rectangle(r, (x, u), (x + g, u + b), RENK[tk.durum[y.ad]], 5 if tk.durum[y.ad] == pn.BOS else 2)
    H = 760
    sol = cv2.resize(r, None, fx=H / r.shape[0], fy=H / r.shape[0], interpolation=cv2.INTER_AREA)
    t = Image.new("RGB", (sol.shape[1] + 520, H), "#0B1F4B")
    t.paste(Image.fromarray(cv2.cvtColor(sol, cv2.COLOR_BGR2RGB)), (0, 0))
    c, x, y = ImageDraw.Draw(t), sol.shape[1] + 24, 18
    eksik = tk.eksikler()
    bilinen = sum(d is not None for d in tk.durum.values())
    c.text((x, y), saat.strftime("%d.%m.%Y  %H:%M:%S"), font=YN, fill="#C9D3EC")
    c.text((x, y + 32), f"{bilinen - len(eksik)} / {len(tk.durum)} alet mevcut", font=YB, fill="white")
    y += 92
    c.rounded_rectangle((x - 8, y - 6, x + 480, y + 32), 6, fill="#C0265B" if eksik else "#2E8B57")
    c.text((x + 4, y), "EKSİK LİSTESİ" if eksik else "EKSİK YOK" if bilinen == len(tk.durum) else "OKUNUYOR...", font=YN, fill="white")
    y += 46
    for ad in eksik[:9]:
        c.text((x, y), ad, font=YN, fill="white")
        c.text((x + 470, y + 2), sure_yaz(an - tk.beri[ad]), font=YK, fill="#FFB3CC", anchor="ra")
        y += 30
    if len(eksik) > 9:
        c.text((x, y), f"ve {len(eksik) - 9} alet daha", font=YK, fill="#C9D3EC")
    y = 470
    c.text((x, y), "Son olaylar", font=YN, fill="#C9D3EC")
    for i, (z, alet, olay, _) in enumerate(son[-6:][::-1]):
        c.text((x, y + 32 + 26 * i), f"{z:%H:%M:%S}  {olay}: {alet}", font=YK, fill="white")
    if uyari:
        c.text((x, 668), uyari, font=YK, fill="#FFD166")
    c.text((x, 728), "K: kontrol kaydı    O: gün özeti    Q: çıkış", font=YK, fill="#8FA0CC")
    return cv2.cvtColor(np.array(t), cv2.COLOR_RGB2BGR)


def main(kaynak=None, pano_klasoru="pano", goster=True, kare_ver=None):
    KAYIT.mkdir(exist_ok=True)
    pano = pn.Pano(pano_klasoru)
    kamera, tk = pn.Kamera(kaynak or pn.AYAR["kamera"]), pn.Takipci([y.ad for y in pano.yerler])
    basla, son, uyari, son_duz, gorulen, an = datetime.now(), [], "", pano.dolu, None, 0.0
    saati = lambda t: basla + timedelta(seconds=t) if kamera.dosya else datetime.fromtimestamp(t)
    while True:
        dongu = time.time()
        kare, an = kamera.al()
        if kare is None:
            if kamera.dosya:
                break
            okunan, uyari = [pn.BELIRSIZ] * len(pano.yerler), "Kamera bağlantısı yok. Yeniden deneniyor..."
        else:
            duz, okunan = pano.olc(kare)
            gorulen = an if pano.gorunuyor or gorulen is None else gorulen
            son_duz = son_duz if duz is None else duz
            yeni = [(saati(t), ad, olay, sn) for ad, olay, t, sn in tk.guncelle(dict(zip(tk.durum, okunan)), an)]
            if yeni:
                olay_yaz(yeni)
                son += yeni
            kontrol = tk.kontrol_gereken(an)
            uyari = ("Köşe işaretleri görünmüyor: önü kapalı ya da kamera kaymış" if an - gorulen > 5 else
                     "Elle bakın: " + ", ".join(kontrol)[:48] if kontrol else "")
        e = ekran(son_duz, pano, okunan, tk, saati(an), an, son, uyari)
        if kare_ver:
            kare_ver(e, an)
        if goster:
            cv2.imshow("Atolye Takip", e)
            bekle = 1000 / kamera.fps if kamera.dosya else 100        # canlıda saniyede 10 ölçüm yeterli
            tus = cv2.waitKey(max(1, int(bekle - 1000 * (time.time() - dongu)))) & 0xFF
            if tus in (ord("q"), 27) or cv2.getWindowProperty("Atolye Takip", cv2.WND_PROP_VISIBLE) < 1:
                break
            if tus == ord("k"):
                ad = saati(an).strftime("kontrol_%Y%m%d_%H%M%S")
                pn.yaz(KAYIT / f"{ad}.png", e)
                (KAYIT / f"{ad}.txt").write_text(f"Kontrol: {saati(an):%d.%m.%Y %H:%M:%S}\n" + (
                    "Eksikler:\n" + "\n".join("- " + a for a in tk.eksikler()) if tk.eksikler() else "Eksik yok"), encoding="utf-8")
                son.append((saati(an), f"{len(tk.eksikler())} eksik", "KONTROL KAYDI", None))
            if tus == ord("o"):
                print(ozet.yap(saati(an).strftime("%Y-%m-%d")))
    kamera.kapat()
    if goster:
        cv2.destroyAllWindows()
        print(ozet.yap(saati(an).strftime("%Y-%m-%d")))
    return tk, son


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        ornek = "ornek" in sys.argv[1:]
        main("ornek/ornek.mp4" if ornek else None, "ornek/pano" if ornek else "pano")
    except ValueError as h:
        print("HATA:", h)
        sys.exit(1)
