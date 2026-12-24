"""
ozet.py - Gün sonu özeti.   py ozet.py              bugünün özeti
                            py ozet.py 2026-12-25   o günün özeti
Sonuç hem ekrana yazılır hem kayitlar/ozet_<tarih>.csv dosyasına kaydedilir (Excel ile açılır).
"""
import csv
import sys
from datetime import datetime
from pathlib import Path

KAYIT = Path(__file__).resolve().parent / "kayitlar"


def yap(gun=None):
    gun = gun or datetime.now().strftime("%Y-%m-%d")
    yol = KAYIT / "olaylar.csv"
    if not yol.exists():
        return "Henüz kayıt yok."
    with open(yol, encoding="utf-8-sig", newline="") as d:
        satirlar = [s for s in csv.DictReader(d, delimiter=";") if s["tarih"] == gun]
    aletler = {}
    for s in satirlar:
        a = aletler.setdefault(s["alet"], dict(alinma=0, sure=0, son="", saat=""))
        a["alinma"] += s["olay"] == "ALINDI"
        a["sure"] += int(s["eksik_kaldigi_sure_sn"] or 0)
        a["son"], a["saat"] = s["olay"], s["saat"]
    eksik = [(ad, a["saat"]) for ad, a in aletler.items() if a["son"] != "GERİ KONDU"]
    with open(KAYIT / f"ozet_{gun}.csv", "w", encoding="utf-8-sig", newline="") as d:
        y = csv.writer(d, delimiter=";")
        y.writerow(["alet", "kac_kez_alindi", "toplam_eksik_kaldigi_dk", "gun_sonu_durumu", "son_olay_saati"])
        for ad, a in sorted(aletler.items(), key=lambda s: -s[1]["alinma"]):
            y.writerow([ad, a["alinma"], round(a["sure"] / 60, 1), "MEVCUT" if a["son"] == "GERİ KONDU" else "EKSİK", a["saat"]])
    return "\n".join([f"GÜN SONU ÖZETİ  {gun}", f"Toplam alma: {sum(a['alinma'] for a in aletler.values())}",
                      f"Gün sonunda eksik: {len(eksik)}"] + [f"  - {ad} ({s} saatinden beri)" for ad, s in eksik]
                     + [f"Dosya: kayitlar/ozet_{gun}.csv"])


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(yap(sys.argv[1] if len(sys.argv) > 1 else None))
