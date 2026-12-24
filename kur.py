"""
kur.py - Pano kurulumu. Bir kez yapılır; kamera, ışık ya da kancaların yeri değişirse yeniden yapılır.

    1. Bütün aletler asılıyken resim alınır.
    2. Her aletin çevresine fareyle kutu çizilip adı yazılır.
    3. Bütün aletler indirilir, boş panonun resmi alınır.
"""
import json
import sys
import tkinter as tk
from tkinter import messagebox, simpledialog

import cv2
import numpy as np
from PIL import Image, ImageTk

import pano as pn


def ortala(kareler):
    """Birkaç karenin ortancası: kumlanma azalır."""
    return np.median(np.stack(kareler), axis=0).astype(np.uint8)


def kaydet(dolu, bos, yerler, klasor="pano"):
    """Boş resmi dolu resmin üstüne oturtur ve kurulumu yazar. Döner: uyarı listesi"""
    dolu, bos = pn.boyla(dolu), pn.boyla(bos)
    isaret = pn.isaretler(dolu)
    H = pn.hizalama_bul(bos, isaret) if isaret else np.eye(3)
    if H is None or bos.shape != dolu.shape:
        raise ValueError("Boş pano resminde köşe işaretleri bulunamadı ya da kamera çevrilmiş.")
    k = pn.KOK / klasor
    k.mkdir(parents=True, exist_ok=True)
    pn.yaz(k / "dolu.png", dolu)
    pn.yaz(k / "bos.png", pn.donustur(bos, H))
    (k / "yerler.json").write_text(json.dumps(dict(isaretler={n: p.tolist() for n, p in isaret.items()}, yerler=yerler),
                                              ensure_ascii=False, indent=1), encoding="utf-8")
    uyari = [f"{y.ad}: dolu ve boş resim neredeyse aynı. Alet indirilmemiş olabilir." for y in pn.Pano(klasor).yerler if y.guc < 12]
    if len(isaret) < 4:
        uyari.append(f"Köşe işaretlerinden {len(isaret)} tanesi görüldü. 4 olması önerilir.")
    return uyari


class Kur(tk.Tk):
    def __init__(self, kaynak=None):
        super().__init__()
        self.title("Pano kurulumu")
        self.kamera, self.asama, self.yerler, self.dolu, self.bas, self.son = pn.Kamera(kaynak or pn.AYAR["kamera"]), 1, [], None, None, []
        self.yazi = tk.Label(self, font=("", 13), justify="left", anchor="w", padx=12, pady=10)
        self.yazi.pack(fill="x")
        alt = tk.Frame(self)
        alt.pack(side="bottom", fill="x", padx=12, pady=10)
        self.ileri = tk.Button(alt, font=("", 12, "bold"), command=self.devam, padx=12, pady=6)
        self.ileri.pack(side="right")
        self.geri = tk.Button(alt, text="Son kutuyu sil", font=("", 12), command=self.sil, padx=12, pady=6)
        self.tuval = tk.Canvas(self, bg="#222", highlightthickness=0)
        self.tuval.pack(fill="both", expand=True)
        self.tuval.bind("<ButtonPress-1>", lambda o: setattr(self, "bas", (o.x, o.y)) if self.asama == 2 else None)
        self.tuval.bind("<B1-Motion>", self.surukle)
        self.tuval.bind("<ButtonRelease-1>", self.birak)
        self.protocol("WM_DELETE_WINDOW", self.kapat)
        self.metin()
        self.yenile()

    def metin(self):
        self.yazi.configure(text={
            1: "1. adım: Bütün aletler asılı olsun. Dört köşe işareti de görünsün, panonun önünden çekilin.",
            2: "2. adım: Her aletin çevresine fareyle kutu çizin (sol üstten sağ alta) ve adını yazın. Kutular üst üste binmesin.",
            3: "3. adım: Kamerayı oynatmadan bütün aletleri kancalardan indirin. Kancalar yerinde kalsın."}[self.asama])
        self.ileri.configure(text={1: "Dolu panoyu çek", 2: "Kutular bitti", 3: "Boş panoyu çek ve bitir"}[self.asama])
        self.geri.pack(side="left") if self.asama == 2 else self.geri.pack_forget()

    def ciz(self, resim):
        g, y = min(1100, self.winfo_screenwidth() - 80), min(720, self.winfo_screenheight() - 240)
        self.o = min(g / resim.shape[1], y / resim.shape[0])
        k = cv2.resize(resim, None, fx=self.o, fy=self.o, interpolation=cv2.INTER_AREA)
        self.foto = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(k, cv2.COLOR_BGR2RGB)))
        self.tuval.configure(width=k.shape[1], height=k.shape[0])
        self.tuval.delete("all")
        self.tuval.create_image(0, 0, image=self.foto, anchor="nw")
        for yer in self.yerler if self.asama == 2 else []:
            x, u, g, b = (v * self.o for v in yer["kutu"])
            self.tuval.create_rectangle(x, u, x + g, u + b, outline="#E0115F", width=3)
            self.tuval.create_text(x + 4, u + 4, text=yer["ad"], anchor="nw", fill="white", font=("", 10, "bold"))

    def yenile(self):
        """1. ve 3. adımda canlı görüntü ve bulunan köşe işaretleri gösterilir."""
        if self.asama != 2:
            kare, _ = self.kamera.al()
            if kare is not None:
                self.son = (self.son + [pn.boyla(kare)])[-7:]
                r, bulunan = self.son[-1].copy(), pn.isaretler(self.son[-1])
                for p in bulunan.values():
                    cv2.polylines(r, [np.int32(p)], True, (60, 200, 60), 5)
                self.ciz(r)
                self.title(f"Pano kurulumu - görülen köşe işareti: {len(bulunan)} / 4")
        self.after(150, self.yenile)

    def surukle(self, o):
        if self.asama == 2 and self.bas:
            self.tuval.delete("yeni")
            self.tuval.create_rectangle(*self.bas, o.x, o.y, outline="#FFD166", width=2, tags="yeni")

    def birak(self, o):
        if self.asama != 2 or not self.bas:
            return
        (x1, x2), (y1, y2) = sorted((self.bas[0], o.x)), sorted((self.bas[1], o.y))
        self.bas = None
        kutu = [int(v / self.o) for v in (x1, y1, x2 - x1, y2 - y1)]
        if min(kutu[2:]) >= 24:
            ad = simpledialog.askstring("Alet adı", "Bu aletin adı:", parent=self)
            ad = (ad or "").strip()
            if ad in [y["ad"] for y in self.yerler]:
                messagebox.showwarning("Aynı ad", "Bu ad kullanıldı. Sonuna numara ekleyin.")
            elif ad:
                H, W = self.dolu.shape[:2]
                kutu[0], kutu[1] = max(0, kutu[0]), max(0, kutu[1])
                kutu[2], kutu[3] = min(kutu[2], W - kutu[0]), min(kutu[3], H - kutu[1])
                self.yerler.append(dict(ad=ad, kutu=kutu))
        self.ciz(self.dolu)

    def sil(self):
        if self.yerler:
            self.yerler.pop()
        self.ciz(self.dolu)

    def devam(self):
        if self.asama != 2 and not self.son:
            messagebox.showwarning("Görüntü yok", "Kameradan henüz görüntü gelmedi.")
            return
        if self.asama == 1:
            if len(pn.isaretler(self.son[-1])) < 4 and not messagebox.askyesno(
                    "Köşe işaretleri", "4 köşe işaretinin hepsi görülmüyor. Kamera hiç oynamayacaksa yine de devam edilebilir. Devam?"):
                return
            self.dolu = ortala(self.son)
            self.asama = 2
            self.ciz(self.dolu)
        elif self.asama == 2:
            if not self.yerler:
                messagebox.showwarning("Kutu yok", "En az bir alet işaretleyin.")
                return
            self.asama, self.son = 3, []
        else:
            try:
                uyari = kaydet(self.dolu, ortala(self.son), self.yerler)
            except ValueError as h:
                messagebox.showwarning("Olmadı", str(h))
                return
            messagebox.showinfo("Kurulum bitti", f"{len(self.yerler)} alet kaydedildi.\n" + ("\n".join(uyari) or "Sorun görülmedi.")
                                + "\n\nAletleri yerine asıp takibi başlatın.")
            self.kapat()
            return
        self.metin()

    def kapat(self):
        self.kamera.kapat()
        self.destroy()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        Kur().mainloop()
    except ValueError as h:
        print("HATA:", h)
        sys.exit(1)
