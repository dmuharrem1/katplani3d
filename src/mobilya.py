import re
import cv2
import numpy as np

HUCRE = 0.05
DUVAR_PAYI = 0.02

AHSAP, ACIK_AHSAP, KOYU_AHSAP = "#b98a5a", "#d7b48b", "#7a5638"
BEYAZ, KIRIK_BEYAZ, SERAMIK = "#f4f3ef", "#ebe6dc", "#fbfbf9"
KUMAS, KOLTUK, YASTIK = "#9aa3a3", "#5f7a6e", "#d8cfbf"
TEZGAH, DOLAP, METAL, SIYAH = "#e6e1d8", "#a9b9a3", "#b9bfc4", "#2d2d2d"
HALI, BITKI, SAKSI, BATTANIYE = "#cdbfa6", "#4f7d53", "#c8794e", "#c98a6b"

TUR_ESLE = {"salon": "salon", "yatak": "yatak", "mutfak": "mutfak", "yemek": "yemek", "banyo": "banyo",
            "wc": "wc", "calisma": "calisma", "koridor": "bos", "dolap": "bos", "balkon": "bos", "merdiven": "bos",
            "bos": "bos"}
MUTFAK_ADI = re.compile(r"KITCHEN|MUTFAK|KİTCHEN|KITCH", re.I)


def tur_belirle(odalar):
    turler = {}
    if not odalar:
        return turler
    en_buyuk = max(odalar, key=lambda o: o["alan_m2"] or 0)
    adli_var = any(o.get("ad") for o in odalar)
    for o in odalar:
        if o.get("tur_elle") and o.get("tur") in TUR_ESLE:
            turler[o["no"]] = TUR_ESLE[o["tur"]]
            continue
        if o.get("tur") in TUR_ESLE:
            tur = TUR_ESLE[o["tur"]]
            if tur in ("mutfak", "yemek") and MUTFAK_ADI.search(o.get("ad") or "") and \
                    (re.search(r"LIVING|SALON|OTURMA", o.get("ad") or "", re.I) or (o["alan_m2"] or 0) >= 22):
                tur = "salon"
            turler[o["no"]] = tur
            continue
        if adli_var:
            turler[o["no"]] = "bos"
            continue
        a = o["alan_m2"] or 0
        en, boy = sorted([o["en_m"] or 0, o["boy_m"] or 0])
        oran = boy / en if en else 1
        if o is en_buyuk and a >= 14:
            tur = "salon"
        elif a < 2.0:
            tur = "bos"
        elif a < 3.2:
            tur = "wc"
        elif a < 7.5:
            tur = "banyo"
        elif oran > 2.4 or en < 1.6:
            tur = "bos"
        else:
            tur = "yatak"
        turler[o["no"]] = tur
    return turler


def ic_dikdortgen(cokgen_px, olcek):
    pts = np.array(cokgen_px, np.float64) / olcek / HUCRE
    x0, y0 = pts.min(axis=0)
    pts -= (x0, y0)
    w, h = int(np.ceil(pts[:, 0].max())) + 2, int(np.ceil(pts[:, 1].max())) + 2
    maske = np.zeros((h, w), np.uint8)
    cv2.fillPoly(maske, [np.round(pts).astype(np.int32)], 1)
    maske = cv2.erode(maske, np.ones((3, 3), np.uint8))

    en_iyi, kutu = 0, (0, 0, 1, 1)
    yuk = np.zeros(w, int)
    for y in range(h):
        yuk = np.where(maske[y] > 0, yuk + 1, 0)
        yigin = []
        for x in range(w + 1):
            cur = yuk[x] if x < w else 0
            bas = x
            while yigin and yigin[-1][1] >= cur:
                bas, yk = yigin.pop()
                alan = yk * (x - bas)
                if alan > en_iyi:
                    en_iyi, kutu = alan, (bas, y - yk + 1, x, y + 1)
            yigin.append((bas, cur))
    bx1, by1, bx2, by2 = kutu
    return ((bx1 + x0) * HUCRE, (by1 + y0) * HUCRE, (bx2 + x0) * HUCRE, (by2 + y0) * HUCRE)


def ust_uste(a, b, pay=0.0):
    return a[0] < b[2] - pay and b[0] < a[2] - pay and a[1] < b[3] - pay and b[1] < a[3] - pay


class Oda:
    KENARLAR = ("ust", "alt", "sol", "sag")

    def __init__(self, dikdortgen, bosluklar, olcek, kalinlik_m, duvar=None):
        self.x1, self.y1, self.x2, self.y2 = dikdortgen
        self.duvar, self.olcek = duvar, olcek
        self.dolu = []
        self.engel = []
        self.pencere = {k: [] for k in self.KENARLAR}
        self.kapi_var = {k: False for k in self.KENARLAR}
        yakin = kalinlik_m / 2 + 0.3
        for b in bosluklar:
            bas, son, c = b["bas"] / olcek, b["son"] / olcek, b["merkez"] / olcek
            L = son - bas
            if b["yon"] == "yatay":
                adaylar = [("ust", self.y1), ("alt", self.y2)]
                aralik_ic = bas < self.x2 and son > self.x1
            else:
                adaylar = [("sol", self.x1), ("sag", self.x2)]
                aralik_ic = bas < self.y2 and son > self.y1
            if not aralik_ic:
                continue
            for kenar, cizgi in adaylar:
                if abs(c - cizgi) > yakin:
                    continue
                if b["tur"] == "pencere":
                    self.pencere[kenar].append((bas, son))
                    continue
                self.kapi_var[kenar] = True
                d = max(L, 0.8) + 0.1 if b["tur"] == "kapi" else 0.9
                if kenar == "ust":
                    self.engel.append((bas - 0.1, self.y1, son + 0.1, self.y1 + d))
                elif kenar == "alt":
                    self.engel.append((bas - 0.1, self.y2 - d, son + 0.1, self.y2))
                elif kenar == "sol":
                    self.engel.append((self.x1, bas - 0.1, self.x1 + d, son + 0.1))
                else:
                    self.engel.append((self.x2 - d, bas - 0.1, self.x2, son + 0.1))

    @property
    def en(self):
        return self.x2 - self.x1

    @property
    def boy(self):
        return self.y2 - self.y1

    def kenar_uzunlugu(self, k):
        return self.en if k in ("ust", "alt") else self.boy

    def dunya(self, k, u1, u2, v1, v2):
        if k == "ust":
            return (self.x1 + u1, self.y1 + v1, self.x1 + u2, self.y1 + v2)
        if k == "alt":
            return (self.x1 + u1, self.y2 - v2, self.x1 + u2, self.y2 - v1)
        if k == "sol":
            return (self.x1 + v1, self.y1 + u1, self.x1 + v2, self.y1 + u2)
        return (self.x2 - v2, self.y1 + u1, self.x2 - v1, self.y1 + u2)

    def duvara_dayali(self, k, u1, u2):
        if self.duvar is None:
            return True
        h, w = self.duvar.shape
        dis = {"ust": (0, -1), "alt": (0, 1), "sol": (-1, 0), "sag": (1, 0)}[k]
        sayi = tutan = 0
        for u in np.arange(u1 + 0.05, u2 - 0.05 + 1e-6, 0.1):
            x, y, _, _ = self.dunya(k, u, u, 0, 0)
            sayi += 1
            for d in (0.06, 0.15, 0.3):
                px, py = int((x + dis[0] * d) * self.olcek), int((y + dis[1] * d) * self.olcek)
                if 0 <= px < w and 0 <= py < h and self.duvar[py, px]:
                    tutan += 1
                    break
        return sayi == 0 or tutan / sayi >= 0.9

    def bos_mu(self, r, k, u1, u2, yuksek):
        if r[0] < self.x1 - 1e-6 or r[1] < self.y1 - 1e-6 or r[2] > self.x2 + 1e-6 or r[3] > self.y2 + 1e-6:
            return False
        if any(ust_uste(r, e) for e in self.engel + self.dolu):
            return False
        if yuksek:
            bas = self.x1 if k in ("ust", "alt") else self.y1
            for p1, p2 in self.pencere[k]:
                if u1 + bas < p2 and u2 + bas > p1:
                    return False
        return True

    def yerlestir(self, uzunluk, derinlik, kenarlar=None, tercih="orta", yuksek=False, gecit=0.0):
        en_iyi = None
        for sira, k in enumerate(kenarlar or self.KENARLAR):
            L = self.kenar_uzunlugu(k)
            karsi = self.boy if k in ("ust", "alt") else self.en
            if uzunluk > L or derinlik + gecit > karsi:
                continue
            hedef = {"orta": (L - uzunluk) / 2, "bas": 0, "son": L - uzunluk}.get(tercih)
            for u in np.arange(0, L - uzunluk + 1e-6, 0.05):
                r = self.dunya(k, u, u + uzunluk, DUVAR_PAYI, DUVAR_PAYI + derinlik)
                if not self.bos_mu(r, k, u, u + uzunluk, yuksek) or not self.duvara_dayali(k, u, u + uzunluk):
                    continue
                puan = min(u, L - uzunluk - u) if tercih == "kose" else abs(u - hedef)
                puan += sira * 0.6
                if en_iyi is None or puan < en_iyi[0]:
                    en_iyi = (puan, k, u, r)
        if en_iyi is None:
            return None
        _, k, u, r = en_iyi
        self.dolu.append(r)
        return k, u

    def adaylar(self, uzunluk, derinlik, kenarlar=None, yuksek=False, gecit=0.0, adim=0.1):
        for k in kenarlar or self.KENARLAR:
            L = self.kenar_uzunlugu(k)
            karsi = self.boy if k in ("ust", "alt") else self.en
            if uzunluk > L or derinlik + gecit > karsi:
                continue
            for u in np.arange(0, L - uzunluk + 1e-6, adim):
                r = self.dunya(k, u, u + uzunluk, DUVAR_PAYI, DUVAR_PAYI + derinlik)
                if self.bos_mu(r, k, u, u + uzunluk, yuksek) and self.duvara_dayali(k, u, u + uzunluk):
                    yield k, float(u), r

    def pencere_orani(self, k, u1, u2):
        bas = self.x1 if k in ("ust", "alt") else self.y1
        ortak = sum(max(0.0, min(u2 + bas, p2) - max(u1 + bas, p1)) for p1, p2 in self.pencere[k])
        return min(1.0, ortak / max(u2 - u1, 1e-6))

    def kapiya_yakin(self, r, pay=0.4):
        g = (r[0] - pay, r[1] - pay, r[2] + pay, r[3] + pay)
        return any(ust_uste(g, e) for e in self.engel)

    def ortalama_sapmasi(self, k, u, uzunluk):
        L = self.kenar_uzunlugu(k)
        return abs(u - (L - uzunluk) / 2) / max(L, 1.0)

    def kapisiz_kenarlar(self):
        return sorted([k for k in self.KENARLAR if not self.kapi_var[k]] or list(self.KENARLAR),
                      key=lambda k: -self.kenar_uzunlugu(k))


class Cizici:
    def __init__(self):
        self.parcalar = []
        self.adet = 0

    def kutu(self, oda, k, u1, u2, v1, v2, alt, ust, renk):
        x1, y1, x2, y2 = oda.dunya(k, u1, u2, v1, v2)
        self.parcalar.append({"tip": "kutu", "x": round(x1, 3), "z": round(y1, 3), "w": round(x2 - x1, 3),
                              "d": round(y2 - y1, 3), "alt": round(alt, 3), "ust": round(ust, 3), "renk": renk})

    def duz_kutu(self, r, alt, ust, renk, basa=False):
        p = {"tip": "kutu", "x": round(r[0], 3), "z": round(r[1], 3), "w": round(r[2] - r[0], 3),
             "d": round(r[3] - r[1], 3), "alt": alt, "ust": ust, "renk": renk}
        if basa:
            self.parcalar.insert(0, p)
        else:
            self.parcalar.append(p)

    def silindir(self, oda, k, u, v, r, alt, ust, renk):
        x1, y1, _, _ = oda.dunya(k, u, u, v, v)
        self.parcalar.append({"tip": "silindir", "x": round(x1, 3), "z": round(y1, 3), "r": round(r, 3),
                              "alt": round(alt, 3), "ust": round(ust, 3), "renk": renk})


def hali(oda, c, oran):
    w, d = oda.en * oran, oda.boy * oran
    cx, cz = (oda.x1 + oda.x2) / 2, (oda.y1 + oda.y2) / 2
    c.duz_kutu((cx - w / 2, cz - d / 2, cx + w / 2, cz + d / 2), 0.0, 0.012, HALI, basa=True)


KARSI = {"ust": "alt", "alt": "ust", "sol": "sag", "sag": "sol"}


def yatak_puani(oda, k, u, r, toplam, D):
    puan = 0.0
    if oda.kapi_var[k]:
        puan -= 2.0
    if oda.kapi_var[KARSI[k]]:
        puan += 1.0
    puan -= 2.5 * oda.pencere_orani(k, u, u + toplam)
    puan -= 0.8 * oda.ortalama_sapmasi(k, u, toplam)
    ayak = (oda.boy if k in ("ust", "alt") else oda.en) - D
    if ayak >= 1.0:
        puan += 0.6
    if oda.kapiya_yakin(r, 0.3):
        puan -= 1.0
    oda.dolu.append(r)
    gardirop = any(next(oda.adaylar(uz, 0.6, oda.kapisiz_kenarlar(), yuksek=True, gecit=0.7, adim=0.2), None)
                   for uz in (1.5, 1.0))
    oda.dolu.pop()
    if gardirop:
        puan += 1.5
    return puan


def yatak_odasi(oda, c):
    cift = oda.en >= 2.7 and oda.boy >= 2.7
    G, D = (1.6, 2.0) if cift else (0.9, 2.0)
    toplam = G + (1.1 if cift else 0.5)
    en_iyi = None
    for k, u, r in oda.adaylar(toplam, D, gecit=0.6):
        puan = yatak_puani(oda, k, u, r, toplam, D)
        if en_iyi is None or puan > en_iyi[0]:
            en_iyi = (puan, k, u, r)
    if en_iyi:
        _, k, u, r = en_iyi
        oda.dolu.append(r)
        c.adet += 1
        bu = u + 0.55 if cift else u
        c.kutu(oda, k, bu, bu + G, 0.02, D, 0, 0.32, AHSAP)
        c.kutu(oda, k, bu + 0.03, bu + G - 0.03, 0.08, D - 0.03, 0.32, 0.52, BEYAZ)
        c.kutu(oda, k, bu, bu + G, 0.0, 0.08, 0, 1.0, KOYU_AHSAP)
        c.kutu(oda, k, bu + 0.03, bu + G - 0.03, D * 0.45, D - 0.02, 0.52, 0.58, BATTANIYE)
        if cift:
            c.kutu(oda, k, bu + 0.12, bu + 0.72, 0.12, 0.45, 0.52, 0.66, YASTIK)
            c.kutu(oda, k, bu + G - 0.72, bu + G - 0.12, 0.12, 0.45, 0.52, 0.66, YASTIK)
            for kn in (u, bu + G + 0.1):
                c.kutu(oda, k, kn, kn + 0.45, 0.02, 0.42, 0, 0.5, ACIK_AHSAP)
                c.silindir(oda, k, kn + 0.225, 0.22, 0.09, 0.5, 0.78, KIRIK_BEYAZ)
            c.adet += 2
        else:
            c.kutu(oda, k, bu + 0.15, bu + G - 0.15, 0.12, 0.45, 0.52, 0.66, YASTIK)
            c.kutu(oda, k, bu + G + 0.05, bu + G + 0.5, 0.02, 0.42, 0, 0.5, ACIK_AHSAP)
            c.adet += 1
    for uz in (2.0, 1.5, 1.0):
        yer = oda.yerlestir(uz, 0.6, oda.kapisiz_kenarlar(), tercih="kose", yuksek=True, gecit=0.7)
        if yer:
            c.adet += 1
            k, u = yer
            c.kutu(oda, k, u, u + uz, 0.02, 0.62, 0, 2.2, KIRIK_BEYAZ)
            for i in range(1, int(uz / 0.5)):
                c.kutu(oda, k, u + i * 0.5 - 0.005, u + i * 0.5 + 0.005, 0.62, 0.63, 0.05, 2.15, "#cfc8ba")
            break
    hali(oda, c, 0.45)


def mutfak_tezgahi(oda, c, uzunluk_maks=3.2):
    for uz in (uzunluk_maks, 2.6, 2.0, 1.6, 1.2):
        yer = oda.yerlestir(uz + 0.75, 0.62, oda.kapisiz_kenarlar(), tercih="kose", gecit=0.8)
        if yer:
            break
    else:
        return False
    c.adet += 2
    k, u = yer
    c.kutu(oda, k, u, u + 0.7, 0.02, 0.72, 0, 1.85, BEYAZ)
    c.kutu(oda, k, u + 0.34, u + 0.36, 0.72, 0.74, 0.9, 1.5, METAL)
    t = u + 0.75
    c.kutu(oda, k, t, t + uz, 0.02, 0.6, 0, 0.86, DOLAP)
    c.kutu(oda, k, t, t + uz, 0.0, 0.62, 0.86, 0.9, TEZGAH)
    for i in range(1, int(uz / 0.6) + 1):
        c.kutu(oda, k, t + i * 0.6 - 0.004, t + i * 0.6 + 0.004, 0.6, 0.605, 0.05, 0.84, "#93a58d")
    c.kutu(oda, k, t + 0.25, t + 0.75, 0.12, 0.5, 0.9, 0.905, SIYAH)
    for du in (0.37, 0.63):
        for dv in (0.22, 0.4):
            c.silindir(oda, k, t + du, dv, 0.07, 0.905, 0.91, "#555555")
    c.kutu(oda, k, t + uz - 0.85, t + uz - 0.35, 0.12, 0.48, 0.88, 0.905, METAL)
    c.kutu(oda, k, t + uz - 0.62, t + uz - 0.58, 0.04, 0.1, 0.9, 1.2, METAL)
    if not oda.pencere[k]:
        c.kutu(oda, k, t, t + uz, 0.02, 0.37, 1.45, 2.15, DOLAP)
    return True


def tv_yeri(oda, k, su):
    karsi = KARSI[k]
    hu = su - 0.9
    if hu < 0 or hu + 1.8 > oda.kenar_uzunlugu(karsi):
        return None
    r = oda.dunya(karsi, hu, hu + 1.8, 0.02, 0.44)
    if oda.pencere_orani(karsi, hu, hu + 1.8) > 0.15:
        return None
    if oda.bos_mu(r, karsi, hu, hu + 1.8, False) and oda.duvara_dayali(karsi, hu, hu + 1.8):
        return karsi, hu, r
    return None


def koltuk_puani(oda, k, u, r, uz):
    puan = uz * 0.8
    if oda.kapi_var[k]:
        puan -= 1.0
    su = u + uz / 2
    if tv_yeri(oda, k, su):
        puan += 2.5
    if oda.bos_mu(oda.dunya(k, su - 0.55, su + 0.55, 1.4, 1.95), k, 0, 0, False):
        puan += 0.8
    puan -= 0.6 * oda.pencere_orani(k, u, u + uz)
    puan -= 0.8 * oda.ortalama_sapmasi(k, u, uz)
    if oda.kapiya_yakin(r, 0.4):
        puan -= 1.2
    return puan


def salon(oda, c, mutfakli):
    if mutfakli:
        mutfak_tezgahi(oda, c)
    en_iyi = None
    for uz in (2.4, 2.0, 1.6):
        for k, u, r in oda.adaylar(uz, 0.95, gecit=1.6):
            puan = koltuk_puani(oda, k, u, r, uz)
            if en_iyi is None or puan > en_iyi[0]:
                en_iyi = (puan, k, u, r, uz)
    if en_iyi:
        _, k, u, r, uz = en_iyi
        oda.dolu.append(r)
        c.adet += 1
        c.kutu(oda, k, u, u + uz, 0.02, 0.97, 0, 0.42, KOLTUK)
        c.kutu(oda, k, u, u + uz, 0.02, 0.25, 0.42, 0.85, KOLTUK)
        c.kutu(oda, k, u, u + 0.18, 0.02, 0.97, 0.42, 0.62, KOLTUK)
        c.kutu(oda, k, u + uz - 0.18, u + uz, 0.02, 0.97, 0.42, 0.62, KOLTUK)
        for i in range(int((uz - 0.36) / 0.6)):
            c.kutu(oda, k, u + 0.22 + i * 0.62, u + 0.78 + i * 0.62, 0.27, 0.92, 0.42, 0.52, "#6d877b")
        su = u + uz / 2
        sehpa = oda.dunya(k, su - 0.55, su + 0.55, 1.4, 1.95)
        if oda.bos_mu(sehpa, k, 0, 0, False):
            c.adet += 1
            c.kutu(oda, k, su - 0.55, su + 0.55, 1.4, 1.95, 0, 0.4, KOYU_AHSAP)
            c.kutu(oda, k, su - 0.55, su + 0.55, 1.4, 1.95, 0.4, 0.43, ACIK_AHSAP)
            oda.dolu.append(sehpa)
        halir = oda.dunya(k, su - 1.2, su + 1.2, 1.1, 2.4)
        if halir[0] >= oda.x1 and halir[1] >= oda.y1 and halir[2] <= oda.x2 and halir[3] <= oda.y2:
            c.duz_kutu(halir, 0.0, 0.012, HALI, basa=True)
        tv = tv_yeri(oda, k, su)
        if tv:
            karsi, hedef_u, r = tv
            c.adet += 1
            oda.dolu.append(r)
            c.kutu(oda, karsi, hedef_u, hedef_u + 1.8, 0.02, 0.44, 0.1, 0.5, KOYU_AHSAP)
            c.kutu(oda, karsi, hedef_u + 0.3, hedef_u + 1.5, 0.12, 0.17, 0.75, 1.45, SIYAH)
            c.kutu(oda, karsi, hedef_u + 0.85, hedef_u + 0.95, 0.1, 0.25, 0.5, 0.75, SIYAH)
    if oda.en > 3.4 and oda.boy > 3.4:
        yemek_masasi(oda, c)
    for tercih in ("bas", "son"):
        yer = oda.yerlestir(0.45, 0.45, None, tercih=tercih)
        if yer:
            c.adet += 1
            k, u = yer
            c.silindir(oda, k, u + 0.22, 0.24, 0.18, 0, 0.38, SAKSI)
            c.silindir(oda, k, u + 0.22, 0.24, 0.26, 0.38, 1.1, BITKI)
            break


def banyo(oda, c, sadece_wc=False):
    yer = oda.yerlestir(0.45, 0.7, oda.kapisiz_kenarlar())
    if yer:
        c.adet += 1
        k, u = yer
        c.kutu(oda, k, u + 0.03, u + 0.42, 0.02, 0.2, 0.0, 0.8, SERAMIK)
        c.silindir(oda, k, u + 0.225, 0.45, 0.19, 0.0, 0.4, SERAMIK)
        c.silindir(oda, k, u + 0.225, 0.45, 0.2, 0.4, 0.43, "#e9e9e6")
    G, D = (0.45, 0.3) if sadece_wc else (0.8, 0.45)
    yer = oda.yerlestir(G, D, oda.kapisiz_kenarlar())
    if yer:
        c.adet += 1
        k, u = yer
        if not sadece_wc:
            c.kutu(oda, k, u, u + G, 0.02, D, 0.15, 0.8, ACIK_AHSAP)
        c.kutu(oda, k, u, u + G, 0.02, D, 0.8, 0.86, SERAMIK)
        c.kutu(oda, k, u + G / 2 - 0.02, u + G / 2 + 0.02, 0.03, 0.1, 0.86, 1.05, METAL)
        c.kutu(oda, k, u + 0.05, u + G - 0.05, 0.0, 0.02, 1.15, 1.85, "#cfe1ea")
    if sadece_wc:
        return
    yer = oda.yerlestir(1.7, 0.75, None, tercih="kose")
    if yer:
        c.adet += 1
        k, u = yer
        c.kutu(oda, k, u, u + 1.7, 0.02, 0.77, 0, 0.55, SERAMIK)
        c.kutu(oda, k, u + 0.08, u + 1.62, 0.1, 0.69, 0.45, 0.56, "#d9e8ee")
        return
    yer = oda.yerlestir(0.9, 0.9, None, tercih="kose")
    if yer:
        c.adet += 1
        k, u = yer
        c.kutu(oda, k, u, u + 0.9, 0.02, 0.92, 0, 0.06, SERAMIK)
        c.kutu(oda, k, u, u + 0.9, 0.9, 0.92, 0.06, 2.0, "#d2e4ec")
        c.silindir(oda, k, u + 0.45, 0.12, 0.1, 1.9, 1.92, METAL)


def yemek_masasi(oda, c):
    w, d = 1.2, 0.8
    cx, cz = (oda.x1 + oda.x2) / 2, (oda.y1 + oda.y2) / 2
    alan = (cx - w / 2 - 0.55, cz - d / 2 - 0.55, cx + w / 2 + 0.55, cz + d / 2 + 0.55)
    if alan[0] < oda.x1 or alan[1] < oda.y1 or alan[2] > oda.x2 or alan[3] > oda.y2:
        return
    if any(ust_uste(alan, e) for e in oda.dolu + oda.engel):
        return
    c.adet += 5
    oda.dolu.append(alan)
    x, z = cx - w / 2, cz - d / 2
    c.duz_kutu((x, z, x + w, z + d), 0.72, 0.76, ACIK_AHSAP)
    for dx, dz in ((0.05, 0.05), (w - 0.1, 0.05), (0.05, d - 0.1), (w - 0.1, d - 0.1)):
        c.duz_kutu((x + dx, z + dz, x + dx + 0.05, z + dz + 0.05), 0, 0.72, KOYU_AHSAP)
    for dx, dz in ((0.2, -0.48), (w - 0.6, -0.48), (0.2, d + 0.08), (w - 0.6, d + 0.08)):
        c.duz_kutu((x + dx, z + dz, x + dx + 0.4, z + dz + 0.4), 0, 0.45, KUMAS)
        arka = (z + dz, z + dz + 0.05) if dz < 0 else (z + dz + 0.35, z + dz + 0.4)
        c.duz_kutu((x + dx, arka[0], x + dx + 0.4, arka[1]), 0.45, 0.9, KUMAS)


def mutfak(oda, c):
    mutfak_tezgahi(oda, c)
    if oda.en > 3.0 and oda.boy > 3.0:
        yemek_masasi(oda, c)


def calisma(oda, c):
    yer = oda.yerlestir(1.2, 0.6, oda.kapisiz_kenarlar(), gecit=0.7)
    if yer:
        c.adet += 2
        k, u = yer
        c.kutu(oda, k, u, u + 1.2, 0.02, 0.62, 0.72, 0.75, ACIK_AHSAP)
        for du in (0.03, 1.13):
            c.kutu(oda, k, u + du, u + du + 0.04, 0.05, 0.58, 0, 0.72, KOYU_AHSAP)
        c.kutu(oda, k, u + 0.35, u + 0.85, 0.12, 0.15, 0.8, 1.15, SIYAH)
        c.kutu(oda, k, u + 0.4, u + 0.8, 0.75, 1.15, 0, 0.47, KOLTUK)
        c.kutu(oda, k, u + 0.4, u + 0.8, 1.1, 1.15, 0.47, 1.0, KOLTUK)
    for uz in (1.6, 1.0):
        yer = oda.yerlestir(uz, 0.35, oda.kapisiz_kenarlar(), tercih="kose", yuksek=True)
        if yer:
            c.adet += 1
            k, u = yer
            c.kutu(oda, k, u, u + uz, 0.02, 0.37, 0, 1.9, KIRIK_BEYAZ)
            for y in (0.5, 0.95, 1.4):
                c.kutu(oda, k, u + 0.02, u + uz - 0.02, 0.35, 0.36, y, y + 0.02, "#cfc8ba")
            break


def mobilya_yerlestir(plan, olcek):
    odalar = plan.get("odalar", [])
    if not odalar or not olcek:
        return [], 0, {}
    turler = tur_belirle(odalar)
    mutfak_var = "mutfak" in turler.values()
    k_m = plan["duvar_kalinligi"] / olcek
    duvar = np.zeros((plan["yukseklik"], plan["genislik"]), np.uint8)
    for d in plan["duvarlar"]:
        cv2.rectangle(duvar, (d["x"], d["y"]), (d["x"] + d["w"] - 1, d["y"] + d["h"] - 1), 1, -1)
    t = plan["duvar_kalinligi"] // 2
    for b in plan["bosluklar"]:
        if b["tur"] == "pencere":
            m = int(b["merkez"])
            a, z = ((b["bas"], m - t), (b["son"], m + t)) if b["yon"] == "yatay" else ((m - t, b["bas"]), (m + t, b["son"]))
            cv2.rectangle(duvar, a, z, 1, -1)
    c = Cizici()
    for o in sorted(odalar, key=lambda o: -(o["alan_m2"] or 0)):
        tur = turler.get(o["no"], "bos")
        if tur == "bos":
            continue
        oda = Oda(ic_dikdortgen(o["cokgen"], olcek), plan["bosluklar"], olcek, k_m, duvar)
        if oda.en < 0.7 or oda.boy < 0.7:
            continue
        if tur == "salon":
            mutfakli = bool(MUTFAK_ADI.search(o.get("ad") or "")) or \
                (not mutfak_var and not o.get("ad") and (o["alan_m2"] or 0) >= 22)
            salon(oda, c, mutfakli)
        elif tur == "yatak":
            yatak_odasi(oda, c)
        elif tur == "mutfak":
            mutfak(oda, c)
        elif tur == "yemek":
            yemek_masasi(oda, c)
        elif tur == "banyo":
            banyo(oda, c)
        elif tur == "wc":
            banyo(oda, c, sadece_wc=True)
        elif tur == "calisma":
            calisma(oda, c)
    return c.parcalar, c.adet, turler
