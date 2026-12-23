import sys
import os
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt

from duvar_tespiti import on_isleme, duvar_kalinligi_tahmin, duvar_maskesi


def duvarlari_ayir(maske, kalinlik):
    uzunluk = kalinlik * 2
    yatay_cekirdek = cv2.getStructuringElement(cv2.MORPH_RECT, (uzunluk, 1))
    dikey_cekirdek = cv2.getStructuringElement(cv2.MORPH_RECT, (1, uzunluk))
    yatay = cv2.morphologyEx(maske, cv2.MORPH_OPEN, yatay_cekirdek)
    dikey = cv2.morphologyEx(maske, cv2.MORPH_OPEN, dikey_cekirdek)
    kalan = cv2.bitwise_and(maske, cv2.bitwise_not(cv2.bitwise_or(yatay, dikey)))
    return yatay, dikey, kalan


def kutulara_cevir(ikili, yon, min_alan):
    sayi, _, istat, _ = cv2.connectedComponentsWithStats(ikili, 8)
    kutular = []
    for i in range(1, sayi):
        x, y, w, h, alan = istat[i]
        if alan >= min_alan:
            kutular.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h), "yon": yon})
    return kutular


def duvar_olmayanlari_ele(kutular, kalinlik, boyut):
    h, w = boyut
    kalan = []
    for k in kutular:
        dar_kenar = min(k["w"], k["h"]) if k["yon"] != "diger" else 0
        kenara_degiyor = (k["x"] <= 1 or k["y"] <= 1 or
                          k["x"] + k["w"] >= w - 1 or k["y"] + k["h"] >= h - 1)
        if dar_kenar > kalinlik * 3 or kenara_degiyor:
            continue
        kalan.append(k)
    return kalan


def ana_yapiyi_sec(kutular, bosluklar, kalinlik, boyut):
    if not kutular:
        return kutular, bosluklar
    h, w = boyut
    k = kalinlik
    pay = max(2, k // 2)

    def dikdortgen(o):
        if "w" in o:
            return o["x"], o["y"], o["x"] + o["w"], o["y"] + o["h"]
        c = int(o["merkez"])
        if o["yon"] == "yatay":
            return o["bas"], c - k // 2, o["son"], c + k // 2
        return c - k // 2, o["bas"], c + k // 2, o["son"]

    tuval = np.zeros((h, w), np.uint8)
    for o in kutular + bosluklar:
        x1, y1, x2, y2 = dikdortgen(o)
        cv2.rectangle(tuval, (x1 - pay, y1 - pay), (x2 + pay, y2 + pay), 255, -1)
    _, etiket = cv2.connectedComponents(tuval, connectivity=8)

    def bilesen(o):
        x1, y1, x2, y2 = dikdortgen(o)
        return etiket[min(h - 1, max(0, (y1 + y2) // 2)), min(w - 1, max(0, (x1 + x2) // 2))]

    alanlar = {}
    for o in kutular:
        alanlar[bilesen(o)] = alanlar.get(bilesen(o), 0) + o["w"] * o["h"]
    toplam = sum(alanlar.values())
    tut = {e for e, a in alanlar.items() if a >= toplam * 0.03}
    return [o for o in kutular if bilesen(o) in tut], [o for o in bosluklar if bilesen(o) in tut]


def sarkan_parcalari_ele(kutular, bosluklar, kalinlik, boyut):
    h, w = boyut
    k = kalinlik
    tuval = np.zeros((h, w), np.uint8)
    for o in kutular:
        cv2.rectangle(tuval, (o["x"], o["y"]), (o["x"] + o["w"] - 1, o["y"] + o["h"] - 1), 255, -1)
    for b in bosluklar:
        c = int(b["merkez"])
        if b["yon"] == "yatay":
            cv2.rectangle(tuval, (b["bas"], c - k // 2), (b["son"], c + k // 2), 255, -1)
        else:
            cv2.rectangle(tuval, (c - k // 2, b["bas"]), (c + k // 2, b["son"]), 255, -1)

    def taraf_acik_mi(o, yatay, yon):
        for f in (0.25, 0.5, 0.75):
            if yatay:
                x = int(o["x"] + o["w"] * f)
                isin = tuval[o["y"] + o["h"] + k:, x] if yon > 0 else tuval[:max(0, o["y"] - k), x]
            else:
                y = int(o["y"] + o["h"] * f)
                isin = tuval[y, o["x"] + o["w"] + k:] if yon > 0 else tuval[y, :max(0, o["x"] - k)]
            if isin.any():
                return False
        return True

    kalan = []
    for o in kutular:
        yatay = o["w"] >= o["h"]
        if taraf_acik_mi(o, yatay, +1) and taraf_acik_mi(o, yatay, -1):
            continue
        kalan.append(o)
    return kalan


def disari_tasanlari_ele(kutular, bosluklar, kalinlik, boyut):
    h, w = boyut
    k = kalinlik
    tuval = np.zeros((h + 2, w + 2), np.uint8)
    for o in kutular:
        cv2.rectangle(tuval, (o["x"] + 1, o["y"] + 1), (o["x"] + o["w"], o["y"] + o["h"]), 255, -1)
    for b in bosluklar:
        c = int(b["merkez"]) + 1
        if b["yon"] == "yatay":
            cv2.rectangle(tuval, (b["bas"] + 1, c - k // 2), (b["son"] + 1, c + k // 2), 255, -1)
        else:
            cv2.rectangle(tuval, (c - k // 2, b["bas"] + 1), (c + k // 2, b["son"] + 1), 255, -1)
    bos = cv2.bitwise_not(tuval)
    sayi, etiket, istat, _ = cv2.connectedComponentsWithStats(bos, connectivity=4)
    dis = etiket[0, 0]
    ic = np.zeros_like(tuval)
    for i in range(1, sayi):
        if i != dis and istat[i, cv2.CC_STAT_AREA] >= (4 * k) ** 2:
            ic[etiket == i] = 1
    x1 = min(o["x"] for o in kutular); y1 = min(o["y"] for o in kutular)
    x2 = max(o["x"] + o["w"] for o in kutular); y2 = max(o["y"] + o["h"] for o in kutular)
    if ic.sum() < 0.5 * (x2 - x1) * (y2 - y1):
        return kutular

    def ic_var(x, y):
        return 0 <= x < w + 2 and 0 <= y < h + 2 and ic[y, x] > 0

    kalan = []
    for o in kutular:
        yatay = o["w"] >= o["h"]
        uzunluk = max(o["w"], o["h"])
        if uzunluk > k * 6 or uzunluk < k * 1.6:
            kalan.append(o)
            continue
        taraflar = 0
        for f in (0.2, 0.5, 0.8):
            if yatay:
                x = int(o["x"] + o["w"] * f) + 1
                taraflar += ic_var(x, o["y"] - k) + ic_var(x, o["y"] + o["h"] + k + 1)
            else:
                y = int(o["y"] + o["h"] * f) + 1
                taraflar += ic_var(o["x"] - k, y) + ic_var(o["x"] + o["w"] + k + 1, y)
        if taraflar:
            kalan.append(o)
    return kalan


def bosluklari_bul(kutular, yon, kalinlik, maks_bosluk):
    adaylar = [k for k in kutular if k["yon"] in (yon, "diger")]
    if yon == "yatay":
        merkez = lambda k: k["y"] + k["h"] / 2
        bas = lambda k: k["x"]
        son = lambda k: k["x"] + k["w"]
    else:
        merkez = lambda k: k["x"] + k["w"] / 2
        bas = lambda k: k["y"]
        son = lambda k: k["y"] + k["h"]

    adaylar.sort(key=merkez)
    gruplar = []
    for k in adaylar:
        if gruplar and abs(merkez(k) - merkez(gruplar[-1][-1])) < kalinlik / 2:
            gruplar[-1].append(k)
        else:
            gruplar.append([k])

    bosluklar = []
    for grup in gruplar:
        grup.sort(key=bas)
        for a, b in zip(grup, grup[1:]):
            g1, g2 = son(a), bas(b)
            genislik = g2 - g1
            if kalinlik < genislik < maks_bosluk:
                c = (merkez(a) + merkez(b)) / 2
                bosluklar.append({"yon": yon, "bas": int(g1), "son": int(g2), "merkez": float(c)})
    return bosluklar


def ince_cizgiler(gri, maske):
    renkli = (cv2.threshold(gri, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1] > 0).mean() > 0.20
    if renkli:
        esik = max(60.0, float(np.median(gri)) - 35)
        _, hassas = cv2.threshold(gri, esik, 255, cv2.THRESH_BINARY_INV)
    else:
        yerel_arka = cv2.dilate(gri, np.ones((15, 15), np.uint8))
        fark = cv2.subtract(yerel_arka, gri)
        _, hassas = cv2.threshold(fark, 14, 255, cv2.THRESH_BINARY)
    genis_duvar = cv2.dilate(maske, np.ones((5, 5), np.uint8))
    ince = cv2.bitwise_and(hassas, cv2.bitwise_not(genis_duvar))
    return cv2.dilate(ince, np.ones((9, 9), np.uint8))


ESNEK_KAPI = False


def yay_orani(ince, merkez_nokta, yaricap, aci_bas, aci_son, yaricap_y=None):
    h, w = ince.shape
    ry = yaricap if yaricap_y is None else yaricap_y
    acilar = np.linspace(np.radians(aci_bas), np.radians(aci_son), 40)
    isabet = 0
    for a in acilar:
        x = int(merkez_nokta[0] + yaricap * np.cos(a))
        y = int(merkez_nokta[1] + ry * np.sin(a))
        if 0 <= x < w and 0 <= y < h and ince[y, x] > 0:
            isabet += 1
    return isabet / len(acilar)


def mentese_yayi(yon, uc_adi, uc, c, taraf, t):
    if yon == "yatay":
        nokta = (uc, c + taraf * t)
        if uc_adi == "bas":
            aralik = (0, 90) if taraf > 0 else (-90, 0)
        else:
            aralik = (90, 180) if taraf > 0 else (180, 270)
    else:
        nokta = (c + taraf * t, uc)
        if uc_adi == "bas":
            aralik = (0, 90) if taraf > 0 else (90, 180)
        else:
            aralik = (270, 360) if taraf > 0 else (180, 270)
    return nokta, aralik


def uctan_yay_skoru(yon, uc_adi, uc, c, taraf, t, L, ince):
    nokta, (a1, a2) = mentese_yayi(yon, uc_adi, uc, c, taraf, t)
    skor = max(yay_orani(ince, nokta, r, a1 + 10, a2 - 10)
               for r in np.linspace(L * 0.8, L * 1.1, 7))
    if ESNEK_KAPI and skor < 0.9:
        elips = 0.0
        for dik in np.linspace(L * 0.8, L * 1.9, 12):
            for boy in (L * 0.85, L, L * 1.15):
                rx, ry = (boy, dik) if yon == "yatay" else (dik, boy)
                elips = max(elips, yay_orani(ince, nokta, rx, a1 + 10, a2 - 10, ry))
        if elips >= 0.97:
            skor = elips
    return skor


def kapi_skoru(yon, bas, son, c, ince, t):
    L = son - bas
    tek, cift = 0.0, 0.0
    for taraf in (+1, -1):
        for uc_adi, uc in (("bas", bas), ("son", son)):
            tek = max(tek, uctan_yay_skoru(yon, uc_adi, uc, c, taraf, t, L, ince))
        sol = uctan_yay_skoru(yon, "bas", bas, c, taraf, t, L / 2, ince)
        sag = uctan_yay_skoru(yon, "son", son, c, taraf, t, L / 2, ince)
        cift = max(cift, min(sol, sag))
    return tek, cift


def kapi_yonu(yon, bas, son, c, ince, t, cift=False):
    L = son - bas
    en_iyi, sonuc = -1.0, ("bas", 1)
    for taraf in (+1, -1):
        if cift:
            skor = min(uctan_yay_skoru(yon, "bas", bas, c, taraf, t, L / 2, ince),
                       uctan_yay_skoru(yon, "son", son, c, taraf, t, L / 2, ince))
            if skor > en_iyi:
                en_iyi, sonuc = skor, ("iki", taraf)
            continue
        for uc_adi, uc in (("bas", bas), ("son", son)):
            skor = uctan_yay_skoru(yon, uc_adi, uc, c, taraf, t, L, ince)
            if skor > en_iyi:
                en_iyi, sonuc = skor, (uc_adi, taraf)
    return sonuc


def cizgi_profili(b, ince, t):
    tt = int(t * 1.5) + 1
    c = int(b["merkez"])
    if b["yon"] == "yatay":
        bolge = ince[c - tt:c + tt, b["bas"]:b["son"]] > 0
        return bolge.mean(axis=0), bolge.mean(axis=1)
    bolge = ince[b["bas"]:b["son"], c - tt:c + tt] > 0
    return bolge.mean(axis=1), bolge.mean(axis=0)


def bos_araliklar(profil, min_uzunluk):
    bos = profil < 0.1
    araliklar, i = [], 0
    while i < len(bos):
        if bos[i]:
            j = i
            while j < len(bos) and bos[j]:
                j += 1
            if j - i >= min_uzunluk:
                araliklar.append((i, j))
            i = j
        else:
            i += 1
    return araliklar


ESIK_KAPI = 0.85


def dis_duvar_mi(b, maske, kalinlik):
    h, w = maske.shape
    c = int(b["merkez"])
    pay = int(kalinlik * 1.5)
    noktalar = [int(b["bas"] + (b["son"] - b["bas"]) * f) for f in (0.25, 0.5, 0.75)]
    for yon in (+1, -1):
        hepsi_bos = True
        for n in noktalar:
            if b["yon"] == "yatay":
                isin = maske[c + pay:, n] if yon > 0 else maske[:max(0, c - pay), n]
            else:
                isin = maske[n, c + pay:] if yon > 0 else maske[n, :max(0, c - pay)]
            if isin.size == 0 or isin.any():
                hepsi_bos = False
                break
        if hepsi_bos:
            return True
    return False


def bosluk_siniflandir(b, ince, kalinlik, maske):
    L = b["son"] - b["bas"]
    c = b["merkez"]
    t = kalinlik / 2

    def parca(bas, son, tur, skor):
        return {"yon": b["yon"], "bas": int(bas), "son": int(son), "merkez": float(c),
                "tur": tur, "skor": round(float(skor), 2)}

    tek, cift = kapi_skoru(b["yon"], b["bas"], b["son"], c, ince, t)
    if tek >= ESIK_KAPI:
        p = parca(b["bas"], b["son"], "kapi", tek)
        p["mentese"], p["acilis"] = kapi_yonu(b["yon"], b["bas"], b["son"], c, ince, t)
        return [p]
    if cift >= ESIK_KAPI:
        p = parca(b["bas"], b["son"], "kapi", cift)
        p["cift_kanat"] = True
        p["mentese"], p["acilis"] = kapi_yonu(b["yon"], b["bas"], b["son"], c, ince, t, cift=True)
        return [p]

    dis_duvar = dis_duvar_mi(b, maske, kalinlik)
    if dis_duvar and L > 6:
        boyunca, serit = cizgi_profili(b, ince, t)
        if (serit > 0.6).sum() >= 2:
            parcalar, imlec = [], b["bas"]
            for i, j in bos_araliklar(boyunca, kalinlik * 2):
                kb, ks = b["bas"] + i, b["bas"] + j
                tek_k, _ = kapi_skoru(b["yon"], kb, ks, c, ince, t)
                if tek_k >= ESIK_KAPI:
                    if kb - imlec > kalinlik * 2:
                        parcalar.append(parca(imlec, kb, "pencere", serit.max()))
                    kp = parca(kb, ks, "kapi", tek_k)
                    kp["mentese"], kp["acilis"] = kapi_yonu(b["yon"], kb, ks, c, ince, t)
                    parcalar.append(kp)
                    imlec = ks
            if b["son"] - imlec > kalinlik * 2:
                parcalar.append(parca(imlec, b["son"], "pencere", serit.max()))
            return parcalar

    if L <= kalinlik * 8:
        return [parca(b["bas"], b["son"], "aciklik", max(tek, cift))]
    return []


def egiklik_duzelt(goruntu):
    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
    _, ikili = cv2.threshold(gri, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kenar = cv2.Canny(ikili, 50, 150)
    h, w = gri.shape
    cizgiler = cv2.HoughLinesP(kenar, 1, np.pi / 720, threshold=100,
                               minLineLength=min(h, w) // 8, maxLineGap=10)
    if cizgiler is None:
        return goruntu, 0.0
    acilar = []
    for x1, y1, x2, y2 in cizgiler.reshape(-1, 4):
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        a = (a + 45) % 90 - 45
        acilar.append(a)
    aci = float(np.median(acilar))
    if abs(aci) < 0.3:
        return goruntu, 0.0
    M = cv2.getRotationMatrix2D((w / 2, h / 2), aci, 1.0)
    duz = cv2.warpAffine(goruntu, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderValue=(255, 255, 255))
    return duz, aci


RENKLER = {"kapi": (0, 170, 0), "pencere": (0, 140, 255), "aciklik": (200, 0, 200)}


def ciz(goruntu, kutular, bosluklar, kalinlik):
    cikti = goruntu.copy()
    soluk = cv2.addWeighted(cikti, 0.35, np.full_like(cikti, 255), 0.65, 0)
    for k in kutular:
        renk = {"yatay": (40, 40, 220), "dikey": (220, 60, 40), "diger": (90, 90, 90)}[k["yon"]]
        cv2.rectangle(soluk, (k["x"], k["y"]), (k["x"] + k["w"], k["y"] + k["h"]), renk, -1)
    t = kalinlik // 2 + 4
    for b in bosluklar:
        renk = RENKLER[b["tur"]]
        if b["yon"] == "yatay":
            p1, p2 = (b["bas"], int(b["merkez"] - t)), (b["son"], int(b["merkez"] + t))
        else:
            p1, p2 = (int(b["merkez"] - t), b["bas"]), (int(b["merkez"] + t), b["son"])
        cv2.rectangle(soluk, p1, p2, renk, 6)
    return soluk


def main():
    yol = sys.argv[1] if len(sys.argv) > 1 else "data/plan1.png"
    goruntu = cv2.imread(yol)
    if goruntu is None:
        print(f"HATA: '{yol}' okunamadı.")
        return

    goruntu, aci = egiklik_duzelt(goruntu)
    if aci:
        print(f"Plan {aci:.1f}° eğikti, düzeltildi.")

    gri, ikili = on_isleme(goruntu)
    kalinlik = duvar_kalinligi_tahmin(ikili)
    maske = duvar_maskesi(ikili, kalinlik)

    yatay, dikey, kalan = duvarlari_ayir(maske, kalinlik)
    min_alan = kalinlik * kalinlik // 2
    kutular = (kutulara_cevir(yatay, "yatay", min_alan)
               + kutulara_cevir(dikey, "dikey", min_alan)
               + kutulara_cevir(kalan, "diger", min_alan))
    kutular = duvar_olmayanlari_ele(kutular, kalinlik, maske.shape)

    maks_bosluk = max(kalinlik * 25, min(maske.shape) * 0.35)
    bosluklar = (bosluklari_bul(kutular, "yatay", kalinlik, maks_bosluk)
                 + bosluklari_bul(kutular, "dikey", kalinlik, maks_bosluk))
    ince = ince_cizgiler(gri, maske)
    siniflanmis = []
    for b in bosluklar:
        siniflanmis += bosluk_siniflandir(b, ince, kalinlik, maske)
    bosluklar = siniflanmis
    kutular, bosluklar = ana_yapiyi_sec(kutular, bosluklar, kalinlik, maske.shape)
    kutular = sarkan_parcalari_ele(kutular, bosluklar, kalinlik, maske.shape)

    sayac = {t: sum(b["tur"] == t for b in bosluklar) for t in RENKLER}
    print(f"Duvar kalınlığı: {kalinlik} px")
    print(f"Duvar parçası: {len(kutular)}")
    print(f"Kapı: {sayac['kapi']}, Pencere: {sayac['pencere']}, Açıklık: {sayac['aciklik']}")

    os.makedirs("output", exist_ok=True)
    ad = os.path.splitext(os.path.basename(yol))[0]

    veri = {
        "kaynak": yol,
        "genislik": int(goruntu.shape[1]),
        "yukseklik": int(goruntu.shape[0]),
        "duvar_kalinligi": kalinlik,
        "egiklik_duzeltme": aci,
        "duvarlar": kutular,
        "bosluklar": bosluklar,
    }
    with open(f"output/{ad}_plan.json", "w", encoding="utf-8") as f:
        json.dump(veri, f, ensure_ascii=False, indent=2)

    sonuc = ciz(goruntu, kutular, bosluklar, kalinlik)
    cv2.imwrite(f"output/{ad}_vektorler.png", sonuc)

    plt.figure(figsize=(14, 10))
    plt.imshow(cv2.cvtColor(sonuc, cv2.COLOR_BGR2RGB))
    plt.title("Kırmızı: yatay duvar | Mavi: dikey duvar | Gri: küçük parça | "
              "Yeşil: kapı | Turuncu: pencere | Mor: açıklık")
    plt.axis("off")
    plt.tight_layout()
    print(f"Çıktılar: output/{ad}_plan.json ve output/{ad}_vektorler.png")
    plt.show()


if __name__ == "__main__":
    main()
