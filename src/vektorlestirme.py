"""
2. Aşama: Duvar vektörleştirme ve açıklık (kapı/pencere) tespiti

Duvar maskesini yatay ve dikey duvar parçalarına (dikdörtgenlere) ayırır,
aynı hizadaki duvarların arasındaki boşlukları bulur ve her boşluğu
kapı / pencere / açıklık olarak sınıflandırır.
Sonuçlar 3D aşamasında kullanılmak üzere JSON dosyasına yazılır.

Kullanım:
    python src/vektorlestirme.py data/plan1.webp
"""
import sys
import os
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt

from duvar_tespiti import on_isleme, duvar_kalinligi_tahmin, duvar_maskesi


# ---------------------------------------------------------------------------
# 1) Duvar maskesini yatay / dikey parçalara ayırma
# ---------------------------------------------------------------------------
def duvarlari_ayir(maske, kalinlik):
    """Uzun, ince yapılandırma elemanlarıyla morfolojik açma yaparak
    yatay ve dikey duvarları birbirinden ayırır."""
    uzunluk = kalinlik * 2
    yatay_cekirdek = cv2.getStructuringElement(cv2.MORPH_RECT, (uzunluk, 1))
    dikey_cekirdek = cv2.getStructuringElement(cv2.MORPH_RECT, (1, uzunluk))
    yatay = cv2.morphologyEx(maske, cv2.MORPH_OPEN, yatay_cekirdek)
    dikey = cv2.morphologyEx(maske, cv2.MORPH_OPEN, dikey_cekirdek)
    # İkisine de girmeyen küçük parçalar (köşe çıkıntıları vb.)
    kalan = cv2.bitwise_and(maske, cv2.bitwise_not(cv2.bitwise_or(yatay, dikey)))
    return yatay, dikey, kalan


def kutulara_cevir(ikili, yon, min_alan):
    """Bağlı bileşenleri dikdörtgen duvar parçalarına çevirir."""
    sayi, _, istat, _ = cv2.connectedComponentsWithStats(ikili, 8)
    kutular = []
    for i in range(1, sayi):
        x, y, w, h, alan = istat[i]
        if alan >= min_alan:
            kutular.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h), "yon": yon})
    return kutular


def duvar_olmayanlari_ele(kutular, kalinlik, boyut):
    """Duvar olamayacak parçaları atar:
    - Çok kalın parçalar (dar kenarı tipik duvarın 3 katından fazla):
      renkli planlarda mutfak tezgâhı, koyu dolap, gölge gibi dolu alanlar.
    - Görüntünün kenarına değen parçalar: çerçeve çizgileri, kenar boşlukları."""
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
    """Binanın gövdesine bağlı olmayan, havada kalan parçaları atar
    (balkon korkulukları, mobilya parçaları, gölgeler vb.).
    Duvar parçaları ve kapı/pencere boşlukları bir tuvale çizilir; boşluklar
    iki yanındaki duvarları birbirine bağlar. Birbirine değen her şey aynı
    bileşene düşer. Toplam duvar alanının %3'ünden küçük bileşenler atılır."""
    if not kutular:
        return kutular, bosluklar
    h, w = boyut
    k = kalinlik
    pay = max(2, k // 2)

    def dikdortgen(o):
        if "w" in o:                       # duvar parçası
            return o["x"], o["y"], o["x"] + o["w"], o["y"] + o["h"]
        c = int(o["merkez"])               # boşluk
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
    """Hiçbir alanı çevrelemeyen, dışarı sarkan parçaları atar
    (ör. verandadaki bir saksının ya da mobilyanın kalın kenar çizgisi).
    Gerçek bir duvarın en az bir tarafı binanın içine bakar. Parçanın iki
    yanından, duvara dik yönde üçer ışın gönderilir; iki taraftaki ışınların
    hepsi başka bir duvara çarpmadan görüntü kenarına ulaşıyorsa parça
    hiçbir şeyi çevrelemiyordur ve silinir."""
    h, w = boyut
    k = kalinlik
    tuval = np.zeros((h, w), np.uint8)
    for o in kutular:
        cv2.rectangle(tuval, (o["x"], o["y"]), (o["x"] + o["w"] - 1, o["y"] + o["h"] - 1), 255, -1)
    for b in bosluklar:                       # kapı/pencere boşlukları da duvar sayılır
        c = int(b["merkez"])
        if b["yon"] == "yatay":
            cv2.rectangle(tuval, (b["bas"], c - k // 2), (b["son"], c + k // 2), 255, -1)
        else:
            cv2.rectangle(tuval, (c - k // 2, b["bas"]), (c + k // 2, b["son"]), 255, -1)

    def taraf_acik_mi(o, yatay, yon):
        """Parçanın bir tarafındaki üç ışın da dışarı çıkıyor mu?"""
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


# ---------------------------------------------------------------------------
# 2) Aynı hizadaki duvarlar arasındaki boşlukları bulma
# ---------------------------------------------------------------------------
def bosluklari_bul(kutular, yon, kalinlik, maks_bosluk):
    """Aynı çizgi üzerindeki (ör. aynı y'deki yatay) duvarları gruplar,
    aralarındaki boşlukları kapı/pencere adayı olarak döndürür."""
    # "diger" türündeki küçük parçalar (kapı kenarı çıkıntıları) her iki yönde de kullanılır
    adaylar = [k for k in kutular if k["yon"] in (yon, "diger")]
    # Yatay duvarlarda çizgi konumu = merkez y, ilerleme ekseni = x
    if yon == "yatay":
        merkez = lambda k: k["y"] + k["h"] / 2
        bas = lambda k: k["x"]
        son = lambda k: k["x"] + k["w"]
    else:
        merkez = lambda k: k["x"] + k["w"] / 2
        bas = lambda k: k["y"]
        son = lambda k: k["y"] + k["h"]

    # Merkezleri birbirine yakın olan kutuları aynı gruba koy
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
            # Çok dar (birleşme hatası) veya çok geniş (alakasız duvarlar) boşlukları ele.
            # Geniş boşluklar sonradan kapı yayı / pencere çizgisi kanıtı aradığı için
            # üst sınırı cömert tutabiliyoruz.
            if kalinlik < genislik < maks_bosluk:
                c = (merkez(a) + merkez(b)) / 2
                bosluklar.append({"yon": yon, "bas": int(g1), "son": int(g2), "merkez": float(c)})
    return bosluklar


# ---------------------------------------------------------------------------
# 3) Boşlukları sınıflandırma: kapı / pencere / açıklık
# ---------------------------------------------------------------------------
def ince_cizgiler(gri, maske):
    """Duvarlar dışında kalan ince çizgiler (kapı yayları, pencere çizgileri...).
    Kapı yayları çoğu planda kesikli ve açık gri çizildiği için Otsu yerine daha
    hassas bir eşik kullanıyoruz. Eşik, arka plan parlaklığına göre otomatik seçilir:
    arka planın (en yaygın rengin) biraz altındaki her şey çizgi sayılır."""
    arka_plan = float(np.median(gri))
    esik = max(60.0, arka_plan - 35)
    _, hassas = cv2.threshold(gri, esik, 255, cv2.THRESH_BINARY_INV)
    genis_duvar = cv2.dilate(maske, np.ones((5, 5), np.uint8))
    ince = cv2.bitwise_and(hassas, cv2.bitwise_not(genis_duvar))
    # Kesikli çizgilerin aralarını kapatmak için genişletme (tolerans)
    return cv2.dilate(ince, np.ones((9, 9), np.uint8))


def yay_orani(ince, merkez_nokta, yaricap, aci_bas, aci_son):
    """Verilen merkez ve yarıçaptaki çember yayı üzerinde örnek noktalar alır,
    bunların yüzde kaçının çizgiye denk geldiğini döndürür."""
    h, w = ince.shape
    acilar = np.linspace(np.radians(aci_bas), np.radians(aci_son), 40)
    isabet = 0
    for a in acilar:
        x = int(merkez_nokta[0] + yaricap * np.cos(a))
        y = int(merkez_nokta[1] + yaricap * np.sin(a))
        if 0 <= x < w and 0 <= y < h and ince[y, x] > 0:
            isabet += 1
    return isabet / len(acilar)


def mentese_yayi(yon, uc_adi, uc, c, taraf, t):
    """Menteşe noktasını ve kapı yayının açı aralığını verir.
    uc_adi: menteşe boşluğun başında mı sonunda mı; taraf: +1 aşağı/sağ, -1 yukarı/sol.
    Kapı kanadı duvarın ortasından değil yüzeyinden çizildiği için merkez ±t kaydırılır."""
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
    """Bir uçtaki menteşeden çizilen, L yarıçaplı yay için en iyi eşleşme oranı."""
    nokta, (a1, a2) = mentese_yayi(yon, uc_adi, uc, c, taraf, t)
    return max(yay_orani(ince, nokta, r, a1 + 10, a2 - 10)
               for r in np.linspace(L * 0.8, L * 1.1, 7))


def kapi_skoru(yon, bas, son, c, ince, t):
    """Tek kanatlı ve çift kanatlı kapı için en iyi skorları döndürür.
    Tek kanat: bir uçtan boşluk genişliği (L) yarıçaplı tek yay.
    Çift kanat: iki uçtan da L/2 yarıçaplı, aynı tarafa açılan iki yay."""
    L = son - bas
    tek, cift = 0.0, 0.0
    for taraf in (+1, -1):
        for uc_adi, uc in (("bas", bas), ("son", son)):
            tek = max(tek, uctan_yay_skoru(yon, uc_adi, uc, c, taraf, t, L, ince))
        sol = uctan_yay_skoru(yon, "bas", bas, c, taraf, t, L / 2, ince)
        sag = uctan_yay_skoru(yon, "son", son, c, taraf, t, L / 2, ince)
        cift = max(cift, min(sol, sag))   # iki kanat da olmalı
    return tek, cift


def kapi_yonu(yon, bas, son, c, ince, t, cift=False):
    """Kapının menteşesinin hangi uçta ve kanadın duvarın hangi tarafına açıldığını bulur
    (en yüksek yay skorunu veren yapılandırma). 3D'de kapı kanadını çizmek için kullanılır.
    Döndürür: (menteşe ucu "bas"/"son", açılış tarafı +1 aşağı/sağ, -1 yukarı/sol)."""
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
    """Boşluk boyunca her konumda, duvar şeridinin ne kadarının ince çizgiyle
    dolu olduğunu verir (pencere çizgilerinin nerede olduğunu gösterir)."""
    tt = int(t * 1.5) + 1      # duvar şeridinden biraz geniş: kenar çizgilerini de kapsasın
    c = int(b["merkez"])
    if b["yon"] == "yatay":
        bolge = ince[c - tt:c + tt, b["bas"]:b["son"]] > 0
        return bolge.mean(axis=0), bolge.mean(axis=1)   # (konum boyunca, şerit boyunca)
    bolge = ince[b["bas"]:b["son"], c - tt:c + tt] > 0
    return bolge.mean(axis=1), bolge.mean(axis=0)


def bos_araliklar(profil, min_uzunluk):
    """Profilde çizgi olmayan (değeri düşük) ardışık aralıkları bulur."""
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
    """Boşluk bir dış duvarda mı? Boşluğun üç noktasından (çeyrek, orta, üç çeyrek)
    duvara dik yönde ışın gönderilir. Bir taraftaki ışınların hiçbiri başka bir
    duvara çarpmadan görüntü kenarına ulaşıyorsa o taraf binanın dışıdır.
    Bu yöntem dikdörtgen olmayan (girintili/çıkıntılı) binalarda da çalışır."""
    h, w = maske.shape
    c = int(b["merkez"])
    pay = int(kalinlik * 1.5)           # kendi duvarının dışından başla
    noktalar = [int(b["bas"] + (b["son"] - b["bas"]) * f) for f in (0.25, 0.5, 0.75)]
    for yon in (+1, -1):
        hepsi_bos = True
        for n in noktalar:
            if b["yon"] == "yatay":     # dikey ışın (yukarı / aşağı)
                isin = maske[c + pay:, n] if yon > 0 else maske[:max(0, c - pay), n]
            else:                        # yatay ışın (sağa / sola)
                isin = maske[n, c + pay:] if yon > 0 else maske[n, :max(0, c - pay)]
            if isin.size == 0 or isin.any():
                hepsi_bos = False
                break
        if hepsi_bos:
            return True
    return False


def bosluk_siniflandir(b, ince, kalinlik, maske):
    """Bir boşluğu sınıflandırır; gerekirse birden çok parçaya böler.
    Kapı: menteşe noktasından çizilmiş yay (tek veya çift kanat) vardır.
    Pencere: dış duvardadır, içinden duvar boyunca paralel ince çizgiler geçer.
      Pencere içinde çizgisiz bir kısım varsa orada ayrıca kapı aranır
      (ör. pencerenin hemen yanındaki balkon/veranda kapısı).
    Açıklık: kapısız geçiş; kapı genişliğinden çok büyükse alakasız iki duvar
      arasındaki boşluk sayılır ve atılır."""
    L = b["son"] - b["bas"]
    c = b["merkez"]
    t = kalinlik / 2

    def parca(bas, son, tur, skor):
        return {"yon": b["yon"], "bas": int(bas), "son": int(son), "merkez": float(c),
                "tur": tur, "skor": round(float(skor), 2)}

    # --- 1) Kapı ---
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

    # --- 2) Pencere (yalnızca dış duvarlarda) ---
    dis_duvar = dis_duvar_mi(b, maske, kalinlik)
    if dis_duvar and L > 6:
        boyunca, serit = cizgi_profili(b, ince, t)
        if (serit > 0.6).sum() >= 2:
            # Pencere içinde çizgisiz bir aralık varsa orada kapı ara ve böl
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

    # --- 3) Açıklık ---
    if L <= kalinlik * 8:
        return [parca(b["bas"], b["son"], "aciklik", max(tek, cift))]
    return []   # çok geniş ve kapısız: gerçek bir açıklık değil


# ---------------------------------------------------------------------------
# Eğiklik düzeltme
# ---------------------------------------------------------------------------
def egiklik_duzelt(goruntu):
    """Hafif eğik taranmış/çekilmiş planları düzeltir.
    Uzun çizgileri Hough dönüşümüyle bulur, açılarını 90°'ye göre katlayıp
    ortanca (medyan) eğikliği hesaplar ve görüntüyü ters yönde döndürür."""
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
        a = (a + 45) % 90 - 45          # yatay ve dikey çizgileri aynı aralığa katla
        acilar.append(a)
    aci = float(np.median(acilar))
    if abs(aci) < 0.3:                  # ihmal edilebilir eğiklik
        return goruntu, 0.0
    M = cv2.getRotationMatrix2D((w / 2, h / 2), aci, 1.0)
    duz = cv2.warpAffine(goruntu, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderValue=(255, 255, 255))
    return duz, aci


# ---------------------------------------------------------------------------
# Görselleştirme
# ---------------------------------------------------------------------------
# OpenCV renkleri BGR sırasındadır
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

    # Eğik plan ise önce düzelt
    goruntu, aci = egiklik_duzelt(goruntu)
    if aci:
        print(f"Plan {aci:.1f}° eğikti, düzeltildi.")

    # 1. aşama
    gri, ikili = on_isleme(goruntu)
    kalinlik = duvar_kalinligi_tahmin(ikili)
    maske = duvar_maskesi(ikili, kalinlik)

    # 2. aşama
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
