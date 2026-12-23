import os
import sys
import json
import argparse
import time
import webbrowser
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from duvar_tespiti import on_isleme, duvar_kalinligi_tahmin, duvar_maskesi
import vektorlestirme
from vektorlestirme import (egiklik_duzelt, duvarlari_ayir, kutulara_cevir, duvar_olmayanlari_ele,
                            bosluklari_bul, ince_cizgiler, ana_yapiyi_sec, sarkan_parcalari_ele, disari_tasanlari_ele, bosluk_siniflandir, ciz as vektor_ciz)
from oda_tespiti import odalari_bul, ciz as oda_ciz
from model3d import sahne_olustur, obj_yaz
from fotograf import fotografi_duzelt
from metin import OCR_VAR, kelimeleri_oku, plani_oku, ocr_ciz

STANDART_KAPI_M = 0.80


STANDART_DUVAR_M = 0.15


def otomatik_olcek(bosluklar, kalinlik):
    genislikler = sorted(b["son"] - b["bas"] for b in bosluklar if b["tur"] == "kapi")
    if genislikler:
        ortanca = float(np.median(genislikler))
        secilen = [g for g in genislikler if g <= ortanca * 1.4]
        return float(np.median(secilen)) / STANDART_KAPI_M, "kapi", len(secilen)
    return kalinlik / STANDART_DUVAR_M, "duvar", 0


def cozunurlugu_artir(goruntu, hedef=1600):
    buyuk = max(goruntu.shape[:2])
    if buyuk >= hedef * 0.8:
        return goruntu, 1.0
    k = hedef / buyuk
    return cv2.resize(goruntu, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC), k


def analiz_et(goruntu, olcek=None, ad="plan", yukseklikler=None, foto="oto"):
    s = {"sureler": {}}
    t = time.perf_counter()

    def sure(asama):
        nonlocal t
        simdi = time.perf_counter()
        s["sureler"][asama] = simdi - t
        t = simdi

    s["yuklenen"] = goruntu
    goruntu, s["foto"] = fotografi_duzelt(goruntu, foto)
    if s["foto"]["uygulandi"]:
        sure("Fotoğraf düzeltme")

    goruntu, s["buyutme"] = cozunurlugu_artir(goruntu)
    goruntu, aci = egiklik_duzelt(goruntu)
    s["egiklik"] = aci
    s["orijinal"] = goruntu

    gri, ikili = on_isleme(goruntu)
    kalinlik = duvar_kalinligi_tahmin(ikili)
    maske = duvar_maskesi(ikili, kalinlik)
    s.update(ikili=ikili, maske=maske, kalinlik=kalinlik,
             renkli_plan=bool((cv2.threshold(gri, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1] > 0).mean() > 0.20))
    sure("Ön işleme")

    yatay, dikey, kalan = duvarlari_ayir(maske, kalinlik)
    min_alan = kalinlik * kalinlik // 2
    kutular = (kutulara_cevir(yatay, "yatay", min_alan) + kutulara_cevir(dikey, "dikey", min_alan)
               + kutulara_cevir(kalan, "diger", min_alan))
    kutular = duvar_olmayanlari_ele(kutular, kalinlik, maske.shape)
    if not kutular:
        raise ValueError("Planda duvar bulunamadı. Duvarları koyu renkli, net bir plan deneyin.")
    maks_bosluk = max(kalinlik * 25, min(maske.shape) * 0.35)
    adaylar = (bosluklari_bul(kutular, "yatay", kalinlik, maks_bosluk)
               + bosluklari_bul(kutular, "dikey", kalinlik, maks_bosluk))
    ince = ince_cizgiler(gri, maske)
    vektorlestirme.ESNEK_KAPI = bool(s["foto"]["uygulandi"])
    bosluklar = []
    for b in adaylar:
        bosluklar += bosluk_siniflandir(b, ince, kalinlik, maske)
    kutular, bosluklar = ana_yapiyi_sec(kutular, bosluklar, kalinlik, maske.shape)
    kutular = sarkan_parcalari_ele(kutular, bosluklar, kalinlik, maske.shape)
    kutular = disari_tasanlari_ele(kutular, bosluklar, kalinlik, maske.shape)
    s["vektorler"] = vektor_ciz(goruntu, kutular, bosluklar, kalinlik)
    s["sayilar"] = {t: sum(b["tur"] == t for b in bosluklar) for t in ("kapi", "pencere", "aciklik")}
    s["duvar_sayisi"] = len(kutular)
    sure("Duvarlar ve açıklıklar")

    plan = {"kaynak": ad, "genislik": int(goruntu.shape[1]), "yukseklik": int(goruntu.shape[0]),
            "duvar_kalinligi": kalinlik, "egiklik_duzeltme": aci,
            "duvarlar": kutular, "bosluklar": bosluklar}

    s["olcek_otomatik"], s["olcek_kaynak"], s["olcek_kapi_sayisi"] = otomatik_olcek(bosluklar, kalinlik)
    if olcek:
        s["olcek_kaynak"] = "elle"
    olcek = olcek or s["olcek_otomatik"]
    s["olcek"] = olcek

    odalar, etiket = odalari_bul(plan, olcek)
    sure("Odalar")

    s["ocr"] = {"var": OCR_VAR, "ifadeler": [], "olcek": None}
    if OCR_VAR:
        okunan = plani_oku(kelimeleri_oku(goruntu, maske), odalar)
        s["ocr"].update(ifadeler=okunan["ifadeler"], olcek=okunan["olcek"], olcek_ornek=okunan["olcek_ornek"],
                        gorsel=ocr_ciz(goruntu, okunan["ifadeler"]))
        yazi = okunan["olcek"]
        guvenilir = yazi and (okunan["olcek_ornek"] >= 2 or abs(yazi / s["olcek_otomatik"] - 1) < 0.35)
        if guvenilir and s["olcek_kaynak"] != "elle":
            olcek = s["olcek"] = yazi
            s["olcek_kaynak"], s["olcek_kapi_sayisi"] = "yazi", okunan["olcek_ornek"]
            odalar, etiket = odalari_bul(plan, olcek)
        for o in odalar:
            if o["no"] in okunan["adlar"]:
                o.update(okunan["adlar"][o["no"]])
        sure("Metin tanıma")

    plan["olcek"] = olcek
    plan["odalar"] = odalar
    s["odalar"] = odalar
    s["oda_gorseli"] = oda_ciz(goruntu, odalar, etiket)

    s["plan"] = plan
    s["sahne"] = sahne_olustur(plan, olcek, **(yukseklikler or {})) if olcek else None
    sure("3D model")
    return s


def _temiz_duvar(d, w, h):
    x, y = max(0, int(d["x"])), max(0, int(d["y"]))
    dw, dh = max(1, min(int(d["w"]), w - x)), max(1, min(int(d["h"]), h - y))
    yon = d.get("yon") if d.get("yon") in ("yatay", "dikey", "diger") else ("yatay" if dw >= dh else "dikey")
    return {"x": x, "y": y, "w": dw, "h": dh, "yon": yon}


def _temiz_bosluk(b):
    tur = b.get("tur") if b.get("tur") in ("kapi", "pencere", "aciklik") else "aciklik"
    bas, son = sorted((int(b["bas"]), int(b["son"])))
    yeni = {"yon": "yatay" if b.get("yon") == "yatay" else "dikey", "bas": bas, "son": max(son, bas + 2),
            "merkez": float(b["merkez"]), "tur": tur, "skor": float(b.get("skor", 1.0))}
    if tur == "kapi":
        yeni["mentese"] = b.get("mentese") if b.get("mentese") in ("bas", "son", "iki") else "bas"
        yeni["acilis"] = -1 if b.get("acilis") == -1 else 1
    return yeni


def yeniden_olustur(s, duvarlar, bosluklar, yukseklikler=None, turler=None):
    t0 = time.perf_counter()
    goruntu = s["orijinal"]
    h, w = goruntu.shape[:2]
    kalinlik = s["kalinlik"]
    kutular = [_temiz_duvar(d, w, h) for d in duvarlar]
    if not kutular:
        raise ValueError("Planda en az bir duvar kalmalı.")
    bosluklar = [_temiz_bosluk(b) for b in bosluklar]
    eski_adlar = [o for o in s["odalar"] if o.get("ad")]

    plan = dict(s["plan"], duvarlar=kutular, bosluklar=bosluklar, elle_duzeltildi=True)
    olcek = s["olcek"]
    odalar, etiket = odalari_bul(plan, olcek)
    for o in odalar:
        cokgen = np.array(o["cokgen"], np.int32)
        for e in eski_adlar:
            if cv2.pointPolygonTest(cokgen, tuple(map(float, e["merkez"])), False) >= 0:
                o["ad"], o["tur"] = e["ad"], e.get("tur")
                break
    for secim in turler or []:
        try:
            nokta, tur = (float(secim["merkez"][0]), float(secim["merkez"][1])), str(secim["tur"])
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        for o in odalar:
            if cv2.pointPolygonTest(np.array(o["cokgen"], np.int32), nokta, False) >= 0:
                o["tur"], o["tur_elle"] = tur, True
                break

    s = dict(s)
    s["vektorler"] = vektor_ciz(goruntu, kutular, bosluklar, kalinlik)
    s["sayilar"] = {t: sum(b["tur"] == t for b in bosluklar) for t in ("kapi", "pencere", "aciklik")}
    s["duvar_sayisi"] = len(kutular)
    plan["olcek"] = olcek
    plan["odalar"] = odalar
    s["odalar"] = odalar
    s["oda_gorseli"] = oda_ciz(goruntu, odalar, etiket)
    s["plan"] = plan
    s["sahne"] = sahne_olustur(plan, olcek, **(yukseklikler or {})) if olcek else None
    s["sureler"] = dict(s["sureler"], **{"Elle düzeltme": time.perf_counter() - t0})
    return s


def goruntuleyici_html(sahne):
    yol = os.path.join(os.path.dirname(os.path.abspath(__file__)), "goruntuleyici.html")
    with open(yol, encoding="utf-8") as f:
        return f.read().replace("/*SAHNE_VERISI*/null", json.dumps(sahne, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description="Kat planı görüntüsünden 3D model")
    ap.add_argument("goruntu")
    ap.add_argument("--olcek", type=float, help="1 metre kaç piksel (verilmezse kapılardan tahmin edilir)")
    ap.add_argument("--acma", action="store_true", help="tarayıcıyı otomatik açma")
    ap.add_argument("--foto", choices=["oto", "acik", "kapali"], default="oto",
                    help="telefon fotoğrafı düzeltme: oto (kendisi algılar), acik, kapali")
    a = ap.parse_args()

    goruntu = cv2.imread(a.goruntu)
    if goruntu is None:
        print(f"HATA: '{a.goruntu}' okunamadı.")
        sys.exit(1)
    ad = os.path.splitext(os.path.basename(a.goruntu))[0]
    s = analiz_et(goruntu, a.olcek, os.path.basename(a.goruntu), foto=a.foto)
    if s["foto"]["uygulandi"]:
        print("Fotoğraf algılandı: kâğıt bulundu, perspektif ve ışık düzeltildi.")

    print(f"Duvar kalınlığı: {s['kalinlik']} px, duvar parçası: {s['duvar_sayisi']}")
    print("Kapı: {kapi}, Pencere: {pencere}, Açıklık: {aciklik}".format(**s["sayilar"]))
    if s["olcek"]:
        kaynak = {"elle": "elle verildi", "kapi": f"{s['olcek_kapi_sayisi']} kapıdan tahmin edildi",
                  "yazi": f"plandaki {s['olcek_kapi_sayisi']} ölçü yazısından okundu",
                  "duvar": "duvar kalınlığından tahmin edildi"}[s["olcek_kaynak"]]
        print(f"Ölçek: 1 m = {s['olcek']:.1f} px ({kaynak})")
        print(f"{len(s['odalar'])} oda, toplam {sum(o['alan_m2'] for o in s['odalar']):.1f} m²")
        adli = [f"{o['ad']} ({o['alan_m2']} m²)" for o in s["odalar"] if o.get("ad")]
        if adli:
            print("Okunan oda adları:", ", ".join(adli))
    else:
        print("Ölçek bulunamadı (yeterli kapı yok). --olcek ile verin.")

    os.makedirs("output", exist_ok=True)
    cv2.imwrite(f"output/{ad}_duvarlar.png", s["maske"])
    cv2.imwrite(f"output/{ad}_vektorler.png", s["vektorler"])
    cv2.imwrite(f"output/{ad}_odalar.png", s["oda_gorseli"])
    with open(f"output/{ad}_plan.json", "w", encoding="utf-8") as f:
        json.dump(s["plan"], f, ensure_ascii=False, indent=2)
    if s["sahne"]:
        with open(f"output/{ad}_3d.html", "w", encoding="utf-8") as f:
            f.write(goruntuleyici_html(s["sahne"]))
        obj_yaz(s["sahne"], f"output/{ad}_model.obj")
        print(f"3D model: output/{ad}_3d.html")
        if not a.acma:
            webbrowser.open("file://" + os.path.abspath(f"output/{ad}_3d.html"))


if __name__ == "__main__":
    main()
