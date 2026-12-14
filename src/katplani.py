"""
Kat planı → 3D: tüm işlem hattı tek fonksiyonda.

Hem komut satırından hem de web arayüzünden (app.py) kullanılır.
Her aşamanın ara sonuçlarını (görseller, sayılar) döndürür.

Komut satırı:
    python src/katplani.py data/plan2.webp                # ölçek kapılardan otomatik tahmin edilir
    python src/katplani.py data/plan2.webp --olcek 52.8   # ölçek elle verilir
"""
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
from vektorlestirme import (egiklik_duzelt, duvarlari_ayir, kutulara_cevir, duvar_olmayanlari_ele,
                            bosluklari_bul, ince_cizgiler, ana_yapiyi_sec, sarkan_parcalari_ele, bosluk_siniflandir, ciz as vektor_ciz)
from oda_tespiti import odalari_bul, ciz as oda_ciz
from model3d import sahne_olustur, obj_yaz

STANDART_KAPI_M = 0.80   # iç kapıların tipik net geçiş genişliği (metre)


def otomatik_olcek(bosluklar):
    """Ölçeği (piksel/metre) bulunan kapıların genişliğinden tahmin eder.
    İç kapılar neredeyse her zaman 80-90 cm olduğu için kapı genişliklerinin
    ortancası ≈ 0,80 m kabul edilir. Kapı sanılan geniş pencereleri elemek için
    ortancanın 1,4 katından geniş olanlar hesaba katılmaz.
    Döndürür: (ölçek, kullanılan kapı sayısı) ya da (None, 0)."""
    genislikler = sorted(b["son"] - b["bas"] for b in bosluklar if b["tur"] == "kapi")
    if len(genislikler) < 2:
        return None, 0
    ortanca = float(np.median(genislikler))
    secilen = [g for g in genislikler if g <= ortanca * 1.4]
    return float(np.median(secilen)) / STANDART_KAPI_M, len(secilen)


def analiz_et(goruntu, olcek=None, ad="plan", yukseklikler=None):
    """Bir kat planı görüntüsünü baştan sona işler.

    goruntu : OpenCV BGR görüntüsü
    olcek   : 1 metre kaç piksel; None ise kapılardan otomatik tahmin edilir
    yukseklikler : 3D için {"duvar_y", "kapi_y", "denizlik", "pencere_ust"} (metre), isteğe bağlı
    Döndürür: her aşamanın sonuçlarını ve sürelerini içeren sözlük."""
    s = {"sureler": {}}
    t = time.perf_counter()

    def sure(asama):
        nonlocal t
        simdi = time.perf_counter()
        s["sureler"][asama] = simdi - t
        t = simdi

    # 0) Eğiklik düzeltme
    goruntu, aci = egiklik_duzelt(goruntu)
    s["egiklik"] = aci
    s["orijinal"] = goruntu

    # 1) Ön işleme ve duvar maskesi
    gri, ikili = on_isleme(goruntu)
    kalinlik = duvar_kalinligi_tahmin(ikili)
    maske = duvar_maskesi(ikili, kalinlik)
    s.update(ikili=ikili, maske=maske, kalinlik=kalinlik,
             renkli_plan=bool((cv2.threshold(gri, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1] > 0).mean() > 0.20))
    sure("Ön işleme")

    # 2) Vektörleştirme, kapı/pencere tespiti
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
    bosluklar = []
    for b in adaylar:
        bosluklar += bosluk_siniflandir(b, ince, kalinlik, maske)
    kutular, bosluklar = ana_yapiyi_sec(kutular, bosluklar, kalinlik, maske.shape)
    kutular = sarkan_parcalari_ele(kutular, bosluklar, kalinlik, maske.shape)
    s["vektorler"] = vektor_ciz(goruntu, kutular, bosluklar, kalinlik)
    s["sayilar"] = {t: sum(b["tur"] == t for b in bosluklar) for t in ("kapi", "pencere", "aciklik")}
    s["duvar_sayisi"] = len(kutular)
    sure("Duvarlar ve açıklıklar")

    plan = {"kaynak": ad, "genislik": int(goruntu.shape[1]), "yukseklik": int(goruntu.shape[0]),
            "duvar_kalinligi": kalinlik, "egiklik_duzeltme": aci,
            "duvarlar": kutular, "bosluklar": bosluklar}

    # Ölçek: verilmediyse kapılardan tahmin et
    s["olcek_otomatik"], s["olcek_kapi_sayisi"] = otomatik_olcek(bosluklar)
    olcek = olcek or s["olcek_otomatik"]
    s["olcek"] = olcek

    # 3) Oda tespiti ve alan hesabı
    odalar, etiket = odalari_bul(plan, olcek)
    plan["olcek"] = olcek
    plan["odalar"] = odalar
    s["odalar"] = odalar
    s["oda_gorseli"] = oda_ciz(goruntu, odalar, etiket)
    sure("Odalar")

    # 4) 3D sahne
    s["plan"] = plan
    s["sahne"] = sahne_olustur(plan, olcek, **(yukseklikler or {})) if olcek else None
    sure("3D model")
    return s


def goruntuleyici_html(sahne):
    """3D sahne verisini görüntüleyici şablonuna yerleştirir."""
    yol = os.path.join(os.path.dirname(os.path.abspath(__file__)), "goruntuleyici.html")
    with open(yol, encoding="utf-8") as f:
        return f.read().replace("/*SAHNE_VERISI*/null", json.dumps(sahne, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description="Kat planı görüntüsünden 3D model")
    ap.add_argument("goruntu")
    ap.add_argument("--olcek", type=float, help="1 metre kaç piksel (verilmezse kapılardan tahmin edilir)")
    ap.add_argument("--acma", action="store_true", help="tarayıcıyı otomatik açma")
    a = ap.parse_args()

    goruntu = cv2.imread(a.goruntu)
    if goruntu is None:
        print(f"HATA: '{a.goruntu}' okunamadı.")
        sys.exit(1)
    ad = os.path.splitext(os.path.basename(a.goruntu))[0]
    s = analiz_et(goruntu, a.olcek, os.path.basename(a.goruntu))

    print(f"Duvar kalınlığı: {s['kalinlik']} px, duvar parçası: {s['duvar_sayisi']}")
    print("Kapı: {kapi}, Pencere: {pencere}, Açıklık: {aciklik}".format(**s["sayilar"]))
    if s["olcek"]:
        kaynak = "elle verildi" if a.olcek else f"{s['olcek_kapi_sayisi']} kapıdan tahmin edildi"
        print(f"Ölçek: 1 m = {s['olcek']:.1f} px ({kaynak})")
        print(f"{len(s['odalar'])} oda, toplam {sum(o['alan_m2'] for o in s['odalar']):.1f} m²")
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
