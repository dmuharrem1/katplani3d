"""
3. Aşama (a): Oda tespiti ve alan hesabı

2. aşamanın JSON çıktısını (duvarlar + kapı/pencere boşlukları) kullanır:
  1) Duvarlar boş bir tuvale çizilir, kapı/pencere boşlukları da kapatılır.
  2) Geriye kalan boş alanlar bağlı bileşen analiziyle ayrılır; her kapalı alan bir odadır.
     Görüntü kenarına değen alan binanın dışıdır ve atılır.
  3) Ölçek (piksel/metre) ile her odanın alanı m² olarak hesaplanır.

Ölçek iki şekilde verilebilir:
  --olcek 120          -> 1 metre = 120 piksel
  --olcek_sec          -> plan açılır, uzunluğunu bildiğin bir kenarın iki ucuna tıklarsın,
                          sonra kaç metre olduğunu yazarsın

Kullanım:
    python src/oda_tespiti.py output/plan2_plan.json --olcek_sec
    python src/oda_tespiti.py output/plan2_plan.json --olcek 53.5
"""
import sys
import os
import json
import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt


def tuval_olustur(plan):
    """Duvarları ve kapatılmış boşlukları içeren ikili tuval."""
    h, w = plan["yukseklik"], plan["genislik"]
    k = plan["duvar_kalinligi"]
    tuval = np.zeros((h, w), np.uint8)
    for d in plan["duvarlar"]:
        cv2.rectangle(tuval, (d["x"], d["y"]), (d["x"] + d["w"] - 1, d["y"] + d["h"] - 1), 255, -1)
    # Kapı, pencere ve açıklıkları kapat: odalar birbirinden ayrılsın
    for b in plan["bosluklar"]:
        c = int(b["merkez"])
        if b["yon"] == "yatay":
            cv2.rectangle(tuval, (b["bas"], c - k // 2), (b["son"], c + k // 2), 255, -1)
        else:
            cv2.rectangle(tuval, (c - k // 2, b["bas"]), (c + k // 2, b["son"]), 255, -1)
    # Duvar uçlarındaki küçük aralıkları kapatmak için hafif kapama işlemi
    cekirdek = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    return cv2.morphologyEx(tuval, cv2.MORPH_CLOSE, cekirdek)


def odalari_bul(plan, olcek):
    """Kapalı alanları bulur, alanlarını m² cinsinden hesaplar."""
    tuval = tuval_olustur(plan)
    serbest = cv2.bitwise_not(tuval)
    sayi, etiket, istat, merkez = cv2.connectedComponentsWithStats(serbest, connectivity=4)
    h, w = tuval.shape
    k = plan["duvar_kalinligi"]
    odalar = []
    for i in range(1, sayi):
        x, y, bw, bh, alan_px = istat[i]
        # Görüntü kenarına değiyorsa: binanın dışı
        if x == 0 or y == 0 or x + bw >= w or y + bh >= h:
            continue
        # Çok küçük alanlar: duvar aralarındaki kırıntılar
        if alan_px < (k * 4) ** 2:
            continue
        maske = (etiket == i).astype(np.uint8) * 255
        konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        kontur = max(konturlar, key=cv2.contourArea)
        # Kenarları sadeleştir (Douglas-Peucker): 3D zemin için az köşeli çokgen
        cokgen = cv2.approxPolyDP(kontur, k / 2, True)[:, 0, :].tolist()
        alan_m2 = alan_px / (olcek ** 2) if olcek else None
        odalar.append({
            "no": len(odalar) + 1,
            "alan_px": int(alan_px),
            "alan_m2": round(alan_m2, 2) if alan_m2 else None,
            "en_m": round(bw / olcek, 2) if olcek else None,
            "boy_m": round(bh / olcek, 2) if olcek else None,
            "merkez": [float(merkez[i][0]), float(merkez[i][1])],
            "cokgen": cokgen,
        })
    return odalar, etiket


def olcek_sec(goruntu):
    """Kullanıcı plan üzerinde iki noktaya tıklar ve aradaki gerçek uzunluğu girer."""
    plt.figure(figsize=(14, 10))
    plt.imshow(cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB))
    plt.title("Uzunluğunu bildiğin bir kenarın İKİ UCUNA tıkla (ör. bir odanın eni)")
    noktalar = plt.ginput(2, timeout=0)
    plt.close()
    if len(noktalar) < 2:
        print("İki nokta seçilmedi.")
        sys.exit(1)
    (x1, y1), (x2, y2) = noktalar
    piksel = float(np.hypot(x2 - x1, y2 - y1))
    metre = float(input(f"Seçtiğin uzunluk {piksel:.0f} piksel. Gerçekte kaç metre? (ör. 3.3): ")
                  .replace(",", "."))
    return piksel / metre


def ciz(goruntu, odalar, etiket):
    renkli = goruntu.copy()
    rng = np.random.default_rng(3)
    for oda in odalar:
        renk = rng.integers(80, 230, 3).tolist()
        oda["renk"] = "#%02x%02x%02x" % (renk[2], renk[1], renk[0])   # BGR -> HTML rengi
        no_maske = np.zeros(etiket.shape, np.uint8)
        cv2.fillPoly(no_maske, [np.array(oda["cokgen"], np.int32)], 255)
        renkli[no_maske > 0] = (0.45 * renkli[no_maske > 0] + 0.55 * np.array(renk)).astype(np.uint8)
    yazi_boyu = max(0.5, goruntu.shape[1] / 1600)
    for oda in odalar:
        cx, cy = map(int, oda["merkez"])
        metin = f"{oda['alan_m2']} m2" if oda["alan_m2"] else f"#{oda['no']}"
        (tw, th), _ = cv2.getTextSize(metin, cv2.FONT_HERSHEY_SIMPLEX, yazi_boyu, 2)
        cv2.rectangle(renkli, (cx - tw // 2 - 6, cy - th - 6), (cx + tw // 2 + 6, cy + 8), (255, 255, 255), -1)
        cv2.putText(renkli, metin, (cx - tw // 2, cy), cv2.FONT_HERSHEY_SIMPLEX, yazi_boyu, (20, 20, 20), 2,
                    cv2.LINE_AA)
    return renkli


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan_json", help="2. aşamanın çıktısı, ör. output/plan2_plan.json")
    ap.add_argument("--olcek", type=float, help="1 metre kaç piksel")
    ap.add_argument("--olcek_sec", action="store_true", help="ölçeği plan üzerinde tıklayarak belirle")
    ap.add_argument("--goster", action="store_true", help="sonucu pencerede göster")
    a = ap.parse_args()

    with open(a.plan_json, encoding="utf-8") as f:
        plan = json.load(f)
    goruntu = cv2.imread(plan["kaynak"])
    if plan.get("egiklik_duzeltme"):
        h, w = goruntu.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), plan["egiklik_duzeltme"], 1.0)
        goruntu = cv2.warpAffine(goruntu, M, (w, h), borderValue=(255, 255, 255))

    olcek = a.olcek
    if a.olcek_sec:
        olcek = olcek_sec(goruntu)
    if olcek:
        print(f"Ölçek: 1 m = {olcek:.1f} piksel")
    else:
        print("Ölçek verilmedi, alanlar yalnızca piksel cinsinden hesaplanacak.")

    odalar, etiket = odalari_bul(plan, olcek)
    print(f"{len(odalar)} oda bulundu:")
    for o in odalar:
        if olcek:
            print(f"  Oda {o['no']:2d}: {o['alan_m2']:6.2f} m²  ({o['en_m']} x {o['boy_m']} m)")
        else:
            print(f"  Oda {o['no']:2d}: {o['alan_px']} piksel")
    if olcek:
        print(f"Toplam: {sum(o['alan_m2'] for o in odalar):.1f} m²")

    ad = os.path.basename(a.plan_json).replace("_plan.json", "")
    plan["olcek"] = olcek
    plan["odalar"] = odalar
    with open(a.plan_json, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)
    sonuc = ciz(goruntu, odalar, etiket)
    cv2.imwrite(f"output/{ad}_odalar.png", sonuc)
    print(f"Çıktı: output/{ad}_odalar.png (odalar {a.plan_json} dosyasına da eklendi)")
    if a.goster:
        plt.figure(figsize=(14, 10))
        plt.imshow(cv2.cvtColor(sonuc, cv2.COLOR_BGR2RGB))
        plt.axis("off")
        plt.show()


if __name__ == "__main__":
    main()
