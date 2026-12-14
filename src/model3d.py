"""
3. Aşama (b): 3D model ve tarayıcıda görüntüleyici

2. ve 3a aşamalarının JSON çıktısından 3D bir ev modeli üretir:
  - Her duvar parçası, metreye çevrilip 2,7 m yüksekliğinde bir kutu olur.
  - Kapı boşluklarının üstüne lento (2,1 m'den tavana) eklenir.
  - Pencere boşluklarına denizlik altı (0–0,9 m) ve lento (2,1 m'den tavana) eklenir.
  - Her oda kendi renginde bir zemin olur, üstünde alanı yazar.

Çıktılar:
  output/<ad>_3d.html  -> tarayıcıda açılan, döndürülebilen ve içinde yürünebilen model
  output/<ad>_model.obj -> Blender vb. 3D programlarında açılabilen model dosyası

Kullanım:
    python src/model3d.py output/plan2_plan.json
    (önce oda_tespiti.py ile ölçek belirlenmiş olmalı, ya da --olcek verilmeli)
"""
import os
import sys
import json
import argparse
import webbrowser
import cv2
import numpy as np

DUVAR_YUKSEKLIGI = 2.7   # m
KAPI_YUKSEKLIGI = 2.1    # m
DENIZLIK = 0.9           # m (pencere alt kotu)
PENCERE_UST = 2.1        # m


def taban_cokgenleri(plan):
    """Binanın oturduğu alanı (dış duvarların çevrelediği her yer) çokgen olarak bulur.
    Odası tespit edilemeyen yerler de zeminsiz kalmasın diye 3D'de taban olarak kullanılır.
    Duvarlar ve kapatılmış boşluklar çizilir, küçük aralıklar kapama ile kapatılır,
    sonra en dıştaki konturların içi doldurulur."""
    h, w = plan["yukseklik"], plan["genislik"]
    k = plan["duvar_kalinligi"]
    tuval = np.zeros((h, w), np.uint8)
    for d in plan["duvarlar"]:
        cv2.rectangle(tuval, (d["x"], d["y"]), (d["x"] + d["w"], d["y"] + d["h"]), 255, -1)
    for b in plan["bosluklar"]:
        c = int(b["merkez"])
        if b["yon"] == "yatay":
            cv2.rectangle(tuval, (b["bas"], c - k), (b["son"], c + k), 255, -1)
        else:
            cv2.rectangle(tuval, (c - k, b["bas"]), (c + k, b["son"]), 255, -1)
    # Kapama boyutu: binanın kısa kenarının ~%15'i. İç avlu/merdiven boşluğu gibi
    # dışarıya açık görünen girintileri de kapatır, böylece taban tek parça olur.
    ys, xs = np.nonzero(tuval)
    kisa_kenar = min(xs.max() - xs.min(), ys.max() - ys.min()) if xs.size else k * 10
    boy = max(k * 3, int(kisa_kenar * 0.15)) | 1
    cekirdek = cv2.getStructuringElement(cv2.MORPH_RECT, (boy, boy))
    pad = boy
    genis = cv2.copyMakeBorder(tuval, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    tuval = cv2.morphologyEx(genis, cv2.MORPH_CLOSE, cekirdek)[pad:-pad, pad:-pad]
    konturlar, _ = cv2.findContours(tuval, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    en_buyuk = max((cv2.contourArea(c) for c in konturlar), default=0)
    return [cv2.approxPolyDP(c, k / 2, True)[:, 0, :].tolist()
            for c in konturlar if cv2.contourArea(c) >= en_buyuk * 0.15]


def sahne_olustur(plan, olcek, duvar_y=DUVAR_YUKSEKLIGI, kapi_y=KAPI_YUKSEKLIGI,
                  denizlik=DENIZLIK, pencere_ust=PENCERE_UST):
    """Piksel koordinatlarını metreye çevirip 3D kutu ve zemin listesi üretir.
    Plan görüntüsünde x sağa, y aşağı; 3D'de X sağa, Z ileri, Y yukarı."""
    duvarlar = plan["duvarlar"]
    x0 = min(d["x"] for d in duvarlar)
    y0 = min(d["y"] for d in duvarlar)
    m = lambda p: p / olcek
    k = plan["duvar_kalinligi"]

    kutular = []

    def kutu(x, y, w, h, alt, ust, tur):
        kutular.append({"x": round(m(x - x0), 3), "z": round(m(y - y0), 3),
                        "w": round(m(w), 3), "d": round(m(h), 3),
                        "alt": alt, "ust": ust, "tur": tur})

    for d in duvarlar:
        kutu(d["x"], d["y"], d["w"], d["h"], 0, duvar_y, "duvar")

    for b in plan["bosluklar"]:
        c = b["merkez"]
        if b["yon"] == "yatay":
            x, y, w, h = b["bas"], c - k / 2, b["son"] - b["bas"], k
        else:
            x, y, w, h = c - k / 2, b["bas"], k, b["son"] - b["bas"]
        if b["tur"] == "kapi":
            kutu(x, y, w, h, kapi_y, duvar_y, "lento")
        elif b["tur"] == "pencere":
            kutu(x, y, w, h, 0, denizlik, "denizlik")
            kutu(x, y, w, h, pencere_ust, duvar_y, "lento")
            kutu(x, y, w, h, denizlik, pencere_ust, "cam")

    zeminler = []
    for o in plan.get("odalar", []):
        zeminler.append({
            "no": o["no"],
            "alan": o["alan_m2"],
            "noktalar": [[round(m(px - x0), 3), round(m(py - y0), 3)] for px, py in o["cokgen"]],
            "merkez": [round(m(o["merkez"][0] - x0), 3), round(m(o["merkez"][1] - y0), 3)],
        })

    taban = [[[round(m(px - x0), 3), round(m(py - y0), 3)] for px, py in cokgen]
             for cokgen in taban_cokgenleri(plan)]

    genislik = max(kt["x"] + kt["w"] for kt in kutular)
    derinlik = max(kt["z"] + kt["d"] for kt in kutular)
    sayac = {t: sum(b["tur"] == t for b in plan["bosluklar"]) for t in ("kapi", "pencere", "aciklik")}
    return {
        "ad": os.path.basename(plan["kaynak"]),
        "boyut": [round(genislik, 2), round(derinlik, 2)],
        "kutular": kutular,
        "zeminler": zeminler,
        "taban": taban,
        "ozet": {"oda": len(zeminler), "kapi": sayac["kapi"], "pencere": sayac["pencere"],
                 "toplam_alan": round(sum(z["alan"] or 0 for z in zeminler), 1)},
    }


def obj_yaz(sahne, yol):
    """Kutuları Wavefront OBJ formatında yazar (cam hariç)."""
    satirlar = ["# katplani3d modeli", "o ev"]
    n = 0
    yuzler = [(1, 2, 3, 4), (5, 8, 7, 6), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 8, 4), (5, 1, 4, 8)]
    for kt in sahne["kutular"]:
        if kt["tur"] == "cam":
            continue
        x1, x2 = kt["x"], kt["x"] + kt["w"]
        z1, z2 = kt["z"], kt["z"] + kt["d"]
        y1, y2 = kt["alt"], kt["ust"]
        for (x, y, z) in [(x1, y1, z1), (x2, y1, z1), (x2, y1, z2), (x1, y1, z2),
                          (x1, y2, z1), (x2, y2, z1), (x2, y2, z2), (x1, y2, z2)]:
            satirlar.append(f"v {x} {y} {z}")
        for f in yuzler:
            satirlar.append("f " + " ".join(str(n + i) for i in f))
        n += 8
    with open(yol, "w", encoding="utf-8") as f:
        f.write("\n".join(satirlar))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan_json")
    ap.add_argument("--olcek", type=float, help="1 metre kaç piksel (oda_tespiti.py ile belirlenmediyse)")
    ap.add_argument("--acma", action="store_true", help="tarayıcıyı otomatik açma")
    a = ap.parse_args()

    with open(a.plan_json, encoding="utf-8") as f:
        plan = json.load(f)
    olcek = a.olcek or plan.get("olcek")
    if not olcek:
        print("HATA: Ölçek yok. Önce şunu çalıştır:\n"
              f"  python src/oda_tespiti.py {a.plan_json} --olcek_sec")
        sys.exit(1)

    sahne = sahne_olustur(plan, olcek)
    ad = os.path.basename(a.plan_json).replace("_plan.json", "")
    os.makedirs("output", exist_ok=True)

    sablon_yolu = os.path.join(os.path.dirname(os.path.abspath(__file__)), "goruntuleyici.html")
    with open(sablon_yolu, encoding="utf-8") as f:
        html = f.read().replace("/*SAHNE_VERISI*/null", json.dumps(sahne, ensure_ascii=False))
    html_yolu = f"output/{ad}_3d.html"
    with open(html_yolu, "w", encoding="utf-8") as f:
        f.write(html)
    obj_yaz(sahne, f"output/{ad}_model.obj")

    oz = sahne["ozet"]
    print(f"Ev boyutu: {sahne['boyut'][0]} x {sahne['boyut'][1]} m")
    print(f"{oz['oda']} oda, {oz['kapi']} kapı, {oz['pencere']} pencere, toplam {oz['toplam_alan']} m²")
    print(f"Çıktılar: {html_yolu} ve output/{ad}_model.obj")
    if not a.acma:
        webbrowser.open("file://" + os.path.abspath(html_yolu))


if __name__ == "__main__":
    main()
