import os
import re
import difflib
import cv2
import numpy as np

try:
    import pytesseract
    if os.name == "nt":
        for yol in (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                    os.path.expanduser(r"~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe")):
            if os.path.isfile(yol):
                pytesseract.pytesseract.tesseract_cmd = yol
                break
    pytesseract.get_tesseract_version()
    OCR_VAR = True
    _DILLER = set(pytesseract.get_languages(config=""))
    DIL = "+".join(d for d in ("eng", "tur") if d in _DILLER) or "eng"
except Exception:
    OCR_VAR = False
    DIL = None

ODA_SOZLUGU = {
    "salon": ["LIVING", "LOUNGE", "SALON", "OTURMA", "FAMILY"],
    "yatak": ["BED", "BEDROOM", "YATAK"],
    "mutfak": ["KITCHEN", "MUTFAK"],
    "yemek": ["DINING", "YEMEK"],
    "banyo": ["BATH", "BATHROOM", "BANYO", "ENS", "ENSUITE", "SHOWER"],
    "wc": ["WC", "TOILET", "LAVABO", "POWDER", "WC-LV"],
    "koridor": ["HALL", "HALLWAY", "HOL", "KORIDOR", "ANTRE", "ENTRY", "FOYER", "CORRIDOR"],
    "dolap": ["CLOSET", "ROBE", "LINEN", "PANTRY", "WARDROBE", "VESTIYER", "KILER", "STORAGE"],
    "balkon": ["BALKON", "BALCONY", "DECK", "PATIO", "TERAS", "TERRACE"],
    "calisma": ["STUDY", "OFFICE", "CALISMA"],
    "merdiven": ["STAIR", "STAIRS", "MERDIVEN"],
    "oda": ["ODA", "ROOM", "MASTER"],
}
TUR_ADI = {"salon": "Salon", "yatak": "Yatak odası", "mutfak": "Mutfak", "yemek": "Yemek alanı",
           "banyo": "Banyo", "wc": "WC", "koridor": "Hol / koridor", "dolap": "Dolap / kiler",
           "balkon": "Balkon / teras", "calisma": "Çalışma odası", "merdiven": "Merdiven", "oda": "Oda"}
ONCELIK = {"salon": 0, "yatak": 0, "mutfak": 0, "yemek": 0, "banyo": 0, "wc": 0, "calisma": 0,
           "koridor": 1, "balkon": 1, "merdiven": 1, "dolap": 2, "oda": 3}
_ANAHTAR = {k: tur for tur, liste in ODA_SOZLUGU.items() for k in liste}
_TR = str.maketrans("ıİşŞğĞüÜöÖçÇ", "iISSGGUUOOCC")


def kelimeleri_oku(goruntu, duvar_maskesi=None):
    if not OCR_VAR:
        return []
    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY) if goruntu.ndim == 3 else goruntu.copy()
    if duvar_maskesi is not None:
        gri[cv2.dilate(duvar_maskesi, np.ones((5, 5), np.uint8)) > 0] = 255
    k = min(3.0, 2600 / max(gri.shape))
    buyuk = cv2.resize(gri, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
    try:
        d = pytesseract.image_to_data(buyuk, lang=DIL, config="--psm 11",
                                      output_type=pytesseract.Output.DICT)
    except Exception:
        return []
    kelimeler = []
    for i, metin in enumerate(d["text"]):
        metin = metin.strip()
        if not metin or float(d["conf"][i]) < 45 or not re.search(r"[A-Za-z0-9ÇĞİÖŞÜçğıöşü]", metin):
            continue
        x, y, w, h = (d[a][i] / k for a in ("left", "top", "width", "height"))
        kelimeler.append({"metin": metin, "x": x, "y": y, "w": w, "h": h, "guven": float(d["conf"][i])})
    return kelimeler


def ifadelere_birlestir(kelimeler):
    kalan = sorted(kelimeler, key=lambda k: (k["y"], k["x"]))
    ifadeler = []
    while kalan:
        grup = [kalan.pop(0)]
        degisti = True
        while degisti:
            degisti = False
            for k in list(kalan):
                for g in grup:
                    h = max(g["h"], k["h"])
                    ayni_satir = abs((g["y"] + g["h"] / 2) - (k["y"] + k["h"] / 2)) < 0.6 * h
                    yakin = (k["x"] - (g["x"] + g["w"]) < 1.6 * h) and (g["x"] - (k["x"] + k["w"]) < 1.6 * h)
                    if ayni_satir and yakin:
                        grup.append(k); kalan.remove(k); degisti = True
                        break
        grup.sort(key=lambda k: k["x"])
        x1 = min(k["x"] for k in grup); y1 = min(k["y"] for k in grup)
        x2 = max(k["x"] + k["w"] for k in grup); y2 = max(k["y"] + k["h"] for k in grup)
        ifadeler.append({"metin": " ".join(k["metin"] for k in grup), "kutu": [x1, y1, x2, y2],
                         "merkez": [(x1 + x2) / 2, (y1 + y2) / 2]})
    return ifadeler


def oda_turu(metin):
    jetonlar = [j for j in re.findall(r"[A-Z]+(?:-[A-Z]+)?", metin.translate(_TR).upper()) if len(j) >= 2]
    bulunan = []
    for j in jetonlar:
        if j in _ANAHTAR:
            bulunan.append(_ANAHTAR[j])
        elif len(j) >= 5:
            yakin = difflib.get_close_matches(j, _ANAHTAR.keys(), n=1, cutoff=0.72)
            if yakin:
                bulunan.append(_ANAHTAR[yakin[0]])
    ozel = [t for t in bulunan if t != "oda"]
    return ozel[0] if ozel else (bulunan[0] if bulunan else None)


_METRIK = re.compile(r"(\d{1,2}[.,]\d{1,2})\s*[xX×*]\s*(\d{1,2}[.,]\d{1,2})")
_FIT = re.compile(r"(\d{1,2})\s*['’`]\s*-?\s*(?:(\d{1,2})\s*[\"”]?)?\s*[xX×*]\s*(\d{1,2})\s*['’`]\s*-?\s*(?:(\d{1,2})\s*[\"”]?)?")
_FIT_GEVSEK = re.compile(r"(\d{1,2})\s*['’`-]\s*(\d{1,2})\s*[\"”]\s*[xX×*]\s*(\d{1,2})\s*['’`-]\s*(\d{1,2})\s*[\"”]?")
_ALAN = re.compile(r"(?:^|\s)N\s*[:.]?\s*(\d{1,3}(?:[.,]\d{1,2})?)\s*m")


def olcu_oku(metin):
    t = metin.replace("×", "x")
    m = _METRIK.search(t)
    if m:
        a, b = (float(v.replace(",", ".")) for v in m.groups())
        return {"tur": "boyut", "a": a, "b": b, "birim": "m"}
    m = _FIT.search(t) or _FIT_GEVSEK.search(t)
    if m:
        f1, i1, f2, i2 = (int(v) if v else 0 for v in m.groups())
        if i1 < 12 and i2 < 12:
            return {"tur": "boyut", "a": (f1 + i1 / 12) * 0.3048, "b": (f2 + i2 / 12) * 0.3048, "birim": "ft"}
    m = _ALAN.search(t)
    if m:
        return {"tur": "alan", "m2": float(m.group(1).replace(",", "."))}
    return None


def _oda_bul(nokta, odalar):
    for o in odalar:
        if cv2.pointPolygonTest(np.array(o["cokgen"], np.int32), (float(nokta[0]), float(nokta[1])), False) >= 0:
            return o
    return None


def plani_oku(kelimeler, odalar):
    ifadeler = ifadelere_birlestir(kelimeler)
    adaylar, olcekler = {}, []
    for f in ifadeler:
        f["oda_turu"] = oda_turu(f["metin"])
        f["olcu"] = olcu_oku(f["metin"])
        oda = _oda_bul(f["merkez"], odalar)
        f["oda"] = oda["no"] if oda else None
        if oda is None:
            continue
        if f["oda_turu"]:
            ad = re.sub(r"\s+\d+[.,]?\d*\s*[xX×].*$", "", f["metin"])
            ad = re.sub(r"[^\wÇĞİÖŞÜçğıöşü\s-]", "", ad).strip(" .:-")
            ad = re.sub(r"([A-Za-zÇĞİÖŞÜçğıöşü])(\d)", r"\1 \2", ad)
            adaylar.setdefault(oda["no"], []).append(
                (ONCELIK.get(f["oda_turu"], 3), len(adaylar.get(oda["no"], [])),
                 ad.title() if ad.isupper() else ad, f["oda_turu"]))
        o = f["olcu"]
        if not o:
            continue
        xs = [p[0] for p in oda["cokgen"]]; ys = [p[1] for p in oda["cokgen"]]
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        if o["tur"] == "boyut" and 1.0 <= o["a"] <= 20 and 1.0 <= o["b"] <= 20:
            secenekler = [(w / o["a"], h / o["b"]), (w / o["b"], h / o["a"])]
            s1, s2 = min(secenekler, key=lambda s: abs(s[0] - s[1]) / max(s))
            if abs(s1 - s2) / max(s1, s2) < 0.10:
                f["olcek"] = (s1 + s2) / 2
        elif o["tur"] == "alan" and 1.0 <= o["m2"] <= 150:
            f["olcek"] = float(np.sqrt(oda["alan_px"] / o["m2"]))
        if "olcek" in f:
            olcekler.append(f["olcek"])

    adlar = {}
    for no, liste in adaylar.items():
        en_iyi = min(a[0] for a in liste)
        secilen = sorted((a for a in liste if a[0] == en_iyi), key=lambda a: a[1])
        turler, isimler = [], []
        for _, _, ad, tur in secilen:
            if tur not in turler:
                turler.append(tur); isimler.append(ad)
        adlar[no] = {"ad": " + ".join(isimler[:3]), "tur": turler[0]}

    olcek = None
    if olcekler:
        ort = float(np.median(olcekler))
        uyumlu = [s for s in olcekler if abs(s - ort) / ort < 0.10]
        if len(uyumlu) >= max(1, len(olcekler) // 2):
            olcek = float(np.median(uyumlu))
            olcekler = uyumlu
    return {"ifadeler": ifadeler, "adlar": adlar, "olcek": olcek, "olcek_ornek": len(olcekler)}


def ocr_ciz(goruntu, ifadeler):
    cikti = cv2.addWeighted(goruntu, 0.55, np.full_like(goruntu, 255), 0.45, 0)
    kalin = max(2, int(max(goruntu.shape[:2]) / 700))
    for f in ifadeler:
        x1, y1, x2, y2 = (int(v) for v in f["kutu"])
        renk = (60, 170, 40) if f.get("oda_turu") else (20, 130, 235) if f.get("olcek") else \
               (220, 120, 40) if f.get("olcu") else (170, 170, 170)
        cv2.rectangle(cikti, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), renk, kalin)
    return cikti
