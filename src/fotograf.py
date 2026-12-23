import cv2
import numpy as np


def _kucult(goruntu, en=1000):
    h, w = goruntu.shape[:2]
    k = min(1.0, en / max(h, w))
    return (cv2.resize(goruntu, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else goruntu), k


def _kose_sirala(p):
    p = np.asarray(p, np.float32).reshape(4, 2)
    toplam, fark = p.sum(axis=1), np.diff(p, axis=1).ravel()
    return np.float32([p[np.argmin(toplam)], p[np.argmin(fark)], p[np.argmax(toplam)], p[np.argmax(fark)]])


def _dortgene_indir(kontur):
    cevre = cv2.arcLength(kontur, True)
    for oran in (0.01, 0.015, 0.02, 0.03, 0.04, 0.05):
        yaklasik = cv2.approxPolyDP(kontur, oran * cevre, True)
        if len(yaklasik) == 4 and cv2.isContourConvex(yaklasik):
            return yaklasik.reshape(4, 2)
    kabuk = cv2.convexHull(kontur).reshape(-1, 2).astype(np.float32)
    toplam, fark = kabuk.sum(axis=1), np.diff(kabuk, axis=1).ravel()
    return kabuk[[np.argmin(toplam), np.argmin(fark), np.argmax(toplam), np.argmax(fark)]]


def kagit_bul(goruntu):
    kucuk, k = _kucult(goruntu)
    gri = cv2.GaussianBlur(cv2.cvtColor(kucuk, cv2.COLOR_BGR2GRAY), (7, 7), 0)
    h, w = gri.shape
    alan_top = h * w
    adaylar = []

    _, parlak = cv2.threshold(gri, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kenar = cv2.dilate(cv2.Canny(gri, 30, 90), np.ones((5, 5), np.uint8))
    kenar_dolu = np.zeros_like(kenar)
    for c in cv2.findContours(kenar, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        cv2.drawContours(kenar_dolu, [c], -1, 255, -1)

    boy = max(5, int(min(h, w) * 0.03)) | 1
    for maske in (parlak, kenar_dolu):
        m = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (boy, boy)))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (boy, boy)))
        konturlar = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not konturlar:
            continue
        c = max(konturlar, key=cv2.contourArea)
        alan = cv2.contourArea(c)
        if not 0.15 * alan_top < alan < 0.97 * alan_top:
            continue
        dort = _dortgene_indir(c)
        dolu = alan / max(1.0, cv2.contourArea(dort.astype(np.float32)))
        adaylar.append((abs(1 - dolu), alan, dort))

    if not adaylar:
        return None
    adaylar.sort(key=lambda a: (a[0] > 0.08, -a[1]))
    return _kose_sirala(adaylar[0][2] / k)


def fotograf_mi(goruntu, koseler):
    if koseler is None:
        return False
    h, w = goruntu.shape[:2]
    alan = cv2.contourArea(koseler.astype(np.float32))
    if alan > 0.92 * h * w:
        return False
    kucuk, k = _kucult(goruntu, 600)
    maske = np.zeros(kucuk.shape[:2], np.uint8)
    cv2.fillPoly(maske, [np.round(koseler * k).astype(np.int32)], 255)
    maske = cv2.dilate(maske, np.ones((15, 15), np.uint8))
    gri = cv2.cvtColor(kucuk, cv2.COLOR_BGR2GRAY)
    dis = gri[maske == 0]
    if dis.size == 0 or not (dis.mean() < 200 or dis.std() > 25):
        return False
    ic_maske = np.zeros(kucuk.shape[:2], np.uint8)
    cv2.fillPoly(ic_maske, [np.round(koseler * k).astype(np.int32)], 255)
    ic = gri[cv2.erode(ic_maske, np.ones((15, 15), np.uint8)) > 0]
    return ic.size > 0 and (ic >= 0.75 * np.percentile(ic, 95)).mean() > 0.65


def isik_dengesiz_mi(goruntu):
    kucuk, _ = _kucult(goruntu, 600)
    gri = cv2.cvtColor(kucuk, cv2.COLOR_BGR2GRAY)
    arka = cv2.morphologyEx(gri, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    arka = cv2.GaussianBlur(arka, (0, 0), 15)
    ortanca = float(np.median(gri))
    if ortanca >= 240 and arka.std() < 6:
        return False
    return arka.std() > 8 or ortanca < 225


def perspektif_duzelt(goruntu, koseler, kirp=0.006):
    tl, tr, br, bl = koseler
    en = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    boy = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    hedef = np.float32([[0, 0], [en - 1, 0], [en - 1, boy - 1], [0, boy - 1]])
    duz = cv2.warpPerspective(goruntu, cv2.getPerspectiveTransform(koseler, hedef), (en, boy),
                              flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    p = int(min(en, boy) * kirp)
    return duz[p:boy - p, p:en - p]


def isik_duzelt(goruntu):
    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
    kucuk, k = _kucult(gri, 700)
    boy = max(15, int(min(kucuk.shape) * 0.04)) | 1
    arka = cv2.morphologyEx(kucuk, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (boy, boy)))
    arka = cv2.GaussianBlur(arka, (0, 0), boy / 2)
    arka = cv2.resize(arka, (gri.shape[1], gri.shape[0]), interpolation=cv2.INTER_LINEAR)
    duz = cv2.divide(gri, np.maximum(arka, 1), scale=255)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    duz = clahe.apply(duz)
    lut = np.clip((np.arange(256) - 40) * 255.0 / (225 - 40), 0, 255).astype(np.uint8)
    duz = cv2.LUT(duz, lut)
    duz = cv2.medianBlur(duz, 3)
    return duz


def fotografi_duzelt(goruntu, mod="oto", en_fazla=2600):
    sonuc = {"uygulandi": False}
    if mod == "kapali":
        return goruntu, sonuc
    koseler = kagit_bul(goruntu)
    if mod == "oto" and not fotograf_mi(goruntu, koseler):
        if not isik_dengesiz_mi(goruntu):
            return goruntu, sonuc
        koseler = None

    isaretli = goruntu.copy()
    if koseler is not None:
        duz = perspektif_duzelt(goruntu, koseler)
        kalin = max(3, int(max(goruntu.shape[:2]) / 250))
        cv2.polylines(isaretli, [np.round(koseler).astype(np.int32)], True, (40, 200, 90), kalin, cv2.LINE_AA)
        for x, y in koseler:
            cv2.circle(isaretli, (int(x), int(y)), kalin * 4, (40, 200, 90), -1, cv2.LINE_AA)
    else:
        duz = goruntu
    duz, _ = _kucult(duz, en_fazla)
    temiz = isik_duzelt(duz)
    sonuc.update(uygulandi=True, koseler=None if koseler is None else koseler.round(1).tolist(),
                 kagit=isaretli, duz=duz, temiz=temiz)
    return cv2.cvtColor(temiz, cv2.COLOR_GRAY2BGR), sonuc
