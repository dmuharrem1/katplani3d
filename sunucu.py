import os
import sys
import json
import base64
import tempfile
import threading
import webbrowser
import traceback
import uuid
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs, unquote

import cv2
import numpy as np

KOK = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(KOK, "src"))
from katplani import analiz_et, yeniden_olustur, goruntuleyici_html
from model3d import obj_yaz

WEB = os.path.join(KOK, "web")
DOKULAR = os.path.join(WEB, "dokular")
MALZEMELER = ("parke", "fayans", "siva", "ahsap")
DATA = os.path.join(KOK, "data")
GORSEL_UZANTI = (".png", ".jpg", ".jpeg", ".webp")
PORT = 8000
OTURUMLAR = {}
OTURUM_KILIDI = threading.Lock()


def veri_uri(goruntu, en=1600, kalite=88):
    if goruntu.ndim == 2:
        goruntu = cv2.cvtColor(goruntu, cv2.COLOR_GRAY2BGR)
    if goruntu.shape[1] > en:
        goruntu = cv2.resize(goruntu, (en, int(goruntu.shape[0] * en / goruntu.shape[1])),
                             interpolation=cv2.INTER_AREA)
    ok, bayt = cv2.imencode(".jpg", goruntu, [cv2.IMWRITE_JPEG_QUALITY, kalite])
    return "data:image/jpeg;base64," + base64.b64encode(bayt).decode()


def obj_metni(sahne):
    with tempfile.NamedTemporaryFile("w+", suffix=".obj", delete=False, encoding="utf-8") as f:
        yol = f.name
    obj_yaz(sahne, yol)
    with open(yol, encoding="utf-8") as f:
        metin = f.read()
    os.remove(yol)
    return metin


def gomulu_goruntuleyici(sahne):
    return goruntuleyici_html(sahne).replace(
        "</style>", "#panel h1,#panel .alt,#panel .ozet{display:none}#panel{width:250px}</style>", 1)


def doku_listesi():
    sonuc = {}
    if not os.path.isdir(DOKULAR):
        return sonuc
    for ad in MALZEMELER:
        klasor = os.path.join(DOKULAR, ad)
        if not os.path.isdir(klasor):
            continue
        dosyalar = []
        for kok, _, liste in os.walk(klasor):
            dosyalar += [os.path.relpath(os.path.join(kok, f), DOKULAR).replace(os.sep, "/")
                         for f in liste if f.lower().endswith((".jpg", ".jpeg", ".png"))]

        def bul(*anahtarlar, haric=()):
            for f in sorted(dosyalar):
                k = os.path.basename(f).lower()
                if any(a in k for a in anahtarlar) and not any(h in k for h in haric):
                    return "/dokular/" + f
            return None

        harita = {
            "renk": bul("color", "diff", "albedo", "basecolor"),
            "normal": bul("normalgl", "nor_gl") or bul("normal", "nor_", haric=("normaldx", "nor_dx")),
            "puruz": bul("roughness", "rough"),
        }
        if harita["renk"]:
            sonuc[ad] = harita
    hdr = sorted(f for f in os.listdir(DOKULAR) if f.lower().endswith(".hdr"))
    if hdr:
        sonuc["ortam"] = "/dokular/" + hdr[0]
    return sonuc


def sayi(q, ad):
    try:
        return float(q[ad][0]) if ad in q and q[ad][0] != "" else None
    except ValueError:
        return None


def analiz_yaniti(bayt, ad, q):
    goruntu = cv2.imdecode(np.frombuffer(bayt, np.uint8), cv2.IMREAD_COLOR)
    if goruntu is None:
        raise ValueError("Görüntü okunamadı. PNG, JPG ya da WEBP dosyası yükleyin.")
    elle_olcek = sayi(q, "olcek")
    yukseklikler = {k: v for k in ("duvar_y", "kapi_y", "denizlik", "pencere_ust")
                    if (v := sayi(q, k)) is not None}
    foto = q.get("foto", ["oto"])[0]
    s = analiz_et(goruntu, elle_olcek, ad, yukseklikler, foto if foto in ("oto", "acik", "kapali") else "oto")
    return yanit_olustur(s, ad, oturum_ac(s, yukseklikler))


def oturum_ac(s, yukseklikler):
    anahtar = uuid.uuid4().hex
    with OTURUM_KILIDI:
        OTURUMLAR[anahtar] = {"s": s, "yukseklikler": yukseklikler}
        while len(OTURUMLAR) > 8:
            OTURUMLAR.pop(next(iter(OTURUMLAR)))
    return anahtar


def duzenleme_yaniti(veri):
    with OTURUM_KILIDI:
        oturum = OTURUMLAR.get(str(veri.get("oturum", "")))
    if not oturum:
        raise ValueError("Bu planın oturumu sona ermiş. Planı yeniden yükleyip tekrar deneyin.")
    try:
        duvarlar, bosluklar = list(veri["duvarlar"]), list(veri["bosluklar"])
    except (KeyError, TypeError):
        raise ValueError("Düzenleme verisi eksik.")
    turler = veri.get("turler") if isinstance(veri.get("turler"), list) else []
    s = yeniden_olustur(oturum["s"], duvarlar, bosluklar, oturum["yukseklikler"], turler)
    return yanit_olustur(s, s["plan"]["kaynak"], veri["oturum"], duzeltildi=True)


def yanit_olustur(s, ad, oturum, duzeltildi=False):
    odalar = [{k: o.get(k) for k in ("no", "alan_m2", "alan_px", "en_m", "boy_m", "renk", "ad", "tur", "merkez")} for o in s["odalar"]]
    yerlesim = (s["sahne"] or {}).get("oda_turleri", {})
    for o in odalar:
        o["yerlesim"] = yerlesim.get(str(o["no"]))
    return {
        "ad": ad,
        "oturum": oturum,
        "duzeltildi": duzeltildi,
        "boyut": [int(s["orijinal"].shape[1]), int(s["orijinal"].shape[0])],
        "sureler": {k: round(v * 1000, 1) for k, v in s["sureler"].items()},
        "kalinlik": s["kalinlik"],
        "egiklik": round(s["egiklik"], 2),
        "foto": bool(s["foto"]["uygulandi"]),
        "ocr_var": bool(s["ocr"]["var"]),
        "renkli_plan": s["renkli_plan"],
        "sayilar": s["sayilar"],
        "duvar_sayisi": s["duvar_sayisi"],
        "olcek": s["olcek"],
        "olcek_kaynak": s["olcek_kaynak"],
        "olcek_kapi_sayisi": s["olcek_kapi_sayisi"],
        "odalar": odalar,
        "toplam_alan": round(sum(o["alan_m2"] or 0 for o in odalar), 2),
        "gorseller": {
            **({"foto_kagit": veri_uri(s["foto"]["kagit"]), "foto_temiz": veri_uri(s["foto"]["temiz"])}
               if s["foto"]["uygulandi"] else {}),
            **({"ocr": veri_uri(s["ocr"]["gorsel"])} if s["ocr"].get("gorsel") is not None else {}),
            "orijinal": veri_uri(s["orijinal"]),
            "ikili": veri_uri(255 - s["ikili"]),
            "maske": veri_uri(255 - s["maske"]),
            "vektorler": veri_uri(s["vektorler"]),
            "odalar": veri_uri(s["oda_gorseli"]),
        },
        "goruntuleyici": gomulu_goruntuleyici(s["sahne"]) if s["sahne"] else None,
        "obj": obj_metni(s["sahne"]) if s["sahne"] else None,
        "plan": s["plan"],
    }


class Isleyici(BaseHTTPRequestHandler):
    def log_message(self, bicim, *args):
        pass

    def gonder(self, kod, govde, tur="application/json; charset=utf-8"):
        if isinstance(govde, (dict, list)):
            govde = json.dumps(govde, ensure_ascii=False)
        if isinstance(govde, str):
            govde = govde.encode("utf-8")
        self.send_response(kod)
        self.send_header("Content-Type", tur)
        self.send_header("Content-Length", str(len(govde)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(govde)

    def dosya_gonder(self, yol, tur):
        if not os.path.isfile(yol):
            return self.gonder(404, {"hata": "Bulunamadı"})
        with open(yol, "rb") as f:
            self.gonder(200, f.read(), tur)

    def do_GET(self):
        yol = urlparse(self.path).path
        if yol in ("/", "/index.html"):
            return self.dosya_gonder(os.path.join(WEB, "index.html"), "text/html; charset=utf-8")
        if yol == "/api/dokular":
            return self.gonder(200, doku_listesi())
        if yol.startswith("/dokular/"):
            tam = os.path.realpath(os.path.join(DOKULAR, unquote(yol[len("/dokular/"):])))
            if not tam.startswith(os.path.realpath(DOKULAR) + os.sep):
                return self.gonder(404, {"hata": "Bulunamadı"})
            uzanti = os.path.splitext(tam)[1].lower()
            tur = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}.get(uzanti, "application/octet-stream")
            return self.dosya_gonder(tam, tur)
        if yol == "/api/ornekler":
            liste = sorted(f for f in os.listdir(DATA) if f.lower().endswith(GORSEL_UZANTI)) if os.path.isdir(DATA) else []
            return self.gonder(200, liste)
        if yol.startswith("/ornek/"):
            ad = os.path.basename(unquote(yol[len("/ornek/"):]))
            uzanti = os.path.splitext(ad)[1].lower()
            if uzanti not in GORSEL_UZANTI:
                return self.gonder(404, {"hata": "Bulunamadı"})
            tur = {".png": "image/png", ".webp": "image/webp"}.get(uzanti, "image/jpeg")
            return self.dosya_gonder(os.path.join(DATA, ad), tur)
        self.gonder(404, {"hata": "Bulunamadı"})

    def do_POST(self):
        u = urlparse(self.path)
        if u.path not in ("/api/analiz", "/api/duzenle"):
            return self.gonder(404, {"hata": "Bulunamadı"})
        try:
            uzunluk = int(self.headers.get("Content-Length", 0))
            if uzunluk <= 0 or uzunluk > 40 * 1024 * 1024:
                return self.gonder(400, {"hata": "Dosya boş ya da çok büyük (en fazla 40 MB)."})
            bayt = self.rfile.read(uzunluk)
            if u.path == "/api/duzenle":
                try:
                    veri = json.loads(bayt.decode("utf-8"))
                except ValueError:
                    raise ValueError("Düzenleme verisi okunamadı.")
                return self.gonder(200, duzenleme_yaniti(veri))
            ad = unquote(self.headers.get("X-Dosya-Adi", "plan.png"))
            self.gonder(200, analiz_yaniti(bayt, ad, parse_qs(u.query)))
        except ValueError as hata:
            self.gonder(422, {"hata": str(hata)})
        except Exception:
            traceback.print_exc()
            self.gonder(500, {"hata": "Plan işlenirken beklenmeyen bir hata oluştu. Terminaldeki ayrıntıya bakın."})


def main():
    adres = f"http://localhost:{PORT}"
    sunucu = ThreadingHTTPServer(("127.0.0.1", PORT), Isleyici)
    print(f"Sunucu çalışıyor: {adres}   (durdurmak için Ctrl+C)")
    if "--acma" not in sys.argv:
        threading.Timer(0.8, lambda: webbrowser.open(adres)).start()
    try:
        sunucu.serve_forever()
    except KeyboardInterrupt:
        print("\nSunucu durduruldu.")


if __name__ == "__main__":
    main()
