"""
1. Aşama: Ön işleme ve duvar maskesi
Kat planı görüntüsünden kalın duvarları ayırır; yazıları, ince çizgileri,
kapı yaylarını ve mobilyaları temizler.

Kullanım:
    python src/duvar_tespiti.py data/plan1.png
"""
import sys
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def en_koyu_tepe(gri):
    """Histogramdaki en koyu belirgin tepeyi (duvar rengini) bulur.
    Duvarlar genelde planın en koyu ve yeterince geniş alan kaplayan öğesidir."""
    hist = np.bincount(gri.ravel(), minlength=256).astype(float) / gri.size
    yumusak = np.convolve(hist, np.ones(9) / 9, "same")
    for i in range(1, 255):
        if (yumusak[i] >= yumusak[i - 1] and yumusak[i] >= yumusak[i + 1]
                and hist[max(0, i - 15):i + 16].sum() > 0.005):
            return i
    return 0


def on_isleme(goruntu):
    """Gri tonlama + eşikleme. Duvar pikselleri beyaz (255) olur.

    - Siyah-beyaz teknik çizimlerde Otsu eşiği kullanılır.
    - Otsu görüntünün %20'sinden fazlasını "koyu" sayıyorsa plan renkli/dekorludur
      (parke, çim, mobilya). Bu durumda Otsu orta tonları da duvar sanar; duvarlar
      ise hep en koyu renk olduğundan eşik "en koyu tepe + 60" olarak seçilir.
    Ayrıca kırmızıyla çizilmiş duvarlar (ör. ortak duvarlar) da eklenir."""
    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
    gri = cv2.GaussianBlur(gri, (3, 3), 0)
    otsu, ikili = cv2.threshold(gri, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if (ikili > 0).mean() > 0.20:
        esik = min(otsu, en_koyu_tepe(gri) + 60)
        _, ikili = cv2.threshold(gri, esik, 255, cv2.THRESH_BINARY_INV)
        print("Renkli/dekorlu plan algılandı, koyu-tepe eşiği kullanılıyor.")

    # Doygun kırmızı pikseller (renkli planlarda ortak duvarlar)
    hsv = cv2.cvtColor(goruntu, cv2.COLOR_BGR2HSV)
    kirmizi = cv2.inRange(hsv, (0, 150, 120), (10, 255, 255)) | \
              cv2.inRange(hsv, (170, 150, 120), (180, 255, 255))
    ikili = cv2.bitwise_or(ikili, kirmizi)
    return gri, ikili


def duvar_kalinligi_tahmin(ikili):
    """Tipik duvar kalınlığını (piksel) tahmin eder.
    1) Uzun, ince yapılandırma elemanlarıyla açma yapılarak yalnızca uzun düz
       yapılar (duvarlar) bırakılır; yazılar, mobilyalar, semboller elenir.
    2) Mesafe dönüşümünün sırt (yerel maksimum) noktaları her yapının yarı
       kalınlığını verir.
    3) Bu değerlerin ortancası (medyanı) tipik duvar kalınlığıdır. En büyük
       değer yerine ortanca kullanıldığı için farklı kalınlıktaki duvarlar
       (ör. kalın ortak duvarlar) sonucu bozmaz."""
    L = max(15, min(ikili.shape) // 20)
    uzun = cv2.bitwise_or(
        cv2.morphologyEx(ikili, cv2.MORPH_OPEN, np.ones((1, L), np.uint8)),
        cv2.morphologyEx(ikili, cv2.MORPH_OPEN, np.ones((L, 1), np.uint8)))
    mesafe = cv2.distanceTransform(uzun, cv2.DIST_L2, 5)
    sirt = (mesafe == cv2.dilate(mesafe, np.ones((3, 3), np.uint8))) & (mesafe >= 3.5)
    degerler = mesafe[sirt]
    if degerler.size == 0:            # yedek yöntem
        degerler = mesafe[mesafe > 0]
        return max(3, int(round(np.percentile(degerler, 98) * 2)))
    return max(3, int(round(np.median(degerler) * 2)))


def duvar_maskesi(ikili, kalinlik):
    """Duvar kalınlığının yarısından ince her şeyi morfolojik açma ile siler."""
    k = max(3, kalinlik // 2)
    cekirdek = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    maske = cv2.morphologyEx(ikili, cv2.MORPH_OPEN, cekirdek)

    # Küçük kalıntıları (ör. kalın yazı parçaları) alanına göre ele
    sayi, etiket, istat, _ = cv2.connectedComponentsWithStats(maske, 8)
    min_alan = (kalinlik * 2) ** 2
    temiz = np.zeros_like(maske)
    for i in range(1, sayi):
        if istat[i, cv2.CC_STAT_AREA] >= min_alan:
            temiz[etiket == i] = 255
    return temiz


def main():
    yol = sys.argv[1] if len(sys.argv) > 1 else "data/plan1.png"
    goruntu = cv2.imread(yol)
    if goruntu is None:
        print(f"HATA: '{yol}' okunamadı. Dosya adını ve konumunu kontrol et.")
        return

    gri, ikili = on_isleme(goruntu)
    kalinlik = duvar_kalinligi_tahmin(ikili)
    maske = duvar_maskesi(ikili, kalinlik)
    print(f"Görüntü boyutu: {goruntu.shape[1]}x{goruntu.shape[0]}")
    print(f"Tahmini duvar kalınlığı: {kalinlik} piksel")

    os.makedirs("output", exist_ok=True)
    ad = os.path.splitext(os.path.basename(yol))[0]
    cv2.imwrite(f"output/{ad}_ikili.png", ikili)
    cv2.imwrite(f"output/{ad}_duvarlar.png", maske)

    # Karşılaştırma görseli: orijinal | eşiklenmiş | duvar maskesi
    fig, eksen = plt.subplots(1, 3, figsize=(18, 6))
    eksen[0].imshow(cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB))
    eksen[0].set_title("Orijinal plan")
    eksen[1].imshow(ikili, cmap="gray")
    eksen[1].set_title("Eşikleme (Otsu)")
    eksen[2].imshow(maske, cmap="gray")
    eksen[2].set_title(f"Duvar maskesi (kalınlık ≈ {kalinlik}px)")
    for e in eksen:
        e.axis("off")
    plt.tight_layout()
    plt.savefig(f"output/{ad}_karsilastirma.png", dpi=100)
    print(f"Çıktılar output/ klasörüne kaydedildi.")
    plt.show()


if __name__ == "__main__":
    main()
