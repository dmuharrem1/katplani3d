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


def on_isleme(goruntu):
    """Gri tonlama + Otsu eşikleme. Siyah çizgiler beyaz (255) olur."""
    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
    gri = cv2.GaussianBlur(gri, (3, 3), 0)
    # Otsu eşiği otomatik seçer; INV ile koyu çizgiler beyaz olur
    _, ikili = cv2.threshold(gri, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return gri, ikili


def duvar_kalinligi_tahmin(ikili):
    """Mesafe dönüşümüyle tipik duvar kalınlığını (piksel) tahmin eder.
    Her koyu pikselin en yakın beyaz piksele uzaklığı ölçülür; duvarların
    ortasındaki en büyük değerler, kalınlığın yaklaşık yarısıdır."""
    mesafe = cv2.distanceTransform(ikili, cv2.DIST_L2, 5)
    degerler = mesafe[mesafe > 0]
    # Üst %2'lik dilim duvar merkezlerine karşılık gelir
    yari = np.percentile(degerler, 98)
    return max(3, int(round(yari * 2)))


def duvar_maskesi(ikili, kalinlik):
    """Duvar kalınlığının yarısından ince her şeyi morfolojik açma ile siler."""
    k = max(3, kalinlik // 2)
    cekirdek = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    maske = cv2.morphologyEx(ikili, cv2.MORPH_OPEN, cekirdek)

    # Küçük kalıntıları (ör. kalın yazı parçaları) alanına göre ele
    sayi, etiket, istat, _ = cv2.connectedComponentsWithStats(maske, 8)
    min_alan = (kalinlik * 4) ** 2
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
