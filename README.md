# Plan3D: Kat Planından 3D Model

Bir dairenin 2D kat planı görüntüsünü okuyup tarayıcıda gezilebilen bir 3D modele dönüştüren Görüntü İşleme dersi projesi. Derin öğrenme kullanılmaz; her adım klasik OpenCV yöntemleriyle yapılır.

![3D model](gorseller/3d_model.png)

## Ne yapar?

- Plandaki **duvarları, kapıları, pencereleri ve odaları** bulur.
- Oda alanlarını **metrekare** olarak hesaplar.
- **Telefonla çekilmiş** bir plan fotoğrafını düzeltip okuyabilir.
- Plandaki **oda adlarını ve ölçü yazılarını** okur (OCR).
- Yanlış bulunan duvar veya kapıyı **elle düzeltmeye** izin verir.
- Odalara otomatik **mobilya** yerleştirir ve **3D model** üretir.

## Kurulum

```
conda create -n katplani python=3.11 -y
conda activate katplani
pip install -r requirements.txt
```

Oda adlarının okunması için [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) kurulabilir (kurulumda **Turkish** dilini seçin). Kurulmazsa program OCR olmadan çalışır.

## Kullanım

```
python sunucu.py
```

Tarayıcıda `http://localhost:8000` açılır. Örnek bir plan seçin ya da kendi planınızı yükleyin.

![Web arayüzü](gorseller/site.png)

Program bir şeyi yanlış bulursa **Düzenle** sekmesinden duvar ekleyip silebilir, kapı ve pencerelerin türünü değiştirebilirsiniz. Odalar ve 3D model anında güncellenir.

![Düzeltme editörü](gorseller/editor.png)

## Nasıl çalışır?

![İşlem adımları](gorseller/asamalar.png)

| Adım | Ne yapılıyor | Kullanılan yöntemler |
|---|---|---|
| 1. Fotoğraf düzeltme | Kâğıt bulunur, düzleştirilir, gölge silinir | Canny, kontur, perspektif dönüşümü, CLAHE |
| 2. Eşikleme | Koyu çizgiler arka plandan ayrılır | Otsu, Hough ile eğiklik düzeltme |
| 3. Duvar maskesi | Yazılar ve ince çizgiler silinir, duvarlar kalır | Mesafe dönüşümü, morfolojik açma |
| 4. Kapı ve pencere | Duvar boşluklarında kapı yayı ve pencere çizgileri aranır | Yay örnekleme, çizgi profili |
| 5. Odalar | Kapalı alanlar bulunur, alanları hesaplanır | Bağlı bileşen analizi |
| 6. Metin okuma | Oda adları ve ölçüler okunur, ölçek bulunur | Tesseract OCR |
| 7. 3D model | Duvarlar yükseltilir, kapı, pencere ve mobilya eklenir | three.js |

## Sonuçlar

| Plan | Kapı | Pencere | Oda | Toplam alan |
|---|---|---|---|---|
| plan1 | 6 | 7 | 11 | 135,4 m² |
| plan2 | 7 | 3 | 7 | 84,1 m² |
| plan3 | 12 | 9 | 9 | 147,4 m² |

Hesaplanan oda alanları plandaki ölçülerle neredeyse aynı çıkıyor:

| Oda | Planda yazan | Program | Fark |
|---|---|---|---|
| plan3 · Master Bedroom | 12,96 m² | 13,05 m² | %0,7 |
| plan3 · Bedroom 1 | 10,24 m² | 10,27 m² | %0,3 |
| plan2 · Master Bed | 19,80 m² | 19,73 m² | %0,4 |

Telefon fotoğrafında düzeltme kapalıyken 85 kapı (yanlış) bulunurken, düzeltme açıkken temiz planla aynı sonuç (7 kapı) elde edildi.

## Sınırlamalar

- En iyi sonucu duvarları koyu ve belirgin çizilmiş planlarda verir.
- Pencerenin hemen yanında başka bir çizgi varsa kapı sanılabilir; Düzenle sekmesinden düzeltilebilir.
- Mobilyalar plandan okunmaz, oda şekline göre kurallarla yerleştirilir.

## Klasör yapısı

```
katplani3d/
├── sunucu.py       Web sunucusu
├── src/            Görüntü işleme ve 3D kodları
├── web/            Web arayüzü
├── data/           Örnek planlar
└── gorseller/      README görselleri
```

## Kaynaklar

OpenCV, NumPy, Tesseract OCR, three.js. Malzeme dokuları ve HDRI: ambientCG ve Poly Haven (CC0).
